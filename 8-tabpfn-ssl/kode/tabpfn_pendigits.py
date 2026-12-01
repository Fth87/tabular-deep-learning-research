"""TabPFN 3.5 beku: fitur lintasan dan satu putaran pseudo-label pada Pen Digits."""

import argparse
import csv
import json
import os
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from tabpfn_konteks import (
    PERCENTS, SEEDS, TABPFN_VERSION, WEIGHT_NAME, atomic_npz, choose_unlabeled, digest,
    evaluate, group_key, make_model, parse_list, read_data, read_jsonl, save_json, teacher, weights,
)

HERE = Path(__file__).resolve().parent
DATASET = "pendigits"
VARIANTS = {
    "tabpfn": ("original", "none"),
    "tabpfn_loop_hard_k1": ("original", "all"),
    "tabpfn_trajectory": ("trajectory", "none"),
    "tabpfn_selected": ("original", "selected"),
    "tabpfn_trajectory_selected": ("trajectory", "selected"),
}
PAIRS = {
    "trajectory_without_ssl": ("tabpfn_trajectory", "tabpfn"),
    "ssl_on_original": ("tabpfn_selected", "tabpfn"),
    "ssl_on_trajectory": ("tabpfn_trajectory_selected", "tabpfn_trajectory"),
    "trajectory_with_ssl": ("tabpfn_trajectory_selected", "tabpfn_selected"),
    "selection_vs_hard_loop": ("tabpfn_selected", "tabpfn_loop_hard_k1"),
    "combined_vs_hard_loop": ("tabpfn_trajectory_selected", "tabpfn_loop_hard_k1"),
}


def find_splits(explicit, stats, percents):
    if explicit:
        roots = [Path(explicit).expanduser()]
    else:
        roots = [root / "5-augmentasi-latent/data" for root in (HERE.parent, HERE.parents[1])]
        roots.extend(path.parent for path in sorted(Path("/kaggle/input").rglob("label_01")))
    for root in roots:
        if all(
            (root / f"label_{pct:02d}" / DATASET / file).is_file()
            for pct in percents for file in stats[str(pct)]["split_sha256"]
        ):
            return root.resolve()
    raise SystemExit("Split Pen Digits tahap 7 tidak ditemukan. Pasang dataset Kaggle atau isi DATA_DIR.")


def trajectory_features(x, scaler):
    # Geometri harus dihitung pada koordinat asli, karena tiap kolom punya skala berbeda.
    restored = x * np.asarray(scaler["scale"]) + np.asarray(scaler["mean"])
    coords = np.rint(restored).reshape(len(x), 8, 2)
    steps = np.diff(coords, axis=1)
    lengths = np.linalg.norm(steps, axis=-1, keepdims=True)
    directions = steps / np.maximum(lengths, 1e-6)
    width, height = np.ptp(coords, axis=1).T
    aspect = np.log((width + 1.0) / (height + 1.0))
    length = lengths.sum(axis=1)
    return np.concatenate((x, steps.reshape(len(x), 14), directions.reshape(len(x), 14),
                           aspect[:, None], length), axis=1).astype(np.float32)


def choose_pseudo(raw, geometry, y_lab, threshold):
    raw_label = raw.argmax(axis=1)
    geom_label = geometry.argmax(axis=1)
    confidence = np.minimum(raw.max(axis=1), geometry.max(axis=1))
    agree = raw_label == geom_label
    eligible = agree & (confidence >= threshold)

    # Alokasikan kapasitas pool sesuai proporsi kelas train berlabel.
    counts = np.bincount(y_lab, minlength=raw.shape[1])
    shares = len(raw) * counts / counts.sum()
    quotas = np.floor(shares).astype(int)
    remainder = len(raw) - int(quotas.sum())
    if remainder:
        quotas[np.argsort(-(shares - quotas), kind="stable")[:remainder]] += 1

    selected = []
    for label, quota in enumerate(quotas):
        rows = np.flatnonzero(eligible & (raw_label == label))
        order = np.argsort(-confidence[rows], kind="stable")
        selected.extend(rows[order[:quota]].tolist())
    selected = np.asarray(sorted(selected), dtype=int)
    return raw_label, geom_label, confidence, agree, eligible, quotas, selected


def run_group(args, data, scaler, checkpoint, percent, seed, results_path, completed):
    key = group_key(DATASET, percent, seed)
    prediction_dir = args.out / "prediksi" / key
    diagnostic_path = args.out / "diagnostik" / f"{key}.npz"
    pending = [name for name in VARIANTS
               if (key, name) not in completed or not (prediction_dir / f"{name}.npz").is_file()]
    if not pending and diagnostic_path.is_file():
        return

    task, splits, _ = read_data(data, DATASET, percent)
    x_lab, y_lab = splits["train_labeled"]
    x_val, y_val = splits["validation"]
    x_test, y_test = splits["test"]
    all_unlabeled = splits["train_unlabeled"][0]
    limit = min(args.max_unlabeled, len(y_lab) * args.unlabeled_per_label)
    row_ids = choose_unlabeled(len(all_unlabeled), limit, seed)
    if not len(row_ids):
        raise ValueError("Pool tanpa label kosong.")
    x_unl = all_unlabeled[row_ids]
    original = (x_lab, x_unl, x_val, x_test)
    views = {"original": original, "trajectory": tuple(trajectory_features(x, scaler) for x in original)}

    model = make_model(task, seed, checkpoint, args.device)

    def proba(x):
        return teacher(model, x, task, args.chunk)

    def fit_context(x, targets):
        model.fit(x, targets)
        if not np.array_equal(model.classes_, np.arange(len(np.unique(y_lab)))):
            raise ValueError("Urutan kelas TabPFN tidak cocok dengan label split.")

    initial = {}
    for view, (xl, xu, xv, xt) in views.items():
        fit_context(xl, y_lab)
        initial[view] = (proba(xu), proba(xv), proba(xt))
    p_raw = initial["original"][0]
    p_geometry = initial["trajectory"][0]
    raw_label, geom_label, conf, agree, eligible, quotas, selected = choose_pseudo(
        p_raw, p_geometry, y_lab, args.min_confidence
    )
    marked = np.zeros(len(row_ids), dtype=bool)
    marked[selected] = True
    atomic_npz(diagnostic_path, {
        "unlabeled_row": row_ids, "plain_class": raw_label, "trajectory_class": geom_label,
        "plain_confidence": p_raw.max(axis=1), "trajectory_confidence": p_geometry.max(axis=1),
        "joint_confidence": conf, "agreement": agree, "eligible": eligible, "selected": marked,
        "quota_per_class": quotas, "labeled_class_counts": np.bincount(y_lab, minlength=len(quotas)),
    }, compress=True)

    for name in pending:
        view, strategy = VARIANTS[name]
        xl, xu, xv, xt = views[view]
        if strategy == "all":
            used = np.arange(len(row_ids))
        elif strategy == "selected":
            used = selected
        else:
            used = np.empty(0, dtype=int)
        if len(used):
            fit_context(np.concatenate((xl, xu[used])), np.concatenate((y_lab, raw_label[used])))
            pred_val, pred_test = proba(xv), proba(xt)
        else:
            _, pred_val, pred_test = initial[view]
        results, arrays = evaluate(task, None, y_val, y_test, pred_val, pred_test)
        atomic_npz(prediction_dir / f"{name}.npz", arrays, compress=True)
        row = {
            "dataset": DATASET, "label_percent": percent, "seed": seed, "name": name,
            "view": view, "strategy": strategy, "n_features": xl.shape[1], "n_labeled": len(y_lab),
            "n_unlabeled": len(row_ids), "n_agreement": int(agree.sum()), "n_eligible": int(eligible.sum()),
            "n_pseudo": len(used), "pseudo_per_class": np.bincount(raw_label[used], minlength=len(quotas)).tolist(),
            "min_confidence": args.min_confidence,
            "fallback_label_only": strategy == "selected" and not len(used),
            **results,
        }
        with results_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, allow_nan=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
        print(f"{key} {name}: Macro-F1 val {results['validation']['macro_f1']:.4f}, "
              f"test {results['test']['macro_f1']:.4f}, pseudo-label {len(used)}/{len(row_ids)}", flush=True)


def save_csv(file, rows):
    if rows:
        with file.open("w", newline="", encoding="utf-8") as sink:
            writer = csv.DictWriter(sink, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summarize(out, rows, seeds, percents):
    grouped, flat, paired = defaultdict(dict), [], []
    latest = {(r["label_percent"], r["name"], r["seed"]): r for r in rows}
    for (percent, name, seed), row in sorted(latest.items()):
        grouped[percent, name][seed] = row
        flat.append({"label_percent": percent, "name": name, "seed": seed,
                     "n_agreement": row["n_agreement"], "n_eligible": row["n_eligible"],
                     "n_pseudo": row["n_pseudo"], "n_unlabeled": row["n_unlabeled"],
                     "fallback_label_only": row["fallback_label_only"],
                     **{f"{split}_{metric}": value for split in ("validation", "test")
                        for metric, value in row[split].items()}})

    report = ["# Pen Digits · TabPFN dengan fitur lintasan", "",
              "Metode diurutkan berdasarkan Macro-F1 validasi. Skor test memakai metode yang sama.", ""]
    for percent in percents:
        report.extend([f"## {percent}% label", "",
                       "| Metode | Macro-F1 validasi | Macro-F1 test | Pseudo-label rata-rata |",
                       "|---|---:|---:|---:|"])
        stats = []
        for name in VARIANTS:
            group = grouped[percent, name]
            if not set(seeds) <= group.keys():
                continue
            vals = [group[s]["validation"]["macro_f1"] for s in seeds]
            tests = [group[s]["test"]["macro_f1"] for s in seeds]
            stats.append((name, mean(vals), stdev(vals) if len(vals) > 1 else None,
                          mean(tests), mean(group[s]["n_pseudo"] for s in seeds)))
        for name, val, sd, test, size in sorted(stats, key=lambda item: -item[1]):
            spread = f" ± {sd:.4f}" if sd is not None else ""
            report.append(f"| {name} | {val:.4f}{spread} | {test:.4f} | {size:.1f} |")
        report.append("")
        for comparison, (candidate, baseline) in PAIRS.items():
            a, b = grouped[percent, candidate], grouped[percent, baseline]
            for seed in seeds:
                if seed in a and seed in b:
                    paired.append({"label_percent": percent, "seed": seed, "comparison": comparison,
                                   "variant": candidate, "baseline": baseline,
                                   **{f"delta_{split}": a[seed][split]["macro_f1"] - b[seed][split]["macro_f1"]
                                      for split in ("validation", "test")}})

    (out / "ringkasan.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    save_csv(out / "skor_per_run.csv", flat)
    save_csv(out / "selisih_berpasangan.csv", paired)
    print("\n".join(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data")
    parser.add_argument("--weights", default=os.getenv("TABPFN_WEIGHTS"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--percents", default="1")
    parser.add_argument("--seeds", default="42,123,456")
    parser.add_argument("--min-confidence", type=float, default=0.95)
    parser.add_argument("--unlabeled-per-label", type=int, default=5)
    parser.add_argument("--max-unlabeled", type=int, default=5000)
    parser.add_argument("--chunk", type=int, default=2000)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    if not 0 <= args.min_confidence <= 1 or min(args.unlabeled_per_label, args.max_unlabeled, args.chunk) < 1:
        parser.error("Confidence harus 0–1; batas pool dan chunk harus positif.")
    if version("tabpfn") != TABPFN_VERSION:
        parser.error(f"Gunakan tabpfn=={TABPFN_VERSION}.")
    percents, seeds = parse_list(args.percents, PERCENTS), parse_list(args.seeds, SEEDS)
    metadata = json.loads((HERE / "pendigits_coordinate_scaler.json").read_text())
    stats = metadata["by_label_percent"]
    data = find_splits(args.data, stats, percents)
    for percent in percents:
        folder = data / f"label_{percent:02d}" / DATASET
        for name, sha in stats[str(percent)]["split_sha256"].items():
            if digest(folder / name) != sha:
                parser.error(f"{folder / name} tidak cocok dengan skala koordinat dari split tahap 7.")

    checkpoint = weights(HERE, args.weights)
    config = {
        "percents": percents, "seeds": seeds, "min_confidence": args.min_confidence,
        "unlabeled_per_label": args.unlabeled_per_label, "max_unlabeled": args.max_unlabeled,
        "chunk": args.chunk, "device": args.device, "tabpfn_version": TABPFN_VERSION,
        "weights": WEIGHT_NAME, "weights_sha256": digest(checkpoint),
        "source_sha256": {name: digest(HERE / name) for name in
                          ("tabpfn_pendigits.py", "tabpfn_konteks.py", "stage8_common.py",
                           "pendigits_coordinate_scaler.json")},
        "split_sha256": {str(p): stats[str(p)]["split_sha256"] for p in percents},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    config_path = args.out / "config.json"
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        parser.error("Output berasal dari konfigurasi lain. Pilih folder output baru untuk setting ini.")
    save_json(config_path, config)

    results_path = args.out / "results.jsonl"
    completed = {(group_key(DATASET, r["label_percent"], r["seed"]), r["name"])
                 for r in read_jsonl(results_path, repair_tail=True)}
    for percent in percents:
        for seed in seeds:
            run_group(args, data, stats[str(percent)], checkpoint, percent, seed, results_path, completed)
    summarize(args.out, read_jsonl(results_path), seeds, percents)


if __name__ == "__main__":
    main()
