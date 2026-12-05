"""SSL in-context untuk TabPFN 3.5 dan TabICLv2.

CF-MIC memperbarui distribusi pseudo-label lewat K fold selama L putaran.
Setelah refresh selesai, undi M konteks penuh dan rata-ratakan prediksinya.
Loop biasa memakai baris unlabeled yang sama sebagai konteks dan query.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np

from tabpfn_konteks import (
    DATASETS, METRIC, PERCENTS, SEEDS, TABPFN_VERSION, WEIGHT_NAME, atomic_npz, choose_unlabeled, evaluate,
    find_data, group_key, make_model, parse_list, read_data, read_jsonl, teacher, weights,
)

BACKBONES = ("tabpfn", "tabicl")
STRATEGIES = ("hard", "conf", "sample")
QUANTILES = [round(q, 2) for q in np.arange(0.05, 0.96, 0.05)]  # 19 level, median di indeks 9
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def make_backbone(backbone, task, seed, args):
    if backbone == "tabpfn":
        return make_model(task, seed, args.weights, args.device)
    from tabicl import TabICLClassifier, TabICLRegressor

    return (TabICLClassifier if task == "classification" else TabICLRegressor)(device=args.device, random_state=seed)


def infer_unlabeled(backbone, model, x, task, chunk):
    """Klasifikasi: proba (n, k). Regresi/ordinal: kuantil (n, 19) untuk median, lebar, dan sampel."""
    if task == "classification":
        return teacher(model, x, task, chunk)
    if backbone == "tabpfn":
        fn = lambda rows: np.stack(model.predict(rows, output_type="quantiles", quantiles=QUANTILES), axis=1)
    else:
        fn = lambda rows: np.asarray(model.predict(rows, output_type="quantiles", alphas=QUANTILES))
    return np.concatenate([fn(x[s:s + chunk]) for s in range(0, len(x), chunk)]).astype(np.float32)


def nearest_level(values, levels):
    return levels[np.abs(np.asarray(values)[..., None] - levels).argmin(axis=-1)]


def pseudo_labels(out, task, strategy, rng, classes, levels=None):
    """Kembalikan (indeks baris unlabeled terpakai, label)."""
    rows = np.arange(len(out))
    if task == "classification":
        if strategy == "sample":
            cum = out.cumsum(1) / out.sum(1, keepdims=True)
            pick = (rng.random((len(out), 1)) > cum).sum(1).clip(max=out.shape[1] - 1)
            return rows, classes[pick]
        labels = classes[out.argmax(1)]
        confidence = out.max(1)
    else:
        if strategy == "sample":
            if levels is not None:
                draws = out[rows, rng.integers(out.shape[1], size=len(out))]
                return rows, nearest_level(draws, levels)
            grid = np.interp(rng.random(len(out)), QUANTILES, np.arange(len(QUANTILES)))
            left = np.floor(grid).astype(int)
            right = np.minimum(left + 1, out.shape[1] - 1)
            return rows, out[rows, left] + (grid - left) * (out[rows, right] - out[rows, left])
        labels = out[:, QUANTILES.index(0.5)]
        confidence = -(out[:, QUANTILES.index(0.9)] - out[:, QUANTILES.index(0.1)])
    if strategy == "conf":
        rows = np.sort(np.argsort(-confidence, kind="stable")[:max(1, len(out) // 2)])
    return rows, labels[rows]


def point_prediction(dist, task, classes):
    return classes[dist.argmax(1)] if task == "classification" else dist[:, QUANTILES.index(0.5)]


def prediction_folds(dist, task, classes, folds, rng):
    shuffled = rng.permutation(len(dist))
    points = point_prediction(dist, task, classes)
    grouped = shuffled[np.argsort(points[shuffled], kind="stable")]
    assignment = np.empty(len(grouped), dtype=int)
    assignment[grouped] = np.arange(len(grouped)) % folds
    return assignment


def copy_diagnostic(dist, rows, labels, task, classes, levels, unlabeled_ids):
    pred = point_prediction(dist[rows], task, classes)
    if task == "classification":
        equal, rule = pred == labels, "kelas sama"
    elif levels is not None:
        equal, rule = nearest_level(pred, levels) == nearest_level(labels, levels), "level terdekat sama"
    else:
        equal, rule = np.isclose(pred, labels, rtol=1e-5, atol=1e-6), "median mendekati target"
    stats = {"n": len(rows), "copy_rate": float(equal.mean()), "rule": rule,
             "mean_abs_delta": None if task == "classification" else float(np.abs(pred - labels).mean())}
    arrays = {"unlabeled_row": unlabeled_ids[rows], "pseudo_label": labels, "prediction": pred}
    return stats, arrays


def run_group(args, backbone, dataset, percent, seed, result_path, done):
    task, splits, levels = read_data(args.data, dataset, percent)
    key = group_key(dataset, percent, seed)
    names = [backbone] + [f"{backbone}_loop_{s}_k{k}" for s in args.loop_strategies for k in range(1, args.loops + 1)]
    names += [f"{backbone}_cfmic_{s}_m{m}" for s in args.cfmic_strategies for m in range(1, args.imputations + 1)]
    if all((key, name) in done for name in names):
        return
    x, y = splits["train_labeled"]
    all_unl = splits["train_unlabeled"][0]
    limit = args.max_unlabeled or len(all_unl)
    if args.unlabeled_ratio:
        limit = min(limit, len(y) * args.unlabeled_ratio)
    unlabeled_ids = choose_unlabeled(len(all_unl), limit, seed)
    x_unl = all_unl[unlabeled_ids]
    if len(x_unl) == 0 or (args.cfmic_strategies and len(x_unl) < args.folds):
        raise ValueError(f"{key}: data unlabeled terlalu sedikit untuk {args.folds} fold.")
    (x_val, y_val), (x_test, y_test) = splits["validation"], splits["test"]
    model = make_backbone(backbone, task, seed, args)

    def fit_context(rows, labels):
        model.fit(np.concatenate([x, x_unl[rows]]), np.concatenate([y, labels.astype(y.dtype)]))

    def validation_test():
        return teacher(model, x_val, task, args.chunk), teacher(model, x_test, task, args.chunk)

    def record(name, out_val, out_test, extra, diagnostics=None):
        if (key, name) in done:
            return
        result, arrays = evaluate(task, levels, y_val, y_test, out_val, out_test)
        pred_path = args.out / "prediksi" / key / f"{name}.npz"
        atomic_npz(pred_path, {"out_validation": out_val, "out_test": out_test, **arrays}, compress=True)
        if diagnostics:
            atomic_npz(args.out / "diagnostik" / key / f"{name}.npz", diagnostics, compress=True)
        row = {"name": name, "backbone": backbone, "dataset": dataset, "label_percent": percent, "seed": seed,
               "task": task, **result, **extra, "n_labeled": len(x), "n_unlabeled": len(x_unl),
               "tabpfn_version": version("tabpfn"), "weights": WEIGHT_NAME if backbone == "tabpfn" else "tabicl-v2"}
        with result_path.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(row, allow_nan=False) + "\n")
        metric, _ = METRIC[dataset]
        print(f"{key} {name:24s} val {result['validation'][metric]:.4f} test {result['test'][metric]:.4f}", flush=True)

    model.fit(x, y)
    dist0 = infer_unlabeled(backbone, model, x_unl, task, args.chunk)
    classes = getattr(model, "classes_", None)  # labeled selalu di context, jadi kolom proba tetap
    record(backbone, *validation_test(), {"method": "label_only"})

    for strategy in args.loop_strategies:
        rng = np.random.default_rng(np.random.SeedSequence([seed, STRATEGIES.index(strategy)]))
        dist = dist0
        for k in range(1, args.loops + 1):
            rows, labels = pseudo_labels(dist, task, strategy, rng, classes, levels)
            fit_context(rows, labels)
            dist = infer_unlabeled(backbone, model, x_unl, task, args.chunk)
            copy, arrays = copy_diagnostic(dist, rows, labels, task, classes, levels, unlabeled_ids)
            record(f"{backbone}_loop_{strategy}_k{k}", *validation_test(),
                   {"method": "loop", "strategy": strategy, "loop": k, "n_pseudo": len(rows),
                    "copy": [{"round": k, **copy}]}, arrays)

    for strategy in args.cfmic_strategies:
        rng = np.random.default_rng(np.random.SeedSequence([seed, STRATEGIES.index(strategy)]))
        dist, sum_val, sum_test = dist0, 0.0, 0.0
        fold = prediction_folds(dist0, task, classes, args.folds, np.random.default_rng(seed))
        copies, diagnostics = [], {}
        for round_no in range(1, args.refresh_rounds + 1):
            rows, labels = pseudo_labels(dist, task, strategy, rng, classes, levels)
            refreshed = np.empty_like(dist)
            for f in range(args.folds):
                keep = fold[rows] != f
                held = np.flatnonzero(fold == f)
                fit_context(rows[keep], labels[keep])
                refreshed[held] = infer_unlabeled(backbone, model, x_unl[held], task, args.chunk)
            dist = refreshed
            copy, arrays = copy_diagnostic(dist, rows, labels, task, classes, levels, unlabeled_ids)
            copies.append({"round": round_no, **copy})
            diagnostics.update({f"r{round_no}_{key}": value for key, value in arrays.items()})

        for m in range(1, args.imputations + 1):
            rows, labels = pseudo_labels(dist, task, strategy, rng, classes, levels)
            fit_context(rows, labels)
            out_val, out_test = validation_test()
            sum_val, sum_test = sum_val + out_val, sum_test + out_test
            final = m == args.imputations
            record(f"{backbone}_cfmic_{strategy}_m{m}", sum_val / m, sum_test / m,
                   {"method": "cfmic", "strategy": strategy, "imputations": m, "folds": args.folds,
                    "refresh_rounds": args.refresh_rounds, "n_pseudo": len(rows),
                    **({"copy": copies} if final else {})}, diagnostics if final else None)


def summary(out, data, seeds=SEEDS, pilot_method=None):
    rows = [r for path in sorted(out.glob("results*.jsonl")) for r in read_jsonl(path)]
    copy_fields = ("dataset", "label_percent", "seed", "backbone", "name", "method",
                   "strategy", "round", "n", "copy_rate", "rule", "mean_abs_delta")
    with (out / "copy_rate.csv").open("w", newline="", encoding="utf-8") as sink:
        writer = csv.DictWriter(sink, fieldnames=copy_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**r, **diagnostic} for r in rows for diagnostic in r.get("copy", ()))

    print("# Hasil CF-MIC dan self-training loop\n")
    print(f"Seed ringkasan: {', '.join(map(str, seeds))}. NHANES memakai QWK terkalibrasi.\n")
    print("| Dataset | Label % | Komponen | Pilihan validation | Val | Test | Δ test vs TabPFN |")
    print("|---|---|---|---|---|---|---|")
    pilot_rows = []
    for dataset in DATASETS:
        metric, sign = METRIC[dataset]
        for percent in PERCENTS:
            runs = {}
            for r in rows:
                if (r["dataset"], r["label_percent"]) == (dataset, percent):
                    runs.setdefault(r["name"], {})[r["seed"]] = r
            full = {n: s for n, s in runs.items() if set(seeds) <= set(s)}
            if "tabpfn" not in full:
                continue
            avg = {n: {sp: float(np.mean([s[seed][sp][metric] for seed in seeds])) for sp in ("validation", "test")}
                   for n, s in full.items()}
            best = {bb: max((n for n in avg if full[n][seeds[0]]["backbone"] == bb), key=lambda n: sign * avg[n]["validation"],
                            default=None) for bb in BACKBONES}
            lines = [("TabPFN-3.5 label-only", "tabpfn", avg["tabpfn"])]
            for strategy in STRATEGIES:
                candidates = [n for n in avg if n.startswith(f"tabpfn_loop_{strategy}_k")]
                if candidates:
                    latest = max(candidates, key=lambda n: full[n][seeds[0]]["loop"])
                    lines.append((f"Loop {strategy}", latest, avg[latest]))
            if pilot_method in avg:
                lines.append(("CF-MIC utama", pilot_method, avg[pilot_method]))
            lines += [(f"terbaik {bb}", best[bb], avg[best[bb]]) for bb in BACKBONES if best[bb]]
            if all(best.values()):
                ens = ensemble(out, data, dataset, percent, best["tabpfn"], best["tabicl"], metric, sign, seeds)
                lines.append(("ensemble", f"w_tabpfn={ens[0]}", ens[1]))
            base = avg["tabpfn"]["test"]
            for label, name, score in lines:
                print(f"| {dataset} | {percent} | {label} | {name} | {score['validation']:.4f} | {score['test']:.4f} | "
                      f"{sign * (score['test'] - base):+.4f} |")
            if pilot_method in full:
                deltas = [sign * (full[pilot_method][s]["validation"][metric]
                                  - full["tabpfn"][s]["validation"][metric]) for s in seeds]
                passed = len(seeds) == 3 and (min(deltas) > 0 or np.mean(deltas) > max(deltas) - min(deltas))
                pilot_rows.append((dataset, percent, deltas, "Lolos" if passed else
                                   ("Pakai TabPFN langsung" if len(seeds) == 3 else "Smoke")))
    if pilot_rows:
        print(f"\n## Pilot: {pilot_method} vs TabPFN langsung\n")
        print("Δ positif berarti membaik. Keputusan hanya memakai validasi.\n")
        print("| Dataset | Label % | Δ per seed (urutan di atas) | Rerata Δ | Keputusan |")
        print("|---|---:|---|---:|---|")
        for dataset, percent, deltas, decision in pilot_rows:
            display = ", ".join(f"{d:+.4f}" for d in deltas)
            print(f"| {dataset} | {percent} | {display} | {np.mean(deltas):+.4f} | {decision} |")
        pilot_1pct = {dataset: decision for dataset, percent, _, decision in pilot_rows if percent == 1}
        if len(seeds) == 3 and set(pilot_1pct) == set(DATASETS):
            passed = sum(decision == "Lolos" for decision in pilot_1pct.values())
            print(f"\nPada 1% label, {passed}/{len(DATASETS)} dataset lolos. Target perluasan grid: minimal 2 dataset.")


def ensemble(out, data, dataset, percent, name_a, name_b, metric, sign, seeds=SEEDS):
    """Rerata berbobot dua backbone; bobot dipilih dari rerata validation 3 seed."""
    task, _, levels = read_data(data, dataset, percent)
    scores = {}
    for w in WEIGHTS:
        per_seed = []
        for seed in seeds:
            folder = out / "prediksi" / group_key(dataset, percent, seed)
            with np.load(folder / f"{name_a}.npz") as a, np.load(folder / f"{name_b}.npz") as b:
                mix = {sp: w * a[f"out_{sp}"] + (1 - w) * b[f"out_{sp}"] for sp in ("validation", "test")}
                result, _ = evaluate(task, levels, a["y_validation"], a["y_test"], mix["validation"], mix["test"])
            per_seed.append(result)
        scores[w] = {sp: float(np.mean([r[sp][metric] for r in per_seed])) for sp in ("validation", "test")}
    w = max(WEIGHTS, key=lambda w: sign * scores[w]["validation"])
    return w, scores[w]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=os.getenv("DATA_DIR"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/tahap8_loop"))
    parser.add_argument("--weights", default=os.getenv("TABPFN_WEIGHTS"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--chunk", type=int, default=2000)
    parser.add_argument("--max-unlabeled", type=int, default=5000, help="0 = semua baris; 5000 sama dengan tahap 8")
    parser.add_argument("--unlabeled-ratio", type=int, default=0, help="Batas U:L; 0 = hanya pakai max-unlabeled")
    parser.add_argument("--backbones", default=",".join(BACKBONES))
    parser.add_argument("--loops", type=int, default=2)
    parser.add_argument("--loop-strategies", default="hard,sample", help="ablasi LoopTabFM; kosongkan untuk melewati")
    parser.add_argument("--imputations", type=int, default=4, help="M pada CF-MIC")
    parser.add_argument("--folds", type=int, default=2, help="K pada CF-MIC")
    parser.add_argument("--refresh-rounds", type=int, default=1, help="L pada CF-MIC")
    parser.add_argument("--cfmic-strategies", default="sample")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--percents", default=",".join(map(str, PERCENTS)))
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--worker", type=int, default=0, help="indeks worker; grup dibagi round-robin")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--summary", action="store_true", help="hanya cetak tabel pilihan validation")
    args = parser.parse_args()
    args.out = args.out.resolve()
    seeds = parse_list(args.seeds, SEEDS)
    if args.summary:
        return summary(args.out, find_data(args.data), seeds, f"tabpfn_cfmic_sample_m{args.imputations}")
    if version("tabpfn") != TABPFN_VERSION:
        parser.error(f"Pakai tabpfn=={TABPFN_VERSION} agar sebanding dengan tahap 8")
    if args.loop_strategies and args.loops < 1:
        parser.error("loops minimal 1")
    if args.cfmic_strategies and min(args.imputations, args.folds - 1, args.refresh_rounds) < 1:
        parser.error("imputations dan refresh-rounds minimal 1, folds minimal 2")
    if min(args.max_unlabeled, args.unlabeled_ratio) < 0 or args.chunk < 1:
        parser.error("Batas unlabeled harus nonnegatif dan chunk minimal 1")
    if not 0 <= args.worker < args.workers:
        parser.error("Indeks worker di luar jumlah worker")
    args.backbones = parse_list(args.backbones, BACKBONES)
    args.loop_strategies = parse_list(args.loop_strategies, STRATEGIES) if args.loop_strategies else []
    args.cfmic_strategies = parse_list(args.cfmic_strategies, STRATEGIES) if args.cfmic_strategies else []
    args.data = find_data(args.data)
    args.weights = weights(args.out, args.weights)
    args.out.mkdir(parents=True, exist_ok=True)
    result_path = args.out / f"results_gpu{args.worker}.jsonl"
    done = {(group_key(r["dataset"], r["label_percent"], r["seed"]), r["name"])
            for r in read_jsonl(result_path, repair_tail=True)}
    groups = [(d, p, s) for p in parse_list(args.percents, PERCENTS) for d in parse_list(args.datasets, DATASETS)
              for s in seeds]
    for dataset, percent, seed in groups[args.worker::args.workers]:
        for backbone in args.backbones:
            run_group(args, backbone, dataset, percent, seed, result_path, done)


if __name__ == "__main__":
    main()
