"""Pen Digits pilot for consensus-selected, weighted TabPFN 3.5 contexts."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from tabpfn_konteks import (
    atomic_npz, chunked, digest, evaluate, make_model, read_data, save_json, teacher, weights,
)

DATASET = "pendigits"
METHODS = ("tabpfn", "kumo", "weighted_label_only", "tabpfn_selection_flat",
           "consensus_flat", "consensus_weighted")
COMPARISONS = (
    ("consensus_weighted", "tabpfn"),
    ("consensus_weighted", "weighted_label_only"),
    ("consensus_weighted", "consensus_flat"),
    ("consensus_flat", "tabpfn_selection_flat"),
    ("kumo", "tabpfn"),
)


def load_splits(data):
    candidates = ([Path(data).expanduser()] if data else
                  [p.parent for p in Path("/kaggle/input").rglob("label_01")])
    root = next((p for p in sorted(candidates) if (p / "label_01/pendigits/manifest.json").is_file()), None)
    if root is None:
        raise ValueError("Tambahkan split tahap 7 atau isi DATA_DIR dengan folder induk label_01.")
    _, splits, _ = read_data(root, DATASET, 1)
    return splits, {f.name: digest(f) for f in sorted((root / "label_01/pendigits").glob("*")) if f.is_file()}


def check_proba(proba, n, classes):
    if (proba.shape != (n, len(classes)) or not np.isfinite(proba).all()
            or np.any(proba < 0) or not np.allclose(proba.sum(1), 1.0, atol=2e-4)):
        raise ValueError(f"Probabilitas tidak valid untuk {n} baris dan {len(classes)} kelas: {proba.shape}")
    return proba


def collect(args, splits, checkpoint):
    import torch
    from sdm import TableTensor
    from sdm.models import KumoTabular

    x, y = splits["train_labeled"]
    xu = splits["train_unlabeled"][0]
    xv = splits["validation"][0]
    xt = splits["test"][0]
    classes = np.unique(y)
    if not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("ID kelas Pen Digits harus berurutan mulai dari nol.")

    pending = [seed for seed in args.seeds if not (args.out / f"teacher_s{seed}.npz").exists()]
    if not pending:
        return
    kumo = KumoTabular(task="classification", size=args.kumo_size, device="cuda")
    x_context = TableTensor.from_tensor(torch.as_tensor(x, device="cuda"))
    y_context = TableTensor.from_tensor(torch.as_tensor(y[:, None], device="cuda"))
    for seed in pending:
        print(f"seed {seed}: Kumo dan TabPFN", flush=True)
        kumo.fit(x_context, y_context, num_estimators=args.kumo_estimators,
                 generator=torch.Generator(device="cuda").manual_seed(seed))

        def kumo_predict(rows):
            p = kumo.predict(TableTensor.from_tensor(torch.as_tensor(rows, device="cuda")))
            columns = tuple(str(c) for c in classes)
            if set(p.numerical_columns) != set(columns):
                raise ValueError(f"Kolom kelas Kumo tidak cocok: {p.numerical_columns}")
            order = [p.numerical_columns.index(c) for c in columns]
            return p.numerical[:, order].float().cpu().numpy()

        tab = make_model("classification", seed, checkpoint, "cuda").fit(x, y)
        predictions = {}
        for name, features in (("unlabeled", xu), ("validation", xv), ("test", xt)):
            predictions[f"kumo_{name}"] = check_proba(chunked(kumo_predict, features, args.chunk), len(features), classes)
            predictions[f"tabpfn_{name}"] = check_proba(teacher(tab, features, "classification", args.chunk),
                                                        len(features), classes)
        atomic_npz(args.out / f"teacher_s{seed}.npz", predictions, compress=True)
        kumo.clear()
        del tab


def select_rows(p_tab, p_kumo, y, confidence, per_label):
    pseudo = p_tab.argmax(1)
    tab_score = p_tab.max(1)
    kumo_score = p_kumo.max(1)
    joint_score = np.minimum(tab_score, kumo_score)
    consensus = (pseudo == p_kumo.argmax(1)) & (joint_score >= confidence)
    tab_ids, joint_ids = [], []
    for label, count in zip(*np.unique(y, return_counts=True)):
        matching = np.flatnonzero((pseudo == label) & consensus)
        joint = matching[np.argsort(-joint_score[matching], kind="stable")[:per_label * count]]
        pool = np.flatnonzero((pseudo == label) & (tab_score >= confidence))
        tab = pool[np.argsort(-tab_score[pool], kind="stable")[:len(joint)]]
        tab_ids.extend(tab)
        joint_ids.extend(joint)
    return np.sort(np.asarray(tab_ids, dtype=int)), np.sort(np.asarray(joint_ids, dtype=int)), pseudo, joint_score


def run_weighted(args, splits, checkpoint):
    from weightedpfn import WeightedPFNClassifier

    x, y = splits["train_labeled"]
    xu = splits["train_unlabeled"][0]
    xv, yv = splits["validation"]
    xt, yt = splits["test"]
    classes = np.unique(y)
    all_results = []
    for seed in args.seeds:
        prefix = args.out / f"s{seed}"
        prefix.mkdir(exist_ok=True)
        complete = prefix / "results.json"
        if complete.exists():
            all_results.extend(json.loads(complete.read_text()))
            continue
        with np.load(args.out / f"teacher_s{seed}.npz", allow_pickle=False) as archive:
            predictions = dict(archive)
        tab_ids, joint_ids, pseudo, strength = select_rows(
            predictions["tabpfn_unlabeled"], predictions["kumo_unlabeled"], y,
            args.min_confidence, args.per_label,
        )
        n = len(joint_ids)
        if n:
            unit = min(0.25, args.mass_ratio * len(y) / n)
            quality = 0.5 + 0.5 * (strength[joint_ids] - args.min_confidence) / (1 - args.min_confidence)
            flat = np.full(n, unit, dtype=np.float64)
            variable = unit * quality.astype(np.float64) / quality.mean(dtype=np.float64)
        else:
            flat = variable = np.empty(0, dtype=np.float64)
        if len(tab_ids) != n or not np.isclose(flat.sum(), variable.sum()):
            raise RuntimeError("Jumlah baris dan total bobot kontrol harus sama.")
        print(f"seed {seed}: {n} pseudo-label, total bobot {flat.sum():.2f}/{len(y)}", flush=True)
        atomic_npz(prefix / "selection.npz", {
            "tabpfn_rows": tab_ids, "consensus_rows": joint_ids, "pseudo_classes": pseudo,
            "joint_confidence": strength, "uniform_weights": flat, "consensus_weights": variable,
        }, compress=True)
        controls = {
            "weighted_label_only": (np.empty(0, dtype=int), None),
            "tabpfn_selection_flat": (tab_ids, flat),
            "consensus_flat": (joint_ids, flat),
            "consensus_weighted": (joint_ids, variable),
        }
        evaluated = []
        wrapper_baseline = None
        for method in METHODS:
            if method in ("tabpfn", "kumo"):
                pv, pt = (predictions[f"{method}_{part}"] for part in ("validation", "test"))
                count, mass = 0, 0.0
            else:
                ids, sample_weights = controls[method]
                count, mass = len(ids), float(sample_weights.sum()) if len(ids) else 0.0
                if not len(ids) and wrapper_baseline is not None:
                    pv, pt = wrapper_baseline
                else:
                    model = WeightedPFNClassifier(model_path=str(checkpoint), device="cuda", weight_quantile=None,
                                                  random_state=seed)
                    if len(ids):
                        model.fit(np.concatenate((x, xu[ids])), np.concatenate((y, pseudo[ids])),
                                  sample_weight=np.concatenate((np.ones(len(y)), sample_weights)))
                    else:
                        model.fit(x, y)
                    pv = chunked(model.predict_proba, xv, args.chunk)
                    pt = chunked(model.predict_proba, xt, args.chunk)
                    if method == "weighted_label_only":
                        wrapper_baseline = pv, pt
            check_proba(pv, len(yv), classes)
            check_proba(pt, len(yt), classes)
            metrics, arrays = evaluate("classification", None, yv, yt, pv, pt)
            atomic_npz(prefix / f"{method}.npz", arrays, compress=True)
            evaluated.append({"seed": seed, "method": method, "pseudo_rows": count, "pseudo_mass": mass, **metrics})
        save_json(complete, evaluated)
        all_results.extend(evaluated)

    save_json(args.out / "results.json", all_results)
    grouped = {method: {row["seed"]: row for row in all_results if row["method"] == method} for method in METHODS}
    metric = "macro_f1"

    def scores_for(method, split):
        return [grouped[method][seed][split][metric] for seed in args.seeds]

    def render(values):
        return f"{mean(values):.4f}" + (f" ± {stdev(values):.4f}" if len(values) > 1 else "")

    report = ["# Pen Digits 1% · pseudo-label berbobot", "",
              "Peringkat memakai Macro-F1 validasi. Skor test mengikuti metode yang sama.",
              "Referensi test historis tahap 6 SSR-RCUS + Zero-out: 0,8938.", "",
              "| Metode | Validasi | Test |", "|---|---:|---:|"]
    for method in sorted(METHODS, key=lambda m: -mean(scores_for(m, "validation"))):
        report.append(f"| {method} | {render(scores_for(method, 'validation'))} | {render(scores_for(method, 'test'))} |")
    report.extend(["", "| Perbandingan | Δ Val | Δ Test | Menang test |", "|---|---:|---:|---:|"])
    pairs = []
    for new, control in COMPARISONS:
        val, test = ([a - b for a, b in zip(scores_for(new, part), scores_for(control, part), strict=True)]
                     for part in ("validation", "test"))
        report.append(f"| {new} vs {control} | {mean(val):+.4f} | {mean(test):+.4f} | "
                      f"{sum(delta > 0 for delta in test)}/{len(test)} |")
        for seed, dv, dt in zip(args.seeds, val, test, strict=True):
            pairs.append({"seed": seed, "method": new, "control": control, "delta_validation": dv, "delta_test": dt})
    save_json(args.out / "paired_deltas.json", pairs)
    (args.out / "ringkasan.md").write_text("\n".join(report) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("teachers", "weighted"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", default="")
    parser.add_argument("--weights", default="")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--kumo-size", choices=("small", "medium", "large"), default="medium")
    parser.add_argument("--kumo-estimators", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--min-confidence", type=float, default=0.85)
    parser.add_argument("--per-label", type=int, default=3)
    parser.add_argument("--mass-ratio", type=float, default=0.5)
    args = parser.parse_args()
    if (not 0 < args.min_confidence < 1 or not 0 < args.mass_ratio <= 1
            or min(args.chunk, args.per_label, args.kumo_estimators) < 1
            or len(set(args.seeds)) != len(args.seeds)):
        parser.error("Periksa confidence, mass ratio, jumlah estimator, chunk, dan seed.")
    expected = "10.2.0" if args.phase == "teachers" else "9.2.0"
    if version("tabpfn") != expected:
        raise RuntimeError(f"Fase {args.phase} membutuhkan tabpfn=={expected}.")
    splits, data_hashes = load_splits(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = weights(args.out.parent / ".weighted_kumo_cache", args.weights)
    config = {key: getattr(args, key) for key in (
        "seeds", "kumo_size", "kumo_estimators", "chunk", "min_confidence", "per_label", "mass_ratio")}
    config.update({"split_sha256": data_hashes, "checkpoint_sha256": digest(checkpoint),
                   "packages": {"teachers_tabpfn": "10.2.0", "structured_data_models": "0.3.0",
                                "weighted_tabpfn": "9.2.0",
                                "weightedpfn_revision": "9c9c4ba56c7ff766f63a1f832c779f4b5836ff90"},
                   "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                                     ("tabpfn_weighted_kumo.py", "tabpfn_konteks.py", "stage8_common.py")}})
    path = args.out / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Folder hasil sudah dipakai dengan konfigurasi lain.")
    if args.phase == "teachers":
        save_json(path, config)
        collect(args, splits, checkpoint)
    else:
        if not path.is_file():
            raise ValueError("Jalankan fase teachers sebelum fase weighted.")
        run_weighted(args, splits, checkpoint)


if __name__ == "__main__":
    main()
