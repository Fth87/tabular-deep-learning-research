"""Paired label-mask benchmark for graph correction and pseudo-label SSL."""

import argparse
import gc
import json
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from scipy.sparse import csr_matrix, diags
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import cohen_kappa_score, f1_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from tabpfn_konteks import (
    DATASETS, METRIC, PERCENTS, TABPFN_VERSION, atomic_npz, calibrate, context_strata,
    digest, folds, make_model, read_data, save_json, teacher, weights,
)
from tabpfn_pendigits import trajectory_features

METHODS = ("tabpfn", "supervised_ensemble", "residual_labeled", "residual_ssl",
           "graph_ssl", "selftrain_teacher", "selftrain_graph", "ssl_ensemble")
DOSES = (0.0, 0.25, 0.5, 0.75, 1.0)
SOURCE_FILES = ("stage8_common.py", "tabpfn_konteks.py", "tabpfn_pendigits.py", "tabpfn_ssl_benchmark.py")


class Geometry:
    def __init__(self, x):
        self.index = NearestNeighbors(algorithm="brute", n_jobs=2).fit(x)
        self.rows = len(x)

    def neighbors(self, x=None, k=20):
        d, ids = self.index.kneighbors(x, n_neighbors=min(k, self.rows - (x is None)))
        width = np.maximum(d[:, d.shape[1] // 2, None], 1e-5)
        w = np.exp(-np.minimum((d / width) ** 2, 60))
        w /= w.sum(axis=1, keepdims=True).clip(min=1e-12)
        return ids, w.astype(np.float32)

    def interpolate(self, x, values, k=12):
        return interpolate(self.neighbors(x, k), values)

    def graph(self):
        ids, w = self.neighbors()
        edges = csr_matrix((w.ravel(), (np.repeat(np.arange(self.rows), ids.shape[1]), ids.ravel())),
                           shape=(self.rows, self.rows))
        symmetric = edges.maximum(edges.T)
        return diags(1 / np.maximum(np.asarray(symmetric.sum(1)).ravel(), 1e-12)) @ symmetric


def interpolate(neighbors, values):
    ids, w = neighbors
    return np.einsum("nk,nkd->nd", w, values[ids])


def diffuse(graph, ids, targets, residual):
    """Jointly diffuse residuals, target values, and support mass."""
    seeds = np.zeros((graph.shape[0], targets.shape[1] * 2 + 1), dtype=np.float32)
    seeds[ids] = np.column_stack((targets, residual, np.ones(len(ids))))
    h = seeds.copy()
    for _ in range(64):
        h = 0.92 * (graph @ h) + 0.08 * seeds
    return h


def normalize(pred, reference):
    clipped = np.maximum(pred, 0)
    total = clipped.sum(axis=1, keepdims=True)
    return np.where(total > 1e-8, clipped / np.maximum(total, 1e-8), reference)


def graph_predictions(base, local, labels, graph_values, classification):
    width = labels.shape[1]
    mass = local[:, -1:]
    mass_floor = max(float(np.median(graph_values[:, -1])) * 0.25, 1e-7)
    support = mass / (mass + mass_floor)
    direct = local[:, :width] / np.maximum(mass, 1e-7)
    direct = support * direct + (1 - support) * base
    corrected = base + local[:, width:2 * width] / (mass + mass_floor)
    if classification:
        return normalize(direct, base), normalize(corrected, base), support[:, 0]
    return direct, corrected, support[:, 0]


def primary_score(task, levels, y, p, thresholds=None):
    if task == "ordinal_regression":
        if thresholds is None:
            thresholds = calibrate(y, p[:, 0], levels)
        rounded = levels[np.searchsorted(thresholds, p[:, 0], side="right")]
        return float(cohen_kappa_score(y, rounded, labels=levels, weights="quadratic"))
    if task == "classification":
        return float(f1_score(y, p.argmax(1), average="macro", zero_division=0))
    return float(mean_squared_error(y, p[:, 0]))


def mix(left, right, fraction):
    return tuple((1 - fraction) * a + fraction * b for a, b in zip(left, right, strict=True))


def best_mix(base, options, score):
    best, recipe, value = base, {"candidate": "anchor", "weight": 0.0}, score(base[0])
    for name, pair in options.items():
        for dose in DOSES[1:]:
            p = mix(base, pair, dose)
            v = score(p[0])
            if v > value + 1e-10:
                best, recipe, value = p, {"candidate": name, "weight": dose}, v
    return best, recipe


def pseudo_rows(task, y, raw, direct, corrected, support, cap):
    if task == "classification":
        raw_class = raw.argmax(1)
        graph_mix = (raw + direct + corrected) / 3
        adjusted = graph_mix.argmax(1)
        confidence = raw.max(1) * (0.5 + 0.5 * support)
        priority = confidence * np.maximum(direct[np.arange(len(raw)), raw_class], 0.05)**0.5
        strata = raw_class
        quotas = np.bincount(y, minlength=raw.shape[1]).astype(float)
        quotas *= cap / len(y)
    else:
        raw_class = raw[:, 0]
        adjusted = 0.5 * raw_class + 0.5 * corrected[:, 0]
        scale = max(float(np.std(y)), 1e-6)
        priority = (0.25 + support) / (1 + np.abs(raw_class - direct[:, 0]) / scale)
        edges = np.unique(np.quantile(raw_class, np.arange(0.1, 1, 0.1)))
        strata = np.searchsorted(edges, raw_class, side="right")
        quotas = np.full(len(edges) + 1, cap / (len(edges) + 1))
    rows = []
    for bucket, limit in enumerate(np.floor(quotas).astype(int)):
        candidates = np.flatnonzero(strata == bucket)
        rows.extend(candidates[np.argsort(-priority[candidates], kind="stable")[:limit]])
    ids = np.sort(np.asarray(rows, dtype=int))
    return ids, raw_class[ids], adjusted[ids]


def run_group(args, dataset, percent, mask, task, levels, split, mask_data, checkpoint, x, feature_views, geometry):
    folder = args.out / f"{dataset}_{percent:02d}_mask{mask}"
    folder.mkdir(exist_ok=True)
    done = folder / "results.json"
    if done.is_file():
        return json.loads(done.read_text())
    labeled = np.asarray(mask_data["rows"], dtype=int)
    classification = task == "classification"
    y = np.asarray(mask_data["y"], dtype=np.int64 if classification else np.float32)
    if labeled.shape != (len(y),) or len(np.unique(labeled)) != len(y) or np.any((labeled < 0) | (labeled >= len(x))):
        raise ValueError("Label mask dimensions or IDs do not match training pool.")
    unlabeled = np.setdiff1d(np.arange(len(x)), labeled)
    yl = np.eye(len(np.unique(y)), dtype=np.float32)[y] if classification else y[:, None]
    val, yv = split["validation"]
    test, yt = split["test"]
    align = np.arange(len(yv))
    stratify = yv if task != "regression" else context_strata(yv, task)
    tune, audit = train_test_split(align, test_size=0.5, random_state=20261201, stratify=stratify)
    metric, direction = METRIC[dataset]
    print(f"{dataset} {percent}% mask={mask}: {len(y)} labels", flush=True)

    def score(p):
        return direction * primary_score(task, levels, yv[tune], p[tune])

    def predict(model, features):
        p = teacher(model, features, task, args.chunk)
        return p if classification else p.reshape(-1, 1)

    tab = make_model(task, args.model_seed, checkpoint, "cuda")
    tab.fit(x[labeled], y)
    base = predict(tab, val), predict(tab, test)
    pool = np.sort(np.random.default_rng(mask).choice(unlabeled, size=min(len(unlabeled), args.pool_rows),
                                                      replace=False))
    raw_unl = predict(tab, x[pool])
    oof = np.zeros_like(yl)
    for tr, query in folds(x[labeled], y, task, args.model_seed):
        tab.fit(x[labeled[tr]], y[tr])
        oof[query] = predict(tab, x[labeled[query]])
    residual = yl - oof

    geo_x, geo_val, geo_test = feature_views
    joint, edges, val_neighbors, test_neighbors = geometry
    labeled_only = Geometry(geo_x[labeled])
    graph_values = diffuse(edges, labeled, yl, residual)
    neighborhoods = (val_neighbors, test_neighbors, joint.neighbors(geo_x[pool], k=12))
    outputs = [graph_predictions(p, interpolate(neighbors, graph_values), yl, graph_values, classification)
               for p, neighbors in zip((*base, raw_unl), neighborhoods, strict=True)]
    graph, corrected = tuple(o[0] for o in outputs[:2]), tuple(o[1] for o in outputs[:2])
    local = tuple(p + labeled_only.interpolate(g, residual) for p, g in zip(base, (geo_val, geo_test)))
    if classification:
        local = tuple(normalize(p, b) for p, b in zip(local, base))

    peers = {"local_residual": local}
    forest_type = ExtraTreesClassifier if classification else ExtraTreesRegressor
    forest = forest_type(n_estimators=256, random_state=args.model_seed, n_jobs=2).fit(geo_x[labeled], y)
    if classification:
        peers["extra_trees"] = (forest.predict_proba(geo_val), forest.predict_proba(geo_test))
    else:
        peers["extra_trees"] = (forest.predict(geo_val)[:, None], forest.predict(geo_test)[:, None])
    if dataset == "pendigits":
        tab.fit(geo_x[labeled], y)
        peers["tabpfn_trajectory"] = predict(tab, geo_val), predict(tab, geo_test)
    supervised, sup_recipe = best_mix(base, peers, score)
    local_fit, local_recipe = best_mix(base, {"local_residual": local}, score)
    corrected_fit, corrected_recipe = best_mix(base, {"graph_residual": corrected}, score)
    graph_fit, graph_recipe = best_mix(base, {"graph_prediction": graph}, score)

    direct_u, corrected_u, mass_u = outputs[2]
    ids, raw_y, graph_y = pseudo_rows(task, y, raw_unl, direct_u, corrected_u, mass_u,
                                      min(len(pool), args.pseudo_cap, 4 * len(y)))
    pseudo_predictions = {}
    for name, targets in (("selftrain_teacher", raw_y), ("selftrain_graph", graph_y)):
        if len(ids):
            tab.fit(np.concatenate((x[labeled], x[pool[ids]])), np.concatenate((y, targets)))
            pseudo_predictions[name] = predict(tab, val), predict(tab, test)
        else:
            pseudo_predictions[name] = base

    ssl, ssl_recipe = best_mix(supervised, {"graph_residual": corrected, "graph_prediction": graph,
                                           **pseudo_predictions}, score)
    approaches = {"tabpfn": (base, {}), "supervised_ensemble": (supervised, sup_recipe),
                  "residual_labeled": (local_fit, local_recipe), "residual_ssl": (corrected_fit, corrected_recipe),
                  "graph_ssl": (graph_fit, graph_recipe), "ssl_ensemble": (ssl, ssl_recipe)}
    for name, pair in pseudo_predictions.items():
        approaches[name] = best_mix(base, {name: pair}, score)

    records = []
    for method in METHODS:
        (pv, pt), recipe = approaches[method]
        cutoffs = calibrate(yv[tune], pv[tune, 0], levels) if levels is not None else None
        results = {part: primary_score(task, levels, targets, p, cutoffs)
                   for part, targets, p in (("validation_selection", yv[tune], pv[tune]),
                                            ("validation_audit", yv[audit], pv[audit]), ("test", yt, pt))}
        records.append({"dataset": dataset, "percent": percent, "mask": mask, "method": method,
                        "metric": metric, "n_labeled": len(labeled), "n_unlabeled": len(unlabeled),
                        "pseudo_context_rows": len(ids), "recipe": recipe, **results})
        arrays = {"y_validation": yv, "y_test": yt, "pred_validation": pv, "pred_test": pt,
                  "selection_rows": tune, "audit_rows": audit}
        if cutoffs is not None:
            arrays.update(levels=levels, cutoffs=cutoffs)
        atomic_npz(folder / f"{method}.npz", arrays, compress=True)
    atomic_npz(folder / "pseudo_labels.npz", {"row_ids": pool[ids], "original": raw_y, "graph": graph_y}, compress=True)
    save_json(done, records)
    del tab
    gc.collect()
    torch.cuda.empty_cache()
    return records


def summarize(args, records):
    save_json(args.out / "results.json", records)
    table = {(r["dataset"], r["percent"], r["method"], r["mask"]): r for r in records}
    report = ["# SSL TabPFN · perbandingan subset label", "",
              "Bobot dipilih pada validation-selection. Validation-audit dan test memakai bobot tersebut.", ""]
    pairs = []
    for dataset, percent in product(args.datasets, args.percents):
        metric, direction = METRIC[dataset]
        report.extend([f"## {dataset} · {percent}% · {metric} {'↑' if direction == 1 else '↓'}", "",
                       "| Metode | Val select | Val audit | Test | Perbaikan vs TabPFN | Menang per mask |",
                       "|---|---:|---:|---:|---:|---:|"])
        def value(method, part):
            return [table[dataset, percent, method, mask][part] for mask in args.masks]

        for method in sorted(METHODS, key=lambda m: -direction * mean(value(m, "validation_selection"))):
            select, audit, test = [mean(value(method, part)) for part in
                                   ("validation_selection", "validation_audit", "test")]
            d = [direction * (a - b) for a, b in zip(value(method, "test"), value("tabpfn", "test"))]
            report.append(f"| {method} | {select:.4f} | {audit:.4f} | {test:.4f} | {mean(d):+.4f} | "
                          f"{sum(v > 1e-8 for v in d)}/{len(d)} |")
        report.append("")
        for new, control in (("ssl_ensemble", "tabpfn"), ("ssl_ensemble", "supervised_ensemble"),
                             ("residual_ssl", "residual_labeled"), ("selftrain_graph", "selftrain_teacher")):
            for part in ("validation_audit", "test"):
                deltas = [direction * (a - b) for a, b in zip(value(new, part), value(control, part), strict=True)]
                for mask, delta in zip(args.masks, deltas, strict=True):
                    pairs.append({"dataset": dataset, "percent": percent, "mask": mask, "split": part,
                                  "method": new, "control": control, "improvement": delta})
                if part == "test":
                    report.append(f"- `{new}` vs `{control}` pada test. Selisih {mean(deltas):+.4f}, "
                                  f"menang pada {sum(d > 1e-8 for d in deltas)}/{len(deltas)} mask.")
        report.append("")
    save_json(args.out / "paired_deltas.json", pairs)
    (args.out / "ringkasan.md").write_text("\n".join(report) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", default="")
    parser.add_argument("--weights", default="")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--percents", nargs="+", type=int, choices=PERCENTS, default=[1])
    parser.add_argument("--masks", nargs="+", type=int, choices=(42, 101, 202, 303, 404), default=[42, 101, 202])
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--pool-rows", type=int, default=4000)
    parser.add_argument("--pseudo-cap", type=int, default=768)
    parser.add_argument("--model-seed", type=int, default=42)
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.chunk, args.pool_rows, args.pseudo_cap) < 1:
        raise ValueError("Aktifkan GPU dan gunakan ukuran batch serta pool positif.")
    if version("tabpfn") != TABPFN_VERSION:
        parser.error(f"Gunakan tabpfn=={TABPFN_VERSION}.")
    here = Path(__file__).resolve().parent
    mask_path = here / "label_masks_ssl.json"
    scaler_path = here / "pendigits_coordinate_scaler.json"
    masks = json.loads(mask_path.read_text())
    scaler = json.loads(scaler_path.read_text())["by_label_percent"]["1"]
    roots = [Path(args.data).expanduser() / "label_01"] if args.data else [
        here.parent / "5-augmentasi-latent/data/label_01",
        here.parents[1] / "5-augmentasi-latent/data/label_01", *sorted(Path("/kaggle/input").rglob("label_01"))]
    source = next((root.parent for root in roots if all(
        (root / dataset / name).is_file()
        for dataset in args.datasets for name in (*masks[dataset]["split_sha256"], "manifest.json")
    )), None)
    if source is None:
        parser.error("Lampirkan split tahap 7 atau isi DATA_DIR dengan folder induk label_01.")
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = weights(args.out.parent / ".tabpfn_ssl_benchmark_cache", args.weights)
    config = {k: getattr(args, k) for k in ("datasets", "percents", "masks", "model_seed", "chunk", "pool_rows", "pseudo_cap")}
    config.update(weights_sha256=digest(checkpoint), masks_sha256=digest(mask_path),
                  source_sha256={name: digest(here / name) for name in SOURCE_FILES},
                  geometry_sha256=digest(scaler_path), tabpfn_version=TABPFN_VERSION)
    path = args.out / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Folder hasil berasal dari konfigurasi lain.")
    save_json(path, config)
    rows = []
    for dataset in args.datasets:
        split_dir = source / "label_01" / dataset
        for name, expected in masks[dataset]["split_sha256"].items():
            if digest(split_dir / name) != expected:
                raise ValueError(f"Versi split berbeda dari label mask: {split_dir / name}")
        task, split, levels = read_data(source, dataset, 1)
        x = np.concatenate((split["train_labeled"][0], split["train_unlabeled"][0]))
        xv, xt = split["validation"][0], split["test"][0]
        geometry = tuple(trajectory_features(a, scaler) for a in (x, xv, xt)) if dataset == "pendigits" else (x, xv, xt)
        if dataset == "pendigits":
            # Convert displacements and total length from the 0–100 coordinate units.
            scale = np.array([1] * 16 + [100] * 14 + [1] * 15 + [200], dtype=np.float32)
            geometry = tuple(g / scale for g in geometry)
        else:
            geometry = tuple(np.clip(g, -8, 8) for g in geometry)
        geo_x, geo_val, geo_test = geometry
        joint = Geometry(geo_x)
        neighborhoods = joint, joint.graph(), joint.neighbors(geo_val, k=12), joint.neighbors(geo_test, k=12)
        for percent, mask in product(args.percents, args.masks):
            data = masks[dataset]["masks"][str(percent)][str(mask)]
            rows.extend(run_group(args, dataset, percent, mask, task, levels, split, data, checkpoint, x, geometry,
                                  neighborhoods))
    summarize(args, rows)


if __name__ == "__main__":
    main()
