"""Compare multi-view graphs and cluster-based SSL across the project datasets."""

import argparse
import json
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import ArpackNoConvergence, eigsh
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
from threadpoolctl import threadpool_limits

from tabpfn_konteks import (
    DATASETS, METRIC, TABPFN_VERSION, atomic_npz, calibrate, context_strata, digest,
    make_model, read_data, save_json, teacher, weights,
)
from tabpfn_pendigits import trajectory_features
from tabpfn_ssl_benchmark import (
    Geometry, best_mix, diffuse, graph_predictions, interpolate, normalize, primary_score,
)

CLUSTERERS = ("spectral", "kmeans", "gmm")
CLUSTER_METHODS = tuple(f"cluster_{name}_{choice}" for name in CLUSTERERS for choice in ("auto", "k10"))
BASE_METHODS = ("tabpfn", "graph_ssl_v1", "supervised_multiview", "graph_path",
                "graph_raster", "graph_multiview")
TEACHER_METHOD = "graph_teacher_affinity"
BENCHMARK_METHODS = (*BASE_METHODS, "graph_multiview_gated", *CLUSTER_METHODS)
METHODS = (*BENCHMARK_METHODS, TEACHER_METHOD)
MASKS = (42, 101, 202, 303, 404)
KS = (6, 8, 10, 12, 16, 20, 24, 32)


def raster_view(x, scaler):
    coords = np.rint(x * scaler["scale"] + scaler["mean"]).reshape(-1, 8, 2)
    fraction = np.linspace(0, 1, 13, dtype=np.float32)[None, None, :, None]
    samples = coords[:, :-1, None, :] + fraction * np.diff(coords, axis=1)[:, :, None, :]
    cells = np.rint(samples.reshape(len(x), -1, 2) * (15 / 100)).clip(0, 15).astype(int)
    images = np.zeros((len(x), 16, 16), dtype=np.float32)
    images[np.arange(len(x))[:, None], cells[:, :, 1], cells[:, :, 0]] = 1
    images = gaussian_filter(images, sigma=(0, 0.9, 0.9)).reshape(len(x), -1)
    return images / np.maximum(np.linalg.norm(images, axis=1, keepdims=True), 1e-8)


def feature_views(dataset, inputs, scaler):
    if dataset == "pendigits":
        scale = np.array([1] * 16 + [100] * 14 + [1] * 15 + [200], dtype=np.float32)
        return (tuple(trajectory_features(a, scaler) / scale for a in inputs),
                tuple(raster_view(a, scaler) for a in inputs))
    rank = QuantileTransformer(n_quantiles=256, output_distribution="uniform", random_state=42)
    rank.fit(inputs[0])
    return (tuple(np.clip(a, -8, 8) for a in inputs),
            tuple(rank.transform(a).astype(np.float32) for a in inputs))


def local_affinity(index, k):
    distances, ids = index.index.kneighbors(n_neighbors=k)
    distances = distances.astype(np.float32)
    scale = np.maximum(distances[:, 6], 1e-6)
    row = np.repeat(np.arange(len(ids)), k)
    affinity = np.exp(-np.minimum(distances**2 / (scale[:, None] * scale[ids]), 35))
    weighted = csr_matrix((affinity.ravel(), (row, ids.ravel())), shape=(len(ids), len(ids)))
    # Keep one-sided edges at half strength to preserve routes out of sparse neighborhoods.
    return (weighted + weighted.T) * 0.5


def local_graph(index, k):
    affinity = local_affinity(index, k)
    return diags(1 / np.maximum(np.asarray(affinity.sum(1)).ravel(), 1e-12)) @ affinity


def cluster_memberships(views):
    scaled = []
    for train, val, test in views:
        center = train.mean(axis=0)
        radius = np.sqrt(np.mean(np.sum((train - center)**2, axis=1)))
        scaled.append(tuple((x - center) / max(radius, 1e-6) for x in (train, val, test)))
    train, val, test = (np.concatenate(blocks, axis=1) for blocks in zip(*scaled, strict=True))
    index = Geometry(train)
    affinity = local_affinity(index, k=28)
    matrix = laplacian(affinity.astype(np.float64), normed=True).tocsr()
    start = np.random.default_rng(42).normal(size=len(train))
    try:
        spectrum, vectors = eigsh(matrix, k=max(KS) + 1, which="SM", tol=1e-6, v0=start)
    except ArpackNoConvergence:
        spectrum, vectors = eigsh(matrix, k=max(KS) + 1, sigma=-1e-3, which="LM", tol=1e-6, v0=start)
    order = spectrum.argsort()
    spectrum, vectors = spectrum[order], vectors[:, order]
    gaps = {k: float(spectrum[k] - spectrum[k - 1]) for k in KS}
    sample = np.random.default_rng(42).choice(len(train), size=min(1800, len(train)), replace=False)
    centers, mixtures, silhouettes, bics = {}, {}, {}, {}
    with threadpool_limits(limits=2):
        reduced = PCA(n_components=24, random_state=42).fit_transform(train)
        for k in KS:
            centers[k] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(train)
            silhouettes[k] = float(silhouette_score(train[sample], centers[k][sample]))
            gmm = GaussianMixture(n_components=k, covariance_type="diag", n_init=3,
                                  max_iter=300, reg_covar=1e-5, random_state=42).fit(reduced)
            bics[k] = float(gmm.bic(reduced))
            mixtures[k] = gmm
        scores = {"spectral": gaps, "kmeans": silhouettes, "gmm": bics}
        for name, by_k in scores.items():
            print(f"Cluster {name}: {by_k}", flush=True)
        best = {"spectral": max(gaps, key=gaps.get), "kmeans": max(silhouettes, key=silhouettes.get),
                "gmm": min(bics, key=bics.get)}
        memberships = {}
        for choice, k in (("auto", best["spectral"]), ("k10", 10)):
            embedding = vectors[:, :k]
            embedding = embedding / np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-12)
            ids = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(embedding)
            memberships[f"cluster_spectral_{choice}"] = np.eye(k, dtype=np.float32)[ids]
        for choice, k in (("auto", best["kmeans"]), ("k10", 10)):
            memberships[f"cluster_kmeans_{choice}"] = np.eye(k, dtype=np.float32)[centers[k]]
        for choice, k in (("auto", best["gmm"]), ("k10", 10)):
            memberships[f"cluster_gmm_{choice}"] = mixtures[k].predict_proba(reduced)
    stats = {"candidates": KS, "selected_k": best, "scores": scores, "spectral_eigenvalues": spectrum.tolist()}
    query_neighbors = tuple(index.neighbors(q, k=12) for q in (val, test))
    return memberships, query_neighbors, stats


def cluster_prediction(membership, rows, labels, neighbors, base, classification):
    evidence = membership[rows].T @ labels
    counts = membership[rows].sum(axis=0)[:, None]
    # One unit of unsupported mass gives TabPFN more weight in sparsely labeled clusters.
    cluster_scores = evidence / (counts + 1)
    train_scores = membership @ cluster_scores
    values = interpolate(neighbors, train_scores)
    support = interpolate(neighbors, membership @ (counts / (counts + 1)))
    prediction = values + np.clip(1 - support, 0, 1) * base
    return normalize(prediction, base) if classification else prediction


def label_diffusion(edges, rows, onehot):
    signal = np.zeros((edges.shape[0], onehot.shape[1]), dtype=np.float32)
    signal[rows] = onehot
    propagated = signal.copy()
    for _ in range(64):
        propagated = 0.96 * (edges @ propagated) + 0.04 * signal
    return propagated


def graph_scores(fields, neighbors, base, classification):
    # Average the two scales after normalization so scale does not set confidence.
    local = [interpolate(neighbors, values) for values in fields]
    if classification:
        return np.mean([normalize(p, base) for p in local], axis=0)
    scores = []
    for field, p in zip(fields, local, strict=True):
        m = p[:, 1:]
        floor = max(float(np.median(field[:, 1])) * 0.25, 1e-7)
        scores.append((p[:, :1] + floor * base) / (m + floor))
    return np.mean(scores, axis=0)


def teacher_affinity(graph, teacher_signal, target_scale):
    edges = graph.tocoo()
    result = np.empty_like(edges.data)
    for start in range(0, edges.nnz, 32_768):
        part = slice(start, start + 32_768)
        distance = np.abs(teacher_signal[edges.row[part]] - teacher_signal[edges.col[part]])
        if target_scale is None:
            distance = 0.5 * distance.sum(axis=1)
        else:
            distance = distance[:, 0] / target_scale
        result[part] = edges.data[part] * (0.25 + 0.75 * np.exp(-2 * distance))
    graph = csr_matrix((result, (edges.row, edges.col)), shape=edges.shape)
    return diags(1 / np.maximum(np.asarray(graph.sum(1)).ravel(), 1e-12)) @ graph


def confidence_gated(path, raster, base, target_scale):
    consensus = (path + raster) / 2
    if target_scale is not None:
        confidence = np.exp(-np.abs(path - raster) / target_scale)
        return confidence * consensus + (1 - confidence) * base
    agreement = 1 - 0.5 * np.abs(path - raster).sum(1, keepdims=True)
    # Margin measures separation between the top two classes at this query.
    top = np.sort(consensus, axis=1)[:, -2:]
    margin = (top[:, 1] - top[:, 0])[:, None]
    confidence = np.clip(agreement * margin, 0, 1)
    return confidence * consensus + (1 - confidence) * base


def evaluate_mask(dataset, task, levels, percent, seed, mask, x, splits, views, graphs, query_neighborhoods, clusters,
                  checkpoint, args, folder):
    rows = np.asarray(mask["rows"], dtype=int)
    classification = task == "classification"
    y = np.asarray(mask["y"], dtype=int if classification else np.float32)
    labels = np.eye(10, dtype=np.float32)[y] if classification else y[:, None]
    signal = labels if classification else np.column_stack((labels, np.ones_like(labels)))
    val, yv = splits["validation"]
    test, yt = splits["test"]
    tune, audit = train_test_split(np.arange(len(yv)), test_size=0.5, random_state=20261201,
                                  stratify=context_strata(yv, task))
    tab = make_model(task, 42, checkpoint, "cuda")

    def predict(features):
        p = teacher(tab, features, task, args.chunk)
        return p if classification else p.reshape(-1, 1)

    tab.fit(x[rows], y)
    base = tuple(predict(xq) for xq in (val, test))
    unlabeled = np.setdiff1d(np.arange(len(x)), rows)
    teacher_signal = np.empty((len(x), labels.shape[1]), dtype=np.float32)
    teacher_signal[rows] = labels
    teacher_signal[unlabeled] = predict(x[unlabeled])

    alt_view = views[0] if dataset == "pendigits" else views[1]
    tab.fit(alt_view[0][rows], y)
    alternative = tuple(predict(xq) for xq in alt_view[1:])
    # Same views as the SSL method, with eligible neighbors restricted to labels.
    knn = [tuple(Geometry(view[0][rows]).neighbors(xq, k=12) for xq in view[1:]) for view in views]
    supervised_knn = tuple((interpolate(p, labels) + interpolate(r, labels)) / 2 for p, r in zip(*knn))

    def score(p):
        return METRIC[dataset][1] * primary_score(task, levels, yv[tune], p[tune])

    legacy, multiscale = graphs
    old_field = diffuse(legacy, rows, labels, np.zeros_like(labels))
    legacy_neighbors, path_neighbors, raster_neighbors = query_neighborhoods
    old = tuple(graph_predictions(p, interpolate(n, old_field), labels, old_field, classification)[0]
                for p, n in zip(base, legacy_neighbors))
    path_fields, raster_fields = ([label_diffusion(g, rows, signal) for g in view] for view in multiscale)
    path = tuple(graph_scores(path_fields, n, p, classification) for n, p in zip(path_neighbors, base))
    shape = tuple(graph_scores(raster_fields, n, p, classification) for n, p in zip(raster_neighbors, base))
    multiview = tuple((a + b) * 0.5 for a, b in zip(path, shape))
    target_scale = None if classification else max(float(y.std()), 1e-6)
    gated = tuple(confidence_gated(a, b, p, target_scale) for a, b, p in zip(path, shape, base))
    candidates = {
        "graph_ssl_v1": {"legacy": old},
        "supervised_multiview": {"tabpfn_trajectory" if classification else "tabpfn_quantile": alternative,
                                 "labeled_knn": supervised_knn},
        "graph_path": {"path": path},
        "graph_raster": {"raster": shape},
        "graph_multiview": {"multiview": multiview},
        "graph_multiview_gated": {"gated": gated},
    }
    conditioned = [[label_diffusion(teacher_affinity(g, teacher_signal, target_scale), rows, signal)
                    for g in view] for view in multiscale]
    estimates = [tuple(graph_scores(fields, n, p, classification) for n, p in zip(neighborhood, base))
                 for fields, neighborhood in zip(conditioned, (path_neighbors, raster_neighbors), strict=True)]
    candidates[TEACHER_METHOD] = {
        "teacher_affinity": tuple((a + b) / 2 for a, b in zip(*estimates, strict=True))
    }
    membership, cluster_neighbors = clusters
    for name, assignments in membership.items():
        pair = tuple(cluster_prediction(assignments, rows, labels, n, p, classification)
                     for n, p in zip(cluster_neighbors, base, strict=True))
        candidates[name] = {"cluster": pair}
    chosen = {name: best_mix(base, options, score) for name, options in candidates.items()}
    chosen["tabpfn"] = (base, {})
    records = []
    for method in METHODS:
        (pv, pt), recipe = chosen[method]
        cutoffs = calibrate(yv[tune], pv[tune, 0], levels) if levels is not None else None
        phases = {"validation_selection": (yv[tune], pv[tune]), "validation_audit": (yv[audit], pv[audit]),
                  "test": (yt, pt)}
        scores = {part: primary_score(task, levels, targets, p, cutoffs) for part, (targets, p) in phases.items()}
        records.append({"dataset": dataset, "metric": METRIC[dataset][0], "percent": percent,
                        "mask": seed, "method": method, "recipe": recipe,
                        "n_labeled": len(rows), **scores})
        if method in membership:
            records[-1]["k"] = membership[method].shape[1]
        arrays = {"pred_validation": pv, "y_validation": yv, "pred_test": pt, "y_test": yt,
                  "selection_rows": tune, "audit_rows": audit}
        if cutoffs is not None:
            arrays.update(levels=levels, cutoffs=cutoffs)
        atomic_npz(folder / f"{method}.npz", arrays, compress=True)
    return records


def report(out, dataset, records, percents, masks, cluster_stats, methods):
    scores = {(r["percent"], r["method"], r["mask"]): r for r in records}
    expected = set(product(percents, methods, masks))
    missing = sorted(expected - scores.keys())
    if missing or scores.keys() - expected or len(scores) != len(records):
        raise ValueError(f"Hasil tidak lengkap atau tidak cocok. Entri hilang: {missing[:5]}")
    save_json(out / "results.json", records)
    metric, direction = METRIC[dataset]
    lines = [f"# {dataset} · {metric} {'↑' if direction == 1 else '↓'}", "",
             "Delta positif berarti metode memperbaiki skor.", ""]
    if cluster_stats is not None:
        lines.extend(["## Jumlah cluster", "",
                      "| Algoritme | K otomatis | K pembanding | Kriteria |",
                      "|---|---:|---:|---|"])
        for name, criterion in zip(CLUSTERERS, ("Eigengap terbesar", "Silhouette tertinggi", "BIC terendah")):
            lines.append(f"| {name} | {cluster_stats['selected_k'][name]} | 10 | {criterion} |")
        lines.extend(["", "K otomatis memakai fitur train. Skor kandidat ada di `cluster_selection.json`.", ""])
    controls = ("tabpfn", "graph_ssl_v1", "supervised_multiview")
    comparisons = [(name, control) for name in ("graph_multiview", "graph_multiview_gated", TEACHER_METHOD)
                   for control in (*controls, "graph_multiview") if name != control]
    comparisons.extend((f"cluster_{name}_auto", "graph_ssl_v1") for name in CLUSTERERS)
    comparisons.extend((f"cluster_{name}_auto", f"cluster_{name}_k10") for name in CLUSTERERS)
    comparisons = [(name, control) for name, control in comparisons if name in methods and control in methods]
    pairs = dict.fromkeys([*product(methods, controls), *comparisons])
    deltas = []
    for percent in percents:
        def values(name, split):
            return [scores[percent, name, seed][split] for seed in masks]

        paired = {}
        for name, control in pairs:
            for split in ("validation_audit", "test"):
                diffs = [direction * (a - b) for a, b in zip(values(name, split), values(control, split), strict=True)]
                paired[name, control, split] = diffs
                for seed, delta in zip(masks, diffs, strict=True):
                    deltas.append({"dataset": dataset, "percent": percent, "mask": seed, "method": name, "control": control,
                                   "split": split, "delta": delta})
        lines += [f"## {percent}% label", "", "| Metode | Val select | Val audit | Test | Δ vs TabPFN | Δ vs graf lama |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name in methods:
            select, audit, test = (mean(values(name, split))
                                   for split in ("validation_selection", "validation_audit", "test"))
            tabpfn_delta, legacy_delta = (mean(paired[name, control, "test"]) for control in controls[:2])
            lines.append(f"| {name} | {select:.4f} | {audit:.4f} | {test:.4f} | "
                         f"{tabpfn_delta:+.4f} | {legacy_delta:+.4f} |")
        lines.append("")
        for name, control in comparisons:
            for split in ("validation_audit", "test"):
                d = paired[name, control, split]
                lines.append(f"- {split} · `{name}` vs `{control}` · {mean(d):+.4f}, "
                             f"menang {sum(x > 1e-8 for x in d)}/{len(d)} subset.")
        lines.append("")
    save_json(out / "paired_deltas.json", deltas)
    (out / "ringkasan.md").write_text("\n".join(lines) + "\n")
    return deltas


def collect_results(source, dataset, percents, masks):
    files = [source / f"{dataset}_{percent:02d}_mask{seed}" / "results.json"
             for percent, seed in product(percents, masks)]
    if all(path.is_file() for path in files):
        return [record for path in files for record in json.loads(path.read_text())]
    report_dir = source / dataset if (source / dataset).is_dir() else source
    return json.loads((report_dir / "results.json").read_text())


def build_bundle(out, source, config):
    datasets = config.get("datasets", ["pendigits"])
    methods = {"focused": (*BASE_METHODS, TEACHER_METHOD), "benchmark": BENCHMARK_METHODS,
               "complete": METHODS}[config.get("study", "benchmark")]
    records, deltas, summaries = [], [], ["# Eksperimen Graph SSL", ""]
    for dataset in datasets:
        source_dir = source / dataset if (source / dataset).is_dir() else source
        cluster_path = source_dir / "cluster_selection.json"
        stats = json.loads(cluster_path.read_text()) if CLUSTER_METHODS[0] in methods else None
        rows = collect_results(source, dataset, config["percents"], config["masks"])
        for row in rows:
            row.setdefault("dataset", dataset)
            row.setdefault("metric", METRIC[dataset][0])
        destination = out / dataset
        destination.mkdir(parents=True, exist_ok=True)
        deltas.extend(report(destination, dataset, rows, config["percents"], config["masks"], stats, methods))
        if stats is not None:
            save_json(destination / "cluster_selection.json", stats)
        records.extend(rows)
        summaries.extend("#" + line if line.startswith("#") else line
                         for line in (destination / "ringkasan.md").read_text().splitlines())
        summaries.append("")
    save_json(out / "config.json", config)
    save_json(out / "results.json", records)
    save_json(out / "paired_deltas.json", deltas)
    (out / "ringkasan.md").write_text("\n".join(summaries))


def run_dataset(args, home, root, dataset, masks, checkpoint):
    dataset_out = args.out / dataset
    dataset_out.mkdir(exist_ok=True)
    groups = [(percent, seed, args.out / f"{dataset}_{percent:02d}_mask{seed}")
              for percent, seed in product(args.percents, args.masks)]
    ready = all((folder / "results.json").is_file() for _, _, folder in groups)
    if ready and (dataset_out / "cluster_selection.json").is_file():
        return

    task, splits, levels = read_data(root.parent, dataset, 1)
    x = np.concatenate([splits[key][0] for key in ("train_labeled", "train_unlabeled")])
    inputs = (x, splits["validation"][0], splits["test"][0])
    scaler = json.loads((home / "pendigits_coordinate_scaler.json").read_text())["by_label_percent"]["1"]
    views = feature_views(dataset, inputs, scaler)
    print(f"{dataset} · membangun graf train", flush=True)
    indices = tuple(Geometry(view[0]) for view in views)
    graphs = indices[0].graph(), tuple(tuple(local_graph(index, k) for k in (12, 28)) for index in indices)
    neighbors = tuple(tuple(index.neighbors(q, k=12) for q in view[1:])
                      for index, view in zip(indices, views, strict=True))
    query_neighborhoods = (neighbors[0], *neighbors)
    print(f"{dataset} · memilih K dari fitur train", flush=True)
    memberships, cluster_neighbors, cluster_stats = cluster_memberships(views)
    clusters = memberships, cluster_neighbors
    save_json(dataset_out / "cluster_selection.json", cluster_stats)
    records = []
    for percent, seed, folder in groups:
        folder.mkdir(exist_ok=True)
        done = folder / "results.json"
        print(f"{dataset} · {percent}% · subset {seed}", flush=True)
        if not done.is_file():
            mask = masks["masks"][str(percent)][str(seed)]
            result = evaluate_mask(dataset, task, levels, percent, seed, mask, x, splits, views, graphs,
                                   query_neighborhoods, clusters, checkpoint, args, folder)
            save_json(done, result)
            torch.cuda.empty_cache()
        records.extend(json.loads(done.read_text()))
        if seed == args.masks[-1]:
            finished = args.percents[:args.percents.index(percent) + 1]
            report(dataset_out, dataset, records, finished, args.masks, cluster_stats, METHODS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", default="")
    parser.add_argument("--weights", default="")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--percents", nargs="+", type=int, choices=(1, 10, 30), default=[1, 10, 30])
    parser.add_argument("--masks", nargs="+", type=int, choices=MASKS, default=list(MASKS))
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--report-from", type=Path)
    args = parser.parse_args()
    if args.report_from is not None:
        config = json.loads((args.report_from / "config.json").read_text())
        build_bundle(args.out, args.report_from, config)
        return
    if any(len(set(items)) != len(items) for items in (args.datasets, args.percents, args.masks)):
        parser.error("Dataset, fraksi label, dan subset tidak boleh diulang.")
    if not torch.cuda.is_available() or args.chunk < 1 or version("tabpfn") != TABPFN_VERSION:
        parser.error(f"Aktifkan GPU, gunakan chunk positif dan tabpfn=={TABPFN_VERSION}.")
    home = Path(__file__).resolve().parent
    mask_file = home / "graph_multiview_masks.json"
    if not mask_file.is_file():
        mask_file = home / "label_masks_ssl.json"
    masks = json.loads(mask_file.read_text())
    roots = [Path(args.data).expanduser() / "label_01"] if args.data else sorted(Path("/kaggle/input").rglob("label_01"))
    root = next((r for r in roots if all((r / dataset / "manifest.json").is_file()
                 and all((r / dataset / name).is_file() and digest(r / dataset / name) == expected
                         for name, expected in masks[dataset]["split_sha256"].items())
                 for dataset in args.datasets)), None)
    if root is None:
        parser.error("Split tahap 7 tidak cocok. Lampirkan dataset yang berisi label_01.")
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = weights(args.out.parent / ".tabpfn_ssl_benchmark_cache", args.weights)
    files = ("tabpfn_graph_multiview.py", "tabpfn_ssl_benchmark.py", "tabpfn_konteks.py", "stage8_common.py",
             "tabpfn_pendigits.py", "pendigits_coordinate_scaler.json", mask_file.name)
    config = {"datasets": args.datasets, "study": "complete", "percents": args.percents,
              "masks": args.masks, "chunk": args.chunk, "tabpfn_version": TABPFN_VERSION,
              "weights_sha256": digest(checkpoint), "source_sha256": {name: digest(home / name) for name in files}}
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Folder hasil berasal dari konfigurasi lain.")
    save_json(config_path, config)
    for dataset in args.datasets:
        run_dataset(args, home, root, dataset, masks[dataset], checkpoint)
    build_bundle(args.out, args.out, config)


if __name__ == "__main__":
    main()
