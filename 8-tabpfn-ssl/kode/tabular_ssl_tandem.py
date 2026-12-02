"""Evaluate one reference semi-supervised pipeline across the three project tasks."""

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from stage8_common import scores
from tabpfn_konteks import (
    DATASETS, METRIC, atomic_npz, calibrate, context_strata, digest, make_model, read_data, save_json, teacher, weights,
)

METHODS = ("tabpfn", "tandem_labeled", "tandem_ssl")
MASKS = (42, 101, 202, 303, 404)
SEED = 42


def tandem_embeddings(train, queries):
    from evaluate import extract_embeddings
    from main import cosine_loss, generic_train
    from tandem import GatingNet, Tandem

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    d = train.shape[1]
    model = Tandem(input_dim=d, hidden_layers=[128, 256, 128, 128], num_trees=2,
                   osdt_depth=7, gating_net=GatingNet(d, hidden_dim=128))
    # BatchNorm in upstream training requires at least two rows in the last batch.
    batch = next(size for size in range(min(64, len(train)), 1, -1) if len(train) % size != 1)
    model, loss = generic_train(model, pd.DataFrame(train),
                                [torch.nn.MSELoss(), torch.nn.MSELoss(), cosine_loss],
                                epochs=30, lr=1e-3, batch_size=batch, device="cuda",
                                loss_weights=[0.5, 0.5, 1.0, 0.1])
    encoded = []
    for x in queries:
        chunks = []
        for start in range(0, len(x), 512):
            t = torch.as_tensor(x[start:start + 512], dtype=torch.float32, device="cuda")
            chunks.append(torch.cat(extract_embeddings(model, t), dim=1).cpu().numpy())
        encoded.append(np.concatenate(chunks))
    return tuple(encoded), float(loss), batch


def fit_readout(embeddings, labeled, task):
    train, validation, test = embeddings
    if task == "classification":
        # OVR preserves the author's sklearn 1.6 liblinear multiclass behavior.
        model = OneVsRestClassifier(LogisticRegression(max_iter=200, solver="liblinear"))
        model.fit(train, labeled)
        return tuple(model.predict_proba(x) for x in (validation, test))
    model = MLPRegressor(hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
                         max_iter=500, random_state=0)
    model.fit(train, labeled)
    return tuple(model.predict(x) for x in (validation, test))


def score_parts(task, levels, yv, yt, tune, audit, predictions):
    pv, pt = predictions
    thresholds = calibrate(yv[tune], pv[tune], levels) if levels is not None else None
    parts = {}
    for split, targets, pred in (("validation_selection", yv[tune], pv[tune]),
                                 ("validation_audit", yv[audit], pv[audit]), ("test", yt, pt)):
        raw = pred.argmax(axis=1) if task == "classification" else pred
        values = scores(task, targets, raw, levels)
        if thresholds is not None:
            ordinal = levels[np.searchsorted(thresholds, raw, side="right")]
            values["qwk_calibrated"] = cohen_kappa_score(targets, ordinal, labels=levels, weights="quadratic")
        parts[split] = {key: float(value) if np.isfinite(value) else None for key, value in values.items()}
    return parts, thresholds


def summarize(out, rows):
    table = pd.DataFrame(rows)
    table.to_csv(out / "scores.csv", index=False)
    lines = ["# TANDEM · satu metode SSL untuk tiga dataset", "", "Selisih positif berarti skor membaik.", "",
             "| Dataset | Label | Metode | Val audit | Test | Δ vs TabPFN | Menang vs TabPFN | Δ vs TANDEM berlabel |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    pairs = []
    for (dataset, pct), entries in table.groupby(["dataset", "percent"], sort=False):
        metric, sign = METRIC[dataset]
        cells = entries.pivot(index="mask", columns="method", values=["validation_audit", "test"])
        for name in METHODS:
            audit, test = (cells[phase, name].mean() for phase in ("validation_audit", "test"))
            delta = sign * (cells["test", name] - cells["test", "tabpfn"])
            vs_labeled = sign * (cells["test", name] - cells["test", "tandem_labeled"]).mean()
            lines.append(f"| {dataset} · {metric} | {pct}% | {name} | {audit:.4f} | {test:.4f} | "
                         f"{delta.mean():+.4f} | {sum(delta > 1e-8)}/{len(delta)} | {vs_labeled:+.4f} |")
            for reference, phase in product(METHODS[:2], ("validation_audit", "test")):
                d = sign * (cells[phase, name] - cells[phase, reference])
                pairs.extend({"dataset": dataset, "percent": pct, "mask": seed, "method": name,
                              "control": reference, "split": phase, "improvement": value}
                             for seed, value in d.items())
    pd.DataFrame(pairs).to_csv(out / "paired_deltas.csv", index=False)
    (out / "ringkasan.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", default="")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--percents", nargs="+", type=int, choices=(1, 10, 30), required=True)
    parser.add_argument("--masks", nargs="+", type=int, choices=MASKS, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Aktifkan GPU Kaggle.")
    sys.path.insert(0, str(args.repo))
    local = Path(__file__).with_name("label_masks_ssl.json")
    mask_data = json.loads(local.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    model_path = weights(Path("/tmp/tandem_tabpfn_weights"), args.weights)
    config = {"datasets": args.datasets, "percents": args.percents, "masks": args.masks,
              "weights_sha256": digest(model_path), "ssl_pretrain_seed": SEED}
    config_path = args.out / "config.json"
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        raise ValueError("Konfigurasi run berbeda dari output yang tersimpan.")
    save_json(config_path, config)
    rows = []
    for dataset in args.datasets:
        for filename, check in mask_data[dataset]["split_sha256"].items():
            if digest(args.data / "label_01" / dataset / filename) != check:
                raise ValueError(f"Checksum split berbeda untuk {dataset}/{filename}")
        task, splits, levels = read_data(args.data, dataset, 1)
        x = np.concatenate([splits[name][0] for name in ("train_labeled", "train_unlabeled")])
        xv, yv = splits["validation"]
        xt, yt = splits["test"]
        tune, audit = train_test_split(np.arange(len(yv)), test_size=0.5, random_state=20261201,
                                      stratify=context_strata(yv, task))
        ssl_embeddings = None
        for pct, seed in product(args.percents, args.masks):
            group = args.out / f"{dataset}_{pct:02d}_mask{seed}"
            group.mkdir(exist_ok=True)
            done = group / "results.json"
            if not done.is_file():
                print(f"{dataset} · {pct}% · subset {seed}", flush=True)
                data = mask_data[dataset]["masks"][str(pct)][str(seed)]
                ids = np.asarray(data["rows"], dtype=int)
                y = np.asarray(data["y"], dtype=int if task == "classification" else np.float32)
                with threadpool_limits(limits=2):
                    if ssl_embeddings is None:
                        ssl_embeddings, ssl_loss, ssl_batch = tandem_embeddings(x, (x, xv, xt))
                    x_emb, val_emb, test_emb = ssl_embeddings
                    control, labeled_loss, labeled_batch = tandem_embeddings(x[ids], (x[ids], xv, xt))
                    tab = make_model(task, SEED, model_path, "cuda")
                    tab.fit(x[ids], y)
                    outputs = {"tabpfn": tuple(teacher(tab, v, task, 256) for v in (xv, xt)),
                               "tandem_ssl": fit_readout((x_emb[ids], val_emb, test_emb), y, task),
                               "tandem_labeled": fit_readout(control, y, task)}
                    del tab
                    torch.cuda.empty_cache()
                records = []
                for method, pred in outputs.items():
                    metrics, thresholds = score_parts(task, levels, yv, yt, tune, audit, pred)
                    records.append({"dataset": dataset, "percent": pct, "mask": seed, "method": method, **metrics})
                    arrays = {"pred_validation": pred[0], "pred_test": pred[1], "y_validation": yv,
                              "y_test": yt, "selection_rows": tune, "audit_rows": audit}
                    if thresholds is not None:
                        arrays.update(levels=levels, cutoffs=thresholds)
                    atomic_npz(group / f"{method}.npz", arrays, compress=True)
                save_json(done, {"records": records, "ssl_reconstruction_loss": ssl_loss,
                                 "labeled_reconstruction_loss": labeled_loss, "n_labeled": len(ids),
                                 "ssl_batch": ssl_batch, "labeled_batch": labeled_batch})
            metric = METRIC[dataset][0]
            records = json.loads(done.read_text())["records"]
            if len(records) != len(METHODS) or {r["method"] for r in records} != set(METHODS):
                raise ValueError(f"Hasil belum lengkap: {done}")
            for r in records:
                keys = ("dataset", "percent", "mask", "method")
                rows.append({k: r[k] for k in keys} | {part: r[part][metric]
                                                       for part in ("validation_selection", "validation_audit", "test")})
            summarize(args.out, rows)


if __name__ == "__main__":
    main()
