"""Evaluate reference SSL methods on the project's fixed splits."""

import argparse
import json
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from torch import nn

from stage8_common import scores
from tabpfn_konteks import (
    DATASETS, METRIC, calibrate, context_strata, digest, make_model, read_data, save_json, teacher, weights,
)

METHODS = {
    "nhanes": ("semi2_at", "supervised_at", "tabpfn"),
    "pendigits": ("cc_ssl", "cc_labeled_views", "tabpfn"),
    "superconductivity": ("cogamereg", "cogamereg_labeled", "tabpfn"),
}
CC_PARAMS = {"popA_size": 6, "popB_size": 6, "generations": 50, "teams_per_individual": 2,
             "max_u_fit": 8000, "use_probe_penalty": True, "lam_std": 0.4, "lam_bias": 0.7,
             "lam_added": 0.0, "cfg": {"pcxA": 0.85, "pmutA": 0.45, "pcxB": 0.85, "pmutB": 0.35}}
COGAME_PARAMS = {"ablation_mode": "undecouple_shap", "T": 10, "s": 5, "k": 3, "metric": "euclidean",
                 "threshold": 1e-4, "prefer": "mse", "k_per_labeled": 3, "alpha": 0.2, "beta": 0.4}


def ordinal_semi2(xl, yl, xu, queries, levels, seed, device):
    """Tsuchiya et al. §5 and §6.2, all-threshold logistic surrogate."""
    x = torch.as_tensor(xl, device=device)
    u = torch.as_tensor(xu, device=device)
    y = torch.as_tensor(np.searchsorted(levels, yl), device=device)
    thresholds = torch.arange(len(levels) - 1, device=device)
    binary_targets = y[:, None] > thresholds
    excluded = int(torch.bincount(y, minlength=len(levels)).argmax().item())
    included = y != excluded
    assumed_targets = thresholds < excluded
    results = {}
    for method in ("semi2_at", "supervised_at"):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
        first = nn.Parameter(torch.tensor(-1.5, device=device))
        gaps_raw = nn.Parameter(torch.zeros(len(levels) - 2, device=device))
        optimizer = torch.optim.Adam([*model.parameters(), first, gaps_raw], lr=0.005, weight_decay=1e-4)
        for _ in range(1000):
            optimizer.zero_grad()
            gaps = F.softplus(gaps_raw).clamp_min(1e-8)
            cutoffs = torch.cat((first[None], first + gaps.cumsum(0)))
            logits = model(x) - cutoffs
            labeled_loss = F.softplus(torch.where(binary_targets, -logits, logits)).sum(1)
            risk = labeled_loss.mean()
            if method == "semi2_at":
                u_logits = model(u) - cutoffs
                u_risk = F.softplus(torch.where(assumed_targets, -u_logits, u_logits)).sum(1).mean()
                # With priors estimated from L, each labeled row has coefficient 1 / |L|.
                mimic = F.softplus(torch.where(assumed_targets, -logits, logits)).sum(1)
                correction = u_risk - (mimic * included).mean()
                lu_risk = (labeled_loss * included).mean() + torch.maximum(correction, -0.2 * correction)
                risk = 0.5 * (risk + lu_risk)
            (risk + 10 * (-gaps.log()).clamp_min(0).sum()).backward()
            optimizer.step()
        with torch.no_grad():
            gaps = F.softplus(gaps_raw).clamp_min(1e-8)
            native = torch.cat((first[None], first + gaps.cumsum(0))).cpu().numpy()
            predictions = [model(torch.as_tensor(query, device=device)).flatten().cpu().numpy() for query in queries]
        results[method] = predictions, native
    return results


def classify_cc(xl, yl, xu, xv, yv, xt, yt, tune, audit, seed):
    from cc_ssl_openml import coevolve_ccssl, cotraining_ccssl, summarize_policy, summarize_view

    xl, xu, xv, xt = (pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])]) for x in (xl, xu, xv, xt))
    columns = list(xl.columns)
    fit, probe = train_test_split(tune, test_size=120, random_state=seed, stratify=yv[tune])
    # Probe labels come from the project's selection partition and never from the masked train pool.
    splits = {"X_L": xl, "y_L": yl, "X_U": xu, "X_V": xv.iloc[fit], "y_V": yv[fit],
              "X_P": xv.iloc[probe], "y_P": yv[probe]}
    outcome = coevolve_ccssl(splits=splits, columns=columns, seed=seed,
                            eval_seeds=[seed + 101, seed + 103, seed + 107], **CC_PARAMS)
    best = outcome["best"]
    view = best["view"]
    details = {"view": summarize_view(view), "policy": summarize_policy(best["policy"]),
               "view1_columns": [col for col, selected in zip(columns, view.mask1, strict=True) if selected],
               "view2_columns": [col for col, selected in zip(columns, view.mask2, strict=True) if selected],
               "n_train_labels": len(yl), "n_validation_fitness": len(fit), "n_validation_probe": len(probe)}
    results = {}
    for name, policy in (("cc_ssl", best["policy"]), ("cc_labeled_views", replace(best["policy"], max_iters=0))):
        parts = {}
        for split_name, features, y in (("validation_selection", xv.iloc[tune], yv[tune]),
                                        ("validation_audit", xv.iloc[audit], yv[audit]), ("test", xt, yt)):
            f1, acc, _, added = cotraining_ccssl(xl, yl, xu, features, y, None, None,
                                                columns, view, policy, np.random.default_rng(seed + 999),
                                                max_u_fit=20000)
            parts[split_name] = {"macro_f1": f1, "accuracy": acc, "pseudo_rows_added": added}
        results[name] = parts | {"details": details}
    return results


def regress_cogame(xl, yl, xu, queries, seed):
    from cogamereg import CoGameReg_main, compute_tri_game_shapley, initialize_model_zoo
    from run_benchmark import model_zoo_ablation

    # Author preprocessing uses mean/std from labeled rows only.
    mu, sd = xl.mean(0), xl.std(0)
    sd[sd == 0] = 1
    xl, xu, *queries = ((a - mu) / sd for a in (xl, xu, *queries))
    ssl, ssl_weights = CoGameReg_main(xl, yl, xu, model_zoo_config=model_zoo_ablation,
                                     val_random_state=seed, **COGAME_PARAMS)
    sup = initialize_model_zoo(model_zoo_ablation, random_state=seed)
    for model in sup.values():
        model.fit(xl, yl)
    sup_weights = compute_tri_game_shapley(sup, xl, yl, alpha=0.2, beta=0.4)
    return {name: ([sum(weight[key] * model.predict(query) for key, model in models.items())
                    for query in queries], weight)
            for name, models, weight in (("cogamereg", ssl, ssl_weights), ("cogamereg_labeled", sup, sup_weights))}


def evaluate_predictions(task, levels, yv, yt, tune, audit, values, native=None):
    pv, pt = values
    cutoffs = None
    if levels is not None:
        cutoffs = calibrate(yv[tune], pv[tune], levels)
    result = {}
    for split, y, pred in (("validation_selection", yv[tune], pv[tune]),
                           ("validation_audit", yv[audit], pv[audit]), ("test", yt, pt)):
        if task == "classification":
            pred = pred.argmax(axis=1)
        result[split] = scores(task, y, pred, levels)
        if levels is not None:
            discrete = levels[np.searchsorted(cutoffs, pred, side="right")]
            result[split]["qwk_calibrated"] = float(cohen_kappa_score(y, discrete, labels=levels, weights="quadratic"))
            if native is not None:
                rank = levels[np.searchsorted(native, pred, side="right")]
                result[split]["qwk_native"] = float(cohen_kappa_score(y, rank, labels=levels, weights="quadratic"))
                result[split]["ordinal_mae_native"] = float(mean_absolute_error(y, rank))
    return result


def atomic_result(path, result):
    # A constant prediction can give an undefined Spearman value.
    for entry in result.values():
        for split in ("validation_selection", "validation_audit", "test"):
            entry[split] = {k: float(v) if np.isfinite(v) else None for k, v in entry[split].items()}
    save_json(path, result)


def summarize(out, records):
    rows = pd.DataFrame(records)
    rows.to_csv(out / "scores.csv", index=False)
    controls = {name: methods[1] for name, methods in METHODS.items()}
    lines = ["# Pembanding SSL dari paper", "", "Delta positif berarti skor membaik.", "",
             "| Dataset | Label | Metode | Val audit | Test | Δ vs TabPFN | Menang vs TabPFN | Δ vs kontrol |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    deltas = []
    for (dataset, percent), group in rows.groupby(["dataset", "percent"]):
        _, direction = METRIC[dataset]
        summary = group.groupby("method")[["validation_audit", "test"]].mean()
        paired = group.pivot(index="mask", columns="method", values=["validation_audit", "test"])
        for method, r in summary.iterrows():
            for control in ("tabpfn", controls[dataset]):
                for split in ("validation_audit", "test"):
                    d = direction * (paired[split, method] - paired[split, control])
                    deltas.extend({"dataset": dataset, "percent": percent, "mask": seed,
                                   "method": method, "control": control, "split": split, "improvement": value}
                                  for seed, value in d.items())
            b = direction * (paired["test", method] - paired["test", "tabpfn"])
            c = direction * (r.test - summary.loc[controls[dataset], "test"])
            lines.append(f"| {dataset} | {percent}% | {method} | {r.validation_audit:.4f} | {r.test:.4f} | "
                         f"{b.mean():+.4f} | {(b > 1e-8).sum()}/{len(b)} | {c:+.4f} |")
    pd.DataFrame(deltas).to_csv(out / "paired_deltas.csv", index=False)
    (out / "ringkasan.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cc-repo", required=True)
    parser.add_argument("--cogame-repo", required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--percents", nargs="+", type=int, choices=(1, 10, 30), required=True)
    parser.add_argument("--masks", nargs="+", type=int, required=True)
    parser.add_argument("--weights", default="")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Aktifkan GPU Kaggle.")
    sys.path[:0] = [args.cc_repo, args.cogame_repo]
    masks = json.loads(Path(__file__).with_name("label_masks_ssl.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = weights(Path("/tmp/tabular_ssl_paper_weights"), args.weights)
    config_path = args.out / "config.json"
    config = {"dataset": args.datasets, "percent": args.percents, "mask": args.masks,
              "weights_sha256": digest(checkpoint), "cc": CC_PARAMS, "cogame": COGAME_PARAMS}
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Konfigurasi run berbeda dari hasil yang sudah ada: {config_path}")
    save_json(config_path, config)
    records = []
    torch.set_num_threads(2)
    for dataset in args.datasets:
        for name, checksum in masks[dataset]["split_sha256"].items():
            if digest(args.data / "label_01" / dataset / name) != checksum:
                raise ValueError(f"Split {dataset}/{name} berbeda dari arsip tahap 7.")
        task, splits, levels = read_data(args.data, dataset, 1)
        x = np.concatenate((splits["train_labeled"][0], splits["train_unlabeled"][0]))
        xv, yv = splits["validation"]
        xt, yt = splits["test"]
        tune, audit = train_test_split(np.arange(len(yv)), test_size=0.5, random_state=20261201,
                                      stratify=context_strata(yv, task))
        for percent, seed in product(args.percents, args.masks):
            path = args.out / f"{dataset}_{percent:02d}_mask{seed}.json"
            if not path.is_file():
                print(f"{dataset} · {percent}% · subset {seed}", flush=True)
                mask = masks[dataset]["masks"][str(percent)][str(seed)]
                labeled = np.asarray(mask["rows"], dtype=int)
                y = np.array(mask["y"], dtype=int if task == "classification" else np.float32)
                xl, xu = x[labeled], x[np.setdiff1d(np.arange(len(x)), labeled)]
                with threadpool_limits(limits=2):
                    tab = make_model(task, 42, checkpoint, "cuda")
                    tab.fit(xl, y)
                    predictions = tuple(teacher(tab, q, task, 256) for q in (xv, xt))
                    result = {"tabpfn": evaluate_predictions(task, levels, yv, yt, tune, audit, predictions)}
                    del tab
                    torch.cuda.empty_cache()
                    if dataset == "nhanes":
                        for method, (p, native) in ordinal_semi2(xl, y, xu, (xv, xt), levels, seed, "cuda").items():
                            result[method] = evaluate_predictions(task, levels, yv, yt, tune, audit, p, native)
                    elif dataset == "pendigits":
                        result.update(classify_cc(xl, y, xu, xv, yv, xt, yt, tune, audit, seed))
                    else:
                        for method, (p, weight) in regress_cogame(xl, y, xu, (xv, xt), seed).items():
                            result[method] = evaluate_predictions(task, levels, yv, yt, tune, audit, p)
                            result[method]["details"] = {"weights": {key: float(w) for key, w in weight.items()}}
                atomic_result(path, result)
            saved = json.loads(path.read_text())
            metric = METRIC[dataset][0]
            if set(saved) != set(METHODS[dataset]):
                raise ValueError(f"Skor belum lengkap: {path}")
            for method in METHODS[dataset]:
                records.append({"dataset": dataset, "percent": percent, "mask": seed, "method": method,
                                "metric": metric, **{part: saved[method][part][metric]
                                                     for part in ("validation_selection", "validation_audit", "test")}})
            summarize(args.out, records)


if __name__ == "__main__":
    main()
