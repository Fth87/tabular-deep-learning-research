"""Ablasi distilasi dan RankUp di atas embedding TabPFN 3.5 beku, tanpa ICS."""

import argparse
import csv
import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score
from torch import nn

from stage8_common import angular, scores
from tabpfn_konteks import (
    DATASETS, METRIC, PERCENTS, SEEDS, TABPFN_VERSION, WEIGHT_NAME, atomic_npz, build_base,
    cached, calibrate, choose_unlabeled, evaluate, find_data, group_key, make_model, parse_list,
    partition, read_data, read_jsonl, weights,
)

COSINE = (0.30, 0.50)
CONFIDENCE = 0.95
RANK_WEIGHT = 0.2
UNLABELED_WEIGHT = 0.2
DISTILL_WEIGHT = 1.0
TABM_VERSION = "0.0.3"


@dataclass(frozen=True)
class Recipe:
    student: str = "mlp"
    rankup: bool = False
    distill: bool = False
    rotation: str = ""
    balanced: bool = False


RECIPES = {
    "tabpfn": Recipe(student="direct"),
    "mlp_sup": Recipe(),
    "mlp_distill": Recipe(distill=True),
    "mlp_distill_hidden": Recipe(distill=True, rotation="hidden"),
    "mlp_distill_embedding": Recipe(distill=True, rotation="embedding"),
    "mlp_rankup": Recipe(rankup=True),
    "mlp_rankup_hidden": Recipe(rankup=True, rotation="hidden"),
    "mlp_rankup_distill": Recipe(rankup=True, distill=True),
    "mlp_rankup_distill_hidden": Recipe(rankup=True, distill=True, rotation="hidden"),
    "mlp_rankup_distill_embedding": Recipe(rankup=True, distill=True, rotation="embedding"),
    "linear_sup": Recipe(student="linear"),
    "linear_distill": Recipe(student="linear", distill=True),
    "tabm_sup": Recipe(student="tabm"),
    "tabm_distill": Recipe(student="tabm", distill=True),
    "tabm_distill_hidden": Recipe(student="tabm", distill=True, rotation="hidden"),
    "mlp_sup_weighted": Recipe(balanced=True),
    "mlp_distill_hidden_weighted": Recipe(distill=True, rotation="hidden", balanced=True),
}
PACKS = {
    "core": ("tabpfn", "mlp_sup", "mlp_distill", "mlp_distill_hidden", "mlp_distill_embedding",
             "mlp_rankup", "mlp_rankup_hidden", "mlp_rankup_distill",
             "mlp_rankup_distill_hidden", "mlp_rankup_distill_embedding"),
    "student": ("tabpfn", "mlp_sup", "mlp_distill", "mlp_distill_hidden",
                "linear_sup", "linear_distill", "tabm_sup", "tabm_distill", "tabm_distill_hidden"),
    "imbalance": ("tabpfn", "mlp_sup", "mlp_sup_weighted", "mlp_distill_hidden", "mlp_distill_hidden_weighted"),
    "all": tuple(RECIPES),
}
# (varian, kontrol) dengan split, seed, dan target teacher yang dipasangkan.
COMPARISONS = {
    "distillation_on_mlp": ("mlp_distill", "mlp_sup"),
    "angular_on_distillation": ("mlp_distill_hidden", "mlp_distill"),
    "rankup_with_angular": ("mlp_rankup_distill_hidden", "mlp_distill_hidden"),
    "rankup_without_angular": ("mlp_rankup_distill", "mlp_distill"),
    "angular_on_rankup": ("mlp_rankup_hidden", "mlp_rankup"),
    "angular_on_rankup_distill": ("mlp_rankup_distill_hidden", "mlp_rankup_distill"),
    "distillation_on_rankup": ("mlp_rankup_distill", "mlp_rankup"),
    "distillation_on_rankup_angular": ("mlp_rankup_distill_hidden", "mlp_rankup_hidden"),
    "rotation_site": ("mlp_distill_embedding", "mlp_distill_hidden"),
    "rotation_site_rankup": ("mlp_rankup_distill_embedding", "mlp_rankup_distill_hidden"),
    "linear_student": ("linear_distill", "mlp_distill"),
    "distillation_on_linear": ("linear_distill", "linear_sup"),
    "tabm_student": ("tabm_distill", "mlp_distill"),
    "tabm_student_angular": ("tabm_distill_hidden", "mlp_distill_hidden"),
    "distillation_on_tabm": ("tabm_distill", "tabm_sup"),
    "class_weights_supervised": ("mlp_sup_weighted", "mlp_sup"),
    "class_weights_distill": ("mlp_distill_hidden_weighted", "mlp_distill_hidden"),
}


class Student(nn.Module):
    def __init__(self, width, n_out, recipe, classification):
        super().__init__()
        self.tabm = None
        if recipe.student == "tabm":
            from tabm import TabM

            self.tabm = TabM.make(n_num_features=width, d_out=n_out, k=32, n_blocks=3, d_block=512)
        else:
            self.body = (nn.Identity() if recipe.student == "linear" else
                         nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Dropout(0.1),
                                       nn.Linear(256, 256), nn.ReLU()))
            hidden_width = width if recipe.student == "linear" else 256
            self.head = nn.Linear(hidden_width, n_out)
            self.arc = nn.Linear(hidden_width, 2) if recipe.rankup and not classification else None

    def forward(self, x, rotation=""):
        if rotation == "embedding":
            x = angular(x, *COSINE)
        if self.tabm is not None:
            if rotation != "hidden":
                return self.tabm(x), None
            hook = self.tabm.backbone.register_forward_hook(lambda _module, _inputs, h: angular(h, *COSINE))
            try:
                return self.tabm(x), None
            finally:
                hook.remove()

        h = self.body(x)
        if rotation == "hidden":
            h = angular(h, *COSINE)
        return self.head(h)[:, None, :], self.arc(h) if self.arc is not None else None


def pairwise_logits(arc):
    return arc[:, None, :] - arc[None, :, :]


def supervised_rank_loss(arc, targets):
    difference = targets[:, None] - targets[None, :]
    greater = (difference > 0).float() + 0.5 * (difference == 0).float()
    target_probs = torch.stack((1 - greater, greater), dim=-1)
    return F.cross_entropy(pairwise_logits(arc).reshape(-1, 2), target_probs.reshape(-1, 2))


def rankup_loss(weak_pred, weak_arc, strong_pred, strong_arc, classification):
    if classification:
        confidence, pseudo = weak_pred[:, 0].softmax(-1).max(-1)
        ce = F.cross_entropy(strong_pred[:, 0], pseudo, reduction="none")
    else:
        confidence, pseudo = pairwise_logits(weak_arc).softmax(-1).max(-1)
        ce = F.cross_entropy(pairwise_logits(strong_arc).reshape(-1, 2), pseudo.reshape(-1),
                             reduction="none").reshape_as(confidence)
    accepted = confidence >= CONFIDENCE
    return (ce * accepted).mean(), accepted.float().mean()


def train(recipe, base, task, levels, dataset, y_lab, y_val, seed, steps, device):
    classification = task == "classification"
    torch.manual_seed(seed)
    lab_rng = torch.Generator(device=device).manual_seed(seed)
    unl_rng = torch.Generator(device=device).manual_seed(seed + 1)
    xl, xu, xv, xt = (torch.as_tensor(base[f"e_{split}"], device=device)
                      for split in ("lab", "unl", "val", "test"))
    yl = torch.as_tensor(y_lab, device=device)
    tu = torch.as_tensor(base["t_unl"], device=device)
    n_out = tu.shape[-1] if classification else 1
    target_mean, target_sd = (0.0, 1.0) if classification else (float(y_lab.mean()), float(y_lab.std() + 1e-6))
    yl_scaled = yl if classification else (yl - target_mean) / target_sd
    tu = tu if classification else (tu - target_mean) / target_sd

    class_weights = None
    if recipe.balanced:
        counts = torch.bincount(yl, minlength=n_out)
        if len(counts) != n_out or (counts == 0).any():
            raise ValueError(f"{dataset}: subset berlabel harus mencakup semua kelas untuk weighted CE.")
        class_weights = len(yl) / (n_out * counts.float())

    model = Student(xl.shape[1], n_out, recipe, classification).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    @torch.no_grad()
    def predict(x):
        model.eval()
        result = []
        for batch in x.split(1024):
            output, _ = model(batch)
            result.append(output.softmax(-1).mean(1) if classification else
                          output[..., 0].mean(1) * target_sd + target_mean)
        model.train()
        return torch.cat(result).cpu().numpy()

    metric, sign = METRIC[dataset]
    best_score, best_step, bad_checks, best_state = -np.inf, 0, 0, None
    accept_total = torch.zeros((), device=device)
    best_accept = None
    for step in range(1, steps + 1):
        il = torch.randint(len(xl), (min(32, len(xl)),), device=device, generator=lab_rng)
        output, arc = model(xl[il])
        loss = (F.cross_entropy(output.transpose(1, 2), yl[il, None].expand(-1, output.shape[1]),
                                weight=class_weights) if classification else
                F.mse_loss(output[..., 0], yl_scaled[il, None].expand_as(output[..., 0])))
        if arc is not None:
            loss = loss + RANK_WEIGHT * supervised_rank_loss(arc, yl[il])

        if recipe.rankup or recipe.distill:
            iu = torch.randint(len(xu), (224,), device=device, generator=unl_rng)
            rows = xu[iu]
            strong, strong_arc = model(rows, recipe.rotation)
            if recipe.rankup:
                with torch.no_grad():
                    weak, weak_arc = model(rows)
                consistency, accept = rankup_loss(weak, weak_arc, strong, strong_arc, classification)
                loss = loss + UNLABELED_WEIGHT * consistency
                accept_total += accept
            if recipe.distill:
                kd = (-(tu[iu, None, :] * strong.log_softmax(-1)).sum(-1).mean() if classification else
                      F.mse_loss(strong[..., 0], tu[iu, None].expand_as(strong[..., 0])))
                loss = loss + DISTILL_WEIGHT * kd

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % 50 == 0 or step == steps:
            pred = predict(xv)
            if levels is None:
                score = scores(task, y_val, pred.argmax(1) if classification else pred)[metric]
            else:
                cutoffs = calibrate(y_val, pred, levels)
                calibrated = levels[np.searchsorted(cutoffs, pred, side="right")]
                score = cohen_kappa_score(y_val, calibrated, labels=levels, weights="quadratic")
            value = sign * score
            if np.isfinite(value) and value > best_score:
                best_score, best_step, bad_checks = value, step, 0
                best_state = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
                best_accept = float(accept_total.item() / step) if recipe.rankup else None
            else:
                bad_checks += 1
                if bad_checks >= 20:
                    break

    if best_state is None:
        raise RuntimeError(f"{dataset}: tidak ada checkpoint dengan skor validation finite.")
    model.load_state_dict(best_state)
    return predict(xv), predict(xt), {
        "best_step": best_step, "steps_run": step, "rankup_acceptance": best_accept,
        "class_weights": class_weights.cpu().tolist() if class_weights is not None else None,
    }


def run_group(args, dataset, percent, seed, result_path, done):
    key = group_key(dataset, percent, seed)
    task, splits, levels = read_data(args.data, dataset, percent)
    names = [name for name in args.names if task == "classification" or not RECIPES[name].balanced]
    folder = args.out / "prediksi" / key
    pending = [name for name in names if (key, name) not in done or not (folder / f"{name}.npz").is_file()]
    if not pending:
        return

    indices = choose_unlabeled(len(splits["train_unlabeled"][0]), args.max_unlabeled, seed)
    model = lambda: make_model(task, seed, args.weights, args.device)
    base = cached(args.out / "cache" / f"{key}.npz",
                  lambda: build_base(model, task, splits, indices, seed, args.chunk))
    y_lab = splits["train_labeled"][1]
    y_val, y_test = (splits[split][1] for split in ("validation", "test"))
    for name in pending:
        recipe = RECIPES[name]
        if recipe.student == "direct":
            pred_val, pred_test, info = base["t_val"], base["t_test"], {}
        else:
            pred_val, pred_test, info = train(recipe, base, task, levels, dataset, y_lab, y_val,
                                              seed, args.steps, args.device)
        scores, arrays = evaluate(task, levels, y_val, y_test, pred_val, pred_test)
        atomic_npz(folder / f"{name}.npz", arrays, compress=True)
        row = {"dataset": dataset, "label_percent": percent, "seed": seed, "name": name,
               "recipe": asdict(recipe), "n_labeled": len(y_lab), "n_unlabeled": len(indices),
               "tabpfn_version": TABPFN_VERSION, "weights": WEIGHT_NAME,
               **scores, **info}
        with result_path.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(row, allow_nan=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
        metric, _ = METRIC[dataset]
        print(f"{key} {name}: val {scores['validation'][metric]:.4f}", flush=True)


def summarize(out, seeds):
    groups = defaultdict(lambda: defaultdict(dict))
    for path in sorted(out.glob("results_gpu*.jsonl")):
        for row in read_jsonl(path):
            groups[row["dataset"], row["label_percent"]][row["name"]][row["seed"]] = row

    report = ["# TabPFN 3.5: distilasi dan RankUp", "",
              "Skor diurutkan menurut rerata validation. Test mengikuti metode yang sama.",
              "NHANES memakai QWK terkalibrasi; QWK mentah, Ordinal MAE, akurasi, dan Spearman ada di skor_per_run.csv.", ""]
    paired = []
    flat = []
    for (dataset, percent), methods in sorted(groups.items()):
        metric, sign = METRIC[dataset]
        complete = {}
        for name, runs in methods.items():
            for seed, row in sorted(runs.items()):
                flat.append({"dataset": dataset, "label_percent": percent, "name": name, "seed": seed,
                             **{f"{split}_{m}": value for split in ("validation", "test")
                                for m, value in row[split].items()},
                             "rankup_acceptance": row.get("rankup_acceptance"),
                             "best_step": row.get("best_step")})
            if set(seeds) <= runs.keys():
                complete[name] = runs
        report.extend([f"## {dataset} · {percent}% label · {metric}", "",
                       "| Metode | Seed | Validation ± SD | Test |", "|---|---:|---:|---:|"])
        stats = []
        for name, runs in complete.items():
            val = [runs[s]["validation"][metric] for s in seeds]
            test = mean(runs[s]["test"][metric] for s in seeds)
            stats.append((name, mean(val), stdev(val) if len(val) > 1 else None, test))
        for name, val, sd, test in sorted(stats, key=lambda row: -sign * row[1]):
            spread = f" ± {sd:.4f}" if sd is not None else ""
            report.append(f"| {name} | {len(seeds)} | {val:.4f}{spread} | {test:.4f} |")
        report.append("")
        for comparison, (variant, control) in COMPARISONS.items():
            if variant in complete and control in complete:
                for seed in seeds:
                    a, b = complete[variant][seed], complete[control][seed]
                    paired.append({"dataset": dataset, "label_percent": percent, "seed": seed,
                                   "comparison": comparison, "variant": variant, "control": control, "metric": metric,
                                   "delta_validation": sign * (a["validation"][metric] - b["validation"][metric]),
                                   "delta_test": sign * (a["test"][metric] - b["test"][metric])})
    (out / "ringkasan.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    for name, rows in (("skor_per_run", flat), ("selisih_berpasangan", paired)):
        if rows:
            columns = list(dict.fromkeys(key for row in rows for key in row))
            with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as sink:
                writer = csv.DictWriter(sink, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data")
    parser.add_argument("--weights", default=os.getenv("TABPFN_WEIGHTS"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pack", choices=tuple(PACKS), default="core")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--percents", default="1")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--max-unlabeled", type=int, default=5000)
    parser.add_argument("--chunk", type=int, default=2000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    seeds = parse_list(args.seeds, SEEDS)
    if args.summary:
        return summarize(args.out, seeds)
    if min(args.steps, args.chunk) < 1 or args.max_unlabeled < 0 or not 0 <= args.worker < args.workers:
        parser.error("Periksa steps, chunk, max-unlabeled, dan indeks worker.")
    if version("tabpfn") != TABPFN_VERSION:
        parser.error(f"Gunakan tabpfn=={TABPFN_VERSION}.")
    args.names = PACKS[args.pack]
    if any(RECIPES[name].student == "tabm" for name in args.names) and version("tabm") != TABM_VERSION:
        parser.error(f"Gunakan tabm=={TABM_VERSION}.")
    args.data = find_data(args.data)
    args.weights = weights(args.out, args.weights)
    args.out.mkdir(parents=True, exist_ok=True)
    datasets = ["pendigits"] if args.pack == "imbalance" else parse_list(args.datasets, DATASETS)
    groups = [(d, p, s) for d in datasets for p in parse_list(args.percents, PERCENTS) for s in seeds]
    result_path = args.out / f"results_gpu{args.worker}.jsonl"
    done = {(group_key(r["dataset"], r["label_percent"], r["seed"]), r["name"])
            for r in read_jsonl(result_path, repair_tail=True)}
    for dataset, percent, seed in partition(groups, args.workers)[args.worker]:
        run_group(args, dataset, percent, seed, result_path, done)


if __name__ == "__main__":
    main()
