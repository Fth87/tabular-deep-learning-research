"""Train and compare SSR-RCUS heads on frozen TabPFN 3.5 embeddings."""

import argparse
import json
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch import nn

from stage8_common import angular
from tabpfn_konteks import (
    DATASETS, METRIC, atomic_npz, build_base, context_strata, digest, make_model, read_data, save_json, weights,
)
from tabular_ssl_tandem import score_parts

HEADS = ("mlp", "ft_transformer", "tabm")
LOSSES = ("supervised", "rankup", "rcus_labeled", "rcus", "rcus_angular")
METHODS = ("tabpfn", "linear_supervised", *(f"{head}_{loss}" for head, loss in product(HEADS, LOSSES)),
           "blend_selection")
MASKS = (42, 101, 202, 303, 404)
CONFIDENCE, ALPHA = 0.95, 0.5
WEIGHT_L, WEIGHT_U = 0.2, 1.0


class Features(nn.Module):
    def __init__(self, head, n_features, n_embedding, n_out, rank):
        super().__init__()
        width = 64
        n_input = n_features + n_embedding
        self.head = head
        self.n_features = n_features
        if head == "ft_transformer":
            self.feature_weight = nn.Parameter(torch.empty(n_features, width))
            self.feature_bias = nn.Parameter(torch.empty(n_features, width))
            nn.init.normal_(self.feature_weight, std=0.02)
            nn.init.normal_(self.feature_bias, std=0.02)
            self.tabpfn_token = nn.Linear(n_embedding, width)
            block = nn.TransformerEncoderLayer(width, 4, 2 * width, 0.1, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(block, 2, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        elif head == "tabm":
            from tabm import TabM

            self.body = TabM.make(n_num_features=n_input, d_out=width, k=8, n_blocks=2, d_block=128)
        elif head == "mlp":
            self.body = nn.Sequential(nn.Linear(n_input, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.1),
                                      nn.Linear(128, width), nn.LayerNorm(width), nn.GELU())
        else:
            self.body = nn.Identity()
            width = n_input
        self.predictor = nn.Linear(width, n_out)
        self.arc = nn.Linear(width, 2) if rank else None

    def forward(self, x):
        if self.head == "ft_transformer":
            raw, embedding = x.split((self.n_features, x.shape[1] - self.n_features), dim=1)
            feature_tokens = raw.unsqueeze(-1) * self.feature_weight + self.feature_bias
            tokens = torch.cat((self.tabpfn_token(embedding).unsqueeze(1), feature_tokens), dim=1)
            return self.body(tokens)[:, 0]
        h = self.body(x)
        return h.mean(dim=1) if self.head == "tabm" else h


def rank_logits(arc):
    return arc[None, :, :] - arc[:, None, :]


def rank_targets(y):
    first = (1 + (y[None, :] - y[:, None]).sign()) / 2
    return torch.stack((first, 1 - first), dim=-1)


def masked_ce(logits, targets, mask=None):
    if targets.ndim == logits.ndim:
        targets = targets.flatten(0, -2)
    else:
        targets = targets.flatten()
    losses = F.cross_entropy(logits.flatten(0, -2), targets, reduction="none")
    return losses.mean() if mask is None else (losses * mask.flatten()).mean()


def rank_mixup(arc, h, targets, lam, mask=None):
    mixed = arc(lam * h[None, :, :] + (1 - lam) * h[:, None, :])
    original = arc(h)
    from_mix = original[None, :, :] - mixed
    to_mix = mixed - original[:, None, :]
    return masked_ce(from_mix, targets, mask) + masked_ce(to_mix, targets, mask)


def class_mixup(predictor, h, y, n_classes, lam, mask=None):
    hot = F.one_hot(y, n_classes).float()
    mixed = lam * h[None, :, :] + (1 - lam) * h[:, None, :]
    target = lam * hot[None, :, :] + (1 - lam) * hot[:, None, :]
    pairs = None if mask is None else mask[:, None] & mask[None, :]
    return masked_ce(predictor(mixed), target, pairs)


def train_head(head, recipe, data, y, yv, tune, levels, task, dataset, n_features, seed, steps):
    classification = task == "classification"
    rank = not classification and recipe != "supervised"
    mix = recipe.startswith("rcus")
    use_unlabeled = recipe in ("rankup", "rcus", "rcus_angular")
    xl, xu, xv, xt = data
    n_out = int(y.max()) + 1 if classification else 1
    center, scale = (0.0, 1.0) if classification else (float(y.mean()), max(float(y.std()), 1e-6))
    yl = torch.as_tensor(y if classification else (y - center) / scale, device=xl.device)
    torch.manual_seed(seed)
    generator = torch.Generator(device=xl.device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Features(head, n_features, xl.shape[1] - n_features, n_out, rank).to(xl.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    metric, sign = METRIC[dataset]

    @torch.no_grad()
    def predict(x):
        model.eval()
        values = torch.cat([model.predictor(model(batch)) for batch in x.split(128)])
        values = values.softmax(dim=1) if classification else values[:, 0] * scale + center
        return values.cpu().numpy()

    best_value, best_state, best_step, bad = -np.inf, None, 0, 0
    history = []
    accepted = torch.zeros((), device=xl.device)
    for step in range(1, steps + 1):
        model.train()
        i = torch.randint(len(xl), (min(32, len(xl)),), generator=generator, device=xl.device)
        hi, yi = model(xl[i]), yl[i]
        output = model.predictor(hi)
        loss = F.cross_entropy(output, yi) if classification else F.l1_loss(output[:, 0], yi)
        if mix:
            lam_l, lam_u = rng.beta(ALPHA, ALPHA, size=2)
            lam_l, lam_u = max(lam_l, 1 - lam_l), max(lam_u, 1 - lam_u)
            labeled_mix = (class_mixup(model.predictor, hi, yi, n_out, lam_l) if classification else
                           rank_mixup(model.arc, hi, rank_targets(yi), lam_l))
            loss += WEIGHT_L * labeled_mix
        if use_unlabeled:
            j = torch.randint(len(xu), (min(64, len(xu)),), generator=generator, device=xl.device)
            with torch.no_grad():
                model.eval()
                weak = model(xu[j])
                logits = model.predictor(weak) if classification else rank_logits(model.arc(weak))
                conf, pseudo = logits.softmax(-1).max(-1)
                keep = conf >= CONFIDENCE
                accepted += keep.float().mean()
            model.train()
            strong = model(xu[j])
            if recipe == "rcus_angular":
                strong = angular(strong, 0.3, 0.5)
            if mix:
                if classification:
                    loss += WEIGHT_U * class_mixup(model.predictor, strong, pseudo, n_out, lam_u, keep)
                else:
                    loss += WEIGHT_U * rank_mixup(model.arc, strong, pseudo, lam_u, keep)
            elif classification:
                loss += WEIGHT_L * masked_ce(model.predictor(strong), pseudo, keep)
            else:
                loss += WEIGHT_L * masked_ce(rank_logits(model.arc(hi)), rank_targets(yi))
                loss += WEIGHT_U * masked_ce(rank_logits(model.arc(strong)), pseudo, keep)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

        if step == 1 or step % 50 == 0 or step == steps:
            pv = predict(xv[tune])
            value = selection_score(task, levels, yv[tune], pv, metric)
            history.append({"step": step, "selection_score": value,
                            "accepted": float(accepted / step) if use_unlabeled else None})
            if sign * value > best_value:
                best_value, best_state, best_step, bad = sign * value, deepcopy(model.state_dict()), step, 0
            else:
                bad += 1
                if bad >= 7:
                    break
    if best_state is None:
        raise ValueError(f"Skor validation-selection tidak valid: {dataset}/{head}/{recipe}")
    model.load_state_dict(best_state)
    return (predict(xv), predict(xt)), {"step": best_step, "parameters": sum(p.numel() for p in model.parameters()),
                                       "history": history}


def selection_score(task, levels, y, pred, metric):
    from sklearn.metrics import cohen_kappa_score
    from stage8_common import scores
    from tabpfn_konteks import calibrate

    if levels is not None:
        cutoff = calibrate(y, pred, levels)
        return float(cohen_kappa_score(y, levels[np.searchsorted(cutoff, pred, side="right")],
                                      labels=levels, weights="quadratic"))
    return scores(task, y, pred.argmax(1) if task == "classification" else pred)[metric]


def feature_data(base, raw, device):
    features = tuple(np.concatenate((x, base[f"e_{split}"]), axis=1)
                     for x, split in zip(raw, ("lab", "unl", "val", "test"), strict=True))
    mean, scale = features[0].mean(0), features[0].std(0)
    scale = np.where(scale >= 1e-5, scale, 1.0)
    return tuple(torch.as_tensor(np.clip((x - mean) / scale, -10, 10), device=device) for x in features)


def choose_blend(predictions, task, levels, y, tune, dataset):
    baseline = predictions["tabpfn"]
    metric, sign = METRIC[dataset]
    def value(p):
        return sign * selection_score(task, levels, y[tune], p[tune], metric)
    name = max((name for name in predictions if name != "tabpfn"), key=lambda n: value(predictions[n][0]))
    head = predictions[name]
    alpha = max((0.0, 0.25, 0.5, 0.75, 1.0), key=lambda a: value((1 - a) * baseline[0] + a * head[0]))
    return tuple((1 - alpha) * a + alpha * b for a, b in zip(baseline, head, strict=True)), {
        "head": name, "head_weight": alpha}


def report(out, rows):
    table = pd.DataFrame(rows)
    table.to_csv(out / "scores.csv", index=False)
    lines = ["# SSR-RCUS dengan TabPFN 3.5", "", "Δ positif berarti membaik. Menang dihitung per subset label.", "",
             "| Dataset | Label | Metode | Val audit | Test | Δ test vs TabPFN | Menang |",
             "|---|---:|---|---:|---:|---:|---:|"]
    pairs = []
    for (dataset, pct), group in table.groupby(["dataset", "percent"], sort=False):
        metric, sign = METRIC[dataset]
        cells = group.pivot(index="mask", columns="method", values=["validation_audit", "test"])
        for name in METHODS:
            delta = sign * (cells["test", name] - cells["test", "tabpfn"])
            lines.append(f"| {dataset} · {metric} | {pct}% | {name} | "
                         f"{cells['validation_audit', name].mean():.4f} | {cells['test', name].mean():.4f} | "
                         f"{delta.mean():+.4f} | {int((delta > 1e-8).sum())}/{len(delta)} |")
            refs = ["tabpfn"]
            for head in HEADS:
                if name in (f"{head}_rankup", f"{head}_rcus_labeled", f"{head}_rcus", f"{head}_rcus_angular"):
                    refs.append(f"{head}_supervised")
                if name == f"{head}_rcus":
                    refs.extend((f"{head}_rankup", f"{head}_rcus_labeled"))
                if name == f"{head}_rcus_angular":
                    refs.append(f"{head}_rcus")
            for ref, split in product(refs, ("validation_audit", "test")):
                differences = sign * (cells[split, name] - cells[split, ref])
                pairs.extend({"dataset": dataset, "percent": pct, "mask": mask, "method": name,
                              "control": ref, "split": split, "improvement": v} for mask, v in differences.items())
    pd.DataFrame(pairs).to_csv(out / "paired_deltas.csv", index=False)
    (out / "ringkasan.md").write_text("\n".join(lines) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--weights", default="")
    cli.add_argument("--percents", nargs="+", type=int, choices=(1, 10, 30), required=True)
    cli.add_argument("--masks", nargs="+", type=int, choices=MASKS, required=True)
    cli.add_argument("--steps", type=int, required=True)
    cli.add_argument("--chunk", type=int, default=256)
    args = cli.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.chunk) < 1:
        cli.error("GPU dan konfigurasi steps/chunk positif diperlukan.")
    torch.set_num_threads(2)
    device = "cuda"
    args.out.mkdir(parents=True, exist_ok=True)
    model_path = weights(Path("/tmp/ssr_rcus_tabpfn_weights"), args.weights)
    config = {"weights_sha256": digest(model_path), "masks": args.masks, "percents": args.percents,
              "steps": args.steps, "chunk": args.chunk, "methods": list(METHODS), "device": torch.cuda.get_device_name()}
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Konfigurasi berbeda dari run yang tersimpan.")
    save_json(config_path, config)
    masks = json.loads(Path(__file__).with_name("label_masks_ssl.json").read_text())
    rows = []
    for dataset in DATASETS:
        for name, check in masks[dataset]["split_sha256"].items():
            if digest(args.data / "label_01" / dataset / name) != check:
                raise ValueError(f"Split berbeda dari arsip untuk {dataset}/{name}")
        task, splits, levels = read_data(args.data, dataset, 1)
        pool = np.concatenate((splits["train_labeled"][0], splits["train_unlabeled"][0]))
        xv, yv = splits["validation"]
        xt, yt = splits["test"]
        tune, audit = train_test_split(np.arange(len(yv)), test_size=0.5, random_state=20261201,
                                      stratify=context_strata(yv, task))
        for pct, seed in product(args.percents, args.masks):
            group = args.out / f"{dataset}_{pct:02d}_mask{seed}"
            group.mkdir(exist_ok=True)
            done = group / "results.json"
            if not done.exists():
                print(f"{dataset} · {pct}% · subset {seed}", flush=True)
                mask = masks[dataset]["masks"][str(pct)][str(seed)]
                ids = np.asarray(mask["rows"])
                y = np.asarray(mask["y"], dtype=np.int64 if task == "classification" else np.float32)
                xu = pool[np.setdiff1d(np.arange(len(pool)), ids)]
                data = {**splits, "train_labeled": (pool[ids], y), "train_unlabeled": (xu, None)}
                base = build_base(lambda: make_model(task, 42, model_path, device), task, data,
                                  np.arange(len(xu)), seed, args.chunk, unlabeled_teacher=False)
                embeddings = feature_data(base, (pool[ids], xu, xv, xt), device)
                predictions = {"tabpfn": (base["t_val"], base["t_test"])}
                metadata = {}
                for head, recipe in (("linear", "supervised"), *product(HEADS, LOSSES)):
                    name = f"{head}_{recipe}"
                    print(f"  {name}", flush=True)
                    predictions[name], metadata[name] = train_head(
                        head, recipe, embeddings, y, yv, tune, levels, task, dataset, pool.shape[1], seed, args.steps)
                predictions["blend_selection"], metadata["blend_selection"] = choose_blend(
                    predictions, task, levels, yv, tune, dataset)
                records = {}
                arrays = {"y_validation": yv, "y_test": yt, "selection_rows": tune, "audit_rows": audit}
                for name, pred in predictions.items():
                    records[name], cutoffs = score_parts(task, levels, yv, yt, tune, audit, pred)
                    arrays[f"{name}_validation"], arrays[f"{name}_test"] = pred
                    if cutoffs is not None:
                        arrays[f"{name}_cutoffs"] = cutoffs
                if levels is not None:
                    arrays["levels"] = levels
                atomic_npz(group / "predictions.npz", arrays, compress=True)
                save_json(done, {"n_labeled": len(y), "n_unlabeled": len(xu), "metrics": records, "training": metadata})
            result = json.loads(done.read_text())["metrics"]
            metric = METRIC[dataset][0]
            for name in METHODS:
                rows.append({"dataset": dataset, "percent": pct, "mask": seed, "method": name,
                             **{part: values[metric] for part, values in result[name].items()}})
            report(args.out, rows)


if __name__ == "__main__":
    main()
