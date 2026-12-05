"""Run episodic SSR-RCUS fine-tuning through TabPFN 3.5 query embeddings."""

import argparse
import gc
import json
from time import monotonic
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from tabpfn.architectures.interface import PerformanceOptions
from tabpfn.model_loading import load_model
from torch import nn

from stage8_common import angular
from tabpfn_konteks import (
    DATASETS, METRIC, atomic_npz, context_strata, digest, make_model, read_data, save_json, teacher, weights,
)
from tabpfn_ssr_rcus_heads import (
    ALPHA, CONFIDENCE, WEIGHT_L, WEIGHT_U, class_mixup, rank_logits, rank_mixup, rank_targets, selection_score,
)
from tabular_ssl_tandem import score_parts

SCOPES = ("frozen", "last2", "full")
METHODS = ("tabpfn", *(f"{scope}_{loss}" for scope, loss in product(SCOPES, ("supervised", "rcus"))),
           "full_rcus_labeled", "full_rcus_angular")
MASKS = (42, 101, 202, 303, 404)


class Student(nn.Module):
    def __init__(self, backbone, scope, task, n_out):
        super().__init__()
        self.backbone = backbone
        self.task = "multiclass" if task == "classification" else "regression"
        backbone.requires_grad_(scope == "full")
        backbone.heads.requires_grad_(False)
        other = "regression" if self.task == "multiclass" else "multiclass"
        backbone.col_y_encoder[other].requires_grad_(False)
        backbone.icl_y_encoder[other].requires_grad_(False)
        if scope == "last2":
            backbone.icl_blocks[-2:].requires_grad_(True)
            backbone.output_norm.requires_grad_(True)
        self.body = nn.Sequential(nn.LayerNorm(backbone.icl_emsize), nn.Linear(backbone.icl_emsize, 128),
                                  nn.GELU(), nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU())
        self.predictor = nn.Linear(64, n_out)
        self.arc = nn.Linear(64, 2) if self.task == "regression" else None
        self.train_options = PerformanceOptions(force_recompute_layer=scope == "full",
                                               use_chunkwise_inference=False)
        self.eval_options = PerformanceOptions(use_chunkwise_inference=False)

    def encode(self, xc, yc, xq):
        outputs = self.backbone(torch.cat((xc, xq)).unsqueeze(1), yc[:, None], self.task,
                                only_return_standard_out=False,
                                performance_options=self.train_options if self.training else self.eval_options)
        return self.body(outputs["test_embeddings"][:, 0].float())


def split_episode(y, cap, rng, classification):
    order = rng.permutation(len(y))
    q = min(16, len(y) // 3)
    if classification:
        first = np.unique(y[order], return_index=True)[1]
        mandatory = order[first]
        rest = order[~np.isin(order, mandatory)]
        context = np.concatenate((mandatory, rest[q:]))[:cap]
        return context, rest[:q]
    return order[q:q + cap], order[:q]


def class_context(y, cap, rng, classification):
    order = rng.permutation(len(y))
    if classification:
        first = np.unique(y[order], return_index=True)[1]
        mandatory = order[first]
        order = np.concatenate((mandatory, order[~np.isin(order, mandatory)]))
    return order[:cap]


def scaled_context(y, classification):
    if classification:
        return y.float(), 0.0, 1.0
    center = y.mean()
    scale = y.std(unbiased=False).clamp_min(1e-6)
    return (y - center) / scale, center, scale


def lam_beta(rng):
    draw = rng.beta(ALPHA, ALPHA)
    return max(draw, 1 - draw)


def train_variant(method, checkpoint, train, queries, y, yv, tune, dataset, task, levels, seed, args):
    scope, loss_name = method.split("_", 1)
    classification = task == "classification"
    n_out = int(y.max()) + 1 if classification else 1
    torch.manual_seed(seed)
    episode_rng, mix_rng = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    backbone, _, _, _ = load_model(path=checkpoint, estimator_type="classifier" if classification else "regressor")
    model = Student(backbone, scope, task, n_out).cuda()
    xl, xu = train
    targets = torch.as_tensor(y, device=xl.device)
    def device_idx(ids):
        return torch.as_tensor(ids, device=xl.device, dtype=torch.long)

    frozen = scope == "frozen"
    pretrained = {name: p for name, p in backbone.named_parameters() if p.requires_grad}
    if bool(pretrained) == frozen:
        raise RuntimeError(f"Konfigurasi parameter TabPFN tidak sesuai untuk {scope}.")
    head_params = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]
    groups = [{"params": head_params, "lr": 1e-3}]
    if pretrained:
        groups.append({"params": list(pretrained.values()), "lr": 1e-5 if scope == "full" else 2e-5})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4, foreach=False)
    do_mix = loss_name.startswith("rcus")
    ssl = loss_name in ("rcus", "rcus_angular")
    metric, sign = METRIC[dataset]
    eval_ids = device_idx(class_context(y, args.eval_context, np.random.default_rng(seed + 2), classification))
    eval_y, eval_center, eval_scale = scaled_context(targets[eval_ids], classification)
    eval_x = xl[eval_ids]

    @torch.no_grad()
    def predict(x):
        model.eval()
        result = []
        for xq in x.split(args.chunk):
            pred = model.predictor(model.encode(eval_x, eval_y, xq))
            result.append(pred.softmax(-1) if classification else pred[:, 0] * eval_scale + eval_center)
        out = torch.cat(result).cpu().numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError(f"Prediksi nonfinite: {dataset}/{method}")
        return out

    best_score, best_step, best, bad = -np.inf, 0, None, 0
    state_params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    update_proof = None
    history = []
    acceptance = torch.zeros((), device=xl.device)
    for step in range(1, args.steps + 1):
        model.train()
        ctx, labeled = split_episode(y, args.context, episode_rng, classification)
        unlabeled = episode_rng.choice(len(xu), size=min(24, len(xu)), replace=False)
        ic, iq = device_idx(ctx), device_idx(labeled)
        yc, center, scale = scaled_context(targets[ic], classification)
        yr = targets[iq]
        xq = torch.cat((xl[iq], xu[device_idx(unlabeled)])) if ssl else xl[iq]
        h = model.encode(xl[ic], yc, xq)
        hl, hu = h[:len(labeled)], h[len(labeled):]
        output = model.predictor(hl)
        loss = F.cross_entropy(output, yr) if classification else F.l1_loss(output[:, 0], (yr - center) / scale)
        if do_mix:
            lam = lam_beta(mix_rng)
            mix_l = (class_mixup(model.predictor, hl, yr, n_out, lam) if classification else
                     rank_mixup(model.arc, hl, rank_targets(yr), lam))
            loss = loss + WEIGHT_L * mix_l
        if ssl:
            with torch.no_grad():
                logits = model.predictor(hu) if classification else rank_logits(model.arc(hu))
                conf, pseudo = logits.softmax(-1).max(-1)
                keep = conf >= CONFIDENCE
                acceptance += keep.float().mean()
            strong = angular(hu, 0.3, 0.5) if loss_name == "rcus_angular" else hu
            lam = lam_beta(mix_rng)
            mix_u = (class_mixup(model.predictor, strong, pseudo, n_out, lam, keep) if classification else
                     rank_mixup(model.arc, strong, pseudo, lam, keep))
            loss = loss + WEIGHT_U * mix_u

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(list(state_params.values()), 1.0, error_if_nonfinite=True)
        if step == 1 and pretrained:
            candidate = next(((name, p) for name, p in pretrained.items()
                              if p.grad is not None and torch.count_nonzero(p.grad).item() > 0), None)
            if candidate is None:
                raise RuntimeError(f"Loss tidak mencapai backbone {method}.")
            name, param = candidate
            before = param.detach().clone()
        optimizer.step()
        if step == 1 and pretrained:
            delta = (param.detach() - before).abs().max().item()
            if delta == 0:
                raise RuntimeError(f"Bobot TabPFN tidak berubah: {method}/{name}")
            update_proof = {"parameter": name, "max_abs_change_first_step": delta}
            del before

        if step == 1 or step % args.val_every == 0 or step == args.steps:
            value = selection_score(task, levels, yv[tune], predict(queries[0][tune]), metric)
            if not np.isfinite(value):
                raise FloatingPointError(f"Skor selection nonfinite: {dataset}/{method}")
            history.append({"step": step, "selection_score": value, "loss": loss.item(),
                            "acceptance": float(acceptance / step) if ssl else None})
            if sign * value > best_score:
                best_score, best_step, bad = sign * value, step, 0
                best = {name: p.detach().cpu().clone() for name, p in state_params.items()}
            else:
                bad += 1
                if bad >= 3:
                    break
    with torch.no_grad():
        for name, p in state_params.items():
            p.copy_(best[name])
    return tuple(predict(x) for x in queries), {
        "best_step": best_step, "history": history, "backbone_trainable": sum(p.numel() for p in pretrained.values()),
        "head_trainable": sum(p.numel() for p in head_params), "first_backbone_update": update_proof,
        "eval_context_rows": eval_ids.cpu().tolist(),
    }


def report(out, rows):
    df = pd.DataFrame(rows)
    df.to_csv(out / "scores.csv", index=False)
    lines = ["# SSR-RCUS · Fine-tuning TabPFN 3.5", "", "Δ positif berarti skor membaik.", "",
             "| Dataset | Label | Metode | Subset | Validation audit | Test | Δ test vs TabPFN |",
             "|---|---:|---|---:|---:|---:|---:|"]
    comparisons = []
    for (dataset, percent), group in df.groupby(["dataset", "percent"], sort=False):
        metric, sign = METRIC[dataset]
        scores = group.pivot(index="mask", columns="method", values=["validation_audit", "test"])
        for method in METHODS:
            if ("test", method) not in scores:
                continue
            test = scores["test", method]
            audit = scores["validation_audit", method]
            delta = (sign * (test - scores["test", "tabpfn"])).dropna()
            lines.append(f"| {dataset} · {metric} | {percent}% | {method} | {test.count()} | "
                         f"{audit.mean():.4f} | {test.mean():.4f} | {delta.mean():+.4f} |")
            refs = ["tabpfn"]
            if method.endswith("_rcus"):
                scope = method.split("_")[0]
                refs.append(f"{scope}_supervised")
                if scope != "frozen":
                    refs.append("frozen_rcus")
                if scope == "full":
                    refs.append("full_rcus_labeled")
            if method == "full_rcus_angular":
                refs.append("full_rcus")
            for ref, split in product(refs, ("validation_audit", "test")):
                if (split, ref) in scores:
                    diff = (sign * (scores[split, method] - scores[split, ref])).dropna()
                    comparisons.extend({"dataset": dataset, "percent": percent, "mask": mask,
                                        "method": method, "control": ref, "split": split, "improvement": value}
                                       for mask, value in diff.items())
    pd.DataFrame(comparisons).to_csv(out / "paired_deltas.csv", index=False)
    (out / "ringkasan.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--weights", default="")
    parser.add_argument("--percents", nargs="+", type=int, choices=(1, 10, 30), required=True)
    parser.add_argument("--masks", nargs="+", type=int, choices=MASKS, required=True)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--val-every", type=int, default=25)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--eval-context", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=96)
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.val_every, args.chunk) < 1:
        parser.error("Butuh GPU dan steps/val-every/chunk positif.")
    if min(args.context, args.eval_context) < 10:
        parser.error("Context harus cukup untuk mencakup 10 kelas Pen Digits.")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = weights(Path("/tmp/tabpfn_rcus_ft_weights"), args.weights)
    config = {k: v for k, v in vars(args).items() if k not in ("data", "out", "weights")}
    config["weight_sha256"] = digest(checkpoint)
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("Konfigurasi berbeda dari run terdahulu.")
    save_json(config_path, config)
    masks = json.loads(Path(__file__).with_name("label_masks_ssl.json").read_text())
    rows = []
    for dataset in DATASETS:
        for file, check in masks[dataset]["split_sha256"].items():
            if digest(args.data / "label_01" / dataset / file) != check:
                raise ValueError(f"Checksum berbeda: {dataset}/{file}")
        task, splits, levels = read_data(args.data, dataset, 1)
        pool = np.concatenate((splits["train_labeled"][0], splits["train_unlabeled"][0]))
        xv, yv = splits["validation"]
        xt, yt = splits["test"]
        tune, audit = train_test_split(np.arange(len(yv)), test_size=0.5, random_state=20261201,
                                      stratify=context_strata(yv, task))
        queries = tuple(torch.from_numpy(x).cuda() for x in (xv, xt))
        for percent, seed in product(args.percents, args.masks):
            mask = masks[dataset]["masks"][str(percent)][str(seed)]
            ids = np.asarray(mask["rows"])
            y = np.asarray(mask["y"], dtype=np.int64 if task == "classification" else np.float32)
            xl, xu = pool[ids], pool[np.setdiff1d(np.arange(len(pool)), ids)]
            train = tuple(torch.from_numpy(x).cuda() for x in (xl, xu))
            group = args.out / f"{dataset}_{percent:02d}_mask{seed}"
            group.mkdir(exist_ok=True)
            for method in METHODS:
                done = group / f"{method}.json"
                if not done.exists():
                    print(f"{dataset} · {percent}% · {seed} · {method}", flush=True)
                    start = monotonic()
                    torch.cuda.reset_peak_memory_stats()
                    if method == "tabpfn":
                        direct = make_model(task, 42, checkpoint, "cuda").fit(xl, y)
                        pred = tuple(teacher(direct, x, task, args.chunk) for x in (xv, xt))
                        metadata = {"backbone_trainable": 0, "first_backbone_update": None}
                        del direct
                    else:
                        pred, metadata = train_variant(method, checkpoint, train, queries, y, yv,
                                                       tune, dataset, task, levels, seed, args)
                    metadata.update(seconds=monotonic() - start, peak_cuda_bytes=torch.cuda.max_memory_allocated())
                    result, cutoffs = score_parts(task, levels, yv, yt, tune, audit, pred)
                    saved = {"pred_validation": pred[0], "pred_test": pred[1], "y_validation": yv, "y_test": yt,
                             "selection_rows": tune, "audit_rows": audit}
                    if cutoffs is not None:
                        saved.update(levels=levels, cutoffs=cutoffs)
                    atomic_npz(group / f"{method}.npz", saved, compress=True)
                    save_json(done, {"metrics": result, "training": metadata})
                    gc.collect()
                    torch.cuda.empty_cache()

                saved = json.loads(done.read_text())
                metric = METRIC[dataset][0]
                rows.append({"dataset": dataset, "percent": percent, "mask": seed, "method": method,
                             **{part: result[metric] for part, result in saved["metrics"].items()}})
                report(args.out, rows)


if __name__ == "__main__":
    main()
