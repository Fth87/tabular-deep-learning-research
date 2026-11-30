"""Train a residual SSL adapter inside the TabPFN 3.5 prediction path."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, recall_score
from torch import nn
from torch.nn import functional as F

from stage8_common import scores
from tabpfn_konteks import (
    DATASETS, METRIC, PERCENTS, SEEDS, TABPFN_VERSION, atomic_npz, calibrate,
    chunked, digest, evaluate, find_data, folds, group_key, make_model,
    parse_list, partition, read_data, save_json, split_files, teacher, weights,
)

METHODS = ("tabpfn", "adapter_local", "adapter_random", "adapter_neighbors", "adapter_ssl")
PAIRS = (
    ("adapter_ssl", "tabpfn"),
    ("adapter_ssl", "adapter_neighbors"),
    ("adapter_neighbors", "adapter_random"),
    ("adapter_neighbors", "adapter_local"),
)


class NeighborAdapter(nn.Module):
    def __init__(self, dim, bottleneck=32):
        super().__init__()
        self.query = nn.Linear(dim, bottleneck, bias=False)
        self.key = nn.Linear(dim, bottleneck, bias=False)
        self.value = nn.Linear(dim, bottleneck)
        self.output = nn.Linear(bottleneck, dim, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.output.weight)

    def forward(self, query, neighbors, drop=False, generator=None):
        q = F.layer_norm(query.float(), (query.shape[-1],))
        n = F.layer_norm(neighbors.float(), (neighbors.shape[-1],))
        attention = (self.query(q).unsqueeze(-2) * self.key(n)).sum(-1)
        attention = attention / self.query.out_features**0.5
        if drop:
            mask = torch.rand(attention.shape, device=query.device, generator=generator) < 0.35
            mask[..., 0] = False
            attention = attention.masked_fill(mask, -torch.inf)
        value = (attention.softmax(-1).unsqueeze(-1) * self.value(n)).sum(-2)
        residual = self.gate.sigmoid() * self.output(F.gelu(value))
        return (query.float() + residual).to(query.dtype)


def retrieve(query, bank, method, k):
    if method == "adapter_local":
        return query.unsqueeze(-2)
    if method == "adapter_random":
        # The bank was shuffled once. Each query receives the same random reference set.
        return bank[:, None, :k, :].expand(-1, query.shape[1], -1, -1)
    similarities = F.normalize(query.float(), dim=-1) @ F.normalize(bank.float(), dim=-1).mT
    indices = similarities.topk(k, dim=-1).indices
    return bank[torch.arange(len(bank), device=bank.device)[:, None, None], indices]


def native_head(estimator):
    caches = estimator.executor_.model_caches
    if len(caches) != 1 or type(caches[0].get_any()).__name__ != "TabPFNV3p5":
        raise RuntimeError("Adapter ini membutuhkan satu checkpoint TabPFN 3.5.")
    return caches[0].get_any().heads


@dataclass
class Episode:
    bank: torch.Tensor
    query: torch.Tensor
    keys: torch.Tensor | None
    support: torch.Tensor
    kwargs: dict
    targets: torch.Tensor
    permutation: torch.Tensor | None

    def decode(self, head, query):
        logits = head(self.keys, query, self.support, **self.kwargs)[:, 0, :].float()
        return logits if self.permutation is None else logits.index_select(-1, self.permutation)


def make_episodes(task, x, y, bank, unlabeled, seed, checkpoint, device):
    head = bardist = None
    episodes = []
    task_type = "multiclass" if task == "classification" else "regression"
    for fold, (context, query) in enumerate(folds(x, y, task, seed), 1):
        estimator = make_model(task, seed + fold - 1, checkpoint, device)
        estimator.set_params(n_estimators=1, auto_scale_n_estimators=False,
                             fit_mode="fit_preprocessors", enable_torch_compile=False)
        estimator.fit(x[context], y[context])
        head = native_head(estimator).eval().requires_grad_(False)
        captured = []
        handle = head.register_forward_pre_hook(
            lambda _module, args, kwargs: captured.append((args, kwargs)), with_kwargs=True
        )
        rows = np.concatenate((bank, x[query], unlabeled))
        try:
            [(output, config)] = estimator.executor_.iter_outputs(
                rows, autocast=estimator.use_autocast_, task_type=task_type
            )
        finally:
            handle.remove()
        [(args, kwargs)] = captured
        keys, representation, support = args
        if representation.shape[:2] != (1, len(rows)):
            raise RuntimeError(f"Unexpected decoder input {representation.shape} for {len(rows)} rows.")
        dtype = next(head.parameters()).dtype
        # Cloning outside inference_mode makes the tensors usable by autograd.
        representation = representation.detach().to(dtype=dtype).clone()
        keys = None if keys is None else keys.detach().to(dtype=dtype).clone()
        support = support.detach().clone()
        permutation = None
        if task == "classification":
            order = config.class_permutation
            original_order = np.arange(estimator.n_classes_)
            if order is not None:
                original_order[:len(order)] = order
            permutation = torch.as_tensor(original_order, device=device, dtype=torch.long)
            targets = torch.as_tensor(y[query], device=device, dtype=torch.long)
        else:
            normalized = config.target_transform.transform(y[query].reshape(-1, 1)).ravel()
            targets = torch.as_tensor(normalized, device=device, dtype=torch.float32)
            if config.flip_target:
                targets = -targets
            bardist = deepcopy(estimator.znorm_space_bardist_).to(device)
        episodes.append(Episode(representation[:, :len(bank)], representation[:, len(bank):],
                                keys, support, kwargs, targets, permutation))
        del estimator, output, captured
    return episodes, head, bardist


def predict(estimator, task, x, bank, adapter, method, k, chunk):
    if adapter is None or method == "adapter_local":
        prefix = 0
    else:
        prefix = len(bank)
    if adapter is None:
        return teacher(estimator, x, task, chunk)
    infer = estimator.predict_proba if task == "classification" else estimator.predict

    def run(rows):
        hook_called = False

        def adapt(_module, args):
            nonlocal hook_called
            hook_called = True
            keys, emb, support = args
            if emb.ndim != 3 or emb.shape[1] != prefix + len(rows):
                raise RuntimeError(f"Unexpected decoder input {emb.shape}.")
            query = emb[:, prefix:]
            with torch.autocast(device_type=emb.device.type, enabled=False):
                updated = adapter(query, retrieve(query, emb[:, :prefix], method, k))
            return keys, torch.cat((emb[:, :prefix], updated), dim=1), support

        handle = native_head(estimator).register_forward_pre_hook(adapt)
        try:
            prediction = infer(np.concatenate((bank, rows)) if prefix else rows)[prefix:]
        finally:
            handle.remove()
        if not hook_called:
            raise RuntimeError("The active TabPFN decoder did not execute the adapter.")
        return prediction

    return chunked(run, x, chunk).astype(np.float32)


def validation_score(dataset, task, levels, y, pred):
    metric, direction = METRIC[dataset]
    if levels is not None:
        labels = levels[np.searchsorted(calibrate(y, pred, levels), pred, side="right")]
        return cohen_kappa_score(y, labels, labels=levels, weights="quadratic")
    prediction = pred.argmax(axis=1) if task == "classification" else pred
    return direction * scores(task, y, prediction, levels)[metric]


def train(method, episodes, head, bardist, seed, args):
    torch.manual_seed(seed)
    labeled_rng = torch.Generator(device=args.device).manual_seed(seed)
    unlabeled_rng = torch.Generator(device=args.device).manual_seed(seed + 1)
    adapter = NeighborAdapter(episodes[0].query.shape[-1]).to(args.device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=7e-4, weight_decay=0.01)
    period = max(1, args.steps // 2)
    snapshots = {period, args.steps} if args.steps >= 30 else {args.steps}

    for step in range(1, args.steps + 1):
        episode = episodes[(step - 1) % len(episodes)]
        n = len(episode.targets)
        il = torch.randperm(n, device=args.device, generator=labeled_rng)[:32]
        sup = episode.query[:, il]
        if method == "adapter_ssl":
            nu = episode.query.shape[1] - n
            iu = torch.randperm(nu, device=args.device, generator=unlabeled_rng)[:48] + n
            sup = torch.cat((sup, episode.query[:, iu]), dim=1)
        neighbors = retrieve(sup, episode.bank, method, args.neighbors)
        logits = episode.decode(head, adapter(sup, neighbors))
        labels = episode.targets[il]
        supervised = (F.cross_entropy(logits[:len(il)], labels) if bardist is None
                      else bardist(logits[:len(il)], labels).mean())
        with torch.no_grad():
            base_logits = episode.decode(head, sup[:, :len(il)])
        anchor = F.kl_div(logits[:len(il)].log_softmax(-1), base_logits.softmax(-1),
                          reduction="batchmean")
        loss = supervised + 0.05 * anchor
        consistency = loss.new_zeros(())
        if method == "adapter_ssl":
            dropped = adapter(sup[:, len(il):], neighbors[:, len(il):], drop=True, generator=unlabeled_rng)
            student = episode.decode(head, dropped)
            consistency = F.kl_div(student.log_softmax(-1), logits[len(il):].detach().softmax(-1),
                                   reduction="batchmean")
            loss = loss + 0.5 * min(1, step / max(1, args.steps // 4)) * consistency
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in snapshots:
            yield step, adapter, {"supervised": supervised.item(), "anchor": anchor.item(),
                                  "consistency": consistency.item()}


def run_group(args, root, checkpoint, dataset, percent, seed):
    key = group_key(dataset, percent, seed)
    folder = args.out / key
    folder.mkdir(exist_ok=True)
    results = folder / "results.json"
    if results.exists():
        print(f"resume {key}", flush=True)
        return
    print(f"start {key}", flush=True)
    task, splits, levels = read_data(root, dataset, percent)
    x, y = splits["train_labeled"]
    xu, _ = splits["train_unlabeled"]
    xv, yv = splits["validation"]
    reserved = min(args.unlabeled_queries, len(xu) - args.bank)
    if reserved < 1:
        raise ValueError(f"Need more than {args.bank} unlabeled rows for {key}.")
    ids = np.random.default_rng(seed).permutation(len(xu))
    bank = xu[ids[:args.bank]]
    unlabeled = xu[ids[args.bank:args.bank + reserved]]
    episodes, head, bardist = make_episodes(task, x, y, bank, unlabeled, seed, checkpoint, args.device)
    estimator = make_model(task, seed, checkpoint, args.device).fit(x, y)
    if task == "classification" and not np.array_equal(estimator.classes_, np.arange(len(estimator.classes_))):
        raise RuntimeError("Expected contiguous original class IDs.")
    predict_args = (args.neighbors, args.chunk)
    baseline_check = teacher(estimator, xv[:16], task, args.chunk)
    empty = NeighborAdapter(episodes[0].query.shape[-1]).to(args.device).eval()
    identity = predict(estimator, task, xv[:16], bank, empty, "adapter_neighbors", *predict_args)
    tolerance = 0.002 if task == "classification" else 0.01
    delta = float(np.max(np.abs(baseline_check - identity)))
    if not np.allclose(baseline_check, identity, atol=tolerance, rtol=tolerance):
        raise RuntimeError(f"Zero-init adapter identity check failed for {key}, max difference {delta:.6g}.")

    candidates = {}
    for method in METHODS:
        if method == "tabpfn":
            pred = teacher(estimator, xv, task, args.chunk)
            selection = validation_score(dataset, task, levels, yv, pred)
            if not np.isfinite(selection):
                raise RuntimeError(f"Non-finite validation score for {key}/{method}.")
            candidates[method] = (None, pred, None, [])
            continue
        best = None
        history = []
        for step, adapter, losses in train(method, episodes, head, bardist, seed, args):
            pred = predict(estimator, task, xv, bank, adapter.eval(), method, *predict_args)
            selection = validation_score(dataset, task, levels, yv, pred)
            if not np.isfinite(selection):
                raise RuntimeError(f"Non-finite validation score for {key}/{method}/{step}.")
            history.append({"step": step, "validation": float(selection * METRIC[dataset][1]), **losses})
            if best is None or selection > best[0]:
                best = (selection, deepcopy(adapter), pred, step)
        _, adapter, pred, step = best
        candidates[method] = (adapter, pred, step, history)
        print(f"{key} {method} checkpoint={step} completed", flush=True)

    xt, yt = splits["test"]
    rows = []
    for method, (adapter, pv, step, history) in candidates.items():
        pt = predict(estimator, task, xt, bank, adapter, method, *predict_args)
        metrics, arrays = evaluate(task, levels, yv, yt, pv, pt)
        if task == "classification":
            for split in ("validation", "test"):
                recalls = recall_score(arrays[f"y_{split}"], arrays[f"pred_{split}"],
                                       labels=estimator.classes_, average=None, zero_division=0)
                metrics[split].update({f"recall_class_{i}": float(r) for i, r in enumerate(recalls)})
        atomic_npz(folder / f"{method}.npz", arrays, compress=True)
        if adapter is not None:
            torch.save({"state_dict": {k: v.cpu() for k, v in adapter.state_dict().items()},
                        "seed": seed, "method": method, "input_dim": adapter.query.in_features,
                        "step": step, "bank_ids": ids[:args.bank].tolist(), "neighbors": args.neighbors},
                       folder / f"{method}.pt")
        rows.append({"dataset": dataset, "percent": percent, "seed": seed, "method": method,
                     "selected_step": step, "validation_history": history, **metrics})
    save_json(results, {"methods": rows, "identity_max_abs_diff": delta,
                        "bank_rows": len(bank), "unlabeled_query_rows": reserved})
    print(f"done {key}", flush=True)


def export(out, groups):
    records = []
    for group in groups:
        path = out / group_key(*group) / "results.json"
        if not path.exists():
            raise RuntimeError(f"Missing group results: {path}")
        records.extend(json.loads(path.read_text())["methods"])
    save_json(out / "results.json", records)
    flat = []
    for row in records:
        keys = ("dataset", "percent", "seed", "method", "selected_step")
        for split in ("validation", "test"):
            flat.append({key: row[key] for key in keys} | {"split": split} | row[split])
    columns = list(keys) + ["split"] + sorted(set().union(*(r.keys() for r in flat)) - {*keys, "split"})
    with (out / "metrics.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flat)

    blocks = ["# TabPFN 3.5 · Adapter tetangga SSL", "",
              "Rerata ± SD antar seed. Urutan metode dan pemilihan checkpoint memakai validasi.", ""]
    pairs = []
    selected = []
    for dataset, percent in sorted({(row["dataset"], row["percent"]) for row in records}):
        metric, direction = METRIC[dataset]
        by_method = {method: {row["seed"]: row for row in records if row["method"] == method
                              and (row["dataset"], row["percent"]) == (dataset, percent)}
                     for method in METHODS}

        def values(method, split):
            return [row[split][metric] for row in by_method[method].values()]

        ranking = sorted(METHODS, key=lambda method: direction * mean(values(method, "validation")),
                         reverse=True)
        selected.append({"dataset": dataset, "percent": percent, "method": ranking[0],
                         "metric": metric, "validation_mean": mean(values(ranking[0], "validation"))})
        blocks.extend((f"## {dataset} · {percent}% · {metric} {'↑' if direction == 1 else '↓'}",
                       "", "| Metode | Validasi | Test |", "|---|---:|---:|"))
        for method in ranking:
            rendered = []
            for split in ("validation", "test"):
                v = values(method, split)
                rendered.append(f"{mean(v):.4f}" + (f" ± {stdev(v):.4f}" if len(v) > 1 else ""))
            blocks.append(f"| {method} | {' | '.join(rendered)} |")
        blocks.append("")
        for method, control in PAIRS:
            for seed, row in by_method[method].items():
                for split in ("validation", "test"):
                    ref = by_method[control][seed][split][metric]
                    pairs.append({"dataset": dataset, "percent": percent, "seed": seed,
                                  "split": split, "metric": metric, "method": method,
                                  "control": control, "improvement": direction * (row[split][metric] - ref)})
    (out / "ringkasan.md").write_text("\n".join(blocks) + "\n")
    save_json(out / "selected_by_validation.json", selected)
    with (out / "paired_deltas.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", default="")
    parser.add_argument("--weights", default="")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--percents", default="1")
    parser.add_argument("--seeds", default="42,123,456")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--bank", type=int, default=256)
    parser.add_argument("--neighbors", type=int, default=8)
    parser.add_argument("--unlabeled-queries", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=768)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.neighbors, args.unlabeled_queries, args.chunk) < 1 or args.bank < args.neighbors:
        parser.error("Setelan steps, bank, neighbors, unlabeled-queries, atau chunk tidak valid.")
    if not 0 <= args.worker < args.workers:
        parser.error("Indeks worker tidak valid.")
    if version("tabpfn") != TABPFN_VERSION:
        raise RuntimeError(f"Gunakan tabpfn=={TABPFN_VERSION}.")
    datasets = parse_list(args.datasets, DATASETS)
    percents = parse_list(args.percents, PERCENTS)
    seeds = parse_list(args.seeds, SEEDS)
    groups = list(product(datasets, percents, seeds))
    if args.summary:
        export(args.out, groups)
        return
    root = find_data(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = weights(args.out.parent / ".tabpfn_adapter_cache", args.weights)
    config_path = args.out / "config.json"
    config = {"datasets": list(datasets), "percents": list(percents), "seeds": list(seeds),
              "steps": args.steps, "bank": args.bank, "neighbors": args.neighbors,
              "unlabeled_queries": args.unlabeled_queries, "chunk": args.chunk,
              "device": args.device, "tabpfn_version": TABPFN_VERSION, "weights_sha256": digest(checkpoint),
              "methods": list(METHODS),
              "source_sha256": {name: digest(Path(__file__).with_name(name))
                                for name in ("tabpfn_adapter_ssl.py", "tabpfn_konteks.py", "stage8_common.py")},
              "split_sha256": {str(path.relative_to(root)): digest(path) for path in split_files(root)}}
    with (args.out / "config.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError("Folder output sudah dipakai untuk konfigurasi lain.")
        if not config_path.exists():
            save_json(config_path, config)
    assignments = partition(groups, args.workers)
    for group in assignments[args.worker]:
        run_group(args, root, checkpoint, *group)
    if args.workers == 1:
        export(args.out, groups)


if __name__ == "__main__":
    main()
