"""Run the official RankUp training steps with the native TabPFN regressor."""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import subprocess
import sys
from contextlib import nullcontext
from statistics import mean, stdev
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.model_selection import KFold, train_test_split
from torch import nn
from torch.nn import functional as F

from sklearn.metrics import cohen_kappa_score
from tabpfn_konteks import (
    atomic_npz, calibrate, digest, evaluate, make_model, read_data, teacher,
    SPLITS, stratified_subset, weights,
)

UPSTREAM = "7ed6d267783d9dc8f99ae8188b126d125bf3ab79"
DATASETS = ("nhanes", "superconductivity", "wine_quality_red", "elevators_ssdkl")
METHODS = ("tabpfn", "supervised", "rda", "rankup", "rankuprda")
BASE_METHODS = ("rankup", "rankup_distill")
EPOCH_STEPS = 1024
OPTUNA_SEED = 42
OPTUNA_LABEL_PERCENT = 1
NOISE_RANGES = {"weak_noise": (0.0, 1.0), "strong_noise": (0.0, 1.0)}
NOISE_GRID = [[weak / 10, strong / 10] for weak in range(1, 6) for strong in range(6, 10)]
LATENT_OPS = ("gaussian", "zero_out", "scarf", "tabcutmix", "dropout", "angular",
              "tabcutmix_plus", "range_limited")
ANGULAR_GRID = [[weak, strong] for weak in (0.6, 0.7, 0.8, 0.9, 1.0)
                for strong in (0.2, 0.3, 0.4, 0.5)]


def grid_for(op):
    return ANGULAR_GRID if op == "angular" else NOISE_GRID


def select_grid_winners(path, datasets, op, percent):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    winners = {}
    for dataset in datasets:
        metric = ("validation_qwk_calibrated" if dataset in ("nhanes", "wine_quality_red")
                  else "validation_mse")
        pairs, candidates = set(), []
        for row in rows:
            if (row["dataset"] != dataset or row.get("latent_op") != op
                    or row.get("method") != "rankup_distill"
                    or int(row["label_percent"]) != percent):
                continue
            pair = (float(row["weak_noise"]), float(row["strong_noise"]))
            if pair in pairs or row["seed"] != "42":
                raise ValueError(f"{dataset}: duplicate pair or unexpected seed/label fraction in grid CSV")
            pairs.add(pair)
            if row["status"] == "complete" and row[metric]:
                value = float(row[metric])
                if math.isfinite(value):
                    candidates.append(((-value if metric.endswith("qwk_calibrated") else value), *pair, value))
        if pairs != {tuple(pair) for pair in grid_for(op)} or not candidates:
            raise ValueError(f"{dataset}: expected {len(grid_for(op))} grid results and at least one valid score")
        _, weak, strong, value = min(candidates)
        winners[dataset] = {"operator": op, "weak": weak, "strong": strong,
                            "metric": metric, "value": value, "valid_pairs": len(candidates)}
    return winners


class AlgorithmBase:
    """Supply the USB services used by the authors' training steps."""
    def __init__(self, args, net_builder, tb_log=None, logger=None):
        self.args = args
        self.net_builder = net_builder
        self.dataset_dict = args.dataset_dict
        self.num_train_iter = args.steps
        self.ulb_loss_ratio = 1.0 if args.method not in BASE_METHODS else 0.0
        self.hooks = {}
        self.amp_cm = nullcontext
        self.bn_controller = SimpleNamespace(freeze_bn=self.freeze_bn, unfreeze_bn=self.unfreeze_bn)
        self.set_hooks()
        self.model = self.set_model()

    @staticmethod
    def freeze_bn(model):
        # TabPFN uses no batch normalization.
        if any(isinstance(layer, nn.modules.batchnorm._BatchNorm) for layer in model.modules()):
            raise ValueError("The native TabPFN adapter expects no batch normalization.")

    @staticmethod
    def unfreeze_bn(model):
        pass

    def set_model(self, **kwargs):
        return self.net_builder()

    def set_hooks(self):
        pass

    def register_hook(self, hook, name):
        self.hooks[name] = hook

    def call_hook(self, method, name, **kwargs):
        result = getattr(self.hooks[name], method)(self, **kwargs)
        if name == "MaskingHook":
            self.acceptance = result.detach().mean()
        return result

    reg_loss = staticmethod(F.l1_loss)
    compute_prob = staticmethod(lambda logits: torch.softmax(logits, dim=-1))

    @staticmethod
    def process_out_dict(**kwargs):
        return kwargs

    @staticmethod
    def process_log_dict(**kwargs):
        return kwargs


def official(root):
    """Load named upstream definitions verbatim, without importing USB's modality dependencies."""
    scope = {"np": np, "torch": torch, "nn": nn, "F": F, "math": math, "AlgorithmBase": AlgorithmBase}

    def load(path, *names):
        path = root / "semilearn" / path
        source = path.read_text()
        definitions = {node.name: node for node in ast.parse(source).body
                       if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
        for name in names:
            node = definitions[name]
            node.decorator_list = []
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)  # noqa: S102

    load("core/hooks/hook.py", "Hook")
    load("core/criterions/cross_entropy.py", "ce_loss", "CELoss")
    load("core/criterions/cls_consistency.py", "cls_consistency_loss", "ClsConsistencyLoss")
    load("core/criterions/consistency.py", "consistency_loss")
    AlgorithmBase.consistency_loss = staticmethod(scope["consistency_loss"])
    load("algorithms/hooks/masking.py", "MaskingHook", "FixedThresholdingHook")
    load("algorithms/hooks/pseudo_label.py", "PseudoLabelingHook")
    load("nets/utils.py", "init_weights", "param_groups_weight_decay")
    load("algorithms/rankup/rankup_net.py", "RankUp_Net")
    load("algorithms/rankup/rankup.py", "RankUp")
    load("algorithms/rankuprda/rda.py", "RDAHook")
    load("algorithms/rankuprda/rankuprda.py", "RankUpRDA")
    load("algorithms/rda/rda.py", "RDA")
    load("core/utils/misc.py", "EMA")
    load("core/utils/build.py", "get_optimizer", "get_cosine_schedule_with_warmup")
    class NativeRankUpNet(scope["RankUp_Net"]):
        def forward(self, x, use_arc=False, targets=None, **kwargs):
            output = self.backbone(x, **kwargs)
            if use_arc:
                arc = self.arc_classifier(output["feat"])
                output["logits_arc"], output["targets_arc"] = self.compute_rank_logits(arc, targets)
            return output

    scope["RankUp_Net"] = NativeRankUpNet
    return scope


class NativeTabPFN(nn.Module):
    """Use only TabPFN's own regression decoder and its shared ICL representation."""
    def __init__(self, checkpoint):
        super().__init__()
        from tabpfn.architectures.interface import PerformanceOptions
        from tabpfn.model_loading import load_model

        self.native, self.distribution, _, _ = load_model(path=checkpoint, estimator_type="regressor")
        self.num_features = self.native.icl_emsize
        self.native.heads.mlp_classification.requires_grad_(False)
        self.native.heads.many_class_decoder.requires_grad_(False)
        self.native.col_y_encoder["multiclass"].requires_grad_(False)
        self.native.icl_y_encoder["multiclass"].requires_grad_(False)
        self.train_options = PerformanceOptions(force_recompute_layer=True, use_chunkwise_inference=False)
        self.eval_options = PerformanceOptions(use_chunkwise_inference=True)
        self.latent_groups = None

    def context(self, x, y):
        self.xc, self.yc = x, y[:, None]
        self.context_center = self.yc.mean()
        self.context_scale = self.yc.std(unbiased=False).clamp_min(1e-6)
        self.yc = (self.yc - self.context_center) / self.context_scale

    def readout(self, logits):
        return self.distribution.mean(logits[:, 0].float()) * self.context_scale + self.context_center

    def perturb(self, h, op, strength, rank_targets=None, role=None):
        values = h[0]
        if op == "gaussian":
            scale = values.detach().std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
            return (values + strength * scale * torch.randn_like(values))[None]
        if op == "zero_out":
            return values.masked_fill(torch.rand_like(values) < strength, 0.0)[None]
        if op == "scarf":
            donors = torch.randint(len(values), (len(values),), device=h.device)
            return torch.where(torch.rand_like(values) < strength, values[donors], values)[None]
        if op in ("tabcutmix", "tabcutmix_plus"):
            if rank_targets is None or len(values) < 2:
                return h
            bins = min(5, max(2, len(values) // 4))
            quantiles = torch.linspace(0, 1, bins + 1, device=h.device)[1:-1]
            cuts = torch.unique(torch.quantile(rank_targets.float(), quantiles))
            pseudo = torch.bucketize(rank_targets.float(), cuts)
            eligible = pseudo[:, None].eq(pseudo[None, :])
            eligible.fill_diagonal_(False)
            has_donor = eligible.any(dim=1)
            donors = torch.rand_like(eligible.float()).masked_fill(~eligible, -1).argmax(dim=1)
            if op == "tabcutmix":
                chosen = torch.rand_like(values) < strength
            else:
                if self.latent_groups is None:
                    if role != "unlabeled_weak":
                        return h
                    import scipy.cluster.hierarchy as hierarchy
                    from scipy.spatial.distance import squareform

                    matrix = values.detach().float().cpu().numpy()
                    corr = np.nan_to_num(np.corrcoef(matrix, rowvar=False), nan=0.0)
                    distance = np.clip(1.0 - np.abs(corr), 0.0, 1.0)
                    np.fill_diagonal(distance, 0.0)
                    if distance.shape[0] == 1:
                        self.latent_groups = [torch.tensor([0], device=h.device)]
                    else:
                        tree = hierarchy.linkage(squareform(distance, checks=False), method="average")
                        labels = hierarchy.fcluster(tree, t=0.3, criterion="distance")
                        self.latent_groups = [torch.as_tensor(np.flatnonzero(labels == label), device=h.device)
                                              for label in np.unique(labels)]
                selected = torch.rand((len(values), len(self.latent_groups)), device=h.device) < strength
                chosen = torch.zeros_like(values, dtype=torch.bool)
                for group_id, dims in enumerate(self.latent_groups):
                    chosen[:, dims] = selected[:, group_id:group_id + 1]
            chosen &= has_donor[:, None]
            return torch.where(chosen, values[donors], values)[None]
        if op == "range_limited":
            if len(values) < 2:
                return h
            quantiles = torch.linspace(0, 1, 5, device=h.device)
            edges = torch.stack([torch.quantile(values[:, i].detach(), quantiles)
                                 for i in range(values.shape[1])])
            ids = torch.stack([torch.bucketize(values[:, i].detach().contiguous(), edges[i, 1:-1].contiguous())
                               for i in range(values.shape[1])], dim=1)
            low, high = edges.gather(1, ids.T).T, edges.gather(1, (ids + 1).T).T
            sampled = low + torch.rand_like(values) * (high - low)
            return torch.where(torch.rand_like(values) < strength, sampled, values)[None]
        if op == "dropout":
            return F.dropout(values, p=strength, training=True)[None]
        if op == "angular":
            norm = values.norm(dim=-1, keepdim=True)
            v = values / norm.clamp_min(1e-12)
            u = torch.randn_like(values)
            u = u - (u * v).sum(-1, keepdim=True) * v
            u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            cosine = torch.empty_like(norm).uniform_(max(0.0, strength - 0.05), min(0.999, strength + 0.05))
            rotated = norm * (cosine * v + (1 - cosine.square()).clamp_min(0).sqrt() * u)
            return torch.where(norm > 1e-6, rotated, values)[None]
        raise ValueError(f"Unsupported latent augmentation: {op}")

    def forward(self, query):
        query, view = query if isinstance(query, tuple) else (query, None)
        if isinstance(view, dict):
            op, strength = view.get("operator"), view.get("strength")
            rank_targets = view.get("rank_targets")
            role = view.get("role")
        else:
            op, strength, rank_targets, role = ("gaussian", view, None, None) if view is not None else (None, None, None, None)
        rows = torch.cat((self.xc, query))[:, None, :]
        augmented = []

        def augment_decoder_input(_head, inputs):
            keys, embedding, support = inputs
            if embedding.shape[:2] != (1, len(query)) or augmented:
                raise RuntimeError(f"Unexpected decoder input for latent augmentation: {embedding.shape}")
            h = self.perturb(embedding, op, strength, rank_targets, role) if op is not None else embedding
            augmented.append(h)
            return keys, h, support

        handle = self.native.heads.register_forward_pre_hook(augment_decoder_input) if op is not None else None
        try:
            output = self.native(rows, self.yc, "regression", only_return_standard_out=False,
                                 performance_options=self.train_options)
        finally:
            if handle is not None:
                handle.remove()
        if handle is not None and not augmented:
            raise RuntimeError("Latent augmentation was not applied to the native decoder.")
        feat = augmented[0][0] if augmented else output["test_embeddings"][:, 0]
        return {"logits": self.readout(output["standard"]), "feat": feat}

    @torch.no_grad()
    def predict(self, rows, chunk):
        parts = []
        cache = None
        for query in rows.split(chunk):
            x = (torch.cat((self.xc, query)) if cache is None else query)[:, None, :]
            logits, cache = self.native(x, self.yc, "regression", kv_cache=cache, return_kv_cache=True,
                                       x_is_test_only=cache is not None, performance_options=self.eval_options)
            parts.append(self.readout(logits))
        return torch.cat(parts)


def locate(root, name):
    matches = sorted(path for path in root.rglob(name) if path.is_file())
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} in {root}, found {len(matches)}. Set DATA_DIR or RAW_DIR.")
    return matches[0]


def data_inputs(args):
    stage7 = args.data
    if stage7 is None:
        candidates = {p.parent for p in Path("/kaggle/input").rglob("label_01")
                      if (p / "nhanes" / "manifest.json").is_file()
                      and (p / "superconductivity" / "manifest.json").is_file()}
        if len(candidates) != 1:
            raise ValueError(f"Expected one Stage 7 split root, found {len(candidates)}. Set DATA_DIR.")
        stage7 = candidates.pop()
    wine = locate(args.raw, "winequality-red.csv")
    elevator = {p.parent for p in args.raw.rglob("X.npy")
                if p.parent.name == "elevators_ssdkl" and (p.parent / "y.npy").is_file()}
    if len(elevator) != 1:
        raise ValueError("Add elevators_ssdkl/X.npy and elevators_ssdkl/y.npy to RAW_DIR.")
    elevator = elevator.pop()
    return stage7, wine, elevator


def new_split(dataset, wine, elevator, percent):
    if dataset == "wine_quality_red":
        with wine.open() as stream:
            rows = csv.DictReader(stream, delimiter=";")
            fields = [field for field in rows.fieldnames if field != "quality"]
            data = [[float(row[field]) for field in (*fields, "quality")] for row in rows]
        values = np.asarray(data, dtype=np.float32)
        x, y = values[:, :-1], values[:, -1]
        levels = np.unique(y)
        task = "ordinal_regression"
        expected_shape = (1599, 11)
    else:
        x = np.load(elevator / "X.npy", allow_pickle=False).astype(np.float32)
        y = np.load(elevator / "y.npy", allow_pickle=False).astype(np.float32).reshape(-1)
        levels = None
        task = "regression"
        expected_shape = (16599, 18)
    if x.shape != expected_shape or len(y) != len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"{dataset}: input version or values differ from the expected original dataset.")
    indices = np.arange(len(y))
    rest, test = train_test_split(indices, test_size=0.15, random_state=42,
                                  stratify=y if levels is not None else None)
    train, val = train_test_split(rest, test_size=0.15 / 0.85, random_state=42,
                                  stratify=y[rest] if levels is not None else None)
    rng = np.random.default_rng(42)
    selected = (stratified_subset(y[train], task, percent / 100, rng) if levels is not None else
                rng.choice(len(train), size=round(len(train) * percent / 100), replace=False))
    labeled = train[np.sort(selected)]
    unlabeled = np.delete(train, np.sort(selected))
    ids = dict(zip(SPLITS, (labeled, unlabeled, val, test), strict=True))
    splits = {key: (x[idx], None if key == "train_unlabeled" else y[idx]) for key, idx in ids.items()}
    return task, splits, levels, ids


def dump(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def train(method, official_defs, splits, checkpoint, seed, args, folder, checkpoint_folder,
          teacher_unl=None, augmentation=None, validation_only=False):
    torch.manual_seed(seed)
    device = args.device
    x_lab, y_lab = splits["train_labeled"]
    _, y_val = splits["validation"]
    data = {key: torch.as_tensor(splits[key][0], device=device) for key in SPLITS
            if not validation_only or key != "test"}
    center = float(np.mean(y_lab))
    scale = float(np.std(y_lab)) + 1e-6
    labels = torch.as_tensor((y_lab - center) / scale, device=device)
    teacher_targets = (torch.as_tensor((teacher_unl - center) / scale, device=device)
                       if teacher_unl is not None else None)
    source = {"train_ulb": data["train_unlabeled"], "train_lb": SimpleNamespace(targets=labels.cpu().numpy())}
    folds = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(x_lab))
    rng = np.random.default_rng(seed)

    cfg = SimpleNamespace(method=method, dataset_dict=source, steps=args.steps, arc_ulb_loss_ratio=1.0,
                          arc_loss_ratio=0.2, T=0.5, p_cutoff=0.95, hard_label=True,
                          unsup_warm_up=0.4, rda_num_refine_iter=1024)
    make = lambda: NativeTabPFN(checkpoint)
    algorithm_name = {"rankup": "RankUp", "rankup_distill": "RankUp", "rda": "RDA", "rankuprda": "RankUpRDA"}.get(method)
    algorithm = official_defs[algorithm_name](cfg, make) if algorithm_name else None
    model = (algorithm.model if algorithm else make()).to(device)
    opt = official_defs["get_optimizer"](model, "SGD", lr=0.01, momentum=0.9, weight_decay=0.001)
    schedule = official_defs["get_cosine_schedule_with_warmup"](opt, args.steps)
    native = model.backbone if method in (*BASE_METHODS, "rankuprda") else model
    last_prediction = []

    def capture_prediction(_module, _inputs, output):
        last_prediction[:] = [output["logits"]]

    capture = model.register_forward_hook(capture_prediction) if teacher_targets is not None else None
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    ema = official_defs["EMA"](SimpleNamespace(named_parameters=trainable.items), 0.999)
    ema.register()
    lab_rng = torch.Generator(device=device).manual_seed(seed)
    ulb_rng = torch.Generator(device=device).manual_seed(seed + 1)
    best_mae = math.inf
    best_step = 0
    best_path = checkpoint_folder / "best_ema.pt"

    def predict(split):
        model.eval()
        native.context(data["train_labeled"], labels)
        return native.predict(data[split], args.chunk).cpu().numpy() * scale + center

    def view(x, strength, rank_targets=None, role=None):
        if augmentation is None:
            return x
        return (x, {"operator": augmentation["operator"],
                    "strength": augmentation[strength], "rank_targets": rank_targets, "role": role})

    with (folder / "training.jsonl").open("w", buffering=1) as log:
        for step in range(args.steps):
            model.train()
            context, queries = folds[step % len(folds)]
            if len(context) > args.context:
                context = rng.choice(context, args.context, replace=False)
            native.context(data["train_labeled"][context], labels[context])
            choices = torch.as_tensor(queries, device=device)
            il = choices[torch.randint(len(choices), (32,), generator=lab_rng, device=device)]
            opt.zero_grad(set_to_none=True)
            if algorithm is None:
                loss = F.l1_loss(model(data["train_labeled"][il])["logits"], labels[il])
                stats = {"sup_loss": loss.detach(), "unsup_loss": 0.0, "total_loss": loss.detach()}
            else:
                iu = torch.randint(len(data["train_unlabeled"]), (224,), generator=ulb_rng, device=device)
                algorithm.it, algorithm.epoch = step, step // EPOCH_STEPS
                unl = data["train_unlabeled"][iu]
                if method == "rda":
                    out, stats = algorithm.train_step(data["train_labeled"][il], labels[il], iu, unl)
                else:
                    out, stats = algorithm.train_step(
                        view(data["train_labeled"][il], "weak", labels[il], "labeled"), labels[il], iu,
                        view(unl, "weak", teacher_targets[iu] if teacher_targets is not None else None, "unlabeled_weak"),
                        view(unl, "strong", teacher_targets[iu] if teacher_targets is not None else None, "unlabeled_strong"),
                    )
                    stats["arc_acceptance"] = algorithm.acceptance
                loss = out["loss"]
                if teacher_targets is not None:
                    # The last forward in official RankUp.train_step is the strong view.
                    distill_loss = F.mse_loss(last_prediction.pop(), teacher_targets[iu])
                    stats["rankup_total_loss"] = loss.detach()
                    loss = loss + args.distill_weight * distill_loss
                    stats["distillation_mse"] = distill_loss.detach()
                    stats["total_loss"] = loss.detach()
            if not bool(torch.isfinite(loss).all()):
                raise FloatingPointError(f"{folder}: non-finite training loss at step {step + 1}")
            for name, value in stats.items():
                if torch.is_tensor(value) and not bool(torch.isfinite(value).all()):
                    raise FloatingPointError(f"{folder}: non-finite {name} at step {step + 1}")
                if not torch.is_tensor(value) and isinstance(value, (int, float)) and not math.isfinite(value):
                    raise FloatingPointError(f"{folder}: non-finite {name} at step {step + 1}")
            loss.backward()
            if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in trainable.values()):
                raise FloatingPointError(f"{folder}: non-finite gradient at step {step + 1}")
            if step == 0:
                decoder, backbone = [
                    next(((name, param) for name, param in trainable.items()
                          if fragment in name and param.grad is not None and param.grad.abs().max().item() > 0), None)
                    for fragment in (".heads.output_projection.", ".icl_blocks.")
                ]
                if backbone is None or decoder is None:
                    raise RuntimeError("TabPFN native decoder or shared ICL did not receive gradients.")
                dump(folder / "gradient_probe.json", {
                    role: {"parameter": item[0], "max_abs_grad": float(item[1].grad.abs().max())}
                    for role, item in (("native_decoder", decoder), ("native_icl_backbone", backbone))
                })
            opt.step()
            schedule.step()
            ema.update()

            completed = step + 1
            entry = {"step": completed, "epoch": step // EPOCH_STEPS, "lr": schedule.get_last_lr()[0],
                     **{name: float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
                        for name, value in stats.items()}}
            if completed % EPOCH_STEPS == 0 or completed == args.steps:
                ema.apply_shadow()
                pred = predict("validation")
                mae = float(np.mean(np.abs(pred - y_val)))
                entry["validation_mae"] = mae
                if not math.isfinite(mae):
                    raise FloatingPointError(f"{folder}: non-finite validation MAE at step {completed}")
                if mae < best_mae:
                    best_mae, best_step = mae, completed
                    torch.save({name: p.detach() for name, p in trainable.items()}, best_path)
                ema.restore()
                print(f"{folder.parent.name}/{method}: step={completed} val_mae={mae:.6f}", flush=True)
            log.write(json.dumps(entry, allow_nan=False) + "\n")

    if capture is not None:
        capture.remove()
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True), strict=False)
    if args.save_checkpoints:
        import shutil

        shutil.copy2(best_path, folder / best_path.name)
    return predict("validation"), None if validation_only else predict("test"), best_step


def load_group(dataset, percent, source):
    stage7, wine, elevator = source
    if dataset in DATASETS[:2]:
        task, splits, levels = read_data(stage7, dataset, percent)
        return task, splits, levels, None
    return new_split(dataset, wine, elevator, percent)


def choose_augmentation(dataset, args, source, upstream, checkpoint):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    folder = args.out / "optuna" / dataset
    folder.mkdir(parents=True, exist_ok=True)
    _, splits, levels, _ = load_group(dataset, OPTUNA_LABEL_PERCENT, source)
    metric = "qwk_calibrated" if levels is not None else "mse"
    journal = folder / "study.journal"
    storage = JournalStorage(JournalFileBackend(str(journal)))
    study = optuna.create_study(
        study_name=dataset, storage=storage, load_if_exists=True,
        direction="maximize" if levels is not None else "minimize",
        sampler=optuna.samplers.TPESampler(seed=OPTUNA_SEED, n_startup_trials=10),
    )
    if not study.trials:
        study.enqueue_trial({"weak_noise": 0.10, "strong_noise": 0.30})
    completed = sum(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials)
    remaining = max(0, args.optuna_trials - completed)
    devices = gpu_ids(args)
    workers = devices or [None]
    counts = [remaining // len(workers) + (i < remaining % len(workers)) for i in range(len(workers))]
    processes = []
    for worker_id, (gpu, count) in enumerate(zip(workers, counts, strict=True)):
        if not count:
            continue
        payload = {
            "mode": "optuna", "dataset": dataset, "trials": count,
            "worker_id": worker_id, "sampler_seed": OPTUNA_SEED + worker_id,
            "study_path": str(journal), "out": str(args.out), "data": str(args.data) if args.data else None,
            "raw": str(args.raw), "upstream": str(args.upstream), "checkpoint": str(checkpoint),
            "tune_steps": args.tune_steps, "context": args.context, "chunk": args.chunk,
            "distill_weight": args.distill_weight, "device": args.device,
        }
        processes.append(start_worker(payload, gpu))
    failures = wait_workers(processes)
    study = optuna.load_study(study_name=dataset, storage=storage)
    study.trials_dataframe().to_csv(folder / "trials.csv", index=False)
    if failures:
        raise failures[0]
    completed = sum(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials)
    if completed == 0:
        raise RuntimeError(f"Optuna {dataset}: no valid trial completed; inspect trials.csv and training logs")
    if completed < args.optuna_trials:
        print(f"Warning: Optuna {dataset} has {completed}/{args.optuna_trials} valid trials; selecting the best valid trial.",
              flush=True)
    best = {"seed": OPTUNA_SEED, "label_percent": OPTUNA_LABEL_PERCENT, "metric": metric,
            "value": study.best_value, "trial": study.best_trial.number,
            **study.best_trial.user_attrs["effective_augmentation"]}
    dump(folder / "best_augmentation.json", best)
    print(f"{dataset}: Optuna best {best}", flush=True)
    return best


def gpu_ids(args):
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        return []
    return list(range(min(args.parallel_gpus, torch.cuda.device_count())))


def start_worker(payload, gpu):
    folder = Path(payload["out"]) / "workers"
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / f"{payload['mode']}_{payload.get('dataset', 'final')}_{payload.get('worker_id', 0)}.json"
    dump(config, payload)
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        payload["device"] = "cuda:0"
        dump(config, payload)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--out", payload["out"],
               "--upstream", payload["upstream"], "--worker-config", str(config)]
    print(f"Start worker {config.stem} on GPU {gpu if gpu is not None else 'default'}", flush=True)
    return subprocess.Popen(command, env=env)


def wait_workers(processes):
    failures = []
    for process in processes:
        code = process.wait()
        if code != 0:
            failures.append(subprocess.CalledProcessError(code, process.args))
    return failures


def run_noise_grid(payload, source, upstream, checkpoint):
    output = Path(payload["out"])
    args = SimpleNamespace(steps=payload["steps"], context=payload["context"],
                           chunk=payload["chunk"], device=payload["device"],
                           save_checkpoints=payload["save_checkpoints"],
                           distill_weight=payload["distill_weight"])
    for dataset in payload["datasets"]:
        task, splits, levels, ids = load_group(dataset, payload["percent"], source)
        y_val = splits["validation"][1]
        teacher_model = make_model(task, 42, checkpoint, args.device)
        teacher_model.fit(*splits["train_labeled"])
        teacher_unl = teacher(teacher_model, splits["train_unlabeled"][0], task, args.chunk)
        del teacher_model
        for weak, strong in payload["pairs"]:
            folder = output / "grid" / dataset / f"weak_{weak:.1f}_strong_{strong:.1f}"
            result = folder / "result.json"
            if result.exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            aug = {"operator": payload["latent_op"], "weak": weak, "strong": strong}
            row = {"dataset": dataset, "seed": 42, "label_percent": payload["percent"],
                   "latent_op": payload["latent_op"], "weak_noise": weak, "strong_noise": strong,
                   "method": "rankup_distill", "distill_weight": args.distill_weight,
                   "status": "complete", "best_step": None, "validation_mae": None,
                   "validation_mse": None, "validation_qwk_calibrated": None, "error": ""}
            print(f"{dataset}/{payload['latent_op']}: weak={weak:.2f} strong={strong:.2f}", flush=True)
            try:
                with TemporaryDirectory(dir=output.parent) as tmp:
                    pred, _, step = train("rankup_distill", upstream, splits, checkpoint, 42, args,
                                          folder, Path(tmp), teacher_unl=teacher_unl,
                                          augmentation=aug, validation_only=True)
                error = pred.astype(np.float64) - y_val
                mae, mse = float(np.abs(error).mean()), float(np.square(error).mean())
                if not math.isfinite(mse):
                    raise FloatingPointError("non-finite validation MSE")
                row.update(best_step=step, validation_mae=mae, validation_mse=mse)
                arrays = {"y_validation": y_val, "pred_validation": pred}
                if ids is not None:
                    arrays["validation_rows"] = ids["validation"]
                if levels is not None:
                    cutoffs = calibrate(y_val, pred, levels)
                    classes = levels[np.searchsorted(cutoffs, pred, side="right")]
                    qwk = float(cohen_kappa_score(y_val, classes, labels=levels, weights="quadratic"))
                    if not math.isfinite(qwk):
                        raise FloatingPointError("non-finite calibrated validation QWK")
                    row["validation_qwk_calibrated"] = qwk
                    arrays.update(levels=levels, cutoffs=cutoffs, pred_validation_calibrated=classes)
                atomic_npz(folder / "validation_predictions.npz", arrays, compress=True)
            except FloatingPointError as exc:
                row.update(status="failed", error=str(exc))
                print(f"Failed {folder.name}: {exc}", flush=True)
            dump(result, row)


def run_worker(payload):
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    input_args = SimpleNamespace(
        data=Path(payload["data"]) if payload["data"] else None,
        raw=Path(payload["raw"]),
    )
    source = data_inputs(input_args)
    checkpoint = Path(payload["checkpoint"])
    upstream = official(Path(payload["upstream"]))
    if payload["mode"] == "noise_grid":
        run_noise_grid(payload, source, upstream, checkpoint)
        return
    if payload["mode"] == "optuna":
        import optuna
        from optuna.storages import JournalStorage
        from optuna.storages.journal import JournalFileBackend

        dataset = payload["dataset"]
        _, splits, levels, _ = load_group(dataset, OPTUNA_LABEL_PERCENT, source)
        y_val = splits["validation"][1]
        folder = Path(payload["out"]) / "optuna" / dataset
        folder.mkdir(parents=True, exist_ok=True)
        storage = JournalStorage(JournalFileBackend(payload["study_path"]))
        study = optuna.create_study(
            study_name=dataset, storage=storage, load_if_exists=True,
            direction="maximize" if levels is not None else "minimize",
            sampler=optuna.samplers.TPESampler(seed=payload["sampler_seed"],
                                                n_startup_trials=10, constant_liar=True),
        )
        args = SimpleNamespace(
            out=Path(payload["out"]), steps=payload["tune_steps"],
            context=payload["context"], chunk=payload["chunk"], device=payload["device"],
            save_checkpoints=False, distill_weight=payload["distill_weight"],
        )

        def objective(trial):
            weak = round(trial.suggest_float("weak_noise", *NOISE_RANGES["weak_noise"], step=0.01), 2)
            strong = round(max(weak, trial.suggest_float(
                "strong_noise", *NOISE_RANGES["strong_noise"], step=0.01)), 2)
            augmentation = {"weak_noise": weak, "strong_noise": strong}
            trial.set_user_attr("effective_augmentation", augmentation)
            trial_folder = folder / f"trial_{trial.number:03}"
            trial_folder.mkdir(exist_ok=True)
            dump(trial_folder / "augmentation.json", augmentation)
            with TemporaryDirectory(dir=args.out.parent) as tmp:
                pred, _, chosen_step = train(
                    "rankup", upstream, splits, checkpoint, OPTUNA_SEED, args,
                    trial_folder, Path(tmp), augmentation=augmentation, validation_only=True)
            trial.set_user_attr("checkpoint_step", chosen_step)
            if levels is None:
                value = float(np.mean((pred - y_val) ** 2))
                if not math.isfinite(value):
                    raise FloatingPointError("Optuna received non-finite validation MSE")
                return value
            cutoffs = calibrate(y_val, pred, levels)
            classes = levels[np.searchsorted(cutoffs, pred, side="right")]
            value = float(cohen_kappa_score(y_val, classes, labels=levels, weights="quadratic"))
            if not math.isfinite(value):
                raise FloatingPointError("Optuna received non-finite calibrated validation QWK")
            return value

        # Bad noise trials are marked FAIL, while the worker keeps processing later trials.
        study.optimize(objective, n_trials=payload["trials"], catch=(FloatingPointError,))
        return
    if payload["mode"] == "final":
        args = SimpleNamespace(
            out=Path(payload["out"]), steps=payload["steps"], context=payload["context"],
            chunk=payload["chunk"], device=payload["device"], method=payload["method"],
            distill_weight=payload["distill_weight"], save_checkpoints=payload["save_checkpoints"],
            grid_pilot=payload.get("grid_pilot", False),
        )
        for job in payload["jobs"]:
            run_group(job["dataset"], job["percent"], job["seed"], args, source, upstream,
                      checkpoint, job["augmentation"])
        return
    raise ValueError(f"Unknown worker mode: {payload['mode']}")


def run_group(dataset, percent, seed, args, source, upstream, checkpoint, augmentation):
    validation_only = args.grid_pilot
    group = args.out / f"{dataset}_{percent:02}_s{seed}"
    group.mkdir(exist_ok=True)
    if all((group / method / "scores.json").exists() for method in args.method):
        print(f"Resume: {group.name} complete", flush=True)
        return
    task, splits, levels, ids = load_group(dataset, percent, source)
    if ids is not None:
        atomic_npz(group / "split_rows.npz", ids)
    if augmentation is not None:
        dump(group / "augmentation.json", augmentation)
    _, y_lab = splits["train_labeled"]
    _, y_val = splits["validation"]
    y_test = None if validation_only else splits["test"][1]
    n_unl = len(splits["train_unlabeled"][0])
    dump(group / "split.json", {"dataset": dataset, "pct": percent, "seed": seed,
        "n_lab": len(y_lab), "n_unl": n_unl, "n_val": len(y_val), "n_test": len(y_test) if y_test is not None else None,
        "levels": levels.tolist() if levels is not None else None})
    print(f"{group.name}: labeled={len(y_lab)} unlabeled={n_unl}", flush=True)
    teacher_unl = None
    distill_scores = group / "rankup_distill" / "scores.json"
    if "rankup_distill" in args.method and not distill_scores.exists():
        teacher_path = group / "teacher_unlabeled.npz"
        if teacher_path.exists():
            with np.load(teacher_path, allow_pickle=False) as archive:
                teacher_unl = archive["predictions"]
        else:
            estimator = make_model(task, seed, checkpoint, args.device)
            estimator.fit(*splits["train_labeled"])
            teacher_unl = teacher(estimator, splits["train_unlabeled"][0], task, args.chunk)
            atomic_npz(teacher_path, {"predictions": teacher_unl}, compress=True)
            del estimator
        if teacher_unl.shape != (n_unl,) or not np.isfinite(teacher_unl).all():
            raise ValueError(f"{group.name}: invalid teacher predictions")
    for method in args.method:
        folder = group / method
        folder.mkdir(exist_ok=True)
        if (folder / "scores.json").exists():
            continue
        if method == "tabpfn":
            estimator = make_model(task, seed, checkpoint, args.device)
            estimator.fit(*splits["train_labeled"])
            val, test = (teacher(estimator, splits[name][0], task, args.chunk)
                         for name in ("validation", "test"))
            step = None
            del estimator
        else:
            with TemporaryDirectory(dir=args.out.parent) as tmp:
                val, test, step = train(method, upstream, splits, checkpoint, seed, args, folder, Path(tmp),
                                        teacher_unl if method == "rankup_distill" else None, augmentation=augmentation,
                                        validation_only=validation_only)
        if validation_only:
            error = val.astype(np.float64) - y_val
            result = {"validation_mae": float(np.abs(error).mean()),
                      "validation_mse": float(np.square(error).mean())}
            if levels is not None:
                cutoffs = calibrate(y_val, val, levels)
                classes = levels[np.searchsorted(cutoffs, val, side="right")]
                result["validation_qwk_calibrated"] = float(
                    cohen_kappa_score(y_val, classes, labels=levels, weights="quadratic"))
            result["baseline_grid_value"] = augmentation["value"]
            result["comparison_metric"] = augmentation["metric"]
            dump(folder / "scores.json", {"dataset": dataset, "best_step": step, **result})
            continue
        results, predictions = evaluate(task, levels, y_val, y_test, val, test)
        atomic_npz(folder / "predictions.npz", predictions, compress=True)
        dump(folder / "scores.json", {"dataset": dataset, "percent": percent, "seed": seed, "method": method,
                                      "best_step": step, **results})


def summarize(output):
    rows = []
    for path in sorted(output.glob("*/*/scores.json")):
        record = json.loads(path.read_text())
        metrics = {f"{split}_{m}": v for split in ("validation", "test") for m, v in record.pop(split).items()}
        rows.append({**record, **metrics})
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    by_run = {(r["dataset"], r["percent"], r["seed"], r["method"]): r for r in rows}
    pairs = []
    for (dataset, percent, seed, method), student in sorted(by_run.items()):
        if method != "rankup_distill":
            continue
        control = by_run.get((dataset, percent, seed, "rankup"))
        if control is None:
            continue
        row = {"dataset": dataset, "percent": percent, "seed": seed}
        for key in columns:
            if key.startswith(("validation_", "test_")):
                x, y = student.get(key), control.get(key)
                row["delta_" + key] = x - y if x is not None and y is not None else None
        pairs.append(row)
    if pairs:
        fields = list(dict.fromkeys(key for row in pairs for key in row))
        with (output / "selisih_distilasi_vs_rankup.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(pairs)

    keys = ("dataset", "percent", "method")
    report = ["# Tahap 9 · RankUp dengan kode resmi", "",
              "Checkpoint dipilih berdasarkan MAE validasi dari EMA.",
              "n di bawah adalah jumlah seed yang berhasil disimpan.", "",
              "| Dataset | Label | Metode | n | Validasi MAE | Test MAE (SD) | Test RMSE | Test Spearman | Test QWK |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for dataset, percent, method in sorted({tuple(row[key] for key in keys) for row in rows}):
        group = [row for row in rows if tuple(row[key] for key in keys) == (dataset, percent, method)]

        def metric(name):
            vals = [row.get(name) for row in group if row.get(name) is not None]
            return f"{mean(vals):.5f}" if vals else "—"

        errors = [row["test_mae"] for row in group]
        sd = f" ({stdev(errors):.5f})" if len(errors) > 1 else ""
        rmse = mean(math.sqrt(row["test_mse"]) for row in group)
        report.append(f"| {dataset} | {percent}% | {method} | {len(group)} | {metric('validation_mae')} | "
                      f"{metric('test_mae')}{sd} | {rmse:.5f} | {metric('test_spearman')} | {metric('test_qwk_calibrated')} |")
    (output / "ringkasan.md").write_text("\n".join(report) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--raw", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--percent", nargs="+", type=int, choices=(1, 10, 30), default=(1, 10, 30))
    parser.add_argument("--seed", nargs="+", type=int, default=(42, 123, 456))
    parser.add_argument("--method", nargs="+", choices=(*METHODS, "rankup_distill"), default=METHODS)
    parser.add_argument("--latent-op", choices=LATENT_OPS, default="gaussian")
    parser.add_argument("--distill-weight", type=float, default=1.0)
    parser.add_argument("--optuna-trials", type=int, default=0)
    parser.add_argument("--noise-grid", action="store_true")
    parser.add_argument("--grid-smoke", action="store_true")
    parser.add_argument("--grid-results", type=Path)
    parser.add_argument("--grid-pilot", action="store_true")
    parser.add_argument("--tune-steps", type=int, default=512)
    parser.add_argument("--tune-only", action="store_true")
    parser.add_argument("--steps", type=int, default=3072)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parallel-gpus", type=int, default=2)
    parser.add_argument("--worker-config", type=Path)
    args = parser.parse_args()
    if args.worker_config:
        run_worker(json.loads(args.worker_config.read_text()))
        return
    if args.noise_grid:
        print("Stage 9 runner: RankUp + distillation Gaussian weak/strong grid", flush=True)
    else:
        print("Stage 9 runner: non-finite Optuna trial handling enabled", flush=True)
    if args.steps < 1 or args.context < 1 or args.chunk < 1:
        parser.error("steps, context and chunk must be positive")
    if args.parallel_gpus < 1:
        parser.error("parallel-gpus must be at least 1")
    if args.grid_smoke and not args.noise_grid:
        parser.error("--grid-smoke requires --noise-grid")
    if args.grid_results and (args.noise_grid or args.optuna_trials or not set(args.method) <= set(BASE_METHODS)):
        parser.error("--grid-results is for RankUp and RankUp + distillation with fixed noise")
    if args.grid_pilot and (not args.grid_results or tuple(args.method) != ("rankup_distill",)
                            or tuple(args.percent) != (1,) or tuple(args.seed) != (42,)):
        parser.error("--grid-pilot requires --grid-results --method rankup_distill --percent 1 --seed 42")
    winners = select_grid_winners(args.grid_results, args.dataset, args.latent_op, args.percent[0]) if args.grid_results else {}
    if args.noise_grid and (tuple(args.method) != ("rankup_distill",) or args.optuna_trials or args.tune_only
                            or len(args.percent) != 1 or tuple(args.seed) != (42,)):
        parser.error("--noise-grid requires --method rankup_distill, one --percent and --seed 42")
    if not math.isfinite(args.distill_weight) or args.distill_weight <= 0:
        parser.error("--distill-weight must be finite and positive")
    if args.optuna_trials < 0 or args.tune_steps < 1 or (args.tune_only and not args.optuna_trials):
        parser.error("Optuna requires non-negative trials, positive tune steps and trials for tune-only.")
    if args.optuna_trials and not set(args.method) <= set(BASE_METHODS):
        parser.error("Latent Gaussian-noise tuning supports rankup and rankup_distill only.")
    if set(args.method) & {"rda", "rankuprda"} and args.steps <= EPOCH_STEPS:
        parser.error("--steps must be greater than 1024 so the official RDA activates after epoch zero")
    args.out.mkdir(parents=True, exist_ok=True)
    sources = data_inputs(args)
    stage7, wine, elevator = sources
    hashed = {f"raw/{path.name}": digest(path) for path in (wine, elevator / "X.npy", elevator / "y.npy")}
    input_percents = set(args.percent)
    if args.optuna_trials:
        input_percents.add(OPTUNA_LABEL_PERCENT)
    for dataset in set(args.dataset) & set(DATASETS[:2]):
        for percent in sorted(input_percents):
            directory = stage7 / f"label_{percent:02}" / dataset
            for name in ("manifest.json", *(split + ".npz" for split in SPLITS)):
                hashed[f"stage7/label_{percent:02}/{dataset}/{name}"] = digest(directory / name)
    checkpoint = weights(args.out.parent, args.weights)
    config = {"upstream": UPSTREAM, "steps": args.steps, "chunk": args.chunk, "device": args.device,
              "parallel_gpus": len(gpu_ids(args)),
              "context_train": args.context, "save_checkpoints": args.save_checkpoints,
              "datasets": list(args.dataset), "percents": list(args.percent), "seeds": list(args.seed),
              "methods": list(args.method), "distill_weight": args.distill_weight, "input_sha256": hashed, "weights_sha256": digest(checkpoint),
              "epoch_steps": EPOCH_STEPS, "upstream_hyperparameters": {"lr": 0.01, "batch": 32, "uratio": 7,
                  "ema": 0.999, "arc_weight": 0.2, "arc_ulb": 1.0, "rda_warmup": 0.4, "rda_refine": 1024,
                  "confidence": 0.95, "temperature": 0.5},
              "code_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                  (Path(__file__).name, "tabpfn_konteks.py", "stage8_common.py")}}
    config["latent_augmentation"] = (
        {"operator": args.latent_op, "trials": args.optuna_trials, "tune_steps": args.tune_steps,
         "tune_seed": OPTUNA_SEED, "tune_label_percent": OPTUNA_LABEL_PERCENT,
         "sampler": {"name": "TPESampler", "worker_seeds": [OPTUNA_SEED + i for i in range(len(gpu_ids(args)) or 1)],
                     "n_startup_trials": 10, "constant_liar": True},
         "noise_ranges": {key: list(value) for key, value in NOISE_RANGES.items()}}
        if args.optuna_trials else None
    )
    if args.noise_grid:
        pairs = grid_for(args.latent_op)[:1] if args.grid_smoke else grid_for(args.latent_op)
        config["latent_augmentation"] = {"operator": args.latent_op, "grid": pairs}
    if args.grid_results:
        config["latent_augmentation"] = {"operator": args.latent_op,
                                         "grid_csv_sha256": digest(args.grid_results), "selected": winners,
                                         "validation_only": args.grid_pilot}
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output config differs. Set a distinct RUN_ID.")
    dump(config_path, config)
    if args.grid_results:
        dump(args.out / "best_augmentations.json", winners)
    if args.noise_grid:
        payload = {"mode": "noise_grid", "datasets": args.dataset, "percent": args.percent[0],
                   "latent_op": args.latent_op, "out": str(args.out),
                   "upstream": str(args.upstream), "checkpoint": str(checkpoint), "steps": args.steps,
                   "context": args.context, "chunk": args.chunk, "device": args.device,
                   "distill_weight": args.distill_weight, "pairs": pairs,
                   "save_checkpoints": args.save_checkpoints,
                   "data": str(args.data) if args.data else None, "raw": str(args.raw)}
        devices = gpu_ids(args) or [None]
        try:
            processes = [start_worker({**payload, "worker_id": i, "pairs": pairs[i::len(devices)]}, gpu)
                         for i, gpu in enumerate(devices) if pairs[i::len(devices)]]
            failures = wait_workers(processes)
            if failures:
                raise failures[0]
        finally:
            rows = [json.loads(path.read_text()) for path in sorted(args.out.glob("grid/*/*/result.json"))]
            if rows:
                with (args.out / "validation_grid.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
        return
    upstream = official(args.upstream)
    try:
        for dataset in args.dataset:
            if args.optuna_trials:
                winners[dataset] = choose_augmentation(dataset, args, sources, upstream, checkpoint)
                dump(args.out / "best_augmentations.json", winners)
            if args.tune_only:
                continue
        if not args.tune_only:
            jobs = [{"dataset": dataset, "percent": percent, "seed": seed,
                     "augmentation": winners.get(dataset)}
                    for dataset in args.dataset for percent in args.percent for seed in args.seed]
            devices = gpu_ids(args)
            if len(devices) > 1:
                partitions = [jobs[index::len(devices)] for index in range(len(devices))]
                processes = []
                for worker_id, (gpu, worker_jobs) in enumerate(zip(devices, partitions, strict=True)):
                    payload = {
                        "mode": "final", "worker_id": worker_id, "jobs": worker_jobs,
                        "out": str(args.out), "data": str(args.data) if args.data else None,
                        "raw": str(args.raw), "upstream": str(args.upstream),
                        "checkpoint": str(checkpoint), "steps": args.steps, "context": args.context,
                        "chunk": args.chunk, "method": args.method,
                        "distill_weight": args.distill_weight, "save_checkpoints": args.save_checkpoints,
                        "grid_pilot": args.grid_pilot,
                        "device": "cuda:0",
                    }
                    processes.append(start_worker(payload, gpu))
                failures = wait_workers(processes)
                if failures:
                    raise failures[0]
            else:
                for job in jobs:
                    run_group(job["dataset"], job["percent"], job["seed"], args, sources, upstream,
                              checkpoint, job["augmentation"])
    finally:
        if not args.grid_pilot:
            summarize(args.out)


if __name__ == "__main__":
    main()
