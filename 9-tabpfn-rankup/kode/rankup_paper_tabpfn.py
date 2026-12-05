"""Run the official RankUp training steps with the native TabPFN regressor."""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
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

from tabpfn_konteks import (
    atomic_npz, digest, evaluate, make_model, read_data, teacher,
    SPLITS, stratified_subset, weights,
)

UPSTREAM = "7ed6d267783d9dc8f99ae8188b126d125bf3ab79"
DATASETS = ("nhanes", "superconductivity", "wine_quality_red", "elevators_ssdkl")
METHODS = ("tabpfn", "supervised", "rda", "rankup", "rankuprda")
BASE_METHODS = ("rankup", "rankup_distill")
EPOCH_STEPS = 1024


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

    def context(self, x, y):
        self.xc, self.yc = x, y[:, None]
        self.context_center = self.yc.mean()
        self.context_scale = self.yc.std(unbiased=False).clamp_min(1e-6)
        self.yc = (self.yc - self.context_center) / self.context_scale

    def readout(self, logits):
        return self.distribution.mean(logits[:, 0].float()) * self.context_scale + self.context_center

    def forward(self, query):
        rows = torch.cat((self.xc, query))[:, None, :]
        output = self.native(rows, self.yc, "regression", only_return_standard_out=False,
                             performance_options=self.train_options)
        return {"logits": self.readout(output["standard"]), "feat": output["test_embeddings"][:, 0]}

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


def train(method, official_defs, splits, checkpoint, seed, args, folder, checkpoint_folder, teacher_unl=None):
    torch.manual_seed(seed)
    device = args.device
    x_lab, y_lab = splits["train_labeled"]
    _, y_val = splits["validation"]
    data = {key: torch.as_tensor(splits[key][0], device=device) for key in SPLITS}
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
                    out, stats = algorithm.train_step(data["train_labeled"][il], labels[il], iu, unl, unl)
                    stats["arc_acceptance"] = algorithm.acceptance
                loss = out["loss"]
                if teacher_targets is not None:
                    # The last forward in official RankUp.train_step is the strong view.
                    distill_loss = F.mse_loss(last_prediction.pop(), teacher_targets[iu])
                    stats["rankup_total_loss"] = loss.detach()
                    loss = loss + args.distill_weight * distill_loss
                    stats["distillation_mse"] = distill_loss.detach()
                    stats["total_loss"] = loss.detach()
            loss.backward()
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
                     **{name: float(value) for name, value in stats.items()}}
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
    return predict("validation"), predict("test"), best_step


def run_group(dataset, percent, seed, args, source, upstream, checkpoint):
    group = args.out / f"{dataset}_{percent:02}_s{seed}"
    group.mkdir(exist_ok=True)
    if all((group / method / "scores.json").exists() for method in args.method):
        print(f"Resume: {group.name} complete", flush=True)
        return
    stage7, wine, elevator = source
    if dataset in DATASETS[:2]:
        task, splits, levels = read_data(stage7, dataset, percent)
    else:
        task, splits, levels, ids = new_split(dataset, wine, elevator, percent)
        atomic_npz(group / "split_rows.npz", ids)
    _, y_lab = splits["train_labeled"]
    _, y_val = splits["validation"]
    _, y_test = splits["test"]
    n_unl = len(splits["train_unlabeled"][0])
    dump(group / "split.json", {"dataset": dataset, "pct": percent, "seed": seed,
        "n_lab": len(y_lab), "n_unl": n_unl, "n_val": len(y_val), "n_test": len(y_test),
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
                                        teacher_unl if method == "rankup_distill" else None)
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
    parser.add_argument("--distill-weight", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=3072)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.steps < 1 or args.context < 1 or args.chunk < 1:
        parser.error("steps, context and chunk must be positive")
    if not math.isfinite(args.distill_weight) or args.distill_weight <= 0:
        parser.error("--distill-weight must be finite and positive")
    if set(args.method) & {"rda", "rankuprda"} and args.steps <= EPOCH_STEPS:
        parser.error("--steps must be greater than 1024 so the official RDA activates after epoch zero")
    args.out.mkdir(parents=True, exist_ok=True)
    sources = data_inputs(args)
    stage7, wine, elevator = sources
    hashed = {f"raw/{path.name}": digest(path) for path in (wine, elevator / "X.npy", elevator / "y.npy")}
    for dataset in set(args.dataset) & set(DATASETS[:2]):
        for percent in args.percent:
            directory = stage7 / f"label_{percent:02}" / dataset
            for name in ("manifest.json", *(split + ".npz" for split in SPLITS)):
                hashed[f"stage7/label_{percent:02}/{dataset}/{name}"] = digest(directory / name)
    checkpoint = weights(args.out.parent, args.weights)
    config = {"upstream": UPSTREAM, "steps": args.steps, "chunk": args.chunk, "device": args.device,
              "context_train": args.context, "save_checkpoints": args.save_checkpoints,
              "datasets": list(args.dataset), "percents": list(args.percent), "seeds": list(args.seed),
              "methods": list(args.method), "distill_weight": args.distill_weight, "input_sha256": hashed, "weights_sha256": digest(checkpoint),
              "epoch_steps": EPOCH_STEPS, "upstream_hyperparameters": {"lr": 0.01, "batch": 32, "uratio": 7,
                  "ema": 0.999, "arc_weight": 0.2, "arc_ulb": 1.0, "rda_warmup": 0.4, "rda_refine": 1024,
                  "confidence": 0.95, "temperature": 0.5},
              "code_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                  (Path(__file__).name, "tabpfn_konteks.py", "stage8_common.py")}}
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output config differs. Set a distinct RUN_ID.")
    dump(config_path, config)
    upstream = official(args.upstream)
    try:
        for dataset in args.dataset:
            for percent in args.percent:
                for seed in args.seed:
                    run_group(dataset, percent, seed, args, sources, upstream, checkpoint)
    finally:
        summarize(args.out)


if __name__ == "__main__":
    main()
