"""Compare native fine-tuning scopes on the three tabular splits."""

import argparse
import gc
import json
import logging
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, f1_score, mean_squared_error
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion
from tabpfn.finetuning.finetuned_base import EvalResult
from tabpfn.finetuning.finetuned_classifier import FinetunedTabPFNClassifier
from tabpfn.finetuning.finetuned_regressor import FinetunedTabPFNRegressor
from tabpfn.finetuning.train_util import clone_model_for_evaluation
from torch import nn

from tabpfn_konteks import (
    DATASETS, METRIC, TABPFN_VERSION, atomic_npz, calibrate, digest, evaluate, find_data, read_data,
    save_json, split_files, teacher, weights,
)

METHODS = ("tabpfn", "head_only", "diagscale", "full")
INFERENCE_CONFIG = {"ENABLE_GPU_PREPROCESSING": False, "TRANSFORM_TEXT": False,
                    "TRANSFORM_DATES": False, "SUBSAMPLE_SAMPLES": None}


class DiagScale(nn.Module):
    def __init__(self, scaling):
        super().__init__()
        self.scaling = scaling
        self.delta = nn.Parameter(torch.zeros(scaling.num_heads, scaling.head_dim))

    def forward(self, query, length):
        scaled = self.scaling(query, length)
        return scaled * (1 + self.delta.to(scaled.dtype))


class ScopedEstimator:
    def _initialize_model_variables(self):
        byte_size = super()._initialize_model_variables()
        model = self.model_
        if self.scope == "head_only":
            model.requires_grad_(False)
            modules = ((model.heads.mlp_classification, model.heads.many_class_decoder)
                       if self.estimator_type == "classifier"
                       else (model.heads.mlp_regression, model.heads.output_projection))
            for module in modules:
                module.requires_grad_(True)
        elif self.scope == "diagscale":
            model.requires_grad_(False)
            for block in model.icl_blocks[-2:]:
                attention = block.icl_attention
                scaling = attention.softmax_scaling_layer
                if scaling is None:
                    raise RuntimeError("Blok ICL tidak memiliki modul skala query.")
                if not isinstance(scaling, DiagScale):
                    attention.softmax_scaling_layer = DiagScale(scaling).to(next(model.parameters()).device)
                attention.softmax_scaling_layer.delta.requires_grad_(True)
        return byte_size


class ScopedClassifier(ScopedEstimator, TabPFNClassifier):
    pass


class ScopedRegressor(ScopedEstimator, TabPFNRegressor):
    pass


class ProjectFineTuner:
    @property
    def _metric_name(self):
        return self.metric

    def _create_estimator(self, config):
        cls = ScopedClassifier if self.task == "classification" else ScopedRegressor
        estimator = cls.create_default_for_version(
            self.finetune_model_version, **config, fit_mode="batched", differentiable_input=False
        )
        estimator.scope = self.scope
        return estimator

    def _evaluate_model(self, eval_config, x_train, y_train, x_val, y_val):
        cls = TabPFNClassifier if self.task == "classification" else TabPFNRegressor
        model = clone_model_for_evaluation(self.finetuned_estimator_, eval_config, cls)
        model.fit(x_train, y_train)
        p = teacher(model, x_val, self.task, self.query_chunk)
        if self.task == "classification":
            score = f1_score(y_val, model.classes_[p.argmax(1)], average="macro", zero_division=0)
        elif self.levels is not None:
            cutoffs = calibrate(y_val, p, self.levels)
            ordinal = self.levels[np.searchsorted(cutoffs, p, side="right")]
            score = cohen_kappa_score(y_val, ordinal, labels=self.levels, weights="quadratic")
        else:
            score = mean_squared_error(y_val, p)
        if not np.isfinite(score):
            raise ValueError(f"{self.metric} validasi tidak finite.")
        return EvalResult(primary=float(score) * self.direction)

    def _is_improvement(self, current, best):
        return current > best + self.min_delta

    def _get_initial_best_metric(self):
        return -np.inf

    def _log_epoch_evaluation(self, epoch, eval_result, mean_train_loss):
        loss = float(mean_train_loss) if mean_train_loss is not None and np.isfinite(mean_train_loss) else None
        score = eval_result.primary * self.direction
        self.history.append({"epoch": epoch + 1, "validation_score": score, "mean_train_loss": loss})
        print(f"{self.scope} epoch {epoch + 1} {self.metric} val={score:.6f}", flush=True)


class ProjectClassifier(ProjectFineTuner, FinetunedTabPFNClassifier):
    pass


class ProjectRegressor(ProjectFineTuner, FinetunedTabPFNRegressor):
    pass


def run_method(args, checkpoint, dataset, task, splits, levels, percent, seed, method):
    metric, direction = METRIC[dataset]
    classification = task == "classification"
    x, y = splits["train_labeled"]
    xv, yv = splits["validation"]
    xt, yt = splits["test"]
    group = args.out / f"{dataset}_{percent:02d}_s{seed}"
    group.mkdir(exist_ok=True)
    path = group / f"{method}.json"
    if path.exists():
        return json.loads(path.read_text())
    print(f"{dataset} {percent}% · seed {seed} · {method}", flush=True)
    history = []
    selected_epoch = 0
    trainable = 0
    if method == "tabpfn":
        cls = TabPFNClassifier if classification else TabPFNRegressor
        model = cls.create_default_for_version(
            ModelVersion.V3_5, model_path=str(checkpoint), device="cuda", random_state=seed,
            n_estimators=args.estimators, auto_scale_n_estimators=False, inference_config=INFERENCE_CONFIG,
        ).fit(x, y)
    else:
        torch.manual_seed(seed)
        cls = ProjectClassifier if classification else ProjectRegressor
        config_key = "extra_classifier_kwargs" if classification else "extra_regressor_kwargs"
        options = {config_key: {"model_path": str(checkpoint), "auto_scale_n_estimators": False,
                                "inference_config": INFERENCE_CONFIG}}
        model = cls(
            model_version=ModelVersion.V3_5, device="cuda", random_state=seed,
            epochs=args.epochs, validation_frequency=args.val_every, early_stopping_patience=3,
            learning_rate=args.learning_rate, min_delta=0.0, n_estimators_finetune=1,
            n_estimators_validation=args.estimators, n_estimators_final_inference=args.estimators,
            use_activation_checkpointing=True, use_lr_scheduler=False,
            n_finetune_ctx_plus_query_samples=args.episode_rows, **options,
        )
        model.scope = method
        model.task, model.levels = task, levels
        model.metric, model.direction = metric, direction
        model.query_chunk = args.chunk
        model.history = history
        model.fit(x, y, X_val=xv, y_val=yv)
        selected_epoch = max(history, key=lambda row: direction * row["validation_score"])["epoch"]
        trainable = sum(p.numel() for p in model.finetuned_estimator_.model_.parameters() if p.requires_grad)
        if trainable == 0:
            raise RuntimeError(f"Tidak ada parameter trainable pada {method}.")
    pv = teacher(model, xv, task, args.chunk)
    pt = teacher(model, xt, task, args.chunk)
    if not all(np.isfinite(p).all() for p in (pv, pt)):
        raise ValueError(f"Prediksi nonfinite pada {method}.")
    metrics, arrays = evaluate(task, levels, yv, yt, pv, pt)
    if history and not np.isclose(metrics["validation"][metric],
                                  direction * max(direction * row["validation_score"] for row in history),
                                  atol=1e-5, rtol=1e-5):
        raise RuntimeError(f"Prediksi checkpoint terpilih tidak cocok dengan histori {method}.")
    atomic_npz(group / f"{method}.npz", arrays, compress=True)
    row = {"dataset": dataset, "percent": percent, "seed": seed, "method": method,
           "selected_epoch": selected_epoch, "trainable_parameters": trainable, "history": history, **metrics}
    save_json(path, row)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return row


def summarize(args, rows):
    save_json(args.out / "results.json", rows)
    report = ["# Fine-tuning TabPFN 3.5", "",
              "Peringkat memakai metrik validasi tiap dataset. Epoch 0 adalah checkpoint awal.", ""]
    table = {(r["dataset"], r["percent"], r["method"], r["seed"]): r for r in rows}

    def fmt(values):
        return f"{mean(values):.4f}" + (f" ± {stdev(values):.4f}" if len(values) > 1 else "")

    for dataset, percent in product(args.datasets, args.percents):
        metric, direction = METRIC[dataset]
        arrow = "↑" if direction == 1 else "↓"
        report.extend([f"## {dataset} · {percent}% · {metric} {arrow}", "",
                       "| Metode | Val | Test | Perbaikan test vs TabPFN | Menang test | Epoch per seed |",
                       "|---|---:|---:|---:|---:|---|"])

        def score(method, split):
            return [table[dataset, percent, method, seed][split][metric] for seed in args.seeds]

        for method in sorted(METHODS, key=lambda m: -direction * mean(score(m, "validation"))):
            val, test = score(method, "validation"), score(method, "test")
            deltas = [direction * (a - b) for a, b in zip(test, score("tabpfn", "test"), strict=True)]
            epochs = ", ".join(str(table[dataset, percent, method, seed]["selected_epoch"]) for seed in args.seeds)
            report.append(f"| {method} | {fmt(val)} | {fmt(test)} | {mean(deltas):+.4f} | "
                          f"{sum(d > 0 for d in deltas)}/{len(deltas)} | {epochs} |")
        report.append("")
    (args.out / "ringkasan.md").write_text("\n".join(report) + "\n")


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", default="")
    parser.add_argument("--weights", default="")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--percents", nargs="+", type=int, choices=(1, 10, 30), default=[1])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--val-every", type=int, default=4)
    parser.add_argument("--estimators", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--episode-rows", type=int, default=256)
    parser.add_argument("--chunk", type=int, default=512)
    args = parser.parse_args()
    if min(args.estimators, args.chunk, args.val_every) < 1 or args.epochs < args.val_every or not 0 < args.learning_rate or args.episode_rows < 50:
        parser.error("Periksa epoch, val-every, estimators, chunk, dan learning rate.")
    if version("tabpfn") != TABPFN_VERSION or not torch.cuda.is_available():
        raise RuntimeError(f"Jalankan dengan GPU dan tabpfn=={TABPFN_VERSION}.")
    data = find_data(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = weights(args.out.parent / ".tabpfn_finetune_cache", args.weights)
    config = {k: getattr(args, k) for k in
              ("datasets", "seeds", "percents", "epochs", "val_every", "estimators", "learning_rate", "chunk", "episode_rows")}
    config.update(tabpfn=TABPFN_VERSION, methods=list(METHODS), checkpoint_sha256=digest(checkpoint),
                  data_sha256={str(p.relative_to(data)): digest(p) for p in split_files(data)
                               if p.parent.name in args.datasets and int(p.parent.parent.name[-2:]) in args.percents},
                  source_sha256={name: digest(Path(__file__).with_name(name)) for name in
                                 ("tabpfn_finetune.py", "tabpfn_konteks.py", "stage8_common.py")})
    path = args.out / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Folder output sudah dipakai konfigurasi lain.")
    save_json(path, config)
    rows = []
    for dataset in args.datasets:
        for percent in args.percents:
            task, splits, levels = read_data(data, dataset, percent)
            for seed in args.seeds:
                for method in METHODS:
                    rows.append(run_method(args, checkpoint, dataset, task, splits, levels, percent, seed, method))
    summarize(args, rows)


if __name__ == "__main__":
    main()
