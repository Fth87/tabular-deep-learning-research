"""Stage 6 RCUS with the original training step and TabPFN's native readout."""

import argparse
import ast
from contextlib import nullcontext
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.model_selection import KFold, StratifiedKFold
from tabpfn.architectures.interface import PerformanceOptions
from tabpfn.model_loading import load_model
from torch import nn
from torch.nn import functional as F

from stage8_common import scores
from tabpfn_konteks import atomic_npz, digest, read_data, save_json, weights

ROOT = "semilearn/"
COMMIT = "e79e53f7555d188435869d24e700ec7fe45cca33"
DATASETS = ("nhanes", "pendigits", "superconductivity")
BATCH, URATIO = 32, 7
TOTAL, INTERVAL = 12000, 100


def load_reference(repo, stage6_cls=None):
    # Import the pinned definitions without importing the image/audio training stack.
    env = {"torch": torch, "np": np, "nn": nn, "F": F, "Hook": object}
    def load(path, names, owner=None):
        path = repo / ROOT / path
        tree = ast.parse(path.read_text())
        if owner:
            tree = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
        nodes = {n.name: n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
        exec(compile(ast.Module(body=[nodes[n] for n in names], type_ignores=[]),
                     str(path), "exec"), env)

    load("core/criterions/cross_entropy.py", ("ce_loss", "CELoss"))
    load("core/criterions/cls_consistency.py", ("cls_consistency_loss", "ClsConsistencyLoss"))
    load("algorithms/hooks/masking.py", ("MaskingHook", "FixedThresholdingHook"))
    load("algorithms/hooks/pseudo_label.py", ("PseudoLabelingHook",))
    load("core/utils/misc.py", ("Bn_Controller", "EMA"))
    load("nets/utils.py", ("init_weights",))
    load("core/algorithmbase.py", ("compute_prob", "process_out_dict", "process_log_dict"), "AlgorithmBase")
    load("algorithms/rcus/rcus.py", ("init", "train_step", "arc_manifold_mixup"), "RCUS")
    load("algorithms/rcus/rankup_net.py", ("compute_rank_logits",), "RankUp_Net")
    if stage6_cls is not None:
        load(stage6_cls, ("weak_targets",), "TabularCls")
        load(stage6_cls, ("train_step", "class_mixup"), "TabularRCUSCls")
    return env


class RankAdapter(nn.Module):
    def __init__(self, backbone, distribution, ref, head_only=False):
        super().__init__()
        self.backbone = backbone
        self.distribution = distribution
        backbone.heads.mlp_classification.requires_grad_(False)
        backbone.heads.many_class_decoder.requires_grad_(False)
        backbone.col_y_encoder["multiclass"].requires_grad_(False)
        backbone.icl_y_encoder["multiclass"].requires_grad_(False)
        if head_only:
            backbone.requires_grad_(False)
            backbone.heads.mlp_regression.requires_grad_(True)
            backbone.heads.output_projection.requires_grad_(True)
        self.arc_classifier = nn.Linear(backbone.icl_emsize, 2)
        self.arc_classifier.apply(ref["init_weights"])
        self.compute_rank = ref["compute_rank_logits"]
        self.train_options = PerformanceOptions(force_recompute_layer=not head_only, use_chunkwise_inference=False)
        self.eval_options = PerformanceOptions(use_chunkwise_inference=True)

    def context(self, features, y):
        self.xc = features
        self.center = y.mean()
        self.scale = y.std(unbiased=False).clamp_min(1e-6)
        self.yc = ((y - self.center) / self.scale)[:, None]

    def regression(self, logits):
        return self.distribution.mean(logits[:, 0].float()) * self.scale + self.center

    def forward(self, query, use_arc=False, targets=None):
        rows = torch.cat((self.xc, query))[:, None, :]
        if use_arc:
            out = self.backbone(rows, self.yc, "regression", only_return_standard_out=False,
                                performance_options=self.train_options)
            emb = out["test_embeddings"][:, 0]
            arc = self.arc_classifier(emb)
            logits_mat, targets_mat = self.compute_rank(self, arc, targets)
            return {"logits": self.regression(out["standard"]), "feat": emb,
                    "logits_mat": logits_mat, "targets_mat": targets_mat, "logits_arc": arc}
        return self.regression(self.backbone(rows, self.yc, "regression", performance_options=self.eval_options))

    @torch.no_grad()
    def predict(self, features, chunk):
        parts = []
        cache = None
        for x in features.split(chunk):
            rows = (torch.cat((self.xc, x)) if cache is None else x)[:, None, :]
            logits, cache = self.backbone(
                rows, self.yc, "regression", kv_cache=cache, return_kv_cache=True,
                x_is_test_only=cache is not None, performance_options=self.eval_options)
            parts.append(self.regression(logits))
        return torch.cat(parts)


class ClassAdapter(nn.Module):
    def __init__(self, native, n_classes, head_only=False):
        super().__init__()
        self.native = native
        self.n_classes = n_classes
        self.regressor = SimpleNamespace(out_features=n_classes)
        self.native.heads.mlp_regression.requires_grad_(False)
        self.native.heads.output_projection.requires_grad_(False)
        self.native.col_y_encoder["regression"].requires_grad_(False)
        self.native.icl_y_encoder["regression"].requires_grad_(False)
        if head_only:
            native.requires_grad_(False)
            native.heads.mlp_classification.requires_grad_(True)
            native.heads.many_class_decoder.requires_grad_(True)
        self.train_options = PerformanceOptions(force_recompute_layer=not head_only, use_chunkwise_inference=False)
        self.eval_options = PerformanceOptions(use_chunkwise_inference=True)

    @property
    def backbone(self):
        return self

    def context(self, x, y):
        self.xc, self.yc = x, y.float()[:, None]

    def decode(self, features, keys):
        output = self.native.heads(keys, features.unsqueeze(0), self.yc.T, task_type="multiclass",
                                   num_present_classes=self.n_classes)
        return output[:, 0, :self.n_classes].float()

    def forward(self, query, only_fc=False):
        if only_fc:
            # Stage 6 calls the same decoder on a matrix of mixed query pairs.
            parts = [torch.utils.checkpoint.checkpoint(self.decode, chunk, self.keys, use_reentrant=False)
                     for chunk in query.flatten(0, 1).split(512)]
            return torch.cat(parts).reshape(*query.shape[:-1], self.n_classes)
        out = self.native(torch.cat((self.xc, query))[:, None, :], self.yc, "multiclass",
                          only_return_standard_out=False, performance_options=self.train_options)
        self.keys = self.native.heads.project_decoder_keys(out["train_embeddings"].transpose(0, 1))
        return {"logits": out["standard"][:, 0, :self.n_classes].float(), "feat": out["test_embeddings"][:, 0]}

    @torch.no_grad()
    def predict(self, features, chunk):
        parts = []
        cache = None
        for query in features.split(chunk):
            rows = (torch.cat((self.xc, query)) if cache is None else query)[:, None, :]
            logits, cache = self.native(rows, self.yc, "multiclass", kv_cache=cache, return_kv_cache=True,
                                        x_is_test_only=cache is not None, performance_options=self.eval_options)
            parts.append(logits[:, 0, :self.n_classes].argmax(-1))
        return torch.cat(parts)


def algorithm(ref, model):
    methods = ("train_step", "arc_manifold_mixup", "compute_prob", "process_out_dict", "process_log_dict",
               "class_mixup", "weak_targets")
    rcus = type("RCUS", (), {key: ref[key] for key in methods if key in ref})()
    rcus.model = model
    rcus.amp_cm, rcus.reg_loss, rcus.ulb_loss_ratio = nullcontext, F.l1_loss, 1.0
    rcus.bn_controller = ref["Bn_Controller"]()
    rcus.ce_loss = ref["CELoss"]()
    rcus.cls_consistency_loss = ref["ClsConsistencyLoss"]()
    ref["init"](rcus, arc_ulb_loss_ratio=1.0, arc_lb_loss_ratio=0.2, T=0.5,
                p_cutoff=0.95, hard_label=True, alpha=0.5)
    threshold = ref["FixedThresholdingHook"]()
    pseudo = ref["PseudoLabelingHook"]()

    def hook(name, hook_name, **kwargs):
        obj = {"MaskingHook": threshold, "PseudoLabelingHook": pseudo}[hook_name]
        return getattr(obj, name)(rcus, **kwargs)

    rcus.call_hook = hook
    return rcus


def fit(ref, path, splits, task, seed, context_rows, steps, chunk, folder, head_only=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    x, y = splits["train_labeled"]
    classification = task == "classification"
    labels = y if classification else None
    u = splits["train_unlabeled"][0]
    xv, yv = splits["validation"]
    xt, yt = splits["test"]
    x, u, xv, xt, y = [torch.from_numpy(a).cuda() for a in (x, u, xv, xt, y)]
    if classification:
        native, _, _, _ = load_model(path=path, estimator_type="classifier")
        model = ClassAdapter(native, len(np.unique(labels)), head_only=head_only).cuda()
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    else:
        y_min = y.min()
        y_span = (y.max() - y_min).clamp_min(1e-6)
        y = (y - y_min) / y_span
        native, distribution, _, _ = load_model(path=path, estimator_type="regressor")
        model = RankAdapter(native, distribution, ref, head_only=head_only).cuda()
        splitter = KFold(n_splits=5, shuffle=True, random_state=seed)
    rcus = algorithm(ref, model)
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    name_prefix = "native." if classification else "backbone."
    backbone_params = {name: param for name, param in native.named_parameters() if not name.startswith("heads.")}
    backbone_trainable = sum(param.numel() for param in backbone_params.values() if param.requires_grad)
    if head_only and backbone_trainable:
        raise RuntimeError("Mode head-only memerlukan seluruh backbone beku.")
    tracked = next(iter(native.icl_blocks[0].parameters())) if head_only else None
    tracked_initial = tracked.detach().clone() if tracked is not None else None
    optim = torch.optim.AdamW(trainable.values(), lr=2e-3,
                              weight_decay=3e-4, foreach=False)
    # Keep the official EMA update off frozen tensors, avoiding roundoff drift.
    ema_model = SimpleNamespace(named_parameters=trainable.items) if head_only else model
    ema = ref["EMA"](ema_model, 0.999)
    ema.register()

    def checkpoint_parameters():
        if head_only:
            return {name: param.detach() for name, param in trainable.items()}
        return model.state_dict()

    def restore_parameters(parameters):
        if head_only and parameters.keys() != trainable.keys():
            raise ValueError("Parameter checkpoint head-only tidak cocok.")
        model.load_state_dict(parameters, strict=not head_only)
    folds = list(splitter.split(np.arange(len(x)), labels))
    all_x = torch.cat((x, u))
    all_u_ids = np.arange(len(x), len(all_x))
    best_mae, best_step, history = float("inf"), 0, []
    update_proof = {}
    state = folder / "training_state.pt"
    start_step = 0
    if state.is_file():
        resume = torch.load(state, map_location="cpu", weights_only=False)
        restore_parameters(resume["model"])
        optim.load_state_dict(resume["optim"])
        ema.shadow = {name: tensor.cuda() for name, tensor in resume["ema"].items()}
        start_step, history, best_mae, best_step = (resume[k] for k in ("step", "history", "best_mae", "best_step"))
        rng.bit_generator.state = resume["rng"]
        update_proof = resume["first_updates"]
        np.random.set_state(resume["numpy"])
        torch.cuda.set_rng_state(resume["cuda_rng"])
        del resume

    def idx(a):
        return torch.as_tensor(a, device="cuda", dtype=torch.long)

    def predict(features):
        model.eval()
        model.context(x, y)
        pred = model.predict(features, chunk)
        return (pred if classification else pred * y_span + y_min).cpu().numpy()

    for it in range(start_step + 1, steps + 1):
        model.train()
        context, available = folds[(it - 1) % len(folds)]
        if context_rows and len(context) > context_rows:
            if classification:
                order = rng.permutation(context)
                mandatory = order[np.unique(labels[order], return_index=True)[1]]
                extra = order[~np.isin(order, mandatory)][:context_rows - len(mandatory)]
                context = np.concatenate((mandatory, extra))
            else:
                context = rng.choice(context, size=context_rows, replace=False)
        labeled = rng.choice(available, size=BATCH, replace=True)
        non_context = np.setdiff1d(np.arange(len(x)), context)
        unlabeled = rng.choice(np.concatenate((all_u_ids, non_context)), size=BATCH * URATIO, replace=True)
        model.context(x[idx(context)], y[idx(context)])
        xu = all_x[idx(unlabeled)]
        out, log = rcus.train_step(x[idx(labeled)], y[idx(labeled)], idx(unlabeled), xu, xu)
        optim.zero_grad(set_to_none=True)
        out["loss"].backward()
        if it == 1:
            probes = {}
            decoder = "many_class_decoder" if classification else "output_projection"
            probes_by_role = {"native_decoder": f"{name_prefix}heads.{decoder}."}
            if not head_only:
                probes_by_role["backbone"] = f"{name_prefix}icl_blocks."
            if not classification:
                probes_by_role["arc"] = "arc_classifier."
            for role, prefix in probes_by_role.items():
                name, param = next((n, p) for n, p in trainable.items()
                                   if n.startswith(prefix) and p.grad is not None and torch.count_nonzero(p.grad).item())
                probes[role] = (name, param, param.detach().clone())
        optim.step()
        if it == 1:
            for role, (name, param, before) in probes.items():
                change = (param.detach() - before).abs().max().item()
                if not np.isfinite(change) or change == 0:
                    raise RuntimeError(f"Bobot {role} tidak berubah secara valid pada langkah pertama.")
                update_proof[role] = {"parameter": name, "max_abs_change": change}
            del probes
        ema.update()
        if it % INTERVAL == 0 or it == steps:
            ema.apply_shadow()
            pv = predict(xv)
            if classification:
                macro_f1 = scores(task, yv, pv)["macro_f1"]
                criterion = 1 - macro_f1
                selection = {"validation_macro_f1": macro_f1}
            else:
                criterion = float(np.abs(pv - yv).mean())
                selection = {"validation_mae": criterion}
            if not np.isfinite(criterion):
                raise FloatingPointError(f"Skor validasi nonfinite pada langkah {it}.")
            if criterion < best_mae:
                best_step, best_mae = it, criterion
                best_file = folder / f"best_state_{it}.pt"
                tmp = best_file.with_suffix(".tmp")
                torch.save(checkpoint_parameters(), tmp)
                tmp.replace(best_file)
            ema.restore()
            history.append({"step": it, **selection, **log})
            print(f"step {it}/{steps} · {selection}", flush=True)
            save = {"model": checkpoint_parameters(), "ema": ema.shadow, "optim": optim.state_dict(),
                    "step": it, "history": history, "best_step": best_step, "best_mae": best_mae,
                    "first_updates": update_proof,
                    "rng": rng.bit_generator.state, "numpy": np.random.get_state(), "cuda_rng": torch.cuda.get_rng_state()}
            tmp = state.with_suffix(".tmp")
            torch.save(save, tmp)
            tmp.replace(state)
            del save
            for old in folder.glob("best_state_*.pt"):
                if old.name != f"best_state_{best_step}.pt":
                    old.unlink()
    best_file = folder / f"best_state_{best_step}.pt"
    restore_parameters(torch.load(best_file, map_location="cpu", weights_only=True))
    if head_only and not torch.equal(tracked, tracked_initial):
        raise RuntimeError("Bobot ICL pada backbone beku berubah.")
    metadata = {"best_step": best_step, "history": history, "first_updates": update_proof,
                "backbone_trainable": backbone_trainable,
                "trainable_parameters": sum(param.numel() for param in trainable.values())}
    return predict(xv), predict(xt), metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--stage6-cls", type=Path)
    parser.add_argument("--scope", choices=("backbone", "head"), default="backbone")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", default="")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--percent", choices=(1, 10, 30), type=int, required=True)
    parser.add_argument("--seed", choices=(42, 123, 456), type=int, required=True)
    parser.add_argument("--steps", type=int, default=TOTAL)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--chunk", type=int, default=256)
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.chunk) < 1 or args.context < 0:
        parser.error("Aktifkan GPU dan gunakan steps/chunk positif serta context >= 0.")
    os.environ["TABPFN_MODEL_CACHE_SIZE"] = "0"
    if args.dataset == "pendigits" and (args.stage6_cls is None or 0 < args.context < 10):
        parser.error("Pen Digits membutuhkan kode cabang tahap 6 dan konteks minimal 10 atau 0.")
    cls_source = args.stage6_cls.resolve() if args.dataset == "pendigits" else None
    ref = load_reference(args.repo, cls_source)
    path = weights(Path("/tmp/tabpfn_rcus_original"), args.weights)
    args.out.mkdir(parents=True, exist_ok=True)
    files = args.data / f"label_{args.percent:02d}" / args.dataset
    config = {"dataset": args.dataset, "percent": args.percent, "seed": args.seed, "steps": args.steps,
              "context": args.context, "chunk": args.chunk, "commit": COMMIT, "weights_sha256": digest(path),
              "split_sha256": {p.name: digest(p) for p in sorted(files.iterdir()) if p.suffix in (".npz", ".json")}}
    if args.scope == "head":
        config["scope"] = args.scope
    if cls_source is not None:
        config["stage6_cls_sha256"] = digest(cls_source)
    cfg = args.out / "config.json"
    if cfg.exists() and config != json.loads(cfg.read_text()):
        raise ValueError("Konfigurasi berbeda dari checkpoint tersimpan.")
    save_json(cfg, config)
    task, splits, levels = read_data(args.data, args.dataset, args.percent)
    done = args.out / "tabpfn_ssr_rcus.json"
    if not done.exists():
        _, yv = splits["validation"]
        _, yt = splits["test"]
        pv, pt, meta = fit(ref, path, splits, task, args.seed, args.context, args.steps, args.chunk,
                           args.out, head_only=args.scope == "head")
        result = {split: {k: float(v) if np.isfinite(v) else None for k, v in scores(task, target, pred, levels).items()}
                  for split, target, pred in (("validation", yv, pv), ("test", yt, pt))}
        atomic_npz(args.out / "tabpfn_ssr_rcus.npz", {"validation": pv, "test": pt, "yv": yv, "yt": yt}, compress=True)
        save_json(done, {"scores": result, **meta})
    metrics = json.loads(done.read_text())["scores"]
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
