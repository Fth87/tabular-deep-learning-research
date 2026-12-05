"""Uji CF-MIC end-to-end dengan model sklearn pengganti TabPFN/TabICL (tanpa torch). Jalankan: python test_tabpfn_loop.py"""
import sys, types
from unittest.mock import MagicMock
from pathlib import Path
for m in ("torch", "torch.nn", "torch.nn.functional"):
    sys.modules[m] = MagicMock()
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
import tabpfn_loop as L

class FakeCls:
    def fit(self, x, y):
        self.m = LogisticRegression(max_iter=300).fit(x, y); self.classes_ = self.m.classes_; return self
    def predict_proba(self, x): return self.m.predict_proba(x)
    def predict(self, x): return self.m.predict(x)

class FakeReg:
    def fit(self, x, y):
        self.m = Ridge().fit(x, y); self.sd = float(np.std(y - self.m.predict(x))) + 1e-6
        FakeReg.context_sizes.append(len(x)); return self
    def predict(self, x, output_type="mean", quantiles=None, alphas=None):
        mu = self.m.predict(x)
        if output_type == "mean": return mu
        from scipy.stats import norm
        qs = [mu + self.sd * norm.ppf(q) for q in (quantiles or alphas)]
        return qs if quantiles is not None else np.stack(qs, 1)  # TabPFN: list, TabICL: array
FakeReg.context_sizes = []

L.make_backbone = lambda bb, task, seed, args: FakeCls() if task == "classification" else FakeReg()
L.version = lambda name: "test"
import tempfile
out = Path(tempfile.mkdtemp())
args = types.SimpleNamespace(data=L.find_data(None), out=out, chunk=700, max_unlabeled=600, loops=1,
                             loop_strategies=["hard", "sample"], imputations=2, folds=2, cfmic_strategies=["sample"],
                             unlabeled_ratio=0, refresh_rounds=1)
for ds in ("pendigits", "nhanes", "superconductivity"):
    for seed in L.SEEDS:
        for bb in L.BACKBONES:
            L.run_group(args, bb, ds, 1, seed, out / "results_gpu0.jsonl", set())
rows = L.read_jsonl(out / "results_gpu0.jsonl")
assert len(rows) == 3 * 3 * 2 * 5, len(rows)
# cross-fitting: each CF-MIC context holds labeled + only the other fold of unlabeled (300 of 600)
n_lab = rows[[r["dataset"] for r in rows].index("nhanes")]["n_labeled"]
assert n_lab + 300 in FakeReg.context_sizes and n_lab + 600 in FakeReg.context_sizes
L.summary(out, args.data)
print("ok")
