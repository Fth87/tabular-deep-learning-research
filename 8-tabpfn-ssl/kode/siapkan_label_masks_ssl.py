"""Export alternative label masks aligned to the unchanged stage 7 splits."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
STAGE4 = HERE.parents[1] / "4-augmentasi-input"
SPLITS = HERE.parents[1] / "5-augmentasi-latent/data"
SEEDS = (42, 101, 202, 303, 404)


def pools(spec):
    data = pd.read_csv(STAGE4 / spec["csv"])
    official = spec.get("test_csv")
    if official:
        test = pd.read_csv(STAGE4 / official)
        count = len(data)
        data = pd.concat((data, test), ignore_index=True)
    y = data.pop(spec["target"])
    rows = np.arange(len(y))
    if official:
        train, val = train_test_split(rows[:count], test_size=0.2, random_state=42, stratify=y[:count])
        test = rows[count:]
    elif spec.get("split_policy") == "group_by_features":
        groups = pd.util.hash_pandas_object(data, index=False).to_numpy()
        trainval, test = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42).split(rows, groups=groups))
        tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=42).split(
            trainval, groups=groups[trainval]))
        train, val = trainval[tr], trainval[va]
    else:
        trainval, test = train_test_split(rows, test_size=0.15, random_state=42, stratify=y)
        train, val = train_test_split(trainval, test_size=0.15 / 0.85, random_state=42, stratify=y.iloc[trainval])
    standardized = StandardScaler().fit(data.iloc[train]).transform(data).astype(np.float32)
    return standardized, y.to_numpy(), train, val, test


def main():
    config = json.loads((STAGE4 / "config/datasets.json").read_text())
    payload = {}
    for spec in config["datasets"]:
        name = spec["name"]
        x, y, train, val, test = pools(spec)
        stratify = y[train] if spec["task_type"] != "regression" else None
        original, unlabeled = train_test_split(train, test_size=0.99, random_state=42, stratify=stratify)
        pool = np.concatenate((original, unlabeled))
        positions = np.empty(len(y), dtype=int)
        positions[pool] = np.arange(len(pool))
        root = SPLITS / "label_01" / name
        manifests = json.loads((root / "manifest.json").read_text())
        split_map = {"train_labeled": original, "train_unlabeled": unlabeled, "validation": val, "test": test}
        split_hashes = {}
        from hashlib import sha256
        for label, ids in split_map.items():
            path = root / f"{label}.npz"
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_allclose(x[ids], saved["X"], atol=2e-6, rtol=2e-6, err_msg=f"{name}/{label}")
                if "y" in saved:
                    np.testing.assert_array_equal(y[ids].astype(saved["y"].dtype), saved["y"])
            split_hashes[path.name] = sha256(path.read_bytes()).hexdigest()

        classes = manifests["classes"]
        target = np.array([classes.index(str(v)) for v in y], dtype=int) if classes else y.astype(np.float32)
        masks = {}
        for percent in (1, 10, 30):
            masks[str(percent)] = {}
            for seed in SEEDS:
                ids, _ = train_test_split(train, test_size=1 - percent / 100, random_state=seed, stratify=stratify)
                if stratify is not None and len(set(target[ids])) != len(set(target[train])):
                    raise ValueError(f"{name} {percent}% mask {seed} missing a level")
                masks[str(percent)][str(seed)] = {"rows": positions[ids].tolist(), "y": target[ids].tolist()}
        payload[name] = {"split_sha256": split_hashes, "masks": masks}
    path = HERE / "label_masks_ssl.json"
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(path)


if __name__ == "__main__":
    main()
