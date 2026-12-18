"""Build paired, train-only input pools for the FM A/B/C probe."""
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import ndtr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, QuantileTransformer, StandardScaler


REFERENCE = "539f79741b4cacfbe11a5ac8a570f89c74b2d1a4"
STUDY = Path("results/studies/fm_abc_20261212")
DATA_SEEDS = range(121201, 121207)
MASK_SEEDS = (122101, 122102, 122103)
REAL = ("eye", "gesture")
SYNTHETIC = ("xor", "paired")


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def archived(path):
    return subprocess.check_output(["git", "show", f"{REFERENCE}:docs/ours-vs-lasso/{path}"])


def stratified(labels, percent, seed):
    choice, _ = train_test_split(
        np.arange(len(labels)), train_size=percent / 100, stratify=labels, random_state=seed
    )
    return np.sort(choice)


def synthetic(task, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(6144, 128))
    perm = rng.permutation(x.shape[1])
    if task == "paired":
        # Match the signs, support, marginal distributions and labels of the i.i.d. case.
        # Within each of eight pairs only the magnitudes share a latent normal.
        common = rng.standard_normal((len(x), 8, 1))
        residual = rng.standard_normal((len(x), 8, 2))
        magnitudes = ndtr(np.sqrt(.85) * common + np.sqrt(.15) * residual)
        x[:, :16] = np.sign(x[:, :16]) * magnitudes.reshape(len(x), 16)
    labels = (np.signbit(x[:, 0]) != np.signbit(x[:, 1])).astype(np.int64)
    x = x[:, perm].astype(np.float32)
    train = x[:5120].copy()
    ids = stratified(labels[:5120], 10, seed)
    return dict(x=train, ids=ids, y=labels[ids], permutation=perm,
                support=np.flatnonzero(perm < 2), k=2, classes=2,
                val_rows=512, test_rows=512)


def benchmark(ds, data):
    folder = data / ds
    parts = ("train", "val", "test")
    raw = np.vstack([np.load(folder / f"X_num_{s}.npy") for s in parts])
    y = LabelEncoder().fit_transform(np.concatenate([np.load(folder / f"y_{s}.npy") for s in parts]))
    base = "multiclass/neurips23/" + ds
    source = json.loads(archived(f"{base}/random_feats-50.json"))
    with np.load(io.BytesIO(archived(f"{base}/split.npz"))) as saved:
        splits = {s: saved[s] for s in parts}
        np.testing.assert_array_equal(y, saved["labels"])
    np.testing.assert_array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(len(raw)))
    assert digest(raw) == source["raw"] and digest(y) == source["y"]
    assert np.isfinite(raw).all()
    noise = np.random.RandomState(0).randn(*raw.shape)
    expanded = np.column_stack((raw, noise))
    assert digest(expanded[splits["train"]]) == source["train"]
    return expanded, y, splits, source


def real_case(benchmark_data, percent, seed):
    x, labels, splits, source = benchmark_data
    train = splits["train"]
    ids = stratified(labels[train], percent, seed)
    labeled = x[train[ids]]
    if source["normalization"] == "quantile":
        jitter = .001 / np.maximum(labeled.std(axis=0), .001)
        fit_data = labeled + jitter * np.random.default_rng(0).standard_normal(labeled.shape)
        norm = QuantileTransformer(n_quantiles=max(10, min(1000, len(ids) // 30)),
                                   output_distribution="normal", subsample=10**9,
                                   random_state=0).fit(fit_data)
    else:
        assert source["normalization"] == "standard"
        norm = StandardScaler().fit(labeled)
    features = norm.transform(x[train]).astype(np.float32)
    scaled = StandardScaler().fit(features[ids]).transform(features)
    # The fixed downstream classifier only receives the labeled rows.
    test = splits["test"]
    return dict(x=scaled, ids=ids, y=labels[train[ids]], k=source["k"], classes=source["classes"],
                val_rows=len(splits["val"]), test_rows=len(test), train_rows=train,
                mlp_x=features[ids], test_x=norm.transform(x[test]).astype(np.float32),
                test_y=labels[test])


def cases(data):
    for seed in DATA_SEEDS:
        for task in SYNTHETIC:
            yield f"{task}-10-{seed}", synthetic(task, seed)
    for ds in REAL:
        inputs = benchmark(ds, data)
        for percent in (10, 20):
            for seed in MASK_SEEDS:
                yield f"{ds}-{percent}-{seed}", real_case(inputs, percent, seed)


def inventory(data):
    result = {}
    for key, case in cases(data):
        x, ids, y = case["x"], case["ids"], case["y"]
        assert np.isfinite(x).all() and len(np.unique(ids)) == len(ids) == len(y)
        assert np.array_equal(np.unique(y), np.arange(case["classes"]))
        assert ids.min() >= 0 and ids.max() < len(x)
        result[key] = dict(shape=list(x.shape), labels=len(ids), k=case["k"],
                           nval=case["val_rows"], ntest=case["test_rows"],
                           hashes={k: digest(v) for k, v in case.items() if isinstance(v, np.ndarray)})
    for seed in DATA_SEEDS:
        for field in ("ids", "y", "support", "permutation"):
            assert result[f"xor-10-{seed}"]["hashes"][field] == result[f"paired-10-{seed}"]["hashes"][field]
    return result
