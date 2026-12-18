"""Recompute all paired mlp_50 step comparisons from the frozen endpoint scores."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from .report_fm_mlp50 import check_model, compare, csv_bytes, digest, read, readout, sha

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results/studies/fm_mlp50_steps_20261214"
DOC = ROOT / "docs/ours-vs-lasso/mlp50-steps"
LOCK = "3f7e9a00965e36af79a78e9dfaa6a2394c2f6703d8f1ade40253f8dffa87d26a"
ARMS = {
    "base": (1500, 3000, 6000),
    "short_x": (500, 3000, 6000), "long_x": (3000, 3000, 6000),
    "short_y": (1500, 1500, 6000), "long_y": (1500, 6000, 6000),
    "short_admm": (1500, 3000, 3000), "long_admm": (1500, 3000, 9000),
    "x_to_admm": (500, 3000, 7000), "admm_to_x": (3000, 3000, 4500),
    "y_to_admm": (1500, 1500, 7500), "admm_to_y": (1500, 6000, 3000),
}
TASKS = {"xor": range(121701, 121707), "ring+xor": range(121711, 121717)}
ASSETS = ("design.json", "run.lock", "state.json", "readouts.zip")


def rebuild(task, seed, rule):
    """Regenerate columns, row splits and fit tensors without the training helper."""
    rng = np.random.RandomState(seed)
    x = rng.uniform(size=(1000, 512))
    if task == "xor":
        k = 2
        y = np.where(x[:, 0] > .5, x[:, 1] <= .5, x[:, 1] >= .5)
        extra = np.random.default_rng([seed, 512, 0]).random((1000, 512))
        x = np.concatenate((x, extra), axis=1)
    else:
        k = 4
        r = ((x[:, 0]-.5)**2 + (x[:, 1]-.5)**2)**.5
        y = (np.abs(r-.35) <= .0704) | ((x[:, 2]-.5)*(.5-x[:, 3]) >= .0337)
    rng.uniform(size=(1000, 512))
    columns = np.arange(x.shape[1], dtype=np.int32)
    rng.shuffle(columns)
    order = np.random.default_rng(15).permutation(np.arange(167, 1000, dtype=np.int64))
    fit, dev = order[128:], order[:128]
    inputs = digest(x=(2*x[fit][:, columns]-1).astype("f4"), y=2*y[fit, None].astype("f4")-1,
                    fit=fit, dev=dev, test=np.arange(167, dtype=np.int64), columns=columns)
    assert rule == dict(task=task, d=len(columns), seed=seed, k=k, inputs=inputs)
    return columns, k


def summarize(rows):
    lookup = {(r["task"], r["seed"], r["init"], r["arm"]): r for r in rows}
    assert len(rows) == len(lookup) == 264
    summary, contrasts, screening, seeds, switching = [], [], [], [], []
    for arm, (x, y, s) in ARMS.items():
        total = x+y+s
        budget = dict(arm=arm, x=x, y=y, admm=s, total=total)
        line = budget.copy()
        for task, ids in TASKS.items():
            values = [[lookup[task, i, j, arm]["hits"] for i in ids] for j in (0, 1)]
            block = [lookup[task, i, j, arm] for j in (0, 1) for i in ids]
            k = block[0]["k"]
            hi = [sum(v) for v in values]
            diffs = [b-a for a, b in zip(*values)]
            seeds.append(dict(task=task, arm=arm, init0=hi[0], init1=hi[1], delta=hi[1]-hi[0],
                              better=sum(v > 0 for v in diffs), equal=diffs.count(0),
                              worse=sum(v < 0 for v in diffs), by_data_seed=" ".join(map(str, diffs))))
            summary.append(dict(**budget, task=task, hits=sum(hi), available=k*12,
                                recall=sum(hi)/(k*12), exact=sum(v["exact"] for v in block),
                                ring=sum(v["ring"] for v in block) if k == 4 else "",
                                xor=sum(v["xor"] for v in block), init0=hi[0], init1=hi[1],
                                by_seed_0=" ".join(map(str, values[0])),
                                by_seed_1=" ".join(map(str, values[1]))))
            if arm == "base":
                continue
            delta = [[lookup[task, i, j, arm]["hits"] - lookup[task, i, j, "base"]["hits"]
                      for i in ids] for j in (0, 1)]
            tag = "xor" if k == 2 else "mixed"
            line[tag+"_0"], line[tag+"_1"] = map(sum, delta)
            net = [a+b for a, b in zip(*delta)]
            if k == 2:
                contrasts.append(compare(net, arm+" - base"))
            changed = sum(set(lookup[task, i, j, arm]["columns"].split()) !=
                          set(lookup[task, i, j, "base"]["columns"].split())
                          for i in ids for j in (0, 1))
            switching.append(dict(task=task, arm=arm, different_topk=changed,
                                  improved=sum(d > 0 for v in delta for d in v),
                                  tied=sum(d == 0 for v in delta for d in v),
                                  worse=sum(d < 0 for v in delta for d in v),
                                  delta_by_data_seed=" ".join(map(str, net))))
        if arm != "base":
            line["advance"] = int(min(line["xor_0"], line["xor_1"]) > 0 and
                                  line["mixed_0"] + line["mixed_1"] >= 0)
            screening.append(line)
    bound = 0.
    for i, c in enumerate(sorted(contrasts, key=lambda c: c["p"])):
        bound = max(bound, min(1., c["p"]*(len(contrasts)-i)))
        c["holm"] = bound
    return {"paired.csv": rows, "summary.csv": summary, "initializations.csv": seeds,
            "screening.csv": screening, "contrasts.csv": contrasts, "changes.csv": switching}


def recount(folder, full=False):
    assert sha(folder/"design.json") == LOCK == (folder/"run.lock").read_text().strip()
    cfg, state = read(folder/"design.json"), read(folder/"state.json")
    assert state["status"] == "done" and state["design"] == LOCK and state["count"] == 264
    assert cfg["updates"] == 1260000 and 0 < state["elapsed"] <= cfg["seconds"]
    assert cfg["arms"] == {f"x{x}_y{y}_s{s}": [x, y, s] for x, y, s in ARMS.values()}
    assert cfg["init"] == [0, 1] and len(cfg["cases"]) == 12
    for name, expected in cfg["files"].items():
        assert hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected, name
    keys = sorted(state["picks"])
    assert len(keys) == 264 and sorted(state["models"]) == keys
    files = state["files"]
    assert set(files) == {key+ext for key in keys for ext in (".pt", ".npz")}
    if full:
        for name, h in files.items():
            assert sha(folder/"raw"/name) == h, name
        scores = {key: (folder/"raw"/(key+".npz")).read_bytes() for key in keys}
    else:
        with zipfile.ZipFile(folder/"readouts.zip") as z:
            assert z.namelist() == [key+".npz" for key in keys]
            scores = {key: z.read(key+".npz") for key in keys}
    rows = []
    for task, ids in TASKS.items():
        for seed in ids:
            columns, k = rebuild(task, seed, cfg["cases"][str(seed)])
            for init in (0, 1):
                for arm, (x, y, s) in ARMS.items():
                    key = f"{seed}_{init}_x{x}_y{y}_s{s}"
                    data = scores[key]
                    assert hashlib.sha256(data).hexdigest() == files[key+".npz"]
                    with np.load(io.BytesIO(data), allow_pickle=False) as item:
                        gate, norm = item["gate"], item["norm"]
                    chosen = state["picks"][key]
                    _, stats = readout(gate, norm, columns, k, chosen)
                    if full:
                        check_model(folder/"raw"/(key+".pt"), state["models"][key],
                                    gate, norm, k, chosen)
                    rows.append(dict(task=task, seed=seed, init=init, arm=arm,
                                     x=x, y=y, admm=s, total=x+y+s, **stats))
    return summarize(rows)


def verify(folder=DOC):
    receipt = read(folder/"verification.json")
    assert receipt["design"] == LOCK and receipt["models"] == 264
    tables = recount(folder/"run")
    assert set(receipt["files"]) == set(tables) | {"run/"+name for name in ASSETS}
    for name, h in receipt["files"].items():
        assert sha(folder/name) == h, name
    for name, rows in tables.items():
        assert (folder/name).read_bytes() == csv_bytes(rows), name
    return tables


def export(folder):
    import torch
    torch.set_num_threads(1)
    tables = recount(RAW, full=True)
    folder.mkdir(parents=True, exist_ok=False)
    run = folder/"run"
    run.mkdir()
    for name in ASSETS[:-1]:
        shutil.copyfile(RAW/name, run/name)
    with zipfile.ZipFile(run/"readouts.zip", "x") as z:
        for key in sorted(read(RAW/"state.json")["picks"]):
            name = key+".npz"
            z.writestr(zipfile.ZipInfo(name), (RAW/"raw"/name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    for name, rows in tables.items():
        (folder/name).write_bytes(csv_bytes(rows))
    files = {p.relative_to(folder).as_posix(): sha(p) for p in sorted([*run.iterdir(), *folder.glob("*.csv")])}
    receipt = dict(design=LOCK, models=264, raw_files=528, files=files)
    (folder/"verification.json").write_bytes((json.dumps(receipt, indent=2)+"\n").encode())
    (folder/".gitattributes").write_bytes(
        b"run/** -text\nrun/run.lock whitespace=cr-at-eol\n*.csv -text\nverification.json -text\n")
    return verify(folder)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    results = export(args.export) if args.export else verify()
    for table in ("summary.csv", "screening.csv", "contrasts.csv"):
        print(csv_bytes(results[table]).decode())
    print("Verified 264 paired endpoints.")
