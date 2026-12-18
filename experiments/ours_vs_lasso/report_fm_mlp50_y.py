"""Audit the development choice and independent recovery of mlp_50 Y settings."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from .report_fm_mlp50_steps import check_model, compare, csv_bytes, read, readout, rebuild, sha

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT/"results/studies/fm_mlp50_y_20261214"
DOC = ROOT/"docs/ours-vs-lasso/mlp50-y"
LOCK = "d314e278312f2e7cc5988438b300e526234f638519fadc801bdd93404e66baac"
ARMS = ("base", "half", "split", "low_t", "lr_low", "lr_high", "b128", "b512", "p35", "p65")
GROUPS = (("dev", "xor", 121801), ("check", "xor", 121811), ("check", "ring+xor", 121821))
ASSETS = ("design.json", "run.lock", "state.json", "development.json", "decision.json", "readouts.zip")


def decide(rows):
    dev = {(r["arm"], r["seed"]): r["hits"] for r in rows if r["stage"] == "dev"}
    assert len(dev) == 60
    hits = {a: sum(dev[a, i] for i in range(121801, 121807)) for a in ARMS}
    eligible = [a for a in ARMS[2:] if hits[a] > hits["base"]]
    extra = sorted(eligible, key=lambda a: (-hits[a], ARMS.index(a)))[:1]
    return dict(hits=hits, selected=["base", "half"]+extra)


def summarize(rows):
    decision = decide(rows)
    selected = decision["selected"]
    by_key = {(r["seed"], r["init"], r["arm"]): r for r in rows}
    assert len(by_key) == len(rows) == 60+24*len(selected)
    summary, per_init, paired, screened = [], [], [], []
    for stage, task, first in GROUPS:
        seeds = range(first, first+6)
        inits = [0] if stage == "dev" else [0, 1]
        for arm in (ARMS if stage == "dev" else selected):
            records = [by_key[s, j, arm] for j in inits for s in seeds]
            assert all(r["task"] == task and r["stage"] == stage for r in records)
            k = 2 if task == "xor" else 4
            counts = [r["hits"] for r in records]
            n = len(counts)
            delta = [r["hits"]-by_key[r["seed"], r["init"], "base"]["hits"] for r in records]
            summary.append(dict(stage=stage, task=task, arm=arm, hits=sum(counts),
                                available=k*n, recall=sum(counts)/(k*n), exact=counts.count(k),
                                runs=n, ring=sum(r["ring"] for r in records) if k == 4 else "",
                                xor=sum(r["xor"] for r in records), gain=sum(delta),
                                up=sum(v > 0 for v in delta), same=delta.count(0),
                                down=sum(v < 0 for v in delta)))
            for j in inits:
                block = [by_key[s, j, arm]["hits"] for s in seeds]
                base = [by_key[s, j, "base"]["hits"] for s in seeds]
                per_init.append(dict(stage=stage, task=task, arm=arm, init=j, hits=sum(block),
                                     available=6*k, exact=block.count(k), gain=sum(block)-sum(base),
                                     by_data_seed=" ".join(map(str, block))))
    changes = {(r["task"], r["init"], r["arm"]): r["gain"] for r in per_init if r["stage"] == "check"}
    for a in selected[1:]:
        deltas = [sum(by_key[s, j, a]["hits"]-by_key[s, j, "base"]["hits"] for j in (0, 1))
                  for s in range(121811, 121817)]
        paired.append(compare(deltas, a+" - base"))
        x0, x1 = (changes["xor", j, a] for j in (0, 1))
        m0, m1 = (changes["ring+xor", j, a] for j in (0, 1))
        screened.append(dict(arm=a, xor_0=x0, xor_1=x1, mixed_0=m0, mixed_1=m1,
                             advance=int(min(x0, x1) > 0 and m0+m1 >= 0)))
    bound = 0.
    for i, item in enumerate(sorted(paired, key=lambda r: r["p"])):
        bound = max(bound, min(1., (len(paired)-i)*item["p"]))
        item["holm"] = bound
    return {"paired.csv": rows, "summary.csv": summary, "initializations.csv": per_init,
            "contrasts.csv": paired, "screening.csv": screened}


def verify_draws(cfg):
    """CPU-only replay for export. Check subgroup exclusions and common tail."""
    import torch
    from . import fm_mlp50_y as train
    for d in (1024, 512):
        raw = train.streams(705, d, 1000, 6000)
        assert train.ref.digest(raw) == cfg["draws"][str(d)]
        for rule in cfg["cases"].values():
            if rule["d"] != d:
                continue
            part = train.subsets(rule["seed"], 705, raw["rows"], 1000)
            assert train.ref.digest(part) == rule["halves"]
            order = part["order"]
            assert torch.equal(order.sort().values, torch.arange(705))
            is_a = torch.zeros(705, dtype=torch.bool)
            is_a[order[:353]] = True
            for i, (name, keep) in enumerate([("a", is_a), ("b", ~is_a)]):
                old = raw["rows"][i*1000:(i+1)*1000]
                assert keep[part[name]].all()
                assert torch.equal(old[keep[old]], part[name][keep[old]])
        base = train.ref.schedule(705, d, 3000, 6000, 256)
        assert all(torch.equal(raw[k], v) for k, v in base.items())


def recount(folder, full=False):
    assert sha(folder/"design.json") == LOCK == (folder/"run.lock").read_text().strip()
    cfg, state = read(folder/"design.json"), read(folder/"state.json")
    assert state["design"] == LOCK and state["status"] == "done"
    assert tuple(cfg["arms"]) == ARMS and len(cfg["cases"]) == 18
    for name, h in cfg["files"].items():
        assert hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == h, name
    for name in ("decision", "development"):
        assert sha(folder/(name+".json")) == state[name]
    dev, decision = read(folder/"development.json"), read(folder/"decision.json")
    assert list(state["picks"])[:60] == list(dev)
    assert len(dev) == 60 and all(state["picks"][k] == v for k, v in dev.items())
    n = 60 + 24*len(decision["selected"])
    assert n == state["count"] and n in (108, 132) and len(state["starts"]) == 30
    assert state["updates"] == n*9000 + 30*1500 <= cfg["updates_max"]
    assert 0 < state["elapsed"] <= cfg["seconds"]
    keys = sorted(state["picks"])
    assert len(keys) == n and keys == sorted(state["models"]) == sorted(state["handoffs"])
    files = state["files"]
    assert set(files) == {key+suffix for key in keys for suffix in (".pt", ".npz")}
    if full:
        verify_draws(cfg)
        for name, h in files.items():
            assert sha(folder/"raw"/name) == h, name
        scores = {k: (folder/"raw"/(k+".npz")).read_bytes() for k in keys}
    else:
        with zipfile.ZipFile(folder/"readouts.zip") as z:
            assert z.namelist() == [key+".npz" for key in keys]
            scores = {key: z.read(key+".npz") for key in keys}
    rows = []
    for stage, task, first in GROUPS:
        if stage == "check":
            assert decide(rows) == decision
        arms = ARMS if stage == "dev" else decision["selected"]
        for seed in range(first, first+6):
            rule = cfg["cases"][str(seed)].copy()
            assert rule.pop("stage") == stage
            rule.pop("halves")
            columns, k = rebuild(task, seed, rule)
            for init in ([0] if stage == "dev" else [0, 1]):
                prefix = f"{seed}_{init}"
                assert prefix in state["starts"]
                for arm in arms:
                    key = prefix+"_"+arm
                    assert (key in dev) == (stage == "dev")
                    assert len(state["handoffs"][key]) == 3
                    if arm == "split":
                        assert state["handoffs"][key][0] == state["handoffs"][prefix+"_half"][0]
                    data = scores[key]
                    assert hashlib.sha256(data).hexdigest() == files[key+".npz"]
                    with np.load(io.BytesIO(data), allow_pickle=False) as item:
                        gate, norm = item["gate"], item["norm"]
                    picks = state["picks"][key]
                    _, stats = readout(gate, norm, columns, k, picks)
                    if full:
                        check_model(folder/"raw"/(key+".pt"), state["models"][key], gate, norm, k, picks)
                    rows.append(dict(stage=stage, task=task, seed=seed, init=init, arm=arm, **stats))
    return summarize(rows)


def verify(folder=DOC):
    receipt = read(folder/"verification.json")
    tables = recount(folder/"run")
    n = len(tables["paired.csv"])
    assert receipt["design"] == LOCK and receipt["models"] == n and receipt["raw_files"] == 2*n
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
    n = len(tables["paired.csv"])
    receipt = dict(design=LOCK, models=n, raw_files=2*n, files=files)
    (folder/"verification.json").write_bytes((json.dumps(receipt, indent=2)+"\n").encode())
    (folder/".gitattributes").write_bytes(b"run/** -text\n*.csv -text\nverification.json -text\n")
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
    print("Verified", len(results["paired.csv"]), "endpoints.")
