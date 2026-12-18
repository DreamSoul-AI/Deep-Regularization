"""Verify the P2 tail comparison with NumPy, or export from local PyTorch states."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from .report_fm_xor_p2 import csv_bytes, digest, inputs, ranks, read, sha
from .report_fm_xor_centered import contrast

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT/"results/studies/fm_xor_tail_20261213"
DOC = ROOT/"docs/ours-vs-lasso/xor-tail"
LOCK = "24b03dcb8fddcdadb044f43f97b1f7a92da6fae9f07833f856327d48641862ad"
SEEDS = tuple(range(121511, 121517))
ARMS = ("p2", "zero")
STAGES = ("prefix", "warm", "sparse", "final")


def aggregate(rows):
    assert [(r["seed"],r["arm"]) for r in rows] == [(s,a) for s in SEEDS for a in ARMS]
    h = np.asarray([r["hits"] for r in rows]).reshape(6,2)
    assert np.isin(h, (0,1,2)).all()
    summary = [dict(arm=a, hits=int(x.sum()), recall=float(x.mean()/2),
                    exact=int((x==2).sum()), partial=int((x==1).sum()), missed=int((x==0).sum()))
               for a,x in zip(ARMS,h.T)]
    pair = contrast(h[:,1], h[:,0], "zero","p2")
    return {"paired.csv":rows, "summary.csv":summary, "contrasts.csv":[pair]}


def check_run(run, full):
    cfg, state = read(run/"design.json"),read(run/"status.json")
    assert sha(run/"design.json") == LOCK == state["design"] == (run/"run.lock").read_text()
    assert cfg["seeds"] == list(SEEDS) and cfg["arms"] == list(ARMS)
    assert cfg["steps"] == [1500,1500,6000] and cfg["cut"] == 1000
    assert cfg["schedule"] == "linear" and cfg["post_offset"] == 3000
    assert state["done"] and state["last"] == "complete" and state["seconds"] <= cfg["seconds"]
    assert state["count"] == len(state["picks"]) == len(state["handoffs"]) == 12
    assert len(state["files"]) == 61 and len(state["shared"]) == 6
    assert sha(run/"locked.json") == state["files"]["locked.json"]
    assert read(run/"locked.json") == state["picks"]
    for path,h in cfg["files"].items():
        assert hashlib.sha256((ROOT/path).read_bytes().replace(b"\r\n",b"\n")).hexdigest() == h,path
    for s in SEEDS:
        for a in ARMS:
            assert state["handoffs"][f"{s}/{a}"] == state["files"][f"{s}/prefix.pt"]
    if full:
        for path,h in state["files"].items():
            assert sha(run/path) == h,path
    return cfg,state


def endpoints(run, full=False):
    cfg,state = check_run(run, full)
    rows = []
    with io.BytesIO() if full else zipfile.ZipFile(run/"endpoints.zip") as z:
        if not full:
            assert len(z.namelist()) == 12
        for seed in SEEDS:
            _, perm = inputs(seed,cfg)
            for arm in ARMS:
                key = f"{seed}/{arm}"
                path = key+"/endpoint.npz"
                blob = (run/path).read_bytes() if full else z.read(path)
                assert hashlib.sha256(blob).hexdigest() == state["files"][path]
                with np.load(io.BytesIO(blob), allow_pickle=False) as d:
                    stats = ranks(d["gate"],d["norm"],perm,state["picks"][key])
                rows.append(dict(seed=seed,arm=arm,**stats))
    return aggregate(rows)


def visibility(cfg, masks):
    assert digest(m=masks["p2"]) == cfg["masks"]["p2"]
    assert digest(m=masks["zero"]) == cfg["masks"]["zero"]
    assert np.array_equal(masks["p2"][:1000], masks["zero"][:1000])
    assert np.all(masks["zero"][-1] == 1.)
    assert np.all((masks["p2"]==0) | (masks["zero"]!=0))
    rows = []
    for seed in SEEDS:
        _,perm = inputs(seed,cfg)
        cols = np.flatnonzero(perm < 2)
        for arm in ARMS:
            m = masks[arm][1000:]
            rows.append(dict(seed=seed,arm=arm,both=int((m[:,cols]!=0).all(axis=1).sum()),
                             mean_kept=float((m!=0).sum(axis=1).mean())))
    return rows


def save_masks(dest, masks, probabilities):
    # Save the 1-bit keep decisions and per-step probabilities, not training inputs.
    p = np.stack([probabilities[a] for a in ARMS])
    keep = np.stack([masks[a] != 0 for a in ARMS])
    np.savez_compressed(dest/"visibility.npz", p=p, bits=np.packbits(keep,axis=2))


def read_masks(dest,cfg):
    with np.load(dest/"visibility.npz", allow_pickle=False) as f:
        p = f["p"]
        keep = np.unpackbits(f["bits"],axis=2)
    assert p.shape == (2,1500) and keep.shape == (2,1500,1024)
    assert digest(**dict(zip(ARMS,p))) == cfg["probabilities"]
    t = np.arange(1500)
    base = .5+.25*np.cos(np.pi*t/1499)
    np.testing.assert_allclose(p[0], base, atol=2e-7)
    np.testing.assert_allclose(p[1], base*np.cos(np.pi*np.maximum(t-999,0)/1000)**2, atol=2e-7)
    return dict(zip(ARMS,keep.astype("f4")/(1-p[:,:,None])))


def stages(raw, rows):
    import torch
    from .conditional_flow import ConditionalLabelEndpoint
    cfg,state = read(raw/"design.json"),read(raw/"status.json")
    torch.set_num_threads(3)
    def load(p):
        return torch.load(p, map_location="cpu", weights_only=True)
    model = ConditionalLabelEndpoint(1024)
    data = []
    for i,row in enumerate(rows):
        s,a = row["seed"],row["arm"]
        _,perm = inputs(s,cfg)
        directory = raw/str(s)
        if i%2 == 0:
            x = load(directory/"x.pt")["model"]
            assert digest(**{k:v.numpy() for k,v in x.items()}) == state["shared"][str(s)]
        for stage,steps in zip(STAGES,[1000,1500,3000,None]):
            payload = load((directory if stage=="prefix" else directory/a)/(stage+".pt"))
            model.load_state_dict(payload["model"], strict=True)
            if steps:
                opt = payload["optimizer"]
                assert len(opt["state"]) == len(list(model.parameters()))
                assert all(int(v["step"])==steps for v in opt["state"].values())
                assert all(abs(g["lr"].item()-.001)<1e-9 for g in opt["param_groups"])
            if stage=="sparse":
                for name in ("z","dual"):
                    assert payload[name].shape == (1024,) and torch.isfinite(payload[name]).all()
            gate = model.gate.detach().numpy()
            w = model.endpoint[0].weight.detach().numpy()[:,:1024*32].reshape(128,1024,32)
            norm = np.sqrt(np.square(w,dtype=np.float64).sum(axis=(0,2))).astype("f4")
            if stage=="final":
                with np.load(directory/a/"endpoint.npz",allow_pickle=False) as z:
                    np.testing.assert_array_equal(gate,z["gate"])
                    np.testing.assert_allclose(norm,z["norm"],rtol=2e-5,atol=1e-6)
                    assert ranks(gate,norm,perm)["hits"] == row["hits"]
                    norm = z["norm"]
            stats = dict(seed=s, arm=a, **ranks(gate,norm,perm))
            if stage=="final":
                assert stats == row
            data.append(dict(stage=stage,**stats))
    return data


def export(raw,dest):
    from . import fm_xor_tail as exp
    outputs = endpoints(raw,True)
    cfg = read(raw/"design.json")
    draws = exp.ref.training_draws()
    assert exp.ref.digest(draws)==cfg["draws"]
    masks = {a:m.numpy() for a,m in exp.masks_for(draws["u"]).items()}
    outputs["visibility.csv"] = visibility(cfg,masks)
    outputs["trajectory.csv"] = stages(raw,outputs["paired.csv"])
    dest.mkdir(parents=True,exist_ok=False)
    run = dest/"run"
    run.mkdir()
    save_masks(dest,masks,exp.probabilities())
    for name in ("design.json","status.json","locked.json","run.lock"):
        shutil.copyfile(raw/name,run/name)
    with zipfile.ZipFile(run/"endpoints.zip","x") as z:
        for s in SEEDS:
            for a in ARMS:
                p = f"{s}/{a}/endpoint.npz"
                z.writestr(zipfile.ZipInfo(p),(raw/p).read_bytes())
    for name,records in outputs.items():
        (dest/name).write_bytes(csv_bytes(records))
    files = {f.relative_to(dest).as_posix():sha(f) for f in sorted(dest.rglob("*")) if f.is_file()}
    receipt = dict(design=LOCK, endpoints=12, shared_prefixes=6, stage_readouts=48, files=files)
    (dest/"verification.json").write_bytes((json.dumps(receipt,indent=2)+"\n").encode())


def verify(dest):
    receipt = read(dest/"verification.json")
    assert receipt["design"] == LOCK and receipt["endpoints"] == 12
    for path,h in receipt["files"].items():
        assert sha(dest/path)==h,path
    outputs = endpoints(dest/"run")
    cfg = read(dest/"run/design.json")
    outputs["visibility.csv"] = visibility(cfg,read_masks(dest,cfg))
    for name,rows in outputs.items():
        assert (dest/name).read_bytes() == csv_bytes(rows),name
    def table(name):
        with (dest/name).open(encoding="utf8",newline="") as f:
            return list(csv.DictReader(f))
    traj = table("trajectory.csv")
    vis = table("visibility.csv")
    assert len(traj)==48 and len(vis)==12
    for i,row in enumerate(outputs["paired.csv"]):
        for j,stage in enumerate(STAGES):
            r = traj[4*i+j]
            assert (int(r["seed"]), r["arm"], r["stage"]) == (row["seed"],row["arm"],stage)
            if j==3:
                assert all(r[k]==str(v) for k,v in row.items())
        assert (int(vis[i]["seed"]),vis[i]["arm"]) == (row["seed"],row["arm"])
        if i%2:
            assert traj[4*i] == dict(traj[4*i-4],arm="zero")
            assert 0 <= int(vis[i-1]["both"]) <= int(vis[i]["both"]) <= 500
    for name in ("summary.csv","contrasts.csv"):
        print(csv_bytes(outputs[name]).decode(),end="")
    print("Verified 12 endpoints, 6 common prefixes and 48 stage readouts.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export",type=Path)
    parser.add_argument("--raw",type=Path,default=RAW)
    parser.add_argument("--verify",type=Path,default=DOC)
    a = parser.parse_args()
    if a.export:
        export(a.raw,a.export)
    verify(a.export or a.verify)
