"""Continue a local study with optional telemetry disabled and Python networking denied.

Start with python -I -S -B -u experiments/ours_vs_lasso/fm_gate_noise_offline.py
from the repository root. Only verified, completed fits can be reused.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
assert sys.flags.isolated and sys.flags.no_site and Path.cwd() == ROOT
os.environ.update(DO_NOT_TRACK="1", OTEL_SDK_DISABLED="true", HF_HUB_DISABLE_TELEMETRY="1",
                  POWERSHELL_TELEMETRY_OPTOUT="1", DOTNET_CLI_TELEMETRY_OPTOUT="1",
                  PYTORCH_DISABLE_TELEMETRY="1")


def offline(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
                 "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo",
                 "http.client.connect", "urllib.Request"}:
        raise PermissionError("Local-only study: outbound network disabled")


sys.addaudithook(offline)
user_packages = Path(os.environ["APPDATA"])/"Python"/"Python310"/"site-packages"
sys.path.extend([str(ROOT), str(user_packages), str(Path(sys.base_prefix)/"Lib"/"site-packages")])

from experiments.ours_vs_lasso import fm_gate_noise as exp
from experiments.ours_vs_lasso import flow_dimension_dag as cm
import numpy as np
import torch


OUT = exp.OUT
KEY = "3535c2edf783bc3047b85b08665f1d2fae9e42464d562d3f678a0513d5dfa05d"


def controls(path, seed, x, arrays):
    torch.default_generator.manual_seed(0)
    model = exp.flow.ConditionalLabelEndpoint(exp.DIM).cuda()
    pre = path/"pretrain.pt"
    if not path.exists():
        path.mkdir()
        exp.save_npz(path/"forest.npz", dict(scores=exp.forest(arrays)))
        exp.flow.pretrain_x(model, x)
        exp.checkpoint(pre, dict(seed=seed, design=KEY, state=model.state_dict()))
    saved = exp.load(pre)
    assert saved["seed"] == seed and saved["design"] == KEY
    model.load_state_dict(saved["state"])
    assert torch.all(model.gate == 1) and model.gate.requires_grad
    return model, cm.sha(pre), cm.sha(path/"forest.npz")


def resume():
    config = cm.read(OUT/"design.json")
    assert cm.sha(OUT/"design.json") == KEY == (OUT/"run.lock").read_text()
    assert exp.design() == config
    status = cm.read(OUT/"status.json")
    assert not status["done"] and status["design"] == KEY
    assert not any(OUT.rglob("*.part"))
    with (OUT/"offline.lock").open("x", encoding="utf8") as f:
        f.write(cm.sha(Path(__file__)))
    cm.save(OUT/"interrupted.json",status)
    count = 0
    dev = {a:[] for a in exp.ARMS}
    draws, key = exp.parent.schedule(833, exp.DIM, "cuda")
    assert key == config["draws"]
    perturb = {a:v.cuda() for a,v in exp.perturbations(3000,exp.DIM).items()}
    assert torch.equal(perturb["drop"],draws["masks"])
    for stage in ("dev","confirm"):
        if stage == "confirm" and not decision["candidate"]:
            break
        arms = exp.ARMS if stage=="dev" else ("drop",decision["candidate"])
        for seed in exp.SEEDS[stage]:
            job = exp.case(seed)
            assert cm.digest(job) == config["inputs"][str(seed)]
            x = torch.from_numpy(job["x"]).float().cuda()
            y = torch.from_numpy(2*job["y"]-1).float().cuda().reshape(-1,1)
            path = OUT/str(seed)
            model, start, forest = controls(path,seed,x,job)
            space = exp.flow.spatial_basis(x)
            for a in arms:
                count += 1
                file = path/(a+".npz")
                rec = file.with_suffix(".json")
                meta = dict(arm=a,seed=seed,stage=stage,design=KEY,draw=key,
                            noise=config["noise"][a],start=start,reference=forest,steps=9000)
                if count <= status["fits"]:
                    assert cm.read(rec) == dict(meta, sha256=cm.sha(file))
                    if count == status["fits"]:
                        assert status["latest"] == cm.read(rec)
                    print("Verified existing",count,seed,a,flush=True)
                else:
                    assert not file.exists() and not rec.exists()
                    values = exp.fit(model,space,y,draws,perturb[a],a)
                    assert values["scores"].shape == (18,exp.DIM)
                    exp.save_npz(file,values)
                    meta.update(sha256=cm.sha(file))
                    cm.save(rec,meta)
                    cm.save(OUT/"status.json",dict(fits=count,design=KEY,latest=meta,
                                                   at=cm.now(),done=False))
                    print(count,stage,seed,a,cm.now(),flush=True)
                if stage=="dev":
                    with np.load(file) as f:
                        metric=cm.metrics(f["scores"][-1], np.flatnonzero(job["perm"]<6))
                    dev[a].append(int(metric["hits"]))
        if stage == "dev":
            decision = exp.select(dev)
            cm.save(OUT/"selection.json",decision)
            print("Confirmation candidate",decision["candidate"],flush=True)
    assert count == (48 if decision["candidate"] else 36)
    cm.save(OUT/"status.json",dict(fits=count,design=KEY,at=cm.now(),
                                   candidate=decision["candidate"],done=True))


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1:] == ["check"]:
        import socket
        try:
            sys.audit("socket.connect", None, None)
        except PermissionError:
            print("Offline guard verified",cm.sha(Path(__file__)))
        else:
            raise AssertionError("missing guard")
        assert cm.read(OUT/"design.json") == exp.design()
    elif sys.argv[1:] == ["report"]:
        from experiments.ours_vs_lasso import report_fm_gate_noise
        report_fm_gate_noise.main()
    else:
        assert len(sys.argv)==1
        with torch.cuda.stream(torch.cuda.Stream()):
            resume()
