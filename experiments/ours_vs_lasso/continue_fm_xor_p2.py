"""Recover the externally interrupted 121474/fixed optimizer, then finish pending arms."""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import fm_xor_p2 as exp

ref, flow, out = exp.ref, exp.flow, exp.OUT
KEY = "d75385ecbba8fb6ab184ce69cba7d74c05557d32ea3d4bbec3b620afc691e748"
INTERRUPTED = "397cea712067517d54a541af9f0555fcd39d0fce5f8fdd5ce1232b896fad6202"
EXISTING = {
    "121474/fixed/warm.pt": "3fea1b178e8155c7160c945dcc2d898feb1caa237072dd42e1efd83916f736fc",
    "121474/fixed/sparse.pt": "eba1671a8de88216bdca12867d56a12c1b8c8a4a29d57f0606bbdc1d3e230e29",
}


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def preflight():
    assert (out/"run.lock").read_text() == ref.sha(out/"design.json") == KEY
    assert ref.sha(out/"status.json") == INTERRUPTED
    cfg, state = ref.read(out/"design.json"), ref.read(out/"status.json")
    assert state["design"] == KEY and cfg == exp.design()
    assert not state["done"] and state["last"] == "121474/fixed"
    assert state["count"] == 15 and len(state["files"]) == 64
    assert list(state["picks"]) == [f"{s}/{a}" for s in exp.SEEDS[:3] for a in exp.ARMS]
    assert set(state["shared"]) == set(map(str, exp.SEEDS[:4]))
    expected = {**state["files"], **EXISTING}
    assert {f.relative_to(out).as_posix() for f in out.rglob("*") if f.is_file()} == (
        set(expected) | {"status.json", "design.json", "run.lock"})
    assert all(ref.sha(out/k) == h for k, h in expected.items())
    assert ref.digest(load(out/"121474/pretrain.pt")) == state["shared"]["121474"]
    for name in EXISTING:
        ref.build("mlp", exp.D).load_state_dict(load(out/name), strict=True)
    print("Verified 15 endpoints, 4 X initializations and both unclosed checkpoints.", flush=True)
    return cfg, state


def resume(code_hash):
    cfg, state = preflight()
    assert code_hash == ref.sha(Path(__file__))
    start = time.monotonic()
    with (out/"continuation.lock").open("x") as f:
        f.write(code_hash)
    shutil.copyfile(out/"status.json", out/"interrupted.json")
    assert ref.sha(out/"interrupted.json") == INTERRUPTED
    state["recovery"] = dict(interrupted=INTERRUPTED, runner=code_hash, checked=[],
                             interruption_after_seconds=state["seconds"])

    def note(label):
        seconds = time.monotonic()-start + state["recovery"]["interruption_after_seconds"]
        state.update(last=label, seconds=round(seconds, 2))
        ref.save(out/"status.json", state)
        print(state["count"], label, state["seconds"], flush=True)
        if seconds > cfg["seconds"]:
            raise TimeoutError(label)

    def snapshot(tag, model):
        name = f"{prefix}/{tag}.pt"
        data = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if not all(torch.isfinite(v).all() for v in data.values()):
            raise FloatingPointError(name)
        if name in EXISTING:
            prior = load(out/name)
            if ref.sha(out/name) != EXISTING[name] or ref.digest(data) != ref.digest(prior):
                raise ValueError("Optimizer reconstruction mismatch at "+name)
            assert all(torch.equal(v, prior[k]) for k, v in data.items())
            state["recovery"]["checked"].append(name)
            print("Exact checkpoint match", name, flush=True)
        else:
            with (out/name).open("xb") as f:
                torch.save(data, f)
        state["files"][name] = ref.sha(out/name)

    raw = ref.training_draws()
    masks = exp.make_masks(raw["u"])
    assert ref.digest(raw) == cfg["draws"]
    assert {a: ref.digest(dict(m=m)) for a, m in masks.items()} == cfg["masks"]
    draws = {k: v.cuda() for k, v in raw.items()}
    masks = {a: m.cuda() for a, m in masks.items()}
    for seed in exp.SEEDS[3:]:
        train, p = ref.sample(seed)
        assert cfg["samples"][str(seed)] == dict(train=ref.digest(train), perm=ref.digest(dict(p=p)))
        x, y = (torch.from_numpy(train[k]).cuda() for k in ("x", "y"))
        del train, p
        space = flow.spatial_basis(x)
        shared = ref.build("mlp", exp.D)
        assert ref.digest(shared.state_dict()) == cfg["init"]
        prefix = str(seed)
        if seed == 121474:
            shared.load_state_dict(load(out/prefix/"pretrain.pt"), strict=True)
            shared.cuda()
        else:
            (out/prefix).mkdir()
            note(prefix+"/x")
            shared.cuda()
            flow.pretrain_x(shared, x)
            snapshot("pretrain", shared)
            state["shared"][prefix] = ref.digest(shared.state_dict())
        before = state["shared"][prefix]
        assert ref.digest(shared.state_dict()) == before and shared.gate.eq(1).all()
        for arm in exp.ARMS:
            prefix = f"{seed}/{arm}"
            assert prefix not in state["picks"]
            if prefix != "121474/fixed":
                (out/prefix).mkdir()
            note(prefix)
            model = exp.fit(shared, space, y, draws, masks[arm], arm, snapshot)
            assert state["recovery"]["checked"] == list(EXISTING)
            g, n, top = ref.endpoint(model)
            assert ref.digest(shared.state_dict()) == before
            dest = prefix+"/endpoint.npz"
            with (out/dest).open("xb") as f:
                np.savez_compressed(f, gate=g, norm=n)
            state["files"][dest] = ref.sha(out/dest)
            state["picks"][prefix] = top
            state["count"] += 1
            note("locked/"+prefix)
            del model
        del shared
    assert state["count"] == len(state["picks"]) == 30 and len(state["files"]) == 126
    assert cfg == exp.design() and ref.sha(out/"design.json") == KEY
    assert all(ref.sha(out/k) == v for k, v in state["files"].items())
    assert ref.sha(Path(__file__)) == code_hash
    ref.save(out/"locked.json", state["picks"])
    state["files"]["locked.json"] = ref.sha(out/"locked.json")
    state["done"] = True
    note("complete")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-with-sha256")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.resume_with_sha256:
        with torch.cuda.stream(torch.cuda.Stream()):
            resume(args.resume_with_sha256)
    else:
        preflight()
