"""Paired ordinary P2 warm-ups. Share the first 1,000 updates, then vary p only."""
import argparse
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import fm_xor_schedules as prev

old, ref, flow, ROOT = prev.old, prev.ref, prev.flow, prev.ROOT
OUT = ROOT/"results/studies/fm_xor_tail_20261213"
PLAN = ROOT/"docs/plans/PLAN_20261213_FM_XOR_TAIL.md"
TEST = ROOT/"tests/ours_vs_lasso/test_fm_xor_tail.py"
PREV = ROOT/"docs/ours-vs-lasso/xor-schedules/run/design.json"
LOCK = "295e6df7369740059dd21b38fca46099d3ece472e13d8902c941c72c754999b3"
SEEDS = list(range(121511, 121517))
ARMS = ("p2", "zero")
CUT, WARM = 1000, 1500


def probabilities():
    p = .5 + .25*torch.linspace(0, math.pi, WARM).cos()
    zero = p.clone()
    zero[CUT:] *= .5*(1+torch.linspace(0, math.pi, WARM-CUT+1)[1:].cos())
    return dict(p2=p, zero=zero)


def masks_for(u):
    masks = {}
    for arm, p in probabilities().items():
        p = p[:, None]
        m = (u[:WARM] > p).float()/(1-p)
        if arm == "zero":
            m[-1].fill_(1.)  # p=0 also keeps an exactly zero uniform draw.
        masks[arm] = m
    return masks


def design():
    assert ref.sha(PREV) == LOCK
    prior = ref.read(PREV)
    sources = [Path(m.__file__) for m in (prev, old, old.parent, ref, flow)]
    files = {f.relative_to(ROOT).as_posix(): hashlib.sha256(
        f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in sources+[Path(__file__), PLAN, TEST]}
    for path in sources:
        key = path.relative_to(ROOT).as_posix()
        assert files[key] == prior["files"][key]
    raw = ref.training_draws()
    masks = masks_for(raw["u"])
    assert len(raw["u"]) == 3000 and ref.digest(raw) == prior["draws"]
    assert torch.equal(masks["p2"], ref.mask(raw["u"], WARM, "cosine"))
    assert torch.equal(masks["p2"][:CUT], masks["zero"][:CUT])
    assert old.hashes(masks)["p2"] == prior["masks"]["p2"]
    assert ref.digest(ref.build("mlp", ref.D).state_dict()) == prior["init"]
    assert (prior["c"], prior["rho"], prior["steps"]) == (old.C, flow.RHO, [flow.X_STEPS,WARM,flow.ADMM_STEPS])
    assert prev.schedule_grid() == prior["grid"]
    assert not set(SEEDS).intersection(prior["seeds"])
    samples = {}
    for seed in SEEDS:
        data, perm = ref.sample(seed)
        samples[str(seed)] = dict(train=ref.digest(data), perm=ref.digest(dict(p=perm)))
    assert len({s["train"] for s in samples.values()}) == 6
    return dict(previous=LOCK, files=files, seeds=SEEDS, arms=list(ARMS), cut=CUT, samples=samples,
                draws=prior["draws"], init=prior["init"], masks=old.hashes(masks),
                probabilities=ref.digest(probabilities()), post_offset=len(raw["u"]),
                steps=prior["steps"], d=ref.D, k=2, batch=flow.BATCH, lr=old.LR, decay=.0001,
                rho=flow.RHO, c=old.C, prox=flow.PROX_INTERVAL, rise=prev.RISE, schedule="linear",
                seconds=1200, numpy=np.__version__, torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name())


def finish(shared, start, space, batches, masks, cut=CUT):
    model, opt = old.restore(shared, start, "p2")
    assert all(int(opt.state[p]["step"]) == cut for p in model.parameters())
    args = tuple(b[cut:len(masks)] for b in batches)
    old.parent.segment(model, space, *args, opt, masks[cut:], None, None, None)
    assert all(int(opt.state[p]["step"]) == len(masks) for p in model.parameters())
    return model, opt


def run(out):
    cfg = ref.read(out/"design.json")
    assert set(out.iterdir()) == {out/"design.json"} and design() == cfg
    lock = ref.sha(out/"design.json")
    with (out/"run.lock").open("x", encoding="ascii") as f:
        f.write(lock)
    start = time.monotonic()
    state = dict(design=lock, files={}, count=0, shared={}, handoffs={}, picks={}, done=False)

    def note(label):
        elapsed = time.monotonic()-start
        if elapsed > cfg["seconds"]:
            raise TimeoutError(label)
        state.update(last=label, seconds=round(elapsed, 2))
        ref.save(out/"status.json", state)
        print(state["count"], label, state["seconds"], flush=True)

    def snapshot(path, model, opt=None, **aux):
        payload = dict(model=model.state_dict(), **aux)
        tensors = list(payload["model"].values()) + list(aux.values())
        if opt is not None:
            payload["optimizer"] = opt.state_dict()
            tensors.extend(v for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
        if not torch.stack([torch.isfinite(t).all() for t in tensors]).all():
            raise FloatingPointError(path)
        with (out/path).open("xb") as f:
            torch.save(payload, f)
        state["files"][path] = ref.sha(out/path)

    note("start")
    raw = ref.training_draws()
    masks = masks_for(raw["u"])
    assert ref.digest(raw) == cfg["draws"] and old.hashes(masks) == cfg["masks"]
    draws = {k:v.cuda() for k,v in raw.items()}
    masks = {k:v.cuda() for k,v in masks.items()}
    for seed in SEEDS:
        train, perm = ref.sample(seed)
        assert dict(train=ref.digest(train), perm=ref.digest(dict(p=perm))) == cfg["samples"][str(seed)]
        x, y = (torch.from_numpy(train[k]).cuda() for k in ("x", "y"))
        del train, perm
        (out/str(seed)).mkdir()
        space = flow.spatial_basis(x)
        batches = old.paths(y, draws)
        post = tuple(v[cfg["post_offset"]:] for v in batches)
        assert len(post[0]) == flow.ADMM_STEPS
        note(f"{seed}/x")
        shared = ref.build("mlp", ref.D)
        assert ref.digest(shared.state_dict()) == cfg["init"]
        shared.cuda()
        flow.pretrain_x(shared, x)
        assert shared.gate.eq(1).all()
        snapshot(f"{seed}/x.pt", shared)
        state["shared"][str(seed)] = ref.digest(shared.state_dict())
        source = f"{seed}/prefix.pt"
        model, opt = old.warmup(shared, space, batches, masks["p2"][:CUT], "p2")
        snapshot(source, model, opt)
        del model, opt
        for arm in ARMS:
            key = f"{seed}/{arm}"
            (out/key).mkdir()
            note(key+"/prefix")
            assert ref.sha(out/source) == state["files"][source]
            state["handoffs"][key] = state["files"][source]
            initial = torch.load(out/source, map_location="cuda", weights_only=True)
            model, opt = finish(shared, initial, space, batches, masks[arm])
            del initial
            snapshot(key+"/warm.pt", model, opt)
            note(key+"/warm")

            def save_sparse(m, o, z, dual):
                snapshot(key+"/sparse.pt", m, o, z=z, dual=dual)
                note(key+"/sparse1500")

            prev.sparse(model, opt, space, post, "linear", save_sparse)
            assert all(int(opt.state[p]["step"]) == WARM+flow.ADMM_STEPS for p in model.parameters())
            assert ref.digest(shared.state_dict()) == state["shared"][str(seed)]
            snapshot(key+"/final.pt", model)
            gate, norm, top = ref.endpoint(model)
            path = key+"/endpoint.npz"
            with (out/path).open("xb") as f:
                np.savez_compressed(f, gate=gate, norm=norm)
            state["files"][path] = ref.sha(out/path)
            state["picks"][key] = top
            state["count"] += 1
            note("locked/"+key)
            del model, opt
        del shared
    assert state["count"] == len(state["picks"]) == 12 and len(state["files"]) == 60
    assert lock == ref.sha(out/"design.json") and cfg == design()
    assert all(ref.sha(out/k) == h for k,h in state["files"].items())
    ref.save(out/"locked.json", state["picks"])
    state["files"]["locked.json"] = ref.sha(out/"locked.json")
    state["done"] = True
    note("complete")


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "freeze":
        cfg = design()
        args.out.mkdir(parents=True, exist_ok=False)
        ref.save(args.out/"design.json", cfg)
        print("Frozen", ref.sha(args.out/"design.json"))
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args.out)


if __name__ == "__main__":
    main()
