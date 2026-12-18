"""Cross two MLP warm-ups and four penalty schedules with identical saved handoffs."""
import argparse
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import fm_xor_centered as old

ref, flow, ROOT = old.ref, old.flow, old.ROOT
OUT = ROOT/"results/studies/fm_xor_schedules_20261213"
PLAN = ROOT/"docs/plans/PLAN_20261213_FM_XOR_SCHEDULES.md"
TEST = ROOT/"tests/ours_vs_lasso/test_fm_xor_schedules.py"
PREV = ROOT/"docs/ours-vs-lasso/xor-centered/run/design.json"
LOCK = "b339a55ab59b2f17cbd6a88aa713bba4cea78e4625db8d921b910c2894f4cb36"
SEEDS = list(range(121501, 121507))
WARMS = ("p2", "centered")
SCHEDULES = ("fixed", "linear", "delay", "cosine")
ARMS = [f"{a}_{b}" for a in WARMS for b in SCHEDULES]
WARM, RISE, DELAY = old.WARM, old.RISE, 750


def masks_for(u):
    base = ref.mask(u, WARM, "cosine")
    return {w:base for w in WARMS}


def coefficient(schedule, step):
    if schedule == "fixed":
        return old.C
    if schedule == "linear":
        return old.penalty("ramp", step)
    if schedule == "delay":
        return 0. if step <= DELAY else old.C
    if schedule == "cosine":
        return .5*old.C*(1-math.cos(math.pi*min(step/RISE, 1.)))
    raise ValueError(schedule)


def schedule_grid():
    steps = list(range(flow.PROX_INTERVAL, flow.ADMM_STEPS+1, flow.PROX_INTERVAL))
    if steps[-1] != flow.ADMM_STEPS:
        steps.append(flow.ADMM_STEPS)
    return dict(steps=steps, values={a:[coefficient(a, s) for s in steps] for a in SCHEDULES})


@torch.no_grad()
def prox(model, z, dual, c):
    if c == 0.:
        # Skip both shrinkage and radial rescaling. The original positive-C
        # path clamps its cutoff away from zero, even when passed a zero.
        z.copy_(model.gate+dual)
        dual.zero_()
    else:
        flow.update_ratio_admm(model, z, dual, c)


def sparse(model, opt, space, inputs, schedule, checkpoint, observe=RISE):
    """Keep the control update order. Change only the prox coefficient."""
    z = model.gate.detach().clone()
    dual = torch.zeros_like(z)
    batch = [torch.empty_like(v[0]) for v in inputs]
    knots = space.new_tensor([0., 1/3, 2/3, 1.])
    graph = torch.cuda.CUDAGraph()

    def update():
        target, t, yt, idx = batch
        features = space.index_select(0, idx)
        local = (-(t-knots).square()/.10).exp()
        pred = model.predict_from_basis(old.parent.encode(features, local), yt, t)
        loss = (pred-target).square().mean()+.5*flow.RHO*(model.gate-z+dual).square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()

    steps = len(inputs[0])
    for i in range(steps):
        for dst, src in zip(batch, inputs):
            dst.copy_(src[i])
        if i < 3:
            loss = update()
        else:
            if i == 3:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    loss = update()
            graph.replay()
        if (i+1) % flow.PROX_INTERVAL == 0 or i+1 == steps:
            prox(model, z, dual, coefficient(schedule, i+1))
        if (i+1) % 250 == 0 or i+1 == steps:
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite ADMM loss at {i+1}")
        if i+1 == observe:
            checkpoint(model, opt, z, dual)


def design():
    assert ref.sha(PREV) == LOCK
    prior = ref.read(PREV)
    sources = [Path(m.__file__) for m in (old, old.parent, ref, flow)]
    files = {f.relative_to(ROOT).as_posix(): hashlib.sha256(
        f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in sources+[Path(__file__), PLAN, TEST]}
    for path in sources:
        name = path.relative_to(ROOT).as_posix()
        assert files[name] == prior["files"][name]
    raw = ref.training_draws()
    mask_hash = old.hashes(masks_for(raw["u"]))
    assert all(h == prior["masks"][k] for k, h in mask_hash.items())
    assert ref.digest(raw) == prior["draws"]
    assert ref.digest(ref.build("mlp", ref.D).state_dict()) == prior["init"]
    assert not set(SEEDS).intersection(prior["seeds"])
    samples = {}
    for seed in SEEDS:
        data, p = ref.sample(seed)
        samples[str(seed)] = dict(train=ref.digest(data), perm=ref.digest(dict(p=p)))
    assert len({s["train"] for s in samples.values()}) == 6
    return dict(previous=LOCK, seeds=SEEDS, arms=ARMS, warms=list(WARMS), schedules=list(SCHEDULES),
                grid=schedule_grid(), files=files, samples=samples, draws=prior["draws"],
                init=prior["init"], masks=mask_hash, lr=old.LR, c=old.C, rho=flow.RHO,
                steps=[flow.X_STEPS, WARM, flow.ADMM_STEPS], decay=.0001, prox=flow.PROX_INTERVAL,
                delay=DELAY, rise=RISE, d=ref.D, k=2, batch=flow.BATCH, seconds=2400,
                numpy=np.__version__, torch=str(torch.__version__), gpu=torch.cuda.get_device_name())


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
        state.update(last=label, seconds=round(elapsed, 2))
        ref.save(out/"status.json", state)
        print(state["count"], label, state["seconds"], flush=True)
        if elapsed > cfg["seconds"]:
            raise TimeoutError(label)

    def snapshot(path, model, opt=None, **aux):
        payload = dict(model=model.state_dict(), **aux)
        if opt is not None:
            payload["optimizer"] = opt.state_dict()
        tensors = list(model.state_dict().values()) + list(aux.values())
        if opt is not None:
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
        post = tuple(v[len(raw["u"]):] for v in batches)
        note(f"{seed}/x")
        shared = ref.build("mlp", ref.D)
        assert ref.digest(shared.state_dict()) == cfg["init"]
        shared.cuda()
        flow.pretrain_x(shared, x)
        assert shared.gate.eq(1).all()
        snapshot(f"{seed}/x.pt", shared)
        before = ref.digest(shared.state_dict())
        state["shared"][str(seed)] = before
        for arm in ARMS:
            key = f"{seed}/{arm}"
            (out/key).mkdir()
            note(key)
            warm, schedule = arm.split("_")
            source = f"{seed}/{warm}.pt"
            if schedule == "fixed":
                model, opt = old.warmup(shared, space, batches, masks[warm], warm)
                snapshot(source, model, opt)
                del model, opt
            assert ref.sha(out/source) == state["files"][source]
            state["handoffs"][key] = state["files"][source]
            start_state = torch.load(out/source, map_location="cuda", weights_only=True)
            model, opt = old.restore(shared, start_state, warm)
            del start_state
            note(key+"/handoff")

            def save_sparse(m, o, z, dual):
                snapshot(key+"/sparse.pt", m, o, z=z, dual=dual)
                note(key+"/sparse1500")

            sparse(model, opt, space, post, schedule, save_sparse)
            assert all(int(opt.state[p]["step"]) == WARM+flow.ADMM_STEPS for p in model.parameters())
            assert ref.digest(shared.state_dict()) == before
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
        for warm in WARMS:
            assert len({state["handoffs"][f"{seed}/{warm}_{s}"] for s in SCHEDULES}) == 1
        del shared
    assert state["count"] == len(state["picks"]) == 48 and len(state["files"]) == 162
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
