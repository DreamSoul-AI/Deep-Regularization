"""Six paired MLP endpoints, including one shared Y-to-ADMM handoff."""
import argparse
import copy
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import fm_xor_p2 as parent

ref, flow, ROOT = parent.ref, parent.flow, parent.ROOT
OUT = ROOT/"results/studies/fm_xor_centered_20261213"
PLAN = ROOT/"docs/plans/PLAN_20261213_FM_XOR_CENTERED.md"
TEST = ROOT/"tests/ours_vs_lasso/test_fm_xor_centered.py"
PREV = ROOT/"docs/ours-vs-lasso/xor-p2/run/design.json"
LOCK = "d75385ecbba8fb6ab184ce69cba7d74c05557d32ea3d4bbec3b620afc691e748"
SEEDS = list(range(121491, 121497))
ARMS = ["p2", "centered", "rms", "taper", "gate", "ramp"]
WARM, TAIL, RISE = 1500, 500, 1500
LR, GATE_LR = .001, .00025
C = flow.PENALTIES["xor"]


def warm_key(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return "centered" if arm == "ramp" else arm


def make_masks(u, steps=WARM, tail=TAIL):
    base = ref.mask(u, steps, "cosine")
    q = 1-(.5+.25*torch.linspace(0, math.pi, steps).cos()[:, None])
    taper = base.clone()
    a = .5*(1+torch.linspace(0, math.pi, tail).cos()[:, None])
    taper[-tail:] = 1+a*(base[-tail:]-1)
    return dict(p2=base, centered=base, rms=base*q.sqrt(), taper=taper, gate=base)


def penalty(arm, step):
    return C*min(step/RISE, 1.) if arm == "ramp" else C


def optimizer(model, arm):
    params = model.parameters()
    if arm == "gate":
        params = [{"params": [model.gate], "lr": model.gate.new_tensor(GATE_LR)},
                  {"params": list(model.endpoint.parameters())}]
        assert len(list(model.parameters())) == len(params[1]["params"])+1
    return torch.optim.AdamW(params, lr=model.gate.new_tensor(LR), weight_decay=.0001,
                             fused=True, capturable=True)


def paths(y, draws):
    rows, t, noise = (draws[k] for k in ("rows", "uniform", "noise"))
    clean = y[rows]
    return clean, t, torch.lerp(noise, clean, t), rows


def warmup(shared, space, inputs, mask, arm):
    assert warm_key(arm) == arm
    model = copy.deepcopy(shared)
    opt = optimizer(model, arm)
    mean = None if arm == "p2" else space.mean(0)
    parent.segment(model, space, *(u[:len(mask)] for u in inputs), opt, mask, mean, None, None)
    assert all(int(opt.state[p]["step"]) == len(mask) for p in model.parameters())
    if arm == "gate":
        opt.param_groups[0]["lr"].fill_(LR)
    return model, opt


def restore(shared, start, arm):
    model = copy.deepcopy(shared)
    model.load_state_dict(start["model"], strict=True)
    opt = optimizer(model, warm_key(arm))
    opt.load_state_dict(start["optimizer"])
    for group in opt.param_groups:
        assert group["lr"].is_cuda and abs(group["lr"].item()-LR) < 1e-9
    return model, opt


def sparse(model, opt, space, inputs, arm, checkpoint, observe=RISE):
    """Keep the control update order. Only the ramp arm changes the prox coefficient."""
    z = model.gate.detach().clone()
    dual = torch.zeros_like(z)
    batch = [torch.empty_like(v[0]) for v in inputs]
    knots = space.new_tensor([0., 1/3, 2/3, 1.])
    graph = torch.cuda.CUDAGraph()

    def update():
        target, t, yt, idx = batch
        features = space.index_select(0, idx)
        local = (-(t-knots).square()/.10).exp()
        pred = model.predict_from_basis(parent.encode(features, local), yt, t)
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
            flow.update_ratio_admm(model, z, dual, penalty(arm, i+1))
        if (i+1) % 250 == 0 or i+1 == steps:
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite ADMM loss at {i+1}")
        if i+1 == observe:
            checkpoint(model, opt, z, dual)


def hashes(masks):
    return {a: ref.digest(dict(m=m)) for a, m in masks.items()}


def design():
    assert ref.sha(PREV) == LOCK
    old = ref.read(PREV)
    paths_used = [Path(__file__), Path(parent.__file__), Path(ref.__file__),
                  Path(flow.__file__), PLAN, TEST]
    files = {f.relative_to(ROOT).as_posix(): hashlib.sha256(
        f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in paths_used}
    for path in (parent.__file__, ref.__file__, flow.__file__):
        key = Path(path).relative_to(ROOT).as_posix()
        assert files[key] == old["files"][key]
    raw = ref.training_draws()
    mask_hash = hashes(make_masks(raw["u"]))
    assert mask_hash["centered"] == mask_hash["p2"] == old["masks"]["centered"]
    assert ref.digest(raw) == old["draws"]
    assert ref.digest(ref.build("mlp", ref.D).state_dict()) == old["init"]
    assert (old["c"], old["rho"], old["steps"]) == (C, flow.RHO, [flow.X_STEPS, WARM, flow.ADMM_STEPS])
    samples = {}
    for seed in SEEDS:
        data, p = ref.sample(seed)
        samples[str(seed)] = dict(train=ref.digest(data), perm=ref.digest(dict(p=p)))
    assert len({s["train"] for s in samples.values()}) == 6
    assert not set(old["seeds"]).intersection(SEEDS)
    return dict(previous=LOCK, seeds=SEEDS, arms=ARMS, warm_source={a:warm_key(a) for a in ARMS},
                files=files, samples=samples, draws=old["draws"], init=old["init"], masks=mask_hash,
                lr=LR, gate_lr=GATE_LR, c=C, rho=flow.RHO, steps=old["steps"], decay=.0001,
                prox=flow.PROX_INTERVAL, tail=TAIL, rise=RISE, d=ref.D, k=2, batch=flow.BATCH,
                seconds=2400, numpy=np.__version__, torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name())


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
    masks = make_masks(raw["u"])
    assert ref.digest(raw) == cfg["draws"] and hashes(masks) == cfg["masks"]
    draws = {k:v.cuda() for k,v in raw.items()}
    masks = {k:v.cuda() for k,v in masks.items()}
    for seed in SEEDS:
        train, perm = ref.sample(seed)
        assert dict(train=ref.digest(train), perm=ref.digest(dict(p=perm))) == cfg["samples"][str(seed)]
        x, y = (torch.from_numpy(train[k]).cuda() for k in ("x", "y"))
        del train, perm
        (out/str(seed)).mkdir()
        space = flow.spatial_basis(x)
        batches = paths(y, draws)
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
            source = f"{seed}/{warm_key(arm)}/warm.pt"
            if arm != "ramp":
                model, opt = warmup(shared, space, batches, masks[arm], arm)
                snapshot(source, model, opt)
                del model, opt
            assert ref.sha(out/source) == state["files"][source]
            state["handoffs"][key] = state["files"][source]
            start_state = torch.load(out/source, map_location="cuda", weights_only=True)
            model, opt = restore(shared, start_state, arm)
            del start_state
            note(key+"/handoff")

            def save_sparse(m, o, z, dual):
                snapshot(key+"/sparse.pt", m, o, z=z, dual=dual)
                note(key+"/sparse1500")

            sparse(model, opt, space, post, arm, save_sparse)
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
        assert state["handoffs"][f"{seed}/centered"] == state["handoffs"][f"{seed}/ramp"]
        del shared
    assert state["count"] == len(state["picks"]) == 36 and len(state["files"]) == 144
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
