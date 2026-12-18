"""Paired 1024-dimensional XOR study. Only Y warm-up masking varies.

From the repository root use python -m experiments.ours_vs_lasso.fm_xor_p2 freeze
then run. No truth is read back for scoring until the full study is locked.
"""
import argparse
import copy
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import xor_adaln as ref

flow = ref.flow
ROOT = ref.ROOT
OUT = ROOT / "results/studies/fm_xor_p2_20261213"
PLAN = ROOT / "docs/plans/PLAN_20261213_FM_XOR_P2.md"
TEST = ROOT / "tests/ours_vs_lasso/test_fm_xor_p2.py"
REFERENCE = ROOT / "docs/ours-vs-lasso/xor-adaln/run/design.json"
PREVIOUS = "da346359e2b43b2c34faad1c80efc9d75d7247d0cd377c59f95c8614a185b194"
SEEDS = list(range(121471, 121477))
ARMS = ("fixed", "p2", "group", "reverse", "centered")
D, WARM, GROUPS, OBSERVE = 1024, 1500, 8, 1500


def make_masks(uniform, steps=WARM):
    base = ref.mask(uniform, steps, "cosine")
    u = torch.rand(steps, GROUPS-1, uniform.size(1), generator=torch.Generator().manual_seed(191))
    p = .5 + .25*torch.linspace(0, math.pi, steps).cos()[:, None, None]
    other = (u > p).float() / (1-p)
    return dict(fixed=ref.mask(uniform, steps, "fixed"), p2=base,
                group=torch.cat((base[:, None], other), dim=1),
                reverse=base.flip(0), centered=base)


def encode(features, temporal, mask=None, mean=None):
    if mean is not None:
        features = mean + (features-mean)*mask[:, None]
    basis = (features.unsqueeze(-1)*temporal[:, None, None, :]).flatten(-2)
    if mask is None or mean is not None:
        return basis
    if mask.ndim == 1:
        return basis*mask[:, None]
    groups = mask.shape[0]
    return (basis.unflatten(0, (groups, -1))*mask[:, None, :, None]).flatten(0, 1)


def segment(model, space, target, times, noisy, rows, opt, masks, mean, observe, snapshot):
    """Same graph replay and proximal update order as the original MLP control."""
    sparse = masks is None
    assert not (sparse and mean is not None)
    z = model.gate.detach().clone()
    dual = torch.zeros_like(z)
    inputs = rows, times, noisy, target
    batch = [torch.empty_like(a[0]) for a in inputs]
    m = None if sparse else torch.empty_like(masks[0])
    knots = times.new_tensor([0., 1/3, 2/3, 1.])
    graph = torch.cuda.CUDAGraph()

    def step():
        idx, t, yt, clean = batch
        features = space.index_select(0, idx)
        local = (-(t-knots).square()/.10).exp()
        pred = model.predict_from_basis(encode(features, local, m, mean), yt, t)
        loss = (pred-clean).square().mean()
        if sparse:
            loss = loss+.5*flow.RHO*(model.gate-z+dual).square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()

    for i in range(len(rows)):
        for dst, src in zip(batch, inputs):
            dst.copy_(src[i])
        if not sparse:
            m.copy_(masks[i])
        if i < 3:
            loss = step()
        else:
            if i == 3:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    loss = step()
            graph.replay()
        if sparse and ((i+1) % flow.PROX_INTERVAL == 0 or i+1 == len(rows)):
            flow.update_ratio_admm(model, z, dual, flow.PENALTIES["xor"])
        if (i+1) % 250 == 0 or i+1 == len(rows):
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Y loss, step {i+1}")
        if sparse and i+1 == observe:
            snapshot("sparse", model)


def fit(shared, space, y, draws, mask, arm, snapshot, observe=OBSERVE):
    assert arm in ARMS and mask.ndim == (3 if arm == "group" else 2)
    model = copy.deepcopy(shared)
    opt = torch.optim.AdamW(model.parameters(), lr=y.new_tensor(.001), weight_decay=.0001,
                            fused=True, capturable=True)
    n = len(draws["u"])
    rows, t, noise = (draws[key] for key in ("rows", "uniform", "noise"))
    clean = y[rows]
    mixed = torch.lerp(noise, clean, t)
    mean = space.mean(0) if arm == "centered" else None
    for tag, sl, m, mu in (("warm", slice(len(mask)), mask, mean),
                           ("final", slice(n, None), None, None)):
        segment(model, space, clean[sl], t[sl], mixed[sl], rows[sl], opt, m, mu, observe, snapshot)
        snapshot(tag, model)
    assert all(int(opt.state[p]["step"]) == len(mask)+len(rows)-n for p in model.parameters())
    return model


def source_files():
    sources = [Path(__file__), Path(ref.__file__), Path(flow.__file__), PLAN, TEST]
    return {f.relative_to(ROOT).as_posix(): hashlib.sha256(
        f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in sources}


def design():
    assert ref.sha(REFERENCE) == PREVIOUS
    old = ref.read(REFERENCE)
    files = source_files()
    for path in (Path(ref.__file__), Path(flow.__file__)):
        key = path.relative_to(ROOT).as_posix()
        assert files[key] == old["files"][key]
    model = ref.build("mlp", D)
    init = ref.digest(model.state_dict())
    assert init == old["init"]["mlp"]["hash"]
    raw = ref.training_draws()
    assert ref.digest(raw) == old["draws"]
    mask_hash = {a: ref.digest(dict(m=m)) for a, m in make_masks(raw["u"]).items()}
    assert mask_hash["fixed"] == old["masks"]["1500_fixed"]
    assert mask_hash["p2"] == mask_hash["centered"] == old["masks"]["1500_cosine"]
    samples = {}
    for seed in SEEDS:
        train, p = ref.sample(seed)
        samples[str(seed)] = dict(train=ref.digest(train), perm=ref.digest(dict(p=p)))
    assert len({v["train"] for v in samples.values()}) == len(SEEDS)
    return dict(previous=PREVIOUS, files=files, samples=samples, seeds=SEEDS, arms=list(ARMS),
                d=D, k=2, groups=GROUPS, extra_stream=191, steps=[flow.X_STEPS, WARM, flow.ADMM_STEPS],
                observe=OBSERVE, batch=flow.BATCH, lr=.001, decay=.0001, c=flow.PENALTIES["xor"],
                rho=flow.RHO, prox=flow.PROX_INTERVAL, masks=mask_hash, draws=ref.digest(raw),
                init=init, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                numpy=np.__version__, seconds=2400)


def run(out):
    cfg = ref.read(out/"design.json")
    assert set(out.iterdir()) == {out/"design.json"} and cfg == design()
    key = ref.sha(out/"design.json")
    with (out/"run.lock").open("x", encoding="ascii") as f:
        f.write(key)
    start = time.monotonic()
    state = dict(design=key, files={}, shared={}, picks={}, count=0, done=False)

    def progress(label):
        elapsed = time.monotonic()-start
        state.update(seconds=round(elapsed, 2), last=label)
        ref.save(out/"status.json", state)
        print(state["count"], label, round(elapsed, 1), flush=True)
        if elapsed > cfg["seconds"]:
            raise TimeoutError(label)

    def record(path):
        state["files"][path.relative_to(out).as_posix()] = ref.sha(path)

    def snapshot(tag, model):
        dest = folder/(tag+".pt")
        parts = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if not all(torch.isfinite(v).all() for v in parts.values()):
            raise FloatingPointError(f"nonfinite {dest}")
        with dest.open("xb") as f:
            torch.save(parts, f)
        record(dest)

    progress("start")
    raw = ref.training_draws()
    masks = make_masks(raw["u"])
    assert ref.digest(raw) == cfg["draws"]
    assert {a: ref.digest(dict(m=m)) for a, m in masks.items()} == cfg["masks"]
    draws = {k: v.cuda() for k, v in raw.items()}
    masks = {a: m.cuda() for a, m in masks.items()}
    for seed in SEEDS:
        train, p = ref.sample(seed)
        assert cfg["samples"][str(seed)] == dict(train=ref.digest(train), perm=ref.digest(dict(p=p)))
        x, y = (torch.from_numpy(train[k]).cuda() for k in ("x", "y"))
        del train, p
        space = flow.spatial_basis(x)
        folder = out/str(seed)
        folder.mkdir()
        progress(f"{seed}/x")
        shared = ref.build("mlp", D)
        assert ref.digest(shared.state_dict()) == cfg["init"]
        shared.cuda()
        flow.pretrain_x(shared, x)
        assert shared.gate.eq(1).all()
        snapshot("pretrain", shared)
        before = ref.digest(shared.state_dict())
        state["shared"][str(seed)] = before
        for arm in ARMS:
            ident = f"{seed}/{arm}"
            folder = out/ident
            folder.mkdir()
            progress(ident)
            model = fit(shared, space, y, draws, masks[arm], arm, snapshot)
            gate, norm, top = ref.endpoint(model)
            assert ref.digest(shared.state_dict()) == before
            payload = folder/"endpoint.npz"
            with payload.open("xb") as f:
                np.savez_compressed(f, gate=gate, norm=norm)
            record(payload)
            state["picks"][ident] = top
            state["count"] += 1
            progress("locked/"+ident)
            del model
        del shared

    assert state["count"] == len(state["picks"]) == 30
    assert len(state["files"]) == 126
    assert key == ref.sha(out/"design.json") and cfg == design()
    assert all(ref.sha(out/k) == v for k, v in state["files"].items())
    ref.save(out/"locked.json", state["picks"])
    record(out/"locked.json")
    state["done"] = True
    progress("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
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
