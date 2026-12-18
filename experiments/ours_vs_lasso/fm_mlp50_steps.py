"""Paired duration study for the existing mlp_50. CUDA only, one frozen run."""
import argparse
import copy
import hashlib
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import current_method as main, fm_xor_p2 as warm, mlp50_inputs as inputs

ref, flow = warm.ref, main.flow
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/studies/fm_mlp50_steps_20261214"
PLAN = ROOT / "docs/plans/PLAN_20261214_FM_MLP50_STEPS.md"
TEST = ROOT / "tests/ours_vs_lasso/test_fm_mlp50_steps.py"
BUDGET = 4800
GRID = {1500: {1500: (6000, 7500), 3000: (3000, 6000, 9000), 6000: (3000, 6000)},
        500: {3000: (6000, 7000)}, 3000: {3000: (4500, 6000)}}
INITS = (0, 1)


def cases():
    for task, dim, k, first in (("xor", 1024, 2, 121701), ("ring+xor", 512, 4, 121711)):
        for seed in range(first, first+6):
            yield task, dim, k, seed


def arms(grid):
    return {f"x{x}_y{y}_s{s}": [x, y, s] for x, ys in grid.items()
            for y, marks in ys.items() for s in marks}


def cost(grid):
    return sum(x + max(ys) + sum(map(max, ys.values())) for x, ys in grid.items())


def streams(n, d, grid):
    length = max(y+max(m) for ys in grid.values() for y, m in ys.items())
    warmup = max(map(max, grid.values()))
    return ref.schedule(n, d, warmup, length-warmup, flow.BATCH)


def design():
    sources = [Path(m.__file__) for m in (flow, main, warm, inputs, ref)] + [Path(__file__), PLAN, TEST]
    files = {p.relative_to(ROOT).as_posix(): hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in sources}
    assert (flow.X_STEPS, flow.WARMUP_STEPS, flow.ADMM_STEPS) == (1500, 3000, 6000)
    assert (flow.RHO, flow.PROX_INTERVAL, flow.BATCH, flow.PENALTIES["xor"]) == (
        .03, 32, 256, .021935347467660904)
    records, draws, initial = {}, {}, {}
    for task, d, k, seed in cases():
        data = inputs.fold_inputs(task, seed, 0, d, permute=True)
        assert data["x"].shape == (705, d) and data["y"].shape == (705, 1)
        assert len(np.unique(np.concatenate([data[t] for t in ("fit", "dev", "test")]))) == 1000
        records[str(seed)] = dict(task=task, d=d, k=k, seed=seed, inputs=ref.digest(data))
        if str(d) not in draws:
            draws[str(d)] = ref.digest(streams(705, d, GRID))
            for init in INITS:
                torch.default_generator.manual_seed(init)
                initial[f"{d}_{init}"] = ref.digest(flow.ConditionalLabelEndpoint(d).state_dict())
    return dict(arms=arms(GRID), init=list(INITS), cases=records, draws=draws, initial=initial,
                files=files, updates=cost(GRID)*len(records)*len(INITS), seconds=BUDGET,
                torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), precision=torch.get_float32_matmul_precision())


def sparse(model, opt, space, arrays, marks, record):
    """Read model weights at locked endpoints. Never insert extra proximal updates."""
    z = model.gate.detach().clone()
    dual = torch.zeros_like(z)
    batch = [torch.empty_like(a[0]) for a in arrays]
    knots = space.new_tensor([0., 1/3, 2/3, 1.])
    graph = torch.cuda.CUDAGraph()

    def step():
        target, t, noisy, idx = batch
        basis = warm.encode(space.index_select(0, idx), (-(t-knots).square()/.10).exp())
        pred = model.predict_from_basis(basis, noisy, t)
        loss = (pred-target).square().mean() + .5*flow.RHO*(model.gate-z+dual).square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()

    for i in range(1, max(marks)+1):
        for dst, src in zip(batch, arrays):
            dst.copy_(src[i-1])
        if i <= 3:
            loss = step()
        else:
            if i == 4:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    loss = step()
            graph.replay()
        if i % flow.PROX_INTERVAL == 0 or i == max(marks):
            flow.update_ratio_admm(model, z, dual, flow.PENALTIES["xor"])
        if i % 250 == 0 or i in marks:
            if not torch.isfinite(loss):
                raise FloatingPointError(f"ADMM loss at {i}")
        if i in marks:
            if not (torch.isfinite(z).all() and torch.isfinite(dual).all()):
                raise FloatingPointError("ADMM state")
            record(i, model)


def train(x, y, init, grid, cpu, record, initial=None):
    def adam(net):
        return torch.optim.AdamW(net.parameters(), lr=x.new_tensor(.001), weight_decay=.0001,
                                 fused=True, capturable=True)

    space = flow.spatial_basis(x)
    masks = ref.mask(cpu["u"], len(cpu["u"]), "fixed").to(x.device)
    rows, t, noise = (cpu[key].to(x.device) for key in ("rows", "uniform", "noise"))
    target = y[rows]
    arrays = (target, t, torch.lerp(noise, target, t), rows)
    for nx, ys in grid.items():
        torch.default_generator.manual_seed(init)
        base = flow.ConditionalLabelEndpoint(x.shape[1])
        if initial is not None:
            assert ref.digest(base.state_dict()) == initial
        base.to(x.device)
        with patch.object(flow, "X_STEPS", nx):
            flow.pretrain_x(base, x)
        opt = adam(base)
        start = 0
        for ny, marks in sorted(ys.items()):
            warm.segment(base, space, *(a[start:ny] for a in arrays), opt,
                         masks[start:ny], None, None, None)
            start = ny
            model = copy.deepcopy(base)
            branch = adam(model)
            branch.load_state_dict(copy.deepcopy(opt.state_dict()))
            sparse(model, branch, space, [a[ny:ny+max(marks)] for a in arrays], marks,
                   lambda ns, m: record(f"x{nx}_y{ny}_s{ns}", m))
            assert all(int(branch.state[p]["step"]) == ny+max(marks) for p in model.parameters())
            assert all(int(opt.state[p]["step"]) == ny for p in base.parameters())
            del model, branch


def select(gate, norm, k):
    score = np.abs(gate)*norm
    top = np.argsort(-score, kind="stable")
    if not np.isfinite(score).all() or score[top[k-1]] <= score[top[k]]:
        raise ValueError("Invalid score or tied boundary")
    return top[:k].tolist()


def run():
    design_file = OUT/"design.json"
    fixed = ref.read(design_file)
    assert fixed == design()
    lock = ref.sha(design_file)
    with (OUT/"run.lock").open("x") as f:
        f.write(lock+"\n")
    start = time.monotonic()
    state = dict(design=lock, status="running", count=0, files={}, models={}, picks={})
    raw = OUT/"raw"
    raw.mkdir()

    def check():
        state["elapsed"] = round(time.monotonic()-start, 3)
        if state["elapsed"] > BUDGET:
            raise TimeoutError()

    def record(arm, model):
        check()
        key = f"{seed}_{init}_{arm}"
        assert key not in state["picks"] and arm in fixed["arms"]
        gate = model.gate.detach().cpu().numpy()
        norm = model.column_norm().detach().cpu().numpy()
        picks = select(gate, norm, k)
        weights = {name: value.cpu() for name, value in model.state_dict().items()}
        if not all(torch.isfinite(t).all() for t in weights.values()):
            raise FloatingPointError("Non-finite parameter")
        with (raw/f"{key}.pt").open("xb") as file:
            torch.save(weights, file)
        with (raw/f"{key}.npz").open("xb") as file:
            np.savez(file, gate=gate, norm=norm)
        for suffix in (".pt", ".npz"):
            state["files"][key+suffix] = ref.sha(raw/(key+suffix))
        state["models"][key] = ref.digest(weights)
        state["picks"][key] = picks
        state["count"] += 1
        ref.save(OUT/"state.json", state)

    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            for task, d, k, seed in cases():
                data = inputs.fold_inputs(task, seed, 0, d, permute=True)
                assert ref.digest(data) == fixed["cases"][str(seed)]["inputs"]
                draws = streams(len(data["x"]), d, GRID)
                assert ref.digest(draws) == fixed["draws"][str(d)]
                x, y = (torch.from_numpy(data[name]).cuda() for name in ("x", "y"))
                for init in INITS:
                    check()
                    train(x, y, init, GRID, draws, record, fixed["initial"][f"{d}_{init}"])
                    check()
                    print(state["count"], seed, init, state["elapsed"], flush=True)
        assert fixed == design() and ref.sha(design_file) == lock
        assert state["count"] == 264 and len(state["files"]) == 528
        assert all(ref.sha(raw/name) == value for name, value in state["files"].items())
        check()
        state.update(status="done")
    except BaseException as error:
        state.update(status="failed", error=repr(error))
        raise
    finally:
        ref.save(OUT/"state.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "run"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not __debug__:
        raise RuntimeError("Checks must be enabled")
    if args.action == "freeze":
        cfg = design()
        OUT.mkdir(parents=True)
        ref.save(OUT/"design.json", cfg)
        print(cfg["updates"], ref.sha(OUT/"design.json"))
    else:
        run()
