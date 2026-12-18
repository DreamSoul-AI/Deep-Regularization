"""Paired conditional-label time ranges using the Table 4C numerical recipe."""
import argparse
import copy
import importlib.util
import time
from pathlib import Path

import numpy as np
import torch

from . import conditional_flow as flow, flow_dimension_dag as common
from .xor_label_objective import DirectEndpoint, checkpoint, load


OUT = Path("results/studies/fm_label_path_20261212")
PLAN = Path("docs/plans/PLAN_20261212_FM_LABEL_PATH.md")
ARMS = ("Direct", "FM-0", "FM-low", "FM-high", "FM-full")
TASKS = (("xor", 1024, 121251), ("ring+xor", 512, 121261))
STEPS = flow.WARMUP_STEPS + flow.ADMM_STEPS
OBSERVE = 500


def time_grid(arm, uniform):
    if arm == "FM-0":
        return torch.zeros_like(uniform)
    if arm == "FM-low":
        return .5 * uniform
    if arm == "FM-high":
        return .5 * uniform + .5
    if arm in ("Direct", "FM-full"):
        return uniform
    raise ValueError(arm)


def cases():
    spec = importlib.util.spec_from_file_location("benchmark_data", common.GEN)
    data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data)
    for i in range(6):
        for task, dim, first in TASKS:
            seed = first + i
            np.random.seed(seed)
            x, _, y = data.generate_dataset(task, 1000, dim)
            permutation = np.random.permutation(dim)
            rows = np.random.default_rng(15).permutation(np.arange(167, 1000))[128:]
            values = dict(x=np.ascontiguousarray(2 * x[rows][:, permutation] - 1, dtype=np.float32),
                          y=(2 * y[rows] - 1).astype(np.float32).reshape(-1, 1),
                          permutation=permutation, rows=rows)
            yield dict(key=f"{task}-{seed}", task=task, seed=seed, dim=dim, k=common.TASKS[task],
                       input_hash=common.digest(values)), values


def schedule(n, d, device, steps=STEPS, warm=flow.WARMUP_STEPS, batch=flow.BATCH):
    rng = torch.Generator().manual_seed(17)
    rows = torch.empty((steps, batch), dtype=torch.long)
    uniform = torch.empty((steps, batch, 1))
    noise = torch.empty_like(uniform)
    for i in range(steps):
        rows[i] = torch.randint(n, (batch,), generator=rng)
        uniform[i] = torch.rand((batch, 1), generator=rng)
        noise[i] = torch.randn((batch, 1), generator=rng)
    masks = torch.rand(warm, d, generator=torch.Generator().manual_seed(19))
    masks = (masks > .5).float().div_(.5 + 1e-8)
    draws = dict(rows=rows, uniform=uniform, noise=noise, masks=masks)
    key = common.digest({name: v.numpy() for name, v in draws.items()})
    return {name: v.to(device) for name, v in draws.items()}, key


def train_segment(model, spatial, clean, times, noisy, rows, opt, masks, record):
    """Replay one optimizer step per batch, refreshing the auxiliary state outside capture."""
    sparse = masks is None
    z = model.gate.detach().clone()
    dual = torch.zeros_like(z)
    centers = clean.new_tensor([0., 1/3, 2/3, 1.])
    buffers = [torch.empty_like(a[0]) for a in (rows, times, noisy, clean)]
    mask = None if sparse else torch.empty_like(masks[0])
    graph = torch.cuda.CUDAGraph()

    def update():
        idx, t, y_t, target = buffers
        time_basis = (-(t - centers).square() / .10).exp()
        space = spatial.index_select(0, idx)
        basis = (space.unsqueeze(-1) * time_basis[:, None, None, :]).flatten(-2)
        if mask is not None:
            basis = basis * mask[:, None]
        pred = model.predict_from_basis(basis, y_t, t)
        loss = (pred - target).square().mean()
        if sparse:
            loss = loss + .5 * flow.RHO * (model.gate - z + dual).square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()

    for i in range(len(rows)):
        for dest, source in zip(buffers, (rows, times, noisy, clean)):
            dest.copy_(source[i])
        if mask is not None:
            mask.copy_(masks[i])
        if i < 3:
            loss = update()
        else:
            if i == 3:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    loss = update()
            graph.replay()
        if sparse and ((i + 1) % flow.PROX_INTERVAL == 0 or i + 1 == len(rows)):
            flow.update_ratio_admm(model, z, dual, flow.PENALTIES["xor"])
        if (i + 1) % OBSERVE == 0 or i + 1 == len(rows):
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite supervised update")
            record()
    return z, dual


def fit(arm, start, spatial, labels, draws):
    model = copy.deepcopy(start)
    if arm == "Direct":
        model = DirectEndpoint(start.dimension).to(labels.device)
        model.load_state_dict(start.state_dict())
    assert all(torch.equal(w, v) for w, v in zip(model.parameters(), start.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=labels.new_tensor(.001),
                            weight_decay=.0001, fused=True, capturable=True)
    times = time_grid(arm, draws["uniform"])
    rows = draws["rows"]
    clean = labels[rows]
    noisy = torch.lerp(draws["noise"], clean, times)
    history = []

    @torch.no_grad()
    def record():
        history.append(torch.stack((model.gate, model.column_norm())))

    warm = len(draws["masks"])
    for section, masks in [(slice(None, warm), draws["masks"]), (slice(warm, None), None)]:
        z, dual = train_segment(model, spatial, clean[section], times[section], noisy[section],
                                rows[section], opt, masks, record)
    assert all(int(s["step"]) == len(times) for s in opt.state.values())
    gate, norm = torch.stack(history).cpu().numpy().transpose(1, 0, 2)
    weights = model.endpoint[0].weight.detach()[:, :start.dimension * 32].cpu().numpy()
    blocks = weights.reshape(128, start.dimension, 32)
    rebuilt = np.sqrt(np.einsum("ijk,ijk->j", blocks, blocks, dtype=np.float64))
    np.testing.assert_allclose(rebuilt, norm[-1], rtol=2e-5, atol=1e-6)
    values = dict(gate=gate, norm=norm, scores=np.abs(gate) * norm,
                  z=z.cpu().numpy(), dual=dual.cpu().numpy())
    assert all(np.isfinite(a).all() for a in values.values())
    return values


def prepare():
    source = Path(__file__).parent
    paths = [Path(__file__), source / "xor_label_objective.py", source / "flow_dimension_dag.py",
             source / "conditional_flow.py", PLAN, common.GEN]
    hashes = {str(path.resolve().relative_to(Path.cwd())): common.sha(path) for path in paths}
    old = common.read(Path("results/studies/xor_label_objective_20261204_v1/freeze.json"))
    assert common.sha(common.GEN) == old["files"]["generator.py"]
    assert common.sha(source / "conditional_flow.py") == old["files"]["conditional_flow.py"]
    jobs = [job for job, _ in cases()]
    assert len({job["input_hash"] for job in jobs}) == 12
    return dict(files=hashes, jobs=jobs, arms=list(ARMS), torch=str(torch.__version__),
                numpy=np.__version__, gpu=torch.cuda.get_device_name())


def execute():
    lock = OUT / "design.json"
    design = common.read(lock)
    assert prepare() == design
    fingerprint = common.sha(lock)
    begin = time.monotonic()
    accepted = 0
    for job, arrays in cases():
        folder = OUT / job["key"]
        folder.mkdir(exist_ok=True)
        x = torch.from_numpy(arrays["x"]).cuda()
        y = torch.from_numpy(arrays["y"]).cuda()
        torch.default_generator.manual_seed(0)
        model = flow.ConditionalLabelEndpoint(job["dim"]).cuda()
        path = folder / "pretrain.pt"
        if not path.exists():
            flow.pretrain_x(model, x)
            checkpoint(path, dict(case=job, design=fingerprint, state=model.state_dict()))
        saved = load(path)
        assert saved["case"] == job and saved["design"] == fingerprint
        model.load_state_dict(saved["state"])
        assert torch.all(model.gate == 1) and model.gate.requires_grad
        shared = common.sha(path)
        spatial = flow.spatial_basis(x)
        draws, draw_hash = schedule(len(x), x.shape[1], x.device)
        for arm in ARMS:
            target = folder / (arm + ".npz")
            meta = folder / (arm + ".json")
            identity = dict(case=job["key"], arm=arm, design=fingerprint,
                            start=shared, schedule=draw_hash, steps=STEPS)
            if meta.exists():
                assert common.read(meta) == dict(identity, sha256=common.sha(target))
            else:
                trace = fit(arm, model, spatial, y, draws)
                assert trace["scores"].shape == (STEPS // OBSERVE, job["dim"])
                tmp = target.with_suffix(".part")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, **trace)
                tmp.replace(target)
                common.save(meta, dict(identity, sha256=common.sha(target)))
            accepted += 1
            print(f"{accepted}/60 {job['key']} {arm}, elapsed {time.monotonic()-begin:.1f}s", flush=True)
            common.save(OUT / "status.json", dict(completed=accepted, total=60, at=common.now(),
                                                design=fingerprint, latest=identity))
    assert accepted == 60


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "prepare":
        OUT.mkdir(parents=True, exist_ok=True)
        lock = OUT / "design.json"
        design = prepare()
        if lock.exists():
            assert common.read(lock) == design
        else:
            common.save(lock, design)
        print("12 input cases, 60 supervised paths", common.sha(lock))
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            execute()


if __name__ == "__main__":
    main()
