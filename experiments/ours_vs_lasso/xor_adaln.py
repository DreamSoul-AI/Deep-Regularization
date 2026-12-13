"""Paired XOR study: two complete backbones x warm-up length x column dropout.

Run with python -m experiments.ours_vs_lasso.xor_adaln {freeze,run} --out DIR.
The test and audit programs are independent of the training entry point.
"""
import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import conditional_flow as flow

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [Path(__file__), Path(flow.__file__), ROOT / "tests/ours_vs_lasso/test_xor_adaln.py",
           ROOT / "docs/ours-vs-lasso/xor-adaln/PROTOCOL.md"]
REFERENCE = "434a278698ab73973c3acc0992b5e2064d8a78ef"
D, W = 1024, 128
SEEDS = list(range(121451, 121457))
BACKBONES = ("mlp", "adaln")
LENGTHS = (1500, 3000)
DROPS = ("fixed", "cosine")
ARMS = [f"{b}_{t}_{p}" for b in BACKBONES for t in LENGTHS for p in DROPS]


class JointAdaLN(nn.Module):
    """No-residual joint AdaLN (upstream arm A), omitting unused legacy parameters."""
    def __init__(self, d):
        super().__init__()
        self.dimension = d
        base = flow.ConditionalLabelEndpoint(d)
        self.gate, self.time = base.gate, base.time
        self.register_buffer("knots", torch.tensor([-2.5,-1.5,-.65,0.,.65,1.5,2.5]))
        stem = nn.Linear(d*4 + 4, W)
        # Reconstruct the upstream QR projection and midpoint contraction.
        raw = torch.randn(d, 32, 4, generator=torch.Generator().manual_seed(23))
        q = torch.linalg.qr(raw).Q.contiguous()
        last = torch.randn(d+1, 32, 4, generator=torch.Generator().manual_seed(23))[-1]
        mid = flow.temporal_basis(torch.tensor([[.5]])).view(4, 1)
        self.x_proj = nn.Parameter((q.view(d, 8, 4, 4)*mid).sum(dim=2))
        self.y_proj = nn.Parameter((torch.linalg.qr(last).Q.reshape(8, 4, 4)*mid).sum(dim=1))
        with torch.no_grad():
            old = base.endpoint[0]
            blocks = old.weight[:, :d*32].reshape(W, d, 32).transpose(0, 1)
            compressed = torch.bmm(blocks, q).transpose(0, 1).flatten(1)
            stem.weight[:, :d*4].copy_(compressed * math.sqrt(8))
            # The joint stem keeps the first four coordinates of the aligned label block.
            slope = torch.empty(d+1, 32).uniform_(-1, 1, generator=torch.Generator().manual_seed(0))[-1]
            stem.weight[:, -4:].copy_((old.weight[:, -1:]*slope/slope.square().sum())[:, :4])
            stem.bias.copy_(old.bias)
        layers = [stem, nn.SiLU()]
        for j in (2, 4, 6):
            mod = nn.Linear(16, W*2)
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)
            layers += [base.endpoint[j], nn.LayerNorm(W, elementwise_affine=False), mod, nn.SiLU()]
        self.endpoint = nn.ModuleList(layers + [base.endpoint[-1]])

    def correction(self, space, t, gate, label=None):
        x4 = torch.bmm((space*gate[:, None]).transpose(0, 1), self.x_proj).transpose(0, 1)
        if label is None:
            y4 = space.new_zeros(len(t), 4)
        else:
            # Keep knots on the device so a captured step has no host-to-device copy.
            bumps = (-(label-self.knots).square()/.65).exp()
            y4 = torch.cat((bumps,label),dim=1) @ self.y_proj
        encoded = self.time(t)
        h = self.endpoint[1](self.endpoint[0](torch.cat((x4.flatten(1), y4), dim=1)))
        for j in (2, 6, 10):
            h = self.endpoint[j+1](self.endpoint[j](h))
            gamma, beta = self.endpoint[j+2](encoded).chunk(2, dim=-1)
            h = self.endpoint[j+3](h*(1+gamma)+beta)
        return self.endpoint[-1](h)

    def predict(self, space, y_t, t, mask):
        scale = (t.square()+(1-t).square()).sqrt()
        gate = self.gate if mask is None else self.gate*mask
        corr = self.correction(space, t, gate, y_t/scale)
        return t*y_t/scale.square()+(1-t)*corr/scale

    @torch.no_grad()
    def column_norm(self):
        blocks = self.endpoint[0].weight[:, :-4].reshape(W, self.dimension, 4).transpose(0, 1)
        return (blocks @ self.x_proj.transpose(1, 2)).norm(dim=(1, 2))


def build(backbone, d):
    torch.default_generator.manual_seed(0)
    return {"mlp": flow.ConditionalLabelEndpoint, "adaln": JointAdaLN}[backbone](d)


def pretrain(model, x):
    if not isinstance(model, JointAdaLN):
        flow.pretrain_x(model, x)
        return
    # Apply the local X optimizer, noise stream and head replacement to the joint network.
    model.gate.requires_grad_(False)
    saved_head = model.endpoint[-1]
    saved_y = model.endpoint[0].weight[:, -4:].detach().clone()
    if x.is_cuda:
        torch.cuda.default_generators[x.device.index].manual_seed(30)
    else:
        torch.default_generator.manual_seed(30)
    model.endpoint[-1] = nn.Linear(W, x.shape[1], device=x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, fused=x.is_cuda)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, flow.X_STEPS, eta_min=.00003)
    rng = torch.Generator(device=x.device).manual_seed(71)
    variance = x.var(unbiased=False)
    for _ in range(flow.X_STEPS):
        rows = torch.randint(len(x), (flow.BATCH,), device=x.device, generator=rng)
        target = x[rows]
        t = torch.rand((len(target), 1), device=x.device, generator=rng)
        noise = torch.randn(target.shape, device=x.device, generator=rng)
        noisy = torch.lerp(noise, target, t)
        std = (variance*t.square()+(1-t).square()).sqrt()
        skip = variance*t*noisy/std.square()
        correction = model.correction(flow.spatial_basis(noisy), t, model.gate)
        loss = (skip+(1-t)*correction/std-target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lr.step()
    if not torch.isfinite(loss.detach()):
        raise FloatingPointError("X loss")
    with torch.no_grad():
        model.endpoint[0].weight[:, -4:].copy_(saved_y)
    model.endpoint[-1] = saved_head
    model.gate.requires_grad_(True)


def sample(seed):
    # Match the benchmark random stream including the unused knockoff matrix.
    r = np.random.RandomState(seed)
    raw = r.rand(1000, D)
    label = ((raw[:, 0]-.5)*(.5-raw[:, 1]) >= 0)
    r.rand(*raw.shape)
    permutation = r.permutation(D)
    rows = np.random.default_rng(15).permutation(np.arange(167, 1000))[128:]
    x = np.ascontiguousarray(2*raw[rows][:, permutation]-1, dtype=np.float32)
    y = np.where(label[rows, None], 1., -1.).astype(np.float32)
    return dict(x=x, y=y, idx=rows), permutation


def schedule(n, d, warm, sparse, batch):
    r = torch.Generator().manual_seed(17)
    rows = torch.empty(warm+sparse, batch, dtype=torch.long)
    t = torch.empty(warm+sparse, batch, 1)
    noise = torch.empty_like(t)
    for i in range(warm+sparse):
        rows[i] = torch.randint(n, (batch,), generator=r)
        t[i] = torch.rand((batch, 1), generator=r)
        noise[i] = torch.randn((batch, 1), generator=r)
    u = torch.rand(warm, d, generator=torch.Generator().manual_seed(19))
    return dict(rows=rows, uniform=t, noise=noise, u=u)


def mask(u, length, kind):
    if kind == "fixed":
        return 2*(u[:length] > .5).float()
    if kind != "cosine":
        raise ValueError(kind)
    p = .5+.25*torch.linspace(0, math.pi, length).cos()[:, None]
    return (u[:length] > p).float()/(1-p)


def segment(model, space, target, t, noisy, rows, opt, masks):
    """One graph replay per step. The dual variables change only in the sparse phase."""
    is_joint = isinstance(model, JointAdaLN)
    z = model.gate.detach().clone()
    dual = torch.zeros_like(z)
    inputs = (rows, t, noisy, target)
    batch = [torch.empty_like(src[0]) for src in inputs]
    mask_buffer = torch.empty_like(masks[0]) if masks is not None else None
    knots = t.new_tensor([0., 1/3, 2/3, 1.])
    graph = torch.cuda.CUDAGraph()

    def step():
        idx, time_point, yt, clean = batch
        features = space.index_select(0, idx)
        if is_joint:
            pred = model.predict(features, yt, time_point, mask_buffer)
        else:
            local = (-(time_point-knots).square()/.10).exp()
            basis = (features.unsqueeze(-1)*local[:, None, None, :]).flatten(-2)
            if mask_buffer is not None:
                basis = basis*mask_buffer[:, None]
            pred = model.predict_from_basis(basis, yt, time_point)
        loss = (pred-clean).square().mean()
        if masks is None:
            loss = loss+.5*flow.RHO*(model.gate-z+dual).square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()

    for i in range(len(rows)):
        for dst, src in zip(batch, inputs):
            dst.copy_(src[i])
        if mask_buffer is not None:
            mask_buffer.copy_(masks[i])
        if i < 3:
            loss = step()
        else:
            if i == 3:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    loss = step()
            graph.replay()
        if masks is None and ((i+1) % flow.PROX_INTERVAL == 0 or i+1 == len(rows)):
            flow.update_ratio_admm(model, z, dual, flow.PENALTIES["xor"])
        if (i+1) % 250 == 0 or i+1 == len(rows):
            if not torch.isfinite(loss):
                raise FloatingPointError("Y loss")


def fit(shared, space, y, draws, masks):
    model = copy.deepcopy(shared)
    opt = torch.optim.AdamW(model.parameters(), lr=y.new_tensor(.001), weight_decay=.0001,
                            fused=True, capturable=True)
    n = len(draws["u"])
    rows, t, noise = (draws[key] for key in ("rows", "uniform", "noise"))
    clean = y[rows]
    mixed = torch.lerp(noise, clean, t)
    for sl, m in ((slice(len(masks)), masks), (slice(n, None), None)):
        segment(model, space, clean[sl], t[sl], mixed[sl], rows[sl], opt, m)
    assert all(int(opt.state[p]["step"]) == len(masks)+len(rows)-n for p in model.parameters())
    return model


def endpoint(model):
    d = model.dimension
    g = model.gate.detach().cpu().numpy()
    a = model.column_norm().detach().cpu().numpy()
    w = model.endpoint[0].weight.detach().cpu().numpy().astype(float)
    if isinstance(model, JointAdaLN):
        proj = model.x_proj.detach().cpu().numpy().astype(float)
        effective = np.einsum("wdp,dcp->wdc", w[:, :-4].reshape(W,d,4), proj)
    else:
        effective = w[:, :d*32].reshape(W,d,32)
    np.testing.assert_allclose(a, np.sqrt((effective**2).sum((0, 2))), rtol=2e-5, atol=1e-6)
    score = np.abs(g)*a
    if not np.isfinite(score).all():
        raise FloatingPointError("non-finite rank")
    order = np.argsort(-score, kind="stable")
    if score[order[1]] == score[order[2]]:
        raise ValueError("boundary tie")
    return g, a, order[:2].tolist()


def digest(values):
    h = hashlib.sha256()
    for name, value in sorted(values.items()):
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        h.update(repr((name,value.shape,value.dtype.str)).encode("ascii"))
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix+".part")
    with tmp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def training_draws():
    return schedule(705, D, max(LENGTHS), flow.ADMM_STEPS, flow.BATCH)


def design():
    files = {p.relative_to(ROOT).as_posix():hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in SOURCES}
    inputs = {}
    for seed in SEEDS:
        train, p = sample(seed)
        inputs[str(seed)] = dict(train=digest(train), perm=digest(dict(p=p)))
    draws = training_draws()
    masks = {f"{n}_{m}":digest(dict(m=mask(draws["u"],n,m))) for n in LENGTHS for m in DROPS}
    init = {}
    for b in BACKBONES:
        model = build(b,D)
        init[b] = dict(hash=digest(model.state_dict()), parameters=sum(p.numel() for p in model.parameters()))
    return dict(seeds=SEEDS, arms=ARMS, d=D, k=2, samples=inputs, draws=digest(draws), masks=masks,
                init=init, x=flow.X_STEPS, sparse=flow.ADMM_STEPS, batch=flow.BATCH,
                c=flow.PENALTIES["xor"], rho=flow.RHO, reference=REFERENCE, files=files,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), numpy=np.__version__,
                seconds=2400)


def run(out):
    cfg = read(out/"design.json")
    assert set(out.iterdir()) == {out/"design.json"} and cfg == design()
    lock = sha(out/"design.json")
    with (out/"run.lock").open("x", encoding="ascii") as f:
        f.write(lock)
    start = time.monotonic()
    raw = training_draws()
    assert digest(raw) == cfg["draws"]
    draws = {k:v.cuda() for k,v in raw.items()}
    masks = {(n,m):mask(raw["u"],n,m).cuda() for n in LENGTHS for m in DROPS}
    state = dict(design=lock, count=0, files={}, shared={}, done=False)

    def progress(label):
        elapsed = time.monotonic()-start
        assert elapsed < cfg["seconds"]
        state.update(seconds=round(elapsed,2), last=label)
        save(out/"status.json",state)
        print(state["count"], label, round(elapsed,1), flush=True)

    for seed in SEEDS:
        train, p = sample(seed)
        assert cfg["samples"][str(seed)] == dict(train=digest(train),perm=digest(dict(p=p)))
        x, y = (torch.from_numpy(train[k]).cuda() for k in ("x","y"))
        del p, train
        space = flow.spatial_basis(x)
        arrays, chosen = {}, {}
        for b in BACKBONES:
            assert time.monotonic()-start < cfg["seconds"]
            shared = build(b,D)
            assert digest(shared.state_dict()) == cfg["init"][b]["hash"]
            shared.cuda()
            pretrain(shared,x)
            assert shared.gate.eq(1).all()
            before = digest(shared.state_dict())
            state["shared"][f"{seed}/{b}"] = before
            for n in LENGTHS:
                for m in DROPS:
                    arm = f"{b}_{n}_{m}"
                    assert time.monotonic()-start < cfg["seconds"]
                    model = fit(shared,space,y,draws,masks[n,m])
                    gate, norm, picks = endpoint(model)
                    assert digest(shared.state_dict()) == before
                    arrays[arm+"_gate"] = gate
                    arrays[arm+"_norm"] = norm
                    chosen[arm] = picks
                    state["count"] += 1
                    progress(f"{seed}/{arm}")
                    del model
            del shared
        assert list(chosen)==ARMS
        payload = out/f"{seed}.npz"
        with payload.open("xb") as f:
            np.savez_compressed(f,**arrays)
        frozen = out/f"{seed}.json"
        save(frozen,chosen)
        for path in (payload,frozen):
            state["files"][path.name] = sha(path)
        _, perm = sample(seed)
        report = {a:int((perm[ix]<2).sum()) for a,ix in read(frozen).items()}
        print(seed, "Top-2", report, flush=True)
        progress(f"locked/{seed}")
    assert cfg == design() and lock == sha(out/"design.json") and state["count"] == 48
    assert all(sha(out/name)==h for name,h in state["files"].items())
    state["done"] = True
    progress("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze","run"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "freeze":
        cfg = design()
        args.out.mkdir(parents=True,exist_ok=False)
        save(args.out/"design.json",cfg)
        print("Frozen",sha(args.out/"design.json"))
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args.out)


if __name__ == "__main__":
    main()
