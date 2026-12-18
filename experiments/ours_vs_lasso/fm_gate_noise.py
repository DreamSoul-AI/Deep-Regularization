"""Paired warm-up noise experiment. Preserve both FM objectives and the sparse phase."""
import argparse
import copy
import importlib.util
from pathlib import Path
import time

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
import torch

from . import conditional_flow as flow
from . import flow_dimension_dag as common
from . import fm_label_path as parent
from .xor_label_objective import checkpoint, load

OUT = Path("results/studies/fm_gate_noise_20261212")
PLAN = Path("docs/plans/PLAN_20261212_FM_GATE_NOISE.md")
TASK = "ring+xor+sum"
ARMS = ("drop", "end", "none", "mult", "add", "pos")
SEEDS = {"dev": list(range(121281, 121287)), "confirm": list(range(121291, 121297))}
DIM = 512


def case(seed):
    spec = importlib.util.spec_from_file_location("synthetic", common.GEN)
    data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data)
    np.random.seed(seed)
    x, _, y = data.generate_dataset(TASK, 1000, DIM)
    p = np.random.permutation(DIM)
    return dict(x=np.ascontiguousarray(2*x[167:, p]-1), y=y[167:], perm=p)


def forest(arrays):
    x = arrays["x"]
    z = (x-x.mean(0))/(x.std(0)+1e-8)
    clf = RandomForestClassifier(n_estimators=500, n_jobs=1, random_state=51966)
    clf.fit(z, arrays["y"])
    return clf.feature_importances_


def perturbations(n, d, seed=19, switch=2000):
    u = torch.rand((n, d), generator=torch.Generator().manual_seed(seed))
    m = (u > .5).float()*2
    early = m.clone()
    early[switch:] = 1
    u = u.double().clamp(2**-25, 1-2**-25)
    z = torch.special.ndtri(u).float()
    return dict(drop=m, none=torch.ones_like(m), end=early, mult=1+z, add=z,
                pos=(-torch.log1p(-u)).float())


def warm(model, spatial, opt, rows, times, mixed, clean, noise, additive, record):
    # The default and all multiplicative controls reuse the exact original forward.
    if not additive:
        parent.train_segment(model, spatial, clean, times, mixed, rows, opt, noise, record)
        return
    buffers = [torch.empty_like(v[0]) for v in (rows, times, mixed, clean, noise)]
    centers = clean.new_tensor([0., 1/3, 2/3, 1.])
    graph = torch.cuda.CUDAGraph()

    def step():
        idx, t, yt, target, eps = buffers
        tb = (-(t - centers).square() / .10).exp()
        sp = spatial.index_select(0, idx)
        basis = (sp.unsqueeze(-1)*tb[:, None, None, :]).flatten(-2)
        condition = (basis * (model.gate + eps)[:, None]).flatten(1)
        s = (t.square() + (1-t).square()).sqrt()
        correction = model.endpoint(torch.cat((condition, model.time(t), yt/s), dim=1))
        pred = t*yt/s.square() + (1-t)*correction/s
        loss = (pred-target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()

    for i in range(len(rows)):
        for b, value in zip(buffers, (rows, times, mixed, clean, noise)):
            b.copy_(value[i])
        if i < 3:
            loss = step()
        else:
            if i == 3:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    loss = step()
            graph.replay()
        if (i+1) % parent.OBSERVE == 0 or i+1 == len(rows):
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite additive warm-up")
            record()


def fit(start, spatial, labels, draws, perturb, arm):
    model = copy.deepcopy(start)
    assert all(torch.equal(w, v) for w, v in zip(model.parameters(), start.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=labels.new_tensor(.001),
                            weight_decay=.0001, fused=True, capturable=True)
    rows, t = draws["rows"], draws["uniform"]
    clean = labels[rows]
    mixed = torch.lerp(draws["noise"], clean, t)
    n = len(perturb)
    assert n == len(draws["masks"])
    history = []

    @torch.no_grad()
    def record():
        history.append(torch.stack((model.gate, model.column_norm())))

    warm(model, spatial, opt, rows[:n], t[:n], mixed[:n], clean[:n], perturb,
         arm == "add", record)
    z, dual = parent.train_segment(model, spatial, clean[n:], t[n:], mixed[n:], rows[n:],
                                   opt, None, record)
    assert all(int(item["step"]) == len(rows) for item in opt.state.values())
    gate, norm = torch.stack(history).cpu().numpy().transpose(1, 0, 2)
    blocks = model.endpoint[0].weight.detach().cpu().numpy()[:, :model.dimension*32]
    blocks = blocks.reshape(128, model.dimension, 32)
    rebuilt = np.sqrt(np.einsum("ijk,ijk->j", blocks, blocks, dtype=np.float64))
    np.testing.assert_allclose(rebuilt, norm[-1], rtol=2e-5, atol=1e-6)
    values = dict(gate=gate, norm=norm, scores=np.abs(gate)*norm,
                  z=z.cpu().numpy(), dual=dual.cpu().numpy())
    if not all(np.isfinite(v).all() for v in values.values()):
        raise FloatingPointError("nonfinite saved values")
    return values


def design():
    sources = [Path(__file__), Path(parent.__file__), Path(flow.__file__), Path(common.__file__),
               Path(__file__).with_name("xor_label_objective.py"), PLAN, common.GEN]
    files = {str(p.resolve().relative_to(Path.cwd())): common.sha(p) for p in sources}
    old = common.read(parent.OUT / "design.json")
    for path in sources[1:5]+[common.GEN]:
        name = str(path.resolve().relative_to(Path.cwd()))
        assert files[name] == old["files"][name]
    p = perturbations(3000, DIM)
    draws, key = parent.schedule(833, DIM, "cpu")
    assert torch.equal(p["drop"], draws["masks"])
    return dict(files=files, task=TASK, dim=DIM, arms=list(ARMS), seeds=SEEDS,
                inputs={str(i):common.digest(case(i)) for ids in SEEDS.values() for i in ids},
                draws=key, noise={a:common.digest({"u":b.numpy()}) for a,b in p.items()},
                sklearn=sklearn.__version__, torch=str(torch.__version__), numpy=np.__version__,
                gpu=torch.cuda.get_device_name(), steps=9000, warm=3000, switch=2000)


def select(scores):
    # Each input is one development instance, never a fold of the confirmation set.
    diffs = {a:np.subtract(scores[a], scores["drop"]).tolist() for a in ARMS[1:]}
    eligible = [a for a, d in diffs.items() if sum(d) >= 2 and
                sum(v > 0 for v in d) > sum(v < 0 for v in d)]
    winner = max(eligible, key=lambda a:sum(diffs[a]), default=None)
    return dict(candidate=winner, eligible=eligible, hit_counts=scores, changes=diffs)


def save_npz(path, data):
    tmp = path.with_suffix(".part")
    with tmp.open("xb") as dest:
        np.savez_compressed(dest, **data)
    tmp.replace(path)


def run():
    lock = OUT / "design.json"
    config = common.read(lock)
    assert config == design()
    fingerprint = common.sha(lock)
    assert not (OUT/"status.json").exists()
    with (OUT/"run.lock").open("x", encoding="utf-8") as f:
        f.write(fingerprint)
    start = time.monotonic()
    draws, key = parent.schedule(833, DIM, "cuda")
    assert key == config["draws"]
    perturb = {a:v.cuda() for a,v in perturbations(3000, DIM).items()}
    assert torch.equal(perturb["drop"], draws["masks"])
    total = 0
    dev = {a:[] for a in ARMS}
    decision = None
    for stage in ["dev", "confirm"]:
        if stage == "confirm" and decision["candidate"] is None:
            break
        arms = ARMS if stage == "dev" else ("drop", decision["candidate"])
        for seed in SEEDS[stage]:
            job = case(seed)
            assert common.digest(job) == config["inputs"][str(seed)]
            path = OUT / str(seed)
            path.mkdir()
            save_npz(path/"forest.npz", dict(scores=forest(job)))
            x = torch.from_numpy(job["x"]).float().cuda()
            y = torch.from_numpy(2*job["y"]-1).float().cuda().reshape(-1,1)
            torch.default_generator.manual_seed(0)
            model = flow.ConditionalLabelEndpoint(DIM).cuda()
            flow.pretrain_x(model, x)
            assert torch.all(model.gate == 1) and model.gate.requires_grad
            pre = path/"pretrain.pt"
            checkpoint(pre, dict(seed=seed, design=fingerprint, state=model.state_dict()))
            model.load_state_dict(load(pre)["state"])
            common_hash = common.sha(pre)
            reference = common.sha(path/"forest.npz")
            spatial = flow.spatial_basis(x)
            for arm in arms:
                values = fit(model, spatial, y, draws, perturb[arm], arm)
                assert values["scores"].shape == (18, DIM)
                file = path/(arm+".npz")
                save_npz(file, values)
                meta = dict(arm=arm, seed=seed, stage=stage, design=fingerprint, draw=key,
                            noise=config["noise"][arm], start=common_hash, reference=reference,
                            steps=9000, sha256=common.sha(file))
                common.save(file.with_suffix(".json"), meta)
                if stage == "dev":
                    with np.load(file) as f:
                        ranking = common.metrics(f["scores"][-1], np.flatnonzero(job["perm"]<6))
                    dev[arm].append(int(ranking["hits"]))
                total += 1
                print(f"{total} {stage} {seed} {arm} elapsed {time.monotonic()-start:.1f}s", flush=True)
                common.save(OUT/"status.json", dict(fits=total, design=fingerprint, latest=meta,
                                                   at=common.now(), done=False))
        if stage == "dev":
            decision = select(dev)
            common.save(OUT/"selection.json", decision)
            print("Confirmation candidate:", decision["candidate"], flush=True)
    assert total == (48 if decision["candidate"] else 36)
    common.save(OUT/"status.json", dict(fits=total, design=fingerprint, at=common.now(),
                                       candidate=decision["candidate"], done=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "prepare":
        OUT.mkdir(parents=True, exist_ok=True)
        lock = OUT/"design.json"
        config = design()
        if lock.exists():
            assert config == common.read(lock)
        else:
            common.save(lock, config)
        print("Design", common.sha(lock))
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            run()


if __name__ == "__main__":
    main()
