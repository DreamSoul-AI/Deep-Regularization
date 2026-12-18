"""Static per-column basis against the archived dynamic Direct and FM-full paths."""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import conditional_flow as flow
from . import flow_dimension_dag as common
from . import fm_label_path as parent
from . import report_fm_label_path as audit
from .xor_label_objective import DirectEndpoint, load


OUT = Path("results/studies/fm_time_basis_20261212")
PLAN = Path("docs/plans/PLAN_20261212_FM_TIME_BASIS.md")
BASE = parent.OUT
PARENT_KEY = "1f6f3e4fe7aebeafded5bc140fa9c6496e99188a8d669aec1a3ef7f2ce98ebd3"
REUSED = {"B": "Direct", "D": "FM-full"}
NEW = ("A", "C")


def static_coefficients():
    """RMS of each Gaussian temporal basis under t uniform on [0,1]."""
    r = math.sqrt(20.)
    return [math.sqrt(math.sqrt(math.pi) * (math.erf(r*c) + math.erf(r*(1-c))) / (2*r))
            for c in (0., 1/3, 2/3, 1.)]


def fixed_features(spatial):
    a = spatial.new_tensor(static_coefficients())
    return (spatial.unsqueeze(-1) * a).flatten(-2)


def segment(model, features, opt, rows, t, mixed, clean, masks, history):
    """As in the original label-path experiment, with time-independent X blocks."""
    z = model.gate.detach().clone()
    dual = torch.zeros_like(z)
    buffers = [torch.empty_like(array[0]) for array in (rows, t, mixed, clean)]
    mask = torch.empty_like(masks[0]) if masks is not None else None
    graph = torch.cuda.CUDAGraph()

    def step():
        idx, times, noisy, target = buffers
        basis = features.index_select(0, idx)
        if mask is not None:
            basis = basis * mask[:, None]
        pred = model.predict_from_basis(basis, noisy, times)
        loss = (pred - target).square().mean()
        if mask is None:
            loss = loss + .5 * flow.RHO * (model.gate - z + dual).square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()

    for i in range(len(rows)):
        for dst, src in zip(buffers, (rows, t, mixed, clean)):
            dst.copy_(src[i])
        if mask is not None:
            mask.copy_(masks[i])
        if i < 3:
            loss = step()
        else:
            if i == 3:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    loss = step()
            graph.replay()
        if mask is None and ((i+1) % flow.PROX_INTERVAL == 0 or i+1 == len(rows)):
            flow.update_ratio_admm(model, z, dual, flow.PENALTIES["xor"])
        if (i+1) % parent.OBSERVE == 0 or i+1 == len(rows):
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite update at segment step {i+1}")
            with torch.no_grad():
                history.append(torch.stack([model.gate, model.column_norm()]))
    return z, dual


def fit(arm, state, features, labels, draws):
    assert arm in NEW and features.shape[2] == 32
    cls = DirectEndpoint if arm == "A" else flow.ConditionalLabelEndpoint
    model = cls(features.shape[1]).to(labels.device)
    model.load_state_dict(state)
    assert torch.all(model.gate == 1) and model.gate.requires_grad
    opt = torch.optim.AdamW(model.parameters(), lr=labels.new_tensor(.001),
                            weight_decay=.0001, fused=True, capturable=True)
    rows, t = draws["rows"], draws["uniform"]
    clean = labels[rows]
    mixed = torch.lerp(draws["noise"], clean, t)
    warm = len(draws["masks"])
    history = []
    for s, masks in ((slice(None, warm), draws["masks"]), (slice(warm, None), None)):
        z, dual = segment(model, features, opt, rows[s], t[s], mixed[s], clean[s], masks, history)
    assert all(int(item["step"]) == len(rows) for item in opt.state.values())
    gate, norm = torch.stack(history).cpu().numpy().transpose(1, 0, 2)
    first = model.endpoint[0].weight.detach().cpu().numpy()[:, :model.dimension * 32]
    blocks = first.reshape(128, model.dimension, 32)
    norms = np.sqrt(np.einsum("ijk,ijk->j", blocks, blocks, dtype=np.float64))
    np.testing.assert_allclose(norms, norm[-1], rtol=2e-5, atol=1e-6)
    values = dict(gate=gate, norm=norm, scores=np.abs(gate)*norm,
                  z=z.cpu().numpy(), dual=dual.cpu().numpy())
    if not all(np.isfinite(a).all() for a in values.values()):
        raise FloatingPointError("Non-finite saved state")
    return values


def design():
    assert common.sha(BASE / "design.json") == PARENT_KEY
    prior = common.read(BASE / "design.json")
    assert prior == parent.prepare()
    hashes = common.read(BASE / "verification.json")["artifacts"]
    assert len(hashes) == 134
    for path, digest in hashes.items():
        assert common.sha(BASE / path) == digest
    files = [Path(__file__), PLAN, Path(audit.__file__), BASE / "verification.json"]
    return dict(parent=PARENT_KEY, jobs=prior["jobs"], reused=REUSED, new=list(NEW),
                files={str(p.resolve().relative_to(Path.cwd())): common.sha(p) for p in files},
                coefficients=static_coefficients(), steps=parent.STEPS, interval=parent.OBSERVE,
                time="full for Fourier and Y, per-channel RMS for X in A and C")


def run(lock):
    setup = common.read(lock)
    assert setup == design()
    key = common.sha(lock)
    status = OUT / "status.json"
    with (OUT / "run.lock").open("x", encoding="utf-8") as f:
        f.write(key)
    assert not status.exists()
    start = time.monotonic()
    n = 0
    for job, values in parent.cases():
        assert job == setup["jobs"][n//2]
        folder = OUT / job["key"]
        folder.mkdir()
        old = BASE / job["key"]
        checkpoint = old / "pretrain.pt"
        initial = load(checkpoint)
        assert initial["case"] == job and initial["design"] == PARENT_KEY
        x = torch.from_numpy(values["x"]).cuda()
        y = torch.from_numpy(values["y"]).cuda()
        features = fixed_features(flow.spatial_basis(x))
        draws, schedule = parent.schedule(len(x), job["dim"], x.device)
        shared = common.sha(checkpoint)
        for name in REUSED.values():
            base = common.read(old / (name + ".json"))
            assert base == dict(design=PARENT_KEY, start=shared, schedule=schedule, steps=9000,
                                case=job["key"], arm=name, sha256=common.sha(old/(name+".npz")))
        for arm in NEW:
            trace = fit(arm, initial["state"], features, y, draws)
            assert trace["scores"].shape == (18, job["dim"])
            target = folder / (arm + ".npz")
            tmp = target.with_suffix(".part")
            with tmp.open("xb") as f:
                np.savez_compressed(f, **trace)
            tmp.replace(target)
            meta = dict(case=job["key"], arm=arm, schedule=schedule, design=key, start=shared,
                        steps=parent.STEPS, sha256=common.sha(target))
            common.save(target.with_suffix(".json"), meta)
            n += 1
            common.save(status, dict(completed=n, total=24, at=common.now(), latest=meta, design=key))
            print(f"{n}/24 {job['key']} {arm} elapsed {time.monotonic()-start:.1f}s", flush=True)
    assert n == 24


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    lock = OUT / "design.json"
    if args.action == "prepare":
        OUT.mkdir(parents=True, exist_ok=True)
        setup = design()
        _, hashes, _ = audit.verify()
        assert hashes == common.read(BASE / "verification.json")["artifacts"]
        if lock.exists():
            assert common.read(lock) == setup
        else:
            common.save(lock, setup)
        print("Verified archived controls. Design", common.sha(lock), setup["coefficients"])
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            run(lock)


if __name__ == "__main__":
    main()
