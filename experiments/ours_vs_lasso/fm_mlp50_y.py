"""Y-only warm-up experiments on mlp_50. No change to the default fitter."""
import argparse
import copy
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from . import fm_mlp50_steps as prev

flow, ref, warm, inputs = prev.flow, prev.ref, prev.warm, prev.inputs
ROOT = prev.ROOT
PLAN = ROOT/"docs/plans/PLAN_20261214_FM_MLP50_Y.md"
TEST = ROOT/"tests/ours_vs_lasso/test_fm_mlp50_y.py"
OUT = ROOT/"results/studies/fm_mlp50_y_20261214"
ARMS = ("base", "half", "split", "low_t", "lr_low", "lr_high", "b128", "b512", "p35", "p65")
BUDGET = 4800


def cases():
    for stage, task, d, k, first in (("dev", "xor", 1024, 2, 121801),
                                      ("check", "xor", 1024, 2, 121811),
                                      ("check", "ring+xor", 512, 4, 121821)):
        for seed in range(first, first+6):
            yield stage, task, d, k, seed


def streams(n, d, third, n_sparse):
    length = third*3
    raw = ref.schedule(n, d, length, n_sparse, 256)
    extra = torch.Generator().manual_seed(83)
    raw["extra_rows"] = torch.randint(n, (length, 256), generator=extra)
    raw["extra_uniform"] = torch.rand(length, 256, 1, generator=extra)
    raw["extra_noise"] = torch.randn(length, 256, 1, generator=extra)
    return raw


def subsets(seed, n, rows, third):
    order = torch.randperm(n, generator=torch.Generator().manual_seed(900000+seed))
    halves = torch.tensor_split(order, 2)
    result = {"order": order}
    for i, part in enumerate(halves):
        keep = torch.zeros(n, dtype=torch.bool)
        keep[part] = True
        r = rows[i*third:(i+1)*third]
        alt = part[torch.randint(len(part), r.shape, generator=torch.Generator().manual_seed(81+i))]
        result["ab"[i]] = torch.where(keep[r], r, alt)
    return result


def config(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return ({"lr_low": .0005, "lr_high": .002}.get(arm, .001),
            {"b128": 128, "b512": 512}.get(arm, 256),
            {"p35": .35, "p65": .65}.get(arm, .5))


def prepare(raw, half, arm, third):
    """Return only the warm-up draws. Sparse sampling never depends on the arm."""
    _, batch, p = config(arm)
    end = 3*third
    def draw(key):
        a = raw[key][:end]
        if batch == 512:
            return torch.cat((a, raw["extra_"+key]), dim=1)
        return a[:, :batch].contiguous()
    rows, t, noise = (draw(key) for key in ("rows", "uniform", "noise"))
    if arm in ("half", "split"):
        rows = rows.clone()
        rows[:third] = half["a"]
        if arm == "split":
            rows[third:2*third] = half["b"]
    if arm == "low_t":
        t = t.clone()
        t[:third] *= .5
    masks = (raw["u"] > p).float()/(1-p)
    return rows, t, noise, masks


def arrays(y, rows, t, noise):
    rows, t, noise = (v.to(y.device) for v in (rows, t, noise))
    target = y[rows]
    return target, t, torch.lerp(noise, target, t), rows


def path(shared, space, y, raw, half, arm, third, tail, observe):
    model = copy.deepcopy(shared)
    lr = y.new_tensor(config(arm)[0])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0001, fused=True, capturable=True)
    rows, t, noise, mask = prepare(raw, half, arm, third)
    data = arrays(y, rows, t, noise)
    mask = mask.to(y.device)
    for i in range(3):
        sl = slice(i*third, (i+1)*third)
        warm.segment(model, space, *(v[sl] for v in data), opt, mask[sl], None, None, None)
        observe(i+1, model)
    lr.fill_(.001)
    warm.segment(model, space, *tail, opt, None, None, None, None)
    assert all(int(opt.state[p]["step"]) == third*3+len(tail[0]) for p in model.parameters())
    return model


def design():
    paths = [Path(m.__file__) for m in (prev, prev.main, flow, inputs, warm, ref)]
    sources = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
               for p in paths+[Path(__file__), TEST, PLAN]}
    assert (flow.X_STEPS, flow.WARMUP_STEPS, flow.ADMM_STEPS, flow.BATCH) == (1500, 3000, 6000, 256)
    assert (flow.PENALTIES["xor"], flow.RHO, flow.PROX_INTERVAL) == (.021935347467660904, .03, 32)
    records, draws, initial = {}, {}, {}
    for stage, task, d, k, seed in cases():
        data = inputs.fold_inputs(task, seed, 0, d, permute=True)
        if str(d) not in draws:
            raw = streams(705, d, 1000, 6000)
            draws[str(d)] = ref.digest(raw)
            for init in (0, 1):
                torch.default_generator.manual_seed(init)
                initial[f"{d}_{init}"] = ref.digest(flow.ConditionalLabelEndpoint(d).state_dict())
        assert data["x"].shape == (705, d) and data["y"].shape == (705, 1)
        assert len(np.unique(np.concatenate([data[t] for t in ("fit", "dev", "test")]))) == 1000
        records[str(seed)] = dict(stage=stage, task=task, d=d, k=k, seed=seed, inputs=ref.digest(data),
                                  halves=ref.digest(subsets(seed, 705, raw["rows"], 1000)))
    return dict(arms={a: list(config(a)) for a in ARMS}, cases=records, draws=draws, initial=initial,
                files=sources, updates_max=1233000, seconds=BUDGET, torch=str(torch.__version__),
                numpy=np.__version__, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                precision=torch.get_float32_matmul_precision())


def choose(hits):
    assert set(hits) == set(ARMS)
    candidate = max(ARMS[2:], key=hits.get)
    return ["base", "half"] + ([candidate] if hits[candidate] > hits["base"] else [])


def advance(dev):
    """Unblind development only, after all its selected columns are on disk."""
    assert len(dev) == 60
    hits = {a: 0 for a in ARMS}
    for stage, task, d, k, seed in cases():
        if stage == "dev":
            perm = inputs.fold_inputs(task, seed, 0, d, permute=True)["columns"]
            for arm in ARMS:
                hits[arm] += int((perm[dev[f"{seed}_0_{arm}"]] < k).sum())
    return dict(hits=hits, selected=choose(hits))


def run():
    fixed = ref.read(OUT/"design.json")
    assert fixed == design()
    lock = ref.sha(OUT/"design.json")
    with (OUT/"run.lock").open("x", newline="\n") as stream:
        stream.write(lock+"\n")
    start = time.monotonic()
    folder = OUT/"raw"
    folder.mkdir()
    state = dict(status="running", design=lock, count=0, updates=0, files={}, starts={},
                 handoffs={}, models={}, picks={})

    def check():
        state["elapsed"] = round(time.monotonic()-start, 3)
        if state["elapsed"] > BUDGET or state["updates"] > fixed["updates_max"]:
            raise TimeoutError("Frozen limit exceeded")

    def save(key, model, k):
        assert key not in state["models"]
        gate = model.gate.detach().cpu().numpy()
        norm = model.column_norm().detach().cpu().numpy()
        chosen = prev.select(gate, norm, k)
        weights = {name: value.cpu() for name, value in model.state_dict().items()}
        if not all(torch.isfinite(t).all() for t in weights.values()):
            raise FloatingPointError("Parameter")
        with (folder/(key+".pt")).open("xb") as file:
            torch.save(weights, file)
        with (folder/(key+".npz")).open("xb") as file:
            np.savez(file, gate=gate, norm=norm)
        for suffix in (".pt", ".npz"):
            state["files"][key+suffix] = ref.sha(folder/(key+suffix))
        state["models"][key] = ref.digest(weights)
        state["picks"][key] = chosen
        state["count"] += 1
        state["updates"] += 9000
        check()
        ref.save(OUT/"state.json", state)

    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            work = list(ARMS)
            for stage, task, d, k, seed in cases():
                if stage == "check" and "decision" not in state:
                    assert state["count"] == 60 and state["updates"] == 549000
                    assert ref.read(OUT/"state.json") == state
                    assert all(ref.sha(folder/n) == h for n, h in state["files"].items())
                    ref.save(OUT/"development.json", state["picks"])
                    decision = advance(ref.read(OUT/"development.json"))
                    ref.save(OUT/"decision.json", decision)
                    state["decision"] = ref.sha(OUT/"decision.json")
                    state["development"] = ref.sha(OUT/"development.json")
                    work = decision["selected"]
                    print("development locked", decision, flush=True)
                data = inputs.fold_inputs(task, seed, 0, d, permute=True)
                raw = streams(705, d, 1000, 6000)
                part = subsets(seed, 705, raw["rows"], 1000)
                rule = fixed["cases"][str(seed)]
                assert ref.digest(data) == rule["inputs"] and ref.digest(part) == rule["halves"]
                assert ref.digest(raw) == fixed["draws"][str(d)]
                x, y = (torch.from_numpy(data[name]).cuda() for name in ("x", "y"))
                space = flow.spatial_basis(x)
                tail = arrays(y, *(raw[name][3000:] for name in ("rows", "uniform", "noise")))
                for init in ((0,) if stage == "dev" else (0, 1)):
                    prefix = f"{seed}_{init}"
                    check()
                    torch.default_generator.manual_seed(init)
                    shared = flow.ConditionalLabelEndpoint(d)
                    assert ref.digest(shared.state_dict()) == fixed["initial"][f"{d}_{init}"]
                    shared.cuda()
                    flow.pretrain_x(shared, x)
                    state["updates"] += 1500
                    state["starts"][prefix] = ref.digest(shared.state_dict())
                    for arm in work:
                        key = prefix+"_"+arm
                        marks = []
                        def monitor(i, m):
                            check()
                            marks.append(ref.digest(m.state_dict()))
                        result = path(shared, space, y, raw, part, arm, 1000, tail, monitor)
                        assert state["starts"][prefix] == ref.digest(shared.state_dict())
                        if arm == "split":
                            assert marks[0] == state["handoffs"][prefix+"_half"][0]
                        state["handoffs"][key] = marks
                        save(key, result, k)
                        del result
                    print(state["count"], prefix, state["elapsed"], flush=True)
        assert state["count"] == 60+24*len(work)
        assert state["updates"] == 549000+24*(1500+9000*len(work))
        assert fixed == design() and ref.sha(OUT/"design.json") == lock
        assert all(ref.sha(folder/n) == h for n, h in state["files"].items())
        assert all(ref.sha(OUT/(n+".json")) == state[n] for n in ("development", "decision"))
        check()
        state.update(status="done")
    except BaseException as e:
        state.update(status="failed", error=repr(e))
        raise
    finally:
        ref.save(OUT/"state.json", state)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "freeze":
        cfg = design()
        OUT.mkdir(parents=True)
        ref.save(OUT/"design.json", cfg)
        print(ref.sha(OUT/"design.json"))
    else:
        run()
