"""Paired A/B/C selector study, followed by the matched masked-reconstruction control."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

import abc_inputs as inputs
import multiclass_flow as mf


OUT = inputs.STUDY
PROTOCOL = Path("docs/plans/PLAN_20261212_FM_ABC_PROBE.md")
ARMS = ("A", "B", "C")
BATCH = 256
X_STEPS = 1500
WARM = 3000
SPARSE = 6000


def write_record(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(data):
    paths = (Path(__file__), Path(inputs.__file__), Path(mf.__file__), mf.SOURCE, PROTOCOL)
    archive = inputs.archived("flow-dimension-dag/source/numerical/conditional_flow.py")
    assert mf.SOURCE.read_bytes().replace(b"\r\n", b"\n") == archive
    return dict(reference=inputs.REFERENCE, torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(), cases=inputs.inventory(data),
                files={p.name: sha(p) for p in paths})


def masked_pretrain(model, x):
    """Same pretrained layers and number of updates as C, predict hidden entries only."""
    model.gate.requires_grad_(False)
    head = model.endpoint[-1]
    n_codes = head.out_features
    original = model.endpoint[0].weight[:, -n_codes:].detach().clone()
    torch.cuda.default_generators[x.device.index].manual_seed(30)
    model.endpoint[-1] = nn.Linear(head.in_features, x.shape[1], device=x.device)
    opt = torch.optim.AdamW(model.endpoint.parameters(), lr=.001, weight_decay=.0001, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, X_STEPS, eta_min=.00003)
    rng = torch.Generator(device=x.device).manual_seed(71)
    empty = x.new_zeros((BATCH, n_codes))
    spatial = mf.flow.spatial_basis(x)
    for _ in range(X_STEPS):
        ids = torch.randint(len(x), (BATCH,), device=x.device, generator=rng)
        t = torch.rand((BATCH, 1), device=x.device, generator=rng)
        target = x[ids]
        hidden = torch.randn(target.shape, device=x.device, generator=rng) < 0
        basis = mf.flow.basis32(spatial[ids], t).masked_fill(hidden.unsqueeze(-1), 0)
        predicted = model.endpoint(torch.cat((basis.flatten(1), model.time(t), empty), dim=1))
        loss = ((predicted - target).square() * hidden).sum() / hidden.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        model.endpoint[0].weight[:, -n_codes:].copy_(original)
    model.endpoint[-1] = head
    model.gate.requires_grad_(True)
    return float(loss.detach())


def readout(model):
    with torch.no_grad():
        gate = model.gate.detach().cpu().numpy().copy()
        norm = model.column_norm().cpu().numpy()
    return dict(gate=gate, norm=norm, scores=np.abs(gate) * norm)


def fit(x, ids, y, classes, arm):
    # Only labeled targets reach this function. B and C differ only in their X pool.
    labeled = x[ids]
    codes = mf.simplex(classes).cuda()
    labels = codes[torch.as_tensor(y, device=x.device, dtype=torch.long)]
    torch.default_generator.manual_seed(0)
    model = mf.VectorEndpoint(x.shape[1], classes - 1).cuda()
    init = inputs.digest(torch.nn.utils.parameters_to_vector(model.parameters()).detach().cpu().numpy())
    loss_x = None
    if arm in ("B", "C"):
        loss_x = mf.pretrain(model, labeled if arm == "B" else x, BATCH, X_STEPS)
    elif arm == "D":
        loss_x = masked_pretrain(model, x)
    else:
        assert arm == "A"
    assert torch.all(model.gate == 1) and model.gate.requires_grad
    optimizer = torch.optim.AdamW(model.parameters(), lr=x.new_tensor(.001),
                                  weight_decay=.0001, fused=True, capturable=True)
    rng = torch.Generator().manual_seed(17)
    masks = torch.rand(WARM, x.shape[1], generator=torch.Generator().manual_seed(19))
    masks = (masks > .5).to(x).div_(.5 + 1e-8)
    spatial = mf.flow.spatial_basis(labeled)
    _, _, warm_loss = mf.segment(model, spatial, labels, optimizer, rng, WARM, BATCH,
                                 masks=masks, graph=True)
    values = {"early_" + key: value for key, value in readout(model).items()}
    z, dual, end_loss = mf.segment(model, spatial, labels, optimizer, rng, SPARSE, BATCH,
                                   penalty=mf.flow.PENALTIES["xor"], graph=True)
    values.update(readout(model), z=z.cpu().numpy(), dual=dual.cpu().numpy())
    assert all(int(s["step"]) == WARM + SPARSE for s in optimizer.state.values())
    assert all(np.isfinite(v).all() for v in values.values())
    return values, dict(initial=init, supervised_rng=inputs.digest(rng.get_state().numpy()),
                        x_steps=0 if arm == "A" else X_STEPS, supervised_steps=WARM + SPARSE,
                        x_pool={"A": 0, "B": len(ids), "C": len(x), "D": len(x)}[arm],
                        losses=[loss_x, warm_loss, end_loss])


def evaluate_mlp(case, ds, cols):
    """Fixed seed and architecture per task. No validation or test-time model choice."""
    widths, drop, lr, decay = {
        "eye": ([512, 256, 128], .2, .001, .0001),
        "gesture": ([256, 128], .1, .003, .00001),
    }[ds]
    torch.manual_seed(1)
    layers = []
    width = len(cols)
    for hidden in widths:
        layers.extend([nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(drop)])
        width = hidden
    layers.append(nn.Linear(width, case["classes"]))
    net = nn.Sequential(*layers).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay, fused=True)
    x = torch.as_tensor(case["mlp_x"][:, cols].copy(), device="cuda")
    labels = torch.as_tensor(case["y"], device="cuda", dtype=torch.long)
    rng = torch.Generator().manual_seed(1)
    for epoch in range(100):
        opt.param_groups[0]["lr"] = lr * min(1, (epoch + 1) / 5) * .1 ** ((epoch >= 40) + (epoch >= 80))
        for rows in torch.randperm(len(x), generator=rng).cuda().split(128):
            loss = nn.functional.cross_entropy(net(x[rows]), labels[rows])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        test = torch.as_tensor(case["test_x"][:, cols].copy(), device="cuda")
        logits = net.eval()(test)
        assert torch.isfinite(logits).all()
        return logits.argmax(1).cpu().numpy()


def save_fit(folder, values, record):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "scores.npz"
    with path.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(stream, **values)
    path.with_suffix(".part").replace(path)
    write_record(folder / "fit.json", dict(record, sha256=sha(path)))


def load_fit(folder):
    record = json.loads((folder / "fit.json").read_text())
    path = folder / "scores.npz"
    assert record["sha256"] == sha(path)
    with np.load(path) as saved:
        return {k: saved[k] for k in saved.files}, record


def run(data, arms, manifest):
    started = time.monotonic()
    count = 0
    for key, case in inputs.cases(data):
        ds = key.split("-")[0]
        x = torch.from_numpy(case["x"]).cuda()
        ids = torch.as_tensor(case["ids"], device=x.device)
        for arm in arms:
            folder = OUT / key / arm
            if (folder / "fit.json").exists():
                _, record = load_fit(folder)
                assert record["case"] == key and record["arm"] == arm
            else:
                clock = time.monotonic()
                values, record = fit(x, ids, case["y"], case["classes"], arm)
                record.update(case=key, arm=arm, seconds=time.monotonic() - clock,
                              labeled=manifest["cases"][key]["labels"])
                save_fit(folder, values, record)
            count += 1
            print(f"{count}/{len(arms)*len(manifest['cases'])} {key} {arm} "
                  f"{record['seconds']:.1f}s elapsed {time.monotonic()-started:.1f}s", flush=True)
        if ds in inputs.REAL:
            cache = {}
            for arm in (*ARMS, "D") if arms == ("D",) else ARMS:
                folder = OUT / key / arm
                pred = folder / "mlp.npy"
                scores = load_fit(folder)[0]["scores"]
                cols = tuple(sorted(np.argsort(-scores, kind="stable")[:case["k"]].tolist()))
                if pred.exists():
                    cache[cols] = np.load(pred)
                    continue
                if cols not in cache:
                    cache[cols] = evaluate_mlp(case, ds, list(cols))
                with pred.with_suffix(".part").open("wb") as stream:
                    np.save(stream, cache[cols])
                pred.with_suffix(".part").replace(pred)
    print("Finished", arms, datetime.now(timezone.utc).isoformat(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "abc", "masked"])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = freeze(args.data)
    lock = OUT / "design.json"
    if args.stage == "prepare":
        OUT.mkdir(parents=True, exist_ok=True)
        if lock.exists():
            assert json.loads(lock.read_text()) == manifest
        else:
            write_record(lock, manifest)
        print("Checked", len(manifest["cases"]), "paired inputs", sha(lock))
        return
    assert manifest == json.loads(lock.read_text())
    if args.stage == "masked":
        for key in manifest["cases"]:
            for arm in ARMS:
                load_fit(OUT / key / arm)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.data, ARMS if args.stage == "abc" else ("D",), manifest)


if __name__ == "__main__":
    main()
