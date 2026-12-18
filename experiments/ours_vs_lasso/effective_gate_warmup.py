"""Bounded BCE-only warm-up comparison; the retained model/solver stay unchanged."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.effective_gate import EffectiveGateConfig, EffectiveGateMLP, load_retained_prox


ROOT = Path(__file__).resolve().parents[2]


def fit(inputs, targets, *, warmup_epochs, config, seed=0, save_epochs=(), on_epoch=None):
    """One matched trajectory. No support truth enters this function.

    Warm-up omits BOTH augmented loss and z/u updates. At its boundary, start
    z from the learned effective gate and u from zero. Adam remains continuous.
    With warmup_epochs=0 the update order equals the retained reference.
    """
    if not 0 <= warmup_epochs < config.epochs:
        raise ValueError("Require 0 <= warmup < total epochs")
    torch.manual_seed(seed)
    raw = np.asarray(inputs)
    mean, std = raw.mean(0), raw.std(0) + 1e-8
    x = torch.tensor((raw - mean) / std, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32)
    model = EffectiveGateMLP(x.shape[1], x.square().mean(0), config.hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=0.)
    loader = DataLoader(TensorDataset(x, y), batch_size=config.batch_size, shuffle=True, num_workers=0)
    prox, _ = load_retained_prox()
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    z = model.effective_gate().detach().clone() if warmup_epochs == 0 else None
    dual = torch.zeros_like(z) if z is not None else None
    trace, snapshots = [], {}
    transition = None

    def snapshot(completed):
        return dict(model={k: v.detach().clone() for k, v in model.state_dict().items()},
                    scores=model.effective_gate().detach().abs().clone(),
                    initial=initial, z=None if z is None else z.clone(),
                    dual=None if dual is None else dual.clone(),
                    mean=torch.tensor(mean), std=torch.tensor(std),
                    config=asdict(config), warmup_epochs=warmup_epochs, seed=seed,
                    completed_epochs=completed, trace=list(trace), transition=transition,
                    torch_rng=torch.get_rng_state().clone())

    for epoch in range(config.epochs):
        active = epoch >= warmup_epochs
        if epoch == warmup_epochs:
            z = model.effective_gate().detach().clone()
            dual = torch.zeros_like(z)
            transition = dict(epoch=epoch, initial_primal=float((model.effective_gate().detach() - z).norm()),
                              initial_dual=float(dual.norm()),
                              optimizer_steps=sorted({int(s["step"]) for s in optimizer.state.values()}))
        total = 0.
        model.train()
        for xx, yy in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(xx).flatten(), yy)
            objective = loss
            if active:
                objective = objective + .5 * config.rho * (model.effective_gate() - z + dual).square().sum()
            if not torch.isfinite(objective):
                raise FloatingPointError(f"Nonfinite objective at epoch {epoch}")
            objective.backward()
            optimizer.step()
            total += float(loss.detach()) * len(xx)
        with torch.no_grad():
            g = model.effective_gate()
            row = dict(epoch=epoch, phase="admm" if active else "bce_only", task_loss=total / len(x))
            if active:
                previous = z.clone()
                z, info = prox(g + dual, config.penalty / config.rho)
                dual = dual + g - z
                if not info["certified"] or not torch.isfinite(dual).all():
                    raise FloatingPointError("Uncertified or nonfinite ADMM update")
                row.update(primal=float((g - z).norm()), dual_residual=float(config.rho * (z - previous).norm()),
                           active_z=int(z.count_nonzero()), prox=info)
            if not torch.isfinite(g).all():
                raise FloatingPointError("Nonfinite effective gate")
            trace.append(row)
            if epoch + 1 in save_epochs:
                snapshots[epoch + 1] = snapshot(epoch + 1)
            if on_epoch is not None:
                on_epoch(epoch + 1, row)
    model.eval()
    state = snapshot(config.epochs)
    state["optimizer"] = optimizer.state_dict()
    return state, snapshots


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_cases(directory):
    """Regenerate the declared seed-0 protocol, recording historical mismatch.

    The old archives are unavailable here. Matching support does not establish
    identical numeric contents: only the two new arms are an exact data pair.
    """
    from sklearn.model_selection import KFold
    from src.feature_selection_data import generate_dataset
    expected = json.loads((ROOT / "docs/ranking-dashboard/512/cases.json").read_text(encoding="utf-8"))
    source_manifest = json.loads((ROOT / "docs/记录 Records/研究记录 Research Record/20261128-baseline-repairs/512/raw-snapshot-manifest.json").read_text(encoding="utf-8"))
    generator = "src/feature_selection_data.py"
    actual_source = hashlib.sha256((ROOT / generator).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if actual_source != source_manifest["files"][generator]:
        raise ValueError("Data generator differs from the recorded source")
    directory.mkdir()
    np.random.seed(0)
    x, _, y = generate_dataset("xor", 1000, 512)
    x = 2. * x - 1.
    records = []
    for fold, (train, test) in enumerate(KFold(6).split(x)):
        permutation = np.arange(512)
        np.random.shuffle(permutation)
        support = np.flatnonzero(permutation < 2)
        path = directory / f"xor-fold{fold}.npz"
        np.savez(path, x=x, y=y, train=train, test=test, permutation=permutation, support=support)
        recorded = expected[path.stem]
        if support.tolist() != recorded["support"] or set(train) & set(test):
            raise ValueError(f"Regenerated support/split differs: {path.name}")
        digest = hashlib.sha256()
        for name, array in sorted(dict(x=x, y=y, train=train, test=test, permutation=permutation, support=support).items()):
            digest.update(repr((name, array.shape, array.dtype.str)).encode("ascii"))
            digest.update(np.ascontiguousarray(array).tobytes())
        records.append(dict(fold=fold, sha256=sha(path), arrays_sha256=digest.hexdigest(),
                            historical_sha256=recorded["sha256"], historical_bytes_equal=sha(path) == recorded["sha256"],
                            support=support.tolist(), train_rows=len(train)))
    return records


def score_metrics(score, support):
    score = score.detach().cpu()
    order = sorted(range(len(score)), key=lambda j: (-float(score[j]), j))
    positive = [j for j in order[:2] if score[j] > 0]
    return dict(recall=len(set(positive) & set(support)) / 2, selected=positive,
                true_ranks=[order.index(j) + 1 for j in support],
                boundary_tie=bool(score[order[1]] == score[order[2]]), nonzero=int(score.count_nonzero()))


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sources = ["src/effective_gate.py", "src/feature_selection_data.py",
               "experiments/ours_vs_lasso/effective_gate_warmup.py",
               "docs/记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/2f836a8e083b6831da0a.py",
               "docs/记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/6ed77fc604592abeabf3.py"]
    config = replace(EffectiveGateConfig(), epochs=240)
    manifest = dict(scope="XOR512 six regenerated seed-0 folds, one fixed model seed, 12 new fits; ranking only",
                    run_id=output.name, pid=os.getpid(), started_at=datetime.now(timezone.utc).isoformat(),
                    config=asdict(config), arms={"admm240": 0, "warm120_admm120": 120},
                    seed=0, threads=1, device="cpu", optimizer_transition="continuous Adam; z=g,u=0",
                    python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                    historical_pairing="Not established: regenerated archive hashes differ; original archives unavailable. Compare only the two new arms.",
                    sources={name: sha(ROOT / name) for name in sources})
    write_json(output / "manifest.json", manifest)
    write_json(output / "status.json", dict(status="preparing", completed_fits=0, total_fits=12))
    rows = []
    started = time.perf_counter()
    try:
        manifest["cases"] = prepare_cases(output / "cases")
        write_json(output / "manifest.json", manifest)
        for fold in range(6):
            with np.load(output / "cases" / f"xor-fold{fold}.npz", allow_pickle=False) as case:
                inputs = case["x"][case["train"]][:, case["permutation"]]
                targets, support = case["y"][case["train"]], case["support"].tolist()
            for arm, warmup in manifest["arms"].items():
                if sha(output / "cases" / f"xor-fold{fold}.npz") != manifest["cases"][fold]["sha256"]:
                    raise ValueError("Paired input file changed")
                write_json(output / "status.json", dict(status="running", fold=fold, arm=arm,
                                                         completed_fits=len(rows), total_fits=12))
                def progress(epoch, trace):
                    if epoch % 60 == 0:
                        print(f"fold={fold} arm={arm} epoch={epoch} phase={trace['phase']} loss={trace['task_loss']:.6f}", flush=True)
                begin = time.perf_counter()
                state, stages = fit(inputs, targets, warmup_epochs=warmup, config=config,
                                    save_epochs=(120,), on_epoch=progress)
                checkpoint = output / f"xor-fold{fold}-{arm}.pt"
                torch.save(dict(final=state, stages=stages), checkpoint)
                loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
                for key, value in state["model"].items():
                    if not torch.equal(value, loaded["final"]["model"][key]):
                        raise ValueError("Checkpoint round trip differs")
                row = dict(fold=fold, arm=arm, data_sha256=manifest["cases"][fold]["sha256"],
                           support=support, checkpoint=checkpoint.name, checkpoint_sha256=sha(checkpoint),
                           seconds=time.perf_counter() - begin, metrics=score_metrics(state["scores"], support),
                           epoch120=score_metrics(stages[120]["scores"], support), scores=state["scores"].tolist(),
                           transition=state["transition"], final_trace=state["trace"][-1],
                           admm_updates=sum(r["phase"] == "admm" for r in state["trace"]),
                           certified_updates=sum(r.get("prox", {}).get("certified", False) for r in state["trace"]))
                with (output / "results.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
                print(f"DONE fold={fold} arm={arm} recall={row['metrics']['recall']}", flush=True)
        if any(sha(ROOT / name) != digest for name, digest in manifest["sources"].items()):
            raise ValueError("Sources changed while running")
        summary = dict(status="complete", completed_fits=len(rows), seconds=time.perf_counter() - started,
                       completed_at=datetime.now(timezone.utc).isoformat(),
                       mean_recall={arm: sum(r["metrics"]["recall"] for r in rows if r["arm"] == arm) / 6
                                    for arm in manifest["arms"]},
                       epoch120_recall={arm: sum(r["epoch120"]["recall"] for r in rows if r["arm"] == arm) / 6
                                        for arm in manifest["arms"]})
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", summary)
        print(json.dumps(summary), flush=True)
    except BaseException as exc:
        write_json(output / "status.json", dict(status="failed", completed_fits=len(rows), error=repr(exc)))
        raise


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
