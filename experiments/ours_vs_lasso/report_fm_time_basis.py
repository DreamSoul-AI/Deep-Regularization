"""Audit four cells, calculate paired recovery and the interaction per instance."""
from collections import defaultdict
from pathlib import Path
import csv
import math

import numpy as np
from scipy.integrate import quad
from scipy.stats import binomtest
import torch

from . import fm_time_basis as study
from . import report_fm_label_path as base
from . import flow_dimension_dag as common

OUT = study.OUT
ARMS = ("A", "B", "C", "D")
COMPARISONS = {
    "B-A": (-1, 1, 0, 0),
    "D-C": (0, 0, -1, 1),
    "C-A": (-1, 0, 1, 0),
    "D-B": (0, -1, 0, 1),
    "time_average": (-.5, .5, -.5, .5),
    "interaction": (1, -1, -1, 1),
}


def verify():
    plan = common.read(OUT / "design.json")
    design_hash = common.sha(OUT / "design.json")
    assert (OUT / "run.lock").read_text() == design_hash
    for file, digest in plan["files"].items():
        assert common.sha(Path(file)) == digest
    assert plan["jobs"] == common.read(study.BASE / "design.json")["jobs"]
    assert plan["parent"] == common.sha(study.BASE / "design.json") == study.PARENT_KEY
    assert plan["reused"] == study.REUSED and plan["new"] == list(study.NEW)
    status = common.read(OUT / "status.json")
    assert status["completed"] == status["total"] == 24 and status["design"] == design_hash
    for a, c in zip(plan["coefficients"], (0, 1/3, 2/3, 1)):
        expected = quad(lambda t: np.exp(-20*(t-c)**2), 0, 1)[0]
        assert math.isclose(a*a, expected, rel_tol=1e-13)
    _, hashes, _ = base.verify()
    assert hashes == common.read(study.BASE / "verification.json")["artifacts"]
    saved = {name: common.sha(OUT/name) for name in ("design.json", "run.lock", "status.json")}
    rows = []
    with (study.BASE / "trajectory.csv").open(encoding="utf-8") as f:
        ref = {(r["task"], int(r["seed"]), r["arm"], int(r["step"])):r for r in csv.DictReader(f)}
    for job in plan["jobs"]:
        perm = base.check_inputs(job)
        key = job["key"]
        shared = common.sha(study.BASE / key / "pretrain.pt")
        schedule = common.read(study.BASE / key / "Direct.json")["schedule"]
        for arm in ARMS:
            origin = study.BASE if arm in study.REUSED else OUT
            name = study.REUSED.get(arm, arm)
            target = origin / key / (name + ".npz")
            meta = target.with_suffix(".json")
            record = common.read(meta)
            expected_key = study.PARENT_KEY if arm in study.REUSED else design_hash
            assert record == dict(case=key, arm=name, steps=9000, design=expected_key, start=shared,
                                  schedule=schedule, sha256=common.sha(target))
            if arm in study.NEW:
                for path in (target, meta):
                    saved[path.relative_to(OUT).as_posix()] = common.sha(path)
            for row in base.evaluate_arm(target, job, perm, name):
                if arm in study.REUSED:
                    prev = ref[job["task"], job["seed"], name, row["step"]]
                    assert {k:str(v) for k,v in row.items()} == prev
                row.update(arm=arm, basis="static" if arm in study.NEW else "dynamic",
                           objective="direct" if arm in ("A", "B") else "denoise")
                rows.append(row)
    assert len(rows) == 864 and len(saved) == 51
    return rows, saved, len(hashes)


def aggregate(rows):
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        group = grouped[row["task"], row["step"]][row["arm"]]
        assert row["seed"] not in group
        group[row["seed"]] = row
    means, pairs, effects = [], [], []
    for (task, step), group in grouped.items():
        ids = sorted(group["A"])
        assert len(ids) == 6 and all(sorted(group[x]) == ids for x in ARMS)
        info = dict(task=task, step=step)
        for arm in ARMS:
            sample = [group[arm][s] for s in ids]
            k = sample[0]["k"]
            recall = np.asarray([x["recall"] for x in sample]) * 100
            means.append(dict(**info, arm=arm, k=k, recall_pct=recall.mean(),
                              sd_pp=recall.std(ddof=1), exact=sum(x["exact"] for x in sample),
                              hits=" ".join(str(x["hits"]) for x in sample),
                              ring_hits=sum(x["ring_hits"] for x in sample) if k == 4 else "",
                              xor_hits=sum(x["xor_hits"] for x in sample),
                              ties=sum(x["tie"] for x in sample)))
        if step not in (3000, 9000):
            continue
        vals = np.asarray([[group[x][s]["recall"]*100 for x in ARMS] for s in ids])
        contrasts = {key:vals @ np.array(coef) for key,coef in COMPARISONS.items()}
        for i, s in enumerate(ids):
            pairs.append(dict(**info, seed=s, **{a:group[a][s]["hits"] for a in ARMS},
                              **{key+"_pp":delta[i] for key,delta in contrasts.items()}))
        for key, delta in contrasts.items():
            wins, losses = int(sum(delta > 0)), int(sum(delta < 0))
            primary = step == 9000 and key in ("B-A", "D-C")
            p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.
            effects.append(dict(**info, contrast=key, mean_pp=delta.mean(), sd_pp=delta.std(ddof=1),
                                positive=wins, equal=len(ids)-wins-losses, negative=losses,
                                sign_p=p if primary else "", holm_p="",
                                by_seed_pp=" ".join(f"{v:g}" for v in delta)))
    main = sorted((r for r in effects if r["sign_p"] != ""), key=lambda d:d["sign_p"])
    assert len(main) == 4
    corrected = 0.
    for i, row in enumerate(main):
        corrected = max(corrected, min(1., (4-i)*row["sign_p"]))
        row["holm_p"] = corrected
    assert (len(means), len(pairs), len(effects)) == (144, 24, 24)
    return means, pairs, effects


def main():
    torch.set_num_threads(1)
    rows, saved, checked = verify()
    means, pairs, effects = aggregate(rows)
    outputs = {}
    for name, records in [("trajectory", rows), ("means", means), ("paired", pairs), ("effects", effects)]:
        path = OUT / (name + ".csv")
        base.write_rows(path, records)
        outputs[path.name] = common.sha(path)
    common.save(OUT / "verification.json", dict(new_fits=24, reused_fits=24, cases=12,
                                               readouts=len(rows), old_hashes_checked=checked,
                                               reused_records_matched=432,
                                               boundary_ties=sum(r["tie"] for r in rows),
                                               ambiguous=sum(r["low"] != r["high"] for r in rows),
                                               artifacts=saved, tables=outputs,
                                               report_sha256=common.sha(Path(__file__))))
    for m in means:
        if m["step"] in (3000, 9000):
            print(m["task"], m["step"], m["arm"], m["hits"], round(m["recall_pct"], 2))


if __name__ == "__main__":
    main()
