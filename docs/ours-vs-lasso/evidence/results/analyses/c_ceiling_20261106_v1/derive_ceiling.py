"""Calculate fixed-center RatioNorm thresholds from saved logs. No model training."""
import hashlib
import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
STUDIES = OUT.parents[1] / "studies"
FREEZES = {
    "predictive_scaling_20261030_v1": "4f4f5f9819c7c985ed66cf124bac356a49ad6ee25ef96291313057570a85d053",
    "dense_grid_20261029_v1": "930881d7d07d308d51969bf69613cb3472137045c1e6479892f7d0cc51ce59dd",
    "grid_skip_20261029_v1": "414fa4a6745daeca1442c42c5856ace2e09a0e7a1b54f5bff957e76cd475e2b4",
}
INTERVALS = 256


def digest(data):
    return hashlib.sha256(data).hexdigest()


def brackets(center, intervals=INTERVALS):
    """Enclose the one-sparse threshold for lambda=C/rho, before roundoff."""
    a = np.sort(np.abs(np.asarray(center, dtype=np.float64)))[::-1]
    if not a.size or not np.isfinite(a).all() or not np.any(a):
        raise ValueError("Threshold requires a finite nonzero center")
    if a.size == 1 or a[1] == 0:
        return 0., 0.
    # Scale to first magnitude 1. The penalty threshold scales quadratically.
    scale = a[0] ** 2
    a = a / a[0]
    t = np.linspace(a[1], 0., intervals + 1)
    tail = np.maximum(a[None, 1:] - t[:, None], 0.)
    tail_sq = np.einsum("ij,ij->i", tail, tail)
    d = np.sqrt((1-t)**2 + tail_sq)
    # e = t + ||(a-t)+|| - 1. Rationalizing avoids cancellation near q=e1.
    e = np.divide(tail_sq, d + 1 - t, out=np.zeros_like(d), where=(d + 1 - t) > 0)
    # A feasible direction q=(a-t)+/d gives h=||q||1-1.
    h = np.divide(tail.sum(axis=1) - e, d, out=np.zeros_like(d), where=d > 0)
    active = h > 0
    def score(slope, intercept, delta):
        return .5 * (slope + intercept/delta) * (2 + intercept + slope*delta)
    lower = max(a[1], np.max(score(t[active], e[active], h[active])))
    # The concave envelope is bounded above by each affine line 1+e+t*h.
    # Each upper segment's score is convex in h, so its maximum is at an end.
    cross = (e[1:] - e[:-1]) / (t[:-1] - t[1:])
    if np.any(np.diff(cross) < -1e-8):
        raise ArithmeticError("Envelope intersections are out of order")
    active = cross > 0
    upper = max(a[1], np.max(score(t[:-1][active], e[:-1][active], cross[active])))
    upper = min(upper, .5*a[1]*(1+np.linalg.norm(a)))
    if not np.isfinite([lower, upper]).all() or lower > upper + 1e-10:
        raise ArithmeticError("Invalid threshold bracket")
    return float(scale*lower), float(scale*max(lower, upper))


def check_algebra():
    assert brackets([3., 0., 0.]) == (0., 0.)
    for n in (2, 7, 128):
        # For equal magnitudes m, F(q)=m^2*(||q||1+1)/2.
        exact = 4*(np.sqrt(n)+1)/2
        np.testing.assert_allclose(brackets(np.full(n, -2.)), [exact, exact], rtol=1e-10)
    center = [3., -2., 1., 0.]
    lo, hi = brackets(center)
    np.testing.assert_allclose(brackets(np.array(center[::-1])*4), [16*lo, 16*hi])
    # Independent check in two dimensions, parameterized directly by angle.
    angle = np.linspace(.000001, np.pi/4, 5000)
    q1, q2 = np.cos(angle), np.sin(angle)
    sampled = ((3*q1+2*q2)**2-9)/(2*(q1+q2-1))
    lo, hi = brackets([3., 2.])
    assert lo-1e-4 <= max(sampled) <= hi+1e-7


def source(root):
    complete = json.loads((root/"completion.json").read_bytes())
    freeze = (root/"freeze.json").read_bytes()
    assert complete["status"] == "complete" and complete["freeze_sha256"] == digest(freeze) == FREEZES[root.name]
    files = json.loads(freeze)["files"]
    raw = (root/"study.json").read_bytes()
    assert digest(raw) == files["study.json"]
    return json.loads(raw), complete["job_artifact_hashes"]


def main():
    check_algebra()
    sources = {name: source(STUDIES/name) for name in FREEZES}
    dense = sources["dense_grid_20261029_v1"][0]
    scaling = sources["predictive_scaling_20261030_v1"][0]
    queue = [(j, "predictive_scaling_20261030_v1", j["job_id"], "larger_scale") for j in scaling["jobs"]]
    queue.extend((j, "dense_grid_20261029_v1", j["job_id"], j["region"]) for j in dense["jobs"])
    queue.extend((j, "grid_skip_20261029_v1", j["parent_job_id"], j["region"]) for j in dense["reused_jobs"])
    trajectories = []
    for job, study, actual_id, region in queue:
        root = STUDIES / study
        log, = (root/"jobs"/actual_id/"logs").glob("*.jsonl")
        data = log.read_bytes()
        name = log.relative_to(root).as_posix()
        assert sources[study][1][name] == digest(data)
        rows = [json.loads(line) for line in data.splitlines()]
        assert len(rows) == 120 and [v["completed_epochs"] for v in rows] == list(range(1, 121))
        rho = job["config"]["rho"]
        assert all(v["rho"] == rho and v["C"] == job["config"]["C"] for v in rows)
        thresholds = rho * np.array([brackets(v["prox"]["center"]) for v in rows])
        i, j = np.argmax(thresholds, axis=0)
        trajectories.append(dict(job=job["job_id"], source_study=study, source_job=actual_id, region=region,
                                 task=job["task"], instance=job["instance"],
                                 C=job["config"]["C"], rho=rho, lr=job["config"]["lr"],
                                 epochs=len(rows), log=name, sha256=digest(data),
                                 max_C1_lower=thresholds[i,0], max_C1_upper=thresholds[j,1],
                                 lower_witness_epoch=int(i+1), upper_witness_epoch=int(j+1),
                                 largest_epoch_bracket_width=float(max(thresholds[:,1]-thresholds[:,0]))))
    assert len(trajectories) == len({(r["source_study"],r["source_job"]) for r in trajectories}) == 600
    assert len({(r["task"],r["instance"],r["C"],r["rho"],r["lr"]) for r in trajectories}) == 600
    record = dict(freezes=FREEZES, intervals=INTERVALS,
                  quantity="C for a one-sparse global proximal minimizer at a fixed saved nonzero center",
                  units="C (already multiplied by logged rho)", trajectories=trajectories)
    (OUT/"thresholds.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for rho in sorted({r["rho"] for r in trajectories}):
        for task in ("ring", "xor"):
            group = [r for r in trajectories if (r["rho"],r["task"]) == (rho,task)]
            print(rho, task, max(r["max_C1_lower"] for r in group), max(r["max_C1_upper"] for r in group))
    print("Largest individual bracket width", max(r["largest_epoch_bracket_width"] for r in trajectories))


if __name__ == "__main__":
    main()
