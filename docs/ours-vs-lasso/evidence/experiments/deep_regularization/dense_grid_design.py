"""Pure schedule for a nested dense grid and a predeclared upper-C probe.

This module neither reads result payloads nor generates data or starts training.
The caller must verify the parent freeze and accepted artifacts before reuse.
"""
from __future__ import annotations

from copy import deepcopy
import itertools
import math


STUDY_ID = "dense_grid_20261029_v1"
PROTOCOL = "docs/plans/PLAN_20261029_DENSE_GRID_V1.md"
PARENT_STUDY_ID = "grid_skip_20261029_v1"
PARENT_FREEZE = "414fa4a6745daeca1442c42c5856ace2e09a0e7a1b54f5bff957e76cd475e2b4"
PARENT_LEVELS = {"C": [0.001, 0.01, 0.1], "rho": [0.1, 1.0, 10.0],
                 "lr": [0.0001, 0.001, 0.01]}
GRID_LEVELS = {key: [values[0], math.sqrt(values[0] * values[1]), values[1],
                     math.sqrt(values[1] * values[2]), values[2]]
               for key, values in PARENT_LEVELS.items()}
EXTENSION = {"C": [0.31622776601683794], "rho": [0.1, math.sqrt(0.1 * 1.0), 1.0],
             "lr": [0.001, math.sqrt(0.001 * 0.01), 0.01]}
DATASETS = tuple((task, 128, instance, 1)
                 for task in ("ring", "xor") for instance in (1, 2))


def _parameters(job):
    config = job["config"]
    values = tuple(config[key] for key in PARENT_LEVELS)
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError("Parent grid parameters must be finite numbers")
    return values


def _invariants(config, *, include_seed=True):
    excluded = {"C", "rho", "lr", "job_id"}
    if not include_seed:
        excluded.add("seed")
    return {key: value for key, value in config.items() if key not in excluded}


def _parent_grid(parent_protocol):
    if parent_protocol.get("study_id") != PARENT_STUDY_ID:
        raise ValueError("The dense grid requires the declared completed parent study")
    grid = [job for job in parent_protocol["jobs"] if job["stage"] == "grid"]
    if len(grid) != 108 or len({job["job_id"] for job in grid}) != 108:
        raise ValueError("Parent must contain exactly 108 uniquely identified grid jobs")
    expected_points = set(itertools.product(*PARENT_LEVELS.values()))
    groups = {identity: {} for identity in DATASETS}
    common = None
    for job in grid:
        identity = tuple(job[key] for key in ("task", "p", "instance", "fold"))
        if identity not in groups or job["method"] != "current":
            raise ValueError("Parent grid has an unexpected method or dataset identity")
        point = _parameters(job)
        if point not in expected_points or point in groups[identity]:
            raise ValueError("Parent grid contains an unexpected or duplicate parameter triple")
        if job["config"].get("job_id") != job["job_id"]:
            raise ValueError("Parent job identity differs from its configuration")
        invariant = _invariants(job["config"], include_seed=False)
        if common is None:
            common = invariant
        elif common != invariant:
            raise ValueError("Parent grid changes non-grid training configuration")
        groups[identity][point] = job
    templates = {}
    for identity, points in groups.items():
        if set(points) != expected_points:
            raise ValueError("Every parent dataset must have the exact original 27-point grid")
        template = next(iter(points.values()))
        for job in points.values():
            if ((job["input"], job["input_sha256"]) != (template["input"], template["input_sha256"])
                    or _invariants(job["config"]) != _invariants(template["config"])):
                raise ValueError("Parent input or initialization changes within a dataset")
        templates[identity] = template
    if len({(job["input"], job["input_sha256"]) for job in templates.values()}) != 4:
        raise ValueError("Expected four distinct parent input identities")
    return groups, templates


def build_schedule(parent_protocol):
    """Return 428 new jobs and 108 explicitly reused evaluations.

    The main 5x5x5 cube contains all original grid coordinates plus geometric
    midpoints. Its 392 new trainings precede the 36 upper-C probe trainings.
    Within each region the order is condition first, then task and instance.
    All inputs, splits and initialization seeds are inherited without mutation.
    """
    parents, templates = _parent_grid(parent_protocol)
    all_jobs = []
    for region, levels in (("main", GRID_LEVELS), ("upper_C", EXTENSION)):
        indices = itertools.product(*(range(len(levels[key])) for key in PARENT_LEVELS))
        for ci, ri, li in indices:
            triple = (levels["C"][ci], levels["rho"][ri], levels["lr"][li])
            point = ("upper_" if region == "upper_C" else "") + f"c{ci}_r{ri}_l{li}"
            for identity in DATASETS:
                task, p, instance, fold = identity
                template = templates[identity]
                job_id = f"dense_{task}_{p}_i{instance}_{point}"
                config = deepcopy(template["config"])
                config.update(zip(PARENT_LEVELS, triple))
                config.update(study_id=STUDY_ID, job_id=job_id, protocol_ref=PROTOCOL)
                parent = parents[identity].get(triple)
                job = {"stage": "dense_grid", "region": region,
                       "source": "reused" if parent else "new", "method": "current",
                       "task": task, "p": p, "instance": instance, "fold": fold,
                       "input": template["input"], "input_sha256": template["input_sha256"],
                       "job_id": job_id, "point": point, "config": config}
                if parent:
                    job.update(parent_job_id=parent["job_id"], parent_config=deepcopy(parent["config"]))
                all_jobs.append(job)
    jobs = [job for job in all_jobs if job["source"] == "new"]
    reused = [job for job in all_jobs if job["source"] == "reused"]
    if (len(all_jobs), len(jobs), len(reused)) != (536, 428, 108):
        raise ValueError("Dense-grid counts differ from the fixed scientific budget")
    return {"grid_levels": deepcopy(GRID_LEVELS), "extension": deepcopy(EXTENSION),
            "jobs": jobs, "reused_jobs": reused, "all_jobs": all_jobs}
