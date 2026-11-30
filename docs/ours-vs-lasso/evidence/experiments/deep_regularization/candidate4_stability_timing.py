"""Full-width random-label timing only; no candidate outcome selection."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(path))
import numpy as np
from experiments.deep_regularization import candidate4_stability_study as s
from experiments.deep_regularization.round2_data import make_arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(ROOT / ".runtime") or root.exists():
        raise ValueError("New temporary timing folder required")
    root.mkdir(parents=True)
    rng = np.random.RandomState(912901)
    arrays = make_arrays(rng.rand(1000, 512), rng.randint(0, 2, 1000), stage="skip",
                         split_seed=912902, validation_seed=912903, permutation_seed=912904)
    path = root / "random_labels.npz"
    np.savez_compressed(path, **arrays)
    rows, estimates = [], {}
    for template in s.jobs()[::2]:
        job = dict(template, epochs=18, updates=180, dense_epochs=6, epochs_per_point=2,
                   lambdas=np.geomspace(3.2768, 3.2768 * 1.02 ** 394, 6).tolist(),
                   input=path.name, input_sha256=s.common.sha(path), seed=912905, sampler_seed=912906)
        start = time.perf_counter()
        s.worker.run_job(path, root / job["arm"], job, time.time() + 600)
        seconds = time.perf_counter() - start
        history = s.read(root / job["arm"] / "history.json")
        dense = history[5]["elapsed_seconds"] - history[0]["elapsed_seconds"]
        sparse = history[-1]["elapsed_seconds"] - history[5]["elapsed_seconds"]
        overhead = max(30., seconds - history[-1]["elapsed_seconds"])
        estimate = (dense / 5 * 30 + sparse / 12 * 2370 + overhead) * 1.35 + 60
        estimates[job["arm"]] = estimate
        rows.append(dict(arm=job["arm"], measured_seconds=seconds, full_fit_seconds=estimate,
                         sparse_seconds_per_epoch=sparse / 12, kind="random_label_software_timing"))
        s.write_json(root / "progress.json", dict(rows=rows, estimates=estimates))
        print(job["arm"], round(seconds, 2), "estimated fit", round(estimate, 1), flush=True)
    maximum = 2 * sum(estimates.values()) + 300
    s.write_json(root / "timing.json", dict(status="passed" if maximum <= 6900 else "over_budget",
        rows=rows, estimates=estimates, maximum_seconds_with_reserve=maximum,
        source_hashes=s.numerical_hashes(), kind="random-label timing, no scientific outcomes"))
    print("Maximum two-fit estimate", round(maximum, 1), flush=True)


if __name__ == "__main__":
    main()
