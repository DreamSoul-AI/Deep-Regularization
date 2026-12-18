from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from experiments.ours_vs_lasso import report_fm_xor_p2 as report


def test_ranking_and_ties():
    p = np.arange(1024)
    p[0], p[50] = 50, 0
    g = np.zeros(1024)
    g[[3, 50, 1]] = [1, -2, .5]
    norms = np.ones(1024)
    norms[1] = 3.
    row = report.ranks(g, norms, p, [50, 1])
    assert row["hits"] == 2 and row["first"] == 0 and row["second"] == 1
    g[3] = 1.5
    with pytest.raises(AssertionError):
        report.ranks(g, norms, p, [50, 1])


def test_paired_contrasts():
    rows = [{"hits": h} for i in range(6) for h in (0, 1, 2, 1, int(i >= 2))]
    out = report.tables(rows)
    group, rev, centered = out["contrasts.csv"]
    assert group["wins"] == 6 and group["p"] == 2/64 and group["holm"] == 6/64
    assert group["candidate"] and group["delta_pp"] == 50
    assert rev["p"] == 1 and rev["ties"] == 6 and not rev["candidate"]
    assert centered["losses"] == 2 and centered["p"] == .5
    assert out["summary.csv"][1]["partial"] == 6


def test_inputs_and_diagnostic_kernel(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from experiments.ours_vs_lasso import fm_xor_p2 as train
    seed = report.SEEDS[0]
    data, perm = train.ref.sample(seed)
    cfg = dict(samples={str(seed): dict(train=train.ref.digest(data),
                                        perm=train.ref.digest(dict(p=perm)))})
    train.ref.save(tmp_path/"design.json", cfg)
    x, p = report.inputs(seed, cfg)
    np.testing.assert_array_equal(x, data["x"])
    np.testing.assert_array_equal(p, perm)
    # Verify on an untrained model and random rows, independent of all fitted endpoints.
    rng = np.random.default_rng(9)
    x = rng.standard_normal((16, 1024)).astype(np.float32)
    d = tmp_path/str(seed)/"p2"
    d.mkdir(parents=True)
    model = train.ref.build("mlp", 1024).eval()
    state = model.state_dict()
    train.ref.save(tmp_path/"status.json", dict(shared={str(seed): train.ref.digest(state)}))
    torch.save(state, d.parent/"pretrain.pt")
    torch.save(state, d/"final.pt")
    g, n, chosen = train.ref.endpoint(model)
    np.savez(d/"endpoint.npz", gate=g, norm=n)
    expected = dict(seed=seed, arm="p2", **report.ranks(g, n, p, chosen))
    with patch.multiple(report, ARMS=("p2",), STAGES=("final",), SEEDS=(seed,)), \
            patch.object(report, "inputs", return_value=(x, p)):
        result = report.diagnostics(tmp_path, [expected])
    assert result[0]["interaction"] >= 0
