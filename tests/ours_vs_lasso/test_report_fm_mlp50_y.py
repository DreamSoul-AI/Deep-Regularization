import pytest

from experiments.ours_vs_lasso import report_fm_mlp50_y as r


def artificial(winner):
    rows = []
    for stage, task, start in r.GROUPS:
        for i in range(start, start+6):
            for j in ([0] if stage == "dev" else [0, 1]):
                arms = r.ARMS if stage == "dev" else ["base", "half"]+(["split"] if winner else [])
                for arm in arms:
                    h = 1
                    if arm == "half":
                        h = 2 if task == "xor" else 0
                    if stage == "dev" and winner and arm in ("split", "b512"):
                        h = 2
                    if stage == "check" and arm == "split":
                        h = 2
                    rows.append(dict(stage=stage, task=task, seed=i, init=j, arm=arm, hits=h, ring=0, xor=h))
    return rows


@pytest.mark.parametrize("winner", [True, False])
def test_prespecified_advancement(winner):
    rows = artificial(winner)
    decision = r.decide(rows)
    assert decision["selected"] == (["base", "half", "split"] if winner else ["base", "half"])
    tables = r.summarize(rows)
    assert tables["screening.csv"][0]["advance"] == 0
    if winner:
        assert tables["screening.csv"][1]["advance"] == 1
    c = tables["contrasts.csv"][0]
    assert c["wins"] == 6 and c["net_hits"] == 12 and c["p"] == .03125
    assert c["holm"] == (.0625 if winner else .03125)
    assert all(r.csv_bytes(t) for t in tables.values())
    with pytest.raises(AssertionError):
        r.summarize(rows[:-1])


def test_published():
    rows = r.verify()["paired.csv"]
    for row in rows:
        cols = set(map(int, row["columns"].split()))
        assert len(cols) == row["k"]
        assert len(cols & set(range(row["k"]))) == row["hits"]
        assert row["exact"] == int(row["hits"] == row["k"])
