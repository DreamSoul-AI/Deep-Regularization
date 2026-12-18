import hashlib

import pytest

from experiments.ours_vs_lasso import report_fm_mlp50_steps as report


def sample():
    for task, ids in report.TASKS.items():
        for seed in ids:
            for init in (0, 1):
                for arm in report.ARMS:
                    k = 2 if task == "xor" else 4
                    hits = 1
                    if arm == "long_x" or (arm == "short_y" and init == 0):
                        hits += 1
                    if arm == "long_y":
                        hits += 1 if k == 2 else -1
                    yield dict(task=task, seed=seed, init=init, arm=arm, k=k, hits=hits,
                               exact=int(hits == k), ring=0 if k == 4 else "", xor=hits,
                               columns=" ".join(map(str, list(range(hits))+list(range(9, 9+k-hits)))))


def test_paired_screen():
    tables = report.summarize(list(sample()))
    screening = tables["screening.csv"]
    assert [v["arm"] for v in screening if v["advance"]] == ["long_x"]
    assert len(tables["contrasts.csv"]) == 10
    c = tables["contrasts.csv"][1]
    assert c["net_hits"] == 12 and c["wins"] == 6
    assert c["p"] == .03125 and c["holm"] == .3125
    assert len(tables["summary.csv"]) == 22
    assert len(tables["changes.csv"]) == 20
    for values in tables.values():
        assert report.csv_bytes(values)


def test_incomplete_blocks_cannot_enter_summary():
    rows = list(sample())
    with pytest.raises(AssertionError):
        report.summarize(rows[:-1]+[rows[0]])


def test_published_readouts():
    result = report.verify()
    rows = result["paired.csv"]
    assert len(rows) == 264
    for r in rows:
        cols = list(map(int, r["columns"].split()))
        assert len(set(cols)) == r["k"]
        assert len(set(cols) & set(range(r["k"]))) == r["hits"]
        assert r["exact"] == int(r["hits"] == r["k"])
    assert hashlib.sha256((report.DOC/"run/design.json").read_bytes()).hexdigest() == report.LOCK
