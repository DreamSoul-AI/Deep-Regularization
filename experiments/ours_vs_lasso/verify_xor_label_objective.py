"""Verify the finished paired study against the frozen data, states and CSVs."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .flow_dimension_dag import sha


OUT = Path(__file__).resolve().parents[2] / "results/studies/xor_label_objective_20261204_v1"


def read_json(path):
    return json.loads(path.read_bytes())


def read_csv(name):
    with (OUT/name).open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def check_data(jobs):
    for dim, seed in {(j["dim"], j["seed"]) for j in jobs}:
        rng = np.random.RandomState(seed)
        raw = rng.rand(1000, dim)
        with np.load(OUT/f"inputs/{dim}-{seed}.npz") as data:
            np.testing.assert_array_equal(2*raw-1, data["x"])
            truth = (raw[:, 0] >= .5) != (raw[:, 1] >= .5)
            np.testing.assert_array_equal(truth, data["y"])
        rng.rand(1000, dim)  # The historical data generator draws knockoff columns next.
        folds = sorted([j for j in jobs if (j["dim"],j["seed"]) == (dim,seed)], key=lambda j:j["fold"])
        assert [j["fold"] for j in folds] == list(range(6))
        for j, test in zip(folds, np.array_split(np.arange(1000),6)):
            np.testing.assert_array_equal(j["perm"],rng.permutation(dim))
            np.testing.assert_array_equal(j["test"],test)
            train = np.setdiff1d(np.arange(1000),test)
            shuffled = np.random.default_rng(15).permutation(train)
            np.testing.assert_array_equal(j["fit"],shuffled[128:])
            np.testing.assert_array_equal(j["reserved"],shuffled[:128])


def verify():
    torch.set_num_threads(1)
    freeze = read_json(OUT/"freeze.json")
    key = sha(OUT/"freeze.json")
    status = read_json(OUT/"status.json")
    assert status["state"] == "complete" and status["accepted"] == status["total"] == 54
    assert status["freeze"] == key
    for name, value in freeze["files"].items():
        assert sha(OUT/name) == value
    jobs = read_json(OUT/"jobs.json")
    assert len(jobs) == 54 and len({j["id"] for j in jobs}) == 54
    assert {j["dim"] for j in jobs} == {512,1024,2048}
    assert {j["seed"] for j in jobs} == {612041,612042,612043}
    assert {p.stem for p in (OUT/"pretrain").glob("*.pt")} == {j["id"] for j in jobs}
    assert {p.stem for p in (OUT/"folds").glob("*.json")} == {j["id"] for j in jobs}
    assert {p.stem for p in (OUT/"checkpoints").glob("*.pt")} == {
        j["id"]+"-"+arm for j in jobs for arm in ("direct","denoise")}
    check_data(jobs)
    totals = read_csv("summary.csv")
    detail = read_csv("paired_folds.csv")
    assert len(detail) == 54 and len(totals) == 12
    paired = []
    for job, saved in zip(jobs,detail):
        ident = job["id"]
        pair = read_json(OUT/"folds"/(ident+".json"))
        initial = OUT/"pretrain"/(ident+".pt")
        init = torch.load(initial,map_location="cpu",weights_only=True)
        assert init["identity"] == pair["identity"] == ident and init["freeze"] == pair["freeze"] == key
        assert sha(initial) == pair["shared"]
        for field in ("dim","seed","fold"):
            assert int(saved[field]) == pair[field] == job[field]
        hits, boundaries = [], []
        for arm in ("direct","denoise"):
            record = pair["arms"][arm]
            path = OUT/"checkpoints"/f"{ident}-{arm}.pt"
            assert sha(path) == record["sha256"]
            ck = torch.load(path,map_location="cpu",weights_only=True)
            assert (ck["identity"],ck["arm"],ck["freeze"],ck["shared"]) == (ident,arm,key,pair["shared"])
            d = job["dim"]
            weights = ck["model"]["endpoint.0.weight"][:,:32*d].reshape(128,d,32).double()
            reconstructed = (torch.linalg.vector_norm(weights,dim=(0,2)) * ck["model"]["gate"].abs()).numpy()
            scores = ck["scores"].numpy()
            np.testing.assert_allclose(reconstructed,scores,rtol=2e-5,atol=1e-6)
            order = np.argsort(-scores,kind="stable")
            p = np.array(job["perm"])
            ranked = p[order[:2]].tolist()
            hit = len({0,1} & set(ranked))
            assert ranked == record["metrics"]["original"] == json.loads(saved[arm+"_original"])
            assert hit == int(saved[arm]) == record["metrics"]["hits"]
            edge = scores[order[1]]
            fixed = set(p[scores>edge])
            tied = set(p[scores==edge])
            slots = 2-len(fixed)
            rebuilt_top = set(p[np.argsort(-reconstructed,kind="stable")[:2]])
            assert fixed <= rebuilt_top <= fixed|tied
            low = len(fixed & {0,1}) + max(0, slots-len(tied-{0,1}))
            high = len(fixed & {0,1}) + min(slots,len(tied & {0,1}))
            assert (low,high)==(int(saved[arm+"_low"]),int(saved[arm+"_high"]))
            hits.append(hit)
            boundaries.append(len(tied)>slots)
        assert (saved["boundary_tie"]=="True")==any(boundaries)
        assert int(saved["delta_pp"]) == (hits[1]-hits[0])*50
        paired.append((job["dim"],job["seed"],*hits,any(boundaries)))
    for t in totals:
        v=[r for r in paired if r[0]==int(t["dim"]) and (t["seed"]=="all" or r[1]==int(t["seed"]))]
        assert len(v)==int(t["n"])
        direct,denoise=np.array([r[2:4] for r in v]).T
        for arm,array in (("direct",direct),("denoise",denoise)):
            assert np.isclose(array.mean()*50,float(t[arm+"_recall_pct"]))
            assert (array==2).sum()==int(t[arm+"_both"])
        assert np.isclose((denoise-direct).mean()*50,float(t["delta_pp"]))
        assert (denoise==2).sum()-(direct==2).sum()==int(t["delta_both"])
        assert np.sum((denoise==2)&(direct<2))==int(t["denoise_only"])
        assert np.sum((direct==2)&(denoise<2))==int(t["direct_only"])
        assert sum(r[4] for r in v)==int(t["tied_folds"])
    return dict(freeze_sha256=key, frozen_files=len(freeze["files"]), dataset_instances=9, data_seeds_per_dimension=3,
                common_pretrains=54, verified_endpoints=108, paired_folds=54,
                fold_boundary_ties=sum(r[4] for r in paired), summary_rows=len(totals))


if __name__=="__main__":
    result=verify()
    (OUT/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result)
