"""Independent input, gate, readout, and selection checks for the warm-up screen."""
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import binomtest
import torch

from . import fm_gate_noise as run
from . import flow_dimension_dag as cm
from .report_fm_label_path import write_rows

OUT = run.OUT


def regenerate(seed):
    rng = np.random.RandomState(seed)
    u = rng.rand(1000, 512)
    ring = np.abs(np.linalg.norm(u[:, :2]-.5, axis=1)-.35) <= .0479
    xor = (u[:, 2]-.5)*(.5-u[:, 3]) >= .0598
    linear = u[:, 4] + u[:, 5] + rng.normal(0, .2, size=1000) >= 1.4074
    rng.rand(1000, 512)
    perm = rng.permutation(512)
    return dict(x=np.array(u[167:, perm]*2-1, order="C"), y=(ring|xor|linear).astype(int)[167:], perm=perm)


def check_draws(config):
    rng = torch.Generator().manual_seed(17)
    samples = [(torch.randint(833, (256,), generator=rng),
                torch.rand(256, 1, generator=rng),
                torch.randn(256, 1, generator=rng)) for _ in range(9000)]
    rows, time, noise = [torch.stack(a).numpy() for a in zip(*samples)]
    u = torch.rand(3000, 512, generator=torch.Generator().manual_seed(19)).numpy().astype(float)
    m = (2*(u > .5)).astype(np.float32)
    assert cm.digest(dict(rows=rows, uniform=time, noise=noise, masks=m)) == config["draws"]
    u = u.clip(2**-25, 1-2**-25)
    z = ndtri(u).astype(np.float32)
    controls = dict(drop=m, none=np.ones_like(m), end=np.concatenate([m[:2000], np.ones_like(m[2000:])]),
                    add=z, mult=z+1, pos=-np.log1p(-u).astype(np.float32))
    stats = []
    for a, x in run.perturbations(3000,512).items():
        assert cm.digest({"u":x.numpy()}) == config["noise"][a]
        np.testing.assert_allclose(x.numpy(), controls[a], rtol=1e-6, atol=1e-7)
        vals = x.double().numpy()
        stats.append(dict(arm=a, kind="offset" if a=="add" else "multiplier",
                          mean=vals.mean(), sd=vals.std(), zero_rate=(vals==0).mean(),
                          negative_rate=(vals<0).mean()))
    return stats


def read_scores(path, perm, stage, seed, arm):
    with np.load(path) as data:
        assert all(np.isfinite(data[n]).all() for n in data.files)
        if arm == "forest":
            assert data["scores"].shape == (512,)
            observations = [(9000, data["scores"])]
        else:
            assert data["gate"].shape == data["norm"].shape == (18, 512)
            assert data["z"].shape == data["dual"].shape == (512,)
            assert (data["norm"]>=0).all()
            scores = np.abs(data["gate"])*data["norm"]
            np.testing.assert_array_equal(scores, data["scores"])
            observations = [(500*i, arr) for i,arr in enumerate(scores,1)]
    truth = np.flatnonzero(perm < 6)
    rows = []
    for step, score in observations:
        m = cm.metrics(score, truth)
        order = np.lexsort((np.arange(512), -score))
        assert m["selected"] == order[:6].tolist()
        pick = perm[order[:6]]
        hits = [int(((pick>=i)&(pick<i+2)).sum()) for i in (0,2,4)]
        assert sum(hits) == m["hits"] and m["low"] <= sum(hits) <= m["high"]
        rows.append(dict(stage=stage, seed=seed, arm=arm, step=step, hits=sum(hits),
                         recall=sum(hits)/6, exact=int(sum(hits)==6), ring=hits[0], xor=hits[1],
                         sum_pair=hits[2], original_columns=" ".join(map(str,pick)),
                         tie=int(m["boundary_tie"]), low=m["low"], high=m["high"]))
    return rows


def verify():
    config = cm.read(OUT/"design.json")
    status = cm.read(OUT/"status.json")
    key = cm.sha(OUT/"design.json")
    assert status["done"] and status["design"] == key == (OUT/"run.lock").read_text()
    assert config["arms"] == list(run.ARMS) and config["seeds"] == run.SEEDS
    for file, sha in config["files"].items():
        assert cm.sha(Path(file)) == sha
    stats = check_draws(config)
    selection = cm.read(OUT/"selection.json")
    hashes = {f:cm.sha(OUT/f) for f in ("design.json","status.json","run.lock","selection.json")}
    if (OUT/"offline.lock").exists():
        continuation = Path(__file__).with_name("fm_gate_noise_offline.py")
        assert cm.sha(continuation) == (OUT/"offline.lock").read_text()
        before = cm.read(OUT/"interrupted.json")
        assert before["design"] == key and before["fits"] == 1
        assert before["latest"] == cm.read(OUT/"121281"/"drop.json")
        for name in ["offline.lock","interrupted.json"]:
            hashes[name] = cm.sha(OUT/name)
    rows, count = [], 0
    chosen = None
    for stage, seeds in run.SEEDS.items():
        if stage == "confirm" and not chosen:
            assert not any((OUT/str(i)).exists() for i in seeds)
            continue
        arms = list(run.ARMS) if stage=="dev" else ["drop",chosen]
        scores = {a:[] for a in arms}
        for seed in seeds:
            job = regenerate(seed)
            assert cm.digest(job) == config["inputs"][str(seed)]
            p = OUT/str(seed)
            init = run.load(p/"pretrain.pt")
            assert init["seed"]==seed and init["design"]==key
            assert torch.all(init["state"]["gate"]==1)
            assert all(torch.isfinite(t).all() for t in init["state"].values())
            expected = {"forest.npz","pretrain.pt"} | {a+ext for a in arms for ext in (".json",".npz")}
            assert {f.name for f in p.iterdir()} == expected
            for file in expected:
                hashes[str(seed)+"/"+file]=cm.sha(p/file)
            rf_hash = hashes[str(seed)+"/forest.npz"]
            rows.extend(read_scores(p/"forest.npz",job["perm"],stage,seed,"forest"))
            for a in arms:
                record = cm.read(p/(a+".json"))
                assert record == dict(arm=a,seed=seed,stage=stage,design=key,draw=config["draws"],
                                      noise=config["noise"][a],start=hashes[str(seed)+"/pretrain.pt"],
                                      reference=rf_hash,steps=9000,sha256=hashes[f"{seed}/{a}.npz"])
                series=read_scores(p/(a+".npz"),job["perm"],stage,seed,a)
                scores[a].append(series[-1]["hits"])
                rows.extend(series)
                count += 1
            if stage=="dev":
                with np.load(p/"drop.npz") as first, np.load(p/"end.npz") as second:
                    for name in ["gate","norm","scores"]:
                        np.testing.assert_array_equal(first[name][:4], second[name][:4])
        if stage=="dev":
            assert run.select(scores) == selection
            chosen = selection["candidate"]
    assert count == status["fits"] and status["candidate"] == chosen
    assert count == (48 if chosen else 36)
    assert len(rows) == count*18 + (12 if chosen else 6)
    return rows, stats, hashes, chosen


def aggregate(rows):
    groups = defaultdict(lambda:defaultdict(dict))
    for row in rows:
        groups[row["stage"],row["step"]][row["arm"]][row["seed"]]=row
    means, diff = [], []
    for (stage,step), group in sorted(groups.items(),key=lambda v:(v[0][0]!="dev",v[0][1])):
        seeds=sorted(group["drop"])
        assert len(seeds)==6
        primary=[]
        for a in (*run.ARMS,"forest"):
            if a not in group:
                continue
            assert sorted(group[a])==seeds
            records=[group[a][s] for s in seeds]
            nums=np.asarray([r["hits"] for r in records])
            means.append(dict(stage=stage,step=step,arm=a,hits=int(nums.sum()),
                              recall_pct=100*nums.sum()/36,sd_pp=100*nums.std(ddof=1)/6,
                              exact=int(sum(nums==6)),by_seed=" ".join(map(str,nums)),
                              **{k:sum(r[k] for r in records) for k in ("ring","xor","sum_pair")}))
            if a=="drop" or step not in (3000,9000):
                continue
            d=nums-np.array([group["drop"][s]["hits"] for s in seeds])
            wins,losses=int(sum(d>0)),int(sum(d<0))
            same, same_signal=0,0
            for s in seeds:
                picks=[set(map(int, group[b][s]["original_columns"].split())) for b in (a,"drop")]
                same += int(picks[0]==picks[1])
                same_signal += int((picks[0]&set(range(6)))==(picks[1]&set(range(6))))
            test = step==9000 and ((stage=="dev" and a in ("mult","add")) or
                                   (stage=="confirm" and a!="forest"))
            p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
            item=dict(stage=stage,step=step,left=a,right="drop",mean_pp=100*d.sum()/36,
                      wins=wins,ties=6-wins-losses,losses=losses,
                      identical_sets=same,identical_signal_sets=same_signal,
                      by_seed_hits=" ".join(map(str,d)),sign_p=p if test else "",holm_p="")
            diff.append(item)
            if test and stage=="dev":
                primary.append(item)
        if primary:
            x,y=sorted(primary,key=lambda v:v["sign_p"])
            x["holm_p"]=min(1.,2*x["sign_p"])
            y["holm_p"]=max(x["holm_p"],y["sign_p"])
    return means,diff


def transitions(rows):
    """Descriptive only. Checkpoint membership, with no fitting or seed selection."""
    paths = defaultdict(dict)
    for r in rows:
        if r["arm"] != "forest":
            paths[r["stage"],r["arm"],r["seed"]][r["step"]] = set(
                map(int,r["original_columns"].split()))
    result = []
    for (stage,arm,seed), series in paths.items():
        assert sorted(series) == list(range(500,9001,500))
        for col in range(6):
            seen = sorted(t for t,s in series.items() if col in s)
            at_warm = col in series[3000]
            at_end = col in series[9000]
            result.append(dict(stage=stage, arm=arm, seed=seed, column=col,
                               rule=("ring","xor","sum")[col//2], at_warm=int(at_warm),
                               at_end=int(at_end), first_seen=min(seen,default=""),
                               last_seen=max(seen,default=""), times_seen=len(seen),
                               missed="hit" if at_end else ("lost" if seen else "never_seen"),
                               observed_steps=" ".join(map(str,seen))))
    return result


def main():
    torch.set_num_threads(1)
    rows,stats,hashes,chosen=verify()
    means,diff=aggregate(rows)
    files={}
    for name,records in [("trajectory",rows),("means",means),("contrasts",diff),("noise",stats),
                         ("transitions",transitions(rows))]:
        file=OUT/(name+".csv")
        write_rows(file,records)
        files[file.name]=cm.sha(file)
    cm.save(OUT/"verification.json",dict(candidate=chosen,readouts=len(rows),
                                        boundary_ties=sum(r["tie"] for r in rows),
                                        ambiguous=sum(r["low"]!=r["high"] for r in rows),
                                        report=cm.sha(Path(__file__)),tables=files,artifacts=hashes))
    for row in means:
        if row["step"] in (3000,9000):
            print(row["stage"],row["step"],row["arm"],row["by_seed"],round(row["recall_pct"],2))


if __name__=="__main__":
    main()
