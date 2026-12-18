"""Offline ranking verification and paired contrasts. No fitting or model selection here."""
import csv
from pathlib import Path

import numpy as np
from experiments.ours_vs_lasso import fm_warmup as w

OUT, cm = w.OUT, w.cm
KEY = "100c8b861709dbd30601a994054a031487a3b51ce1b3d8b75beabb3a9aad1a2f"


def write(name, rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def original(seed):
    # Rebuild the unpermuted source and independent column labels.
    rng = np.random.RandomState(seed)
    x = rng.rand(1000,512)
    radius = np.sqrt((x[:,0]-.5)**2+(x[:,1]-.5)**2)
    ring = abs(radius-.35)<=.0479
    xor = (x[:,2]-.5)*(.5-x[:,3])>=.0598
    plus = x[:,4]+x[:,5]+rng.normal(0,.2,1000)>=1.4074
    rng.rand(1000,512)
    indices = np.arange(512,dtype=np.int32)
    rng.shuffle(indices)
    inputs = dict(x=2*x[167:,indices]-1,y=(ring|xor|plus)[167:].astype(int),perm=indices)
    return indices,cm.digest(inputs)


def verify():
    cfg = cm.read(OUT/"design.json")
    status = cm.read(OUT/"status.json")
    select = cm.read(OUT/"selection.json")
    assert status["done"] and cfg==w.design()
    assert KEY==cm.sha(OUT/"design.json")==status["design"]==(OUT/"run.lock").read_text()
    candidate = select["candidate"]
    assert candidate in w.ARMS
    expected = {(s,a) for s in w.DEV for a in w.ARMS}
    if candidate!=w.BASE:
        expected.update((s,a) for s in w.FRESH for a in [w.BASE,candidate])
    per = {}
    for s in {s for s,a in expected}:
        per[s],digest = original(s)
        assert digest==cfg["inputs"][str(s)]
    starts,prefix = {},{}
    trajectory,rows = [],{}
    for item in status["rows"]:
        s,a,file = item["seed"],item["arm"],Path(item["file"])
        expected.remove((s,a))
        dev = s in w.DEV
        reuse = dev and a in w.REUSED
        stage = "dev" if dev else "fresh"
        assert reuse==item["reuse"] and stage==item["stage"]
        if reuse:
            assert file==w.old.OUT/str(s)/(w.REUSED[a]+".npz")
        else:
            assert file==OUT/str(s)/(a+".npz")
        assert item["sha"]==cm.sha(file)
        x,y,d = w.ARMS[a]
        k = s,x,"X" in d
        assert starts.setdefault(k,item["start"])==item["start"]
        with np.load(file) as f:
            assert all(np.isfinite(f[k]).all() for k in f.files)
            assert f["z"].shape==f["dual"].shape==(512,)
            assert f["gate"].shape==f["norm"].shape==((y+6000)//500,512)
            assert (f["norm"]>=0).all()
            scores = abs(f["gate"])*f["norm"]
            np.testing.assert_array_equal(scores,f["scores"])
            # Shared X and Y prefix must yield identical records before any S change.
            for i in range(y//500):
                k = s,x,"X" in d,"Y" in d,i
                val = cm.digest(dict(g=f["gate"][i],n=f["norm"][i]))
                assert prefix.setdefault(k,val)==val
        for i,vec in enumerate(scores,1):
            step = i*500
            order = sorted(range(len(vec)),key=lambda j:-float(vec[j]))
            selected = per[s][order[:6]].tolist()
            signal = [j for j in selected if j<6]
            pair = [len(set([j,j+1])&set(signal)) for j in [0,2,4]]
            assert sum(pair)==len(signal)
            record = dict(stage=stage,seed=s,arm=a,reused=int(reuse),X=x,Y=y,
                          dropout=d or "off",phase="Y" if step<=y else "S",
                          step_in_phase=step if step<=y else step-y,
                          hits=len(signal),recall_pct=len(signal)*100/6,
                          ring=pair[0],xor=pair[1],sum_pair=pair[2],
                          tie=int(vec[order[5]]==vec[order[6]]),columns=" ".join(map(str,selected)))
            trajectory.append(record)
        assert not record["tie"] and record["hits"]==item["hits"] and record["step_in_phase"]==6000
        rows[s,a] = record
    assert not expected and sum(r["reused"] for r in rows.values())==6
    counts = {a:sum(rows[s,a]["hits"] for s in w.DEV) for a in w.ARMS}
    assert counts==select["totals"]
    order = sorted(w.ARMS,key=lambda k:(-counts[k],sum(w.ARMS[k][:2]),len(w.ARMS[k][2])))
    assert order[0]==candidate
    assert len(list(OUT.glob("*/*.npz")))==len(rows)-6
    return rows,trajectory,candidate


def tables(rows,candidate):
    means = []
    comparisons = []
    for stage,seeds,arms in [("dev",w.DEV,list(w.ARMS)),("fresh",w.FRESH,[w.BASE,candidate])]:
        if stage=="fresh" and candidate==w.BASE:
            continue
        for a in arms:
            x,y,d = w.ARMS[a]
            r = [rows[s,a] for s in seeds]
            h = [v["hits"] for v in r]
            delta = [v["hits"]-rows[s,w.BASE]["hits"] for s,v in zip(seeds,r)]
            counts = {k:sum(v[k] for v in r) for k in ("ring","xor","sum_pair")}
            means.append(dict(stage=stage,arm=a,X=x,Y=y,warmup=x+y,dropout=d or "off",hits=sum(h),
                              max_hits=len(h)*6,pct=sum(h)*100/(len(h)*6),delta_pp=sum(delta)*100/(len(h)*6),
                              wins=sum(z>0 for z in delta),ties=delta.count(0),losses=sum(z<0 for z in delta),
                              by_seed=" ".join(map(str,h)),exact=h.count(6),**counts))

    def contrast(label,pairs):
        values = [sum(rows[s,a]["hits"]-rows[s,b]["hits"] for a,b in pairs)*100/(6*len(pairs))
                  for s in w.DEV]
        comparisons.append(dict(label=label,n_pairs_per_seed=len(pairs),
                                pairs=" ".join(a+"-"+b for a,b in pairs),
                                mean_pp=sum(values)/len(values),**dict(zip(map(str,w.DEV),values))))

    for flag in "XYS":
        pairs = []
        for a,(x,y,d) in w.ARMS.items():
            if (x,y)==(1500,3000) and flag in d:
                pairs.append((a,"1500_3000_"+(d.replace(flag,"") or "off")))
        assert len(pairs)==4
        contrast("mask_"+flag,pairs)
    for name,a,b in [
            ("all_vs_Y","1500_3000_XYS",w.BASE),("Y_vs_none",w.BASE,"1500_3000_off"),
            ("skip_X","0_3000_Y",w.BASE),("skip_Y","1500_0_off",w.BASE),
            ("no_warmup","0_0_off",w.BASE),("shorter_Y","1500_1500_Y",w.BASE),
            ("longer_Y","1500_4500_Y",w.BASE),("all_Y","0_4500_Y",w.BASE),
            ("more_X","3000_1500_Y",w.BASE),("all_Y_clean","0_4500_off","1500_3000_off"),
            ("more_X_clean","3000_1500_off","1500_3000_off")]:
        contrast(name,[(a,b)])
    return means,comparisons


def main():
    rows,trajectory,candidate = verify()
    means,contrasts = tables(rows,candidate)
    data = {"trajectory.csv":trajectory,"endpoints.csv":list(rows.values()),
            "means.csv":means,"contrasts.csv":contrasts}
    for name,records in data.items():
        write(name,records)
    files = list(data)+["design.json","selection.json","status.json","run.lock"]
    info = dict(report=cm.sha(Path(__file__)),hashes={n:cm.sha(OUT/n) for n in files},
                decisions=len(trajectory),fits=len(rows)-6,reused=6,arms=len(w.ARMS),
                ties=sum(r["tie"] for r in trajectory),candidate=candidate)
    cm.save(OUT/"verification.json",info)
    print("Verified",len(rows),"endpoints",len(trajectory),"rankings, ties",info["ties"],candidate)
