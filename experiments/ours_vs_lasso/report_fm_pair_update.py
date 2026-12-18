"""Independent NumPy audit of the FM ranking, saved pair statistics and recovery."""
import csv
import json
import math
import hashlib
import itertools
from pathlib import Path
import numpy as np

ROOT = Path("results/studies")
OUT = ROOT/"fm_pair_update_20261213"
OLD = ROOT/"fm_early_stop_20261213"
KEY = "f1356235999fd9a283c8016cec99cf28a670c876816cc367afbe380a06420679"


def read(file):
    return json.loads(file.read_bytes())


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def digest(data):
    h = hashlib.sha256()
    for k,v in sorted(data.items()):
        h.update(repr((k,v.shape,v.dtype.str)).encode("ascii"))
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def rebuild(seed,d,k,hashes):
    rng = np.random.RandomState(seed)
    a = rng.rand(1000,d)
    r = np.linalg.norm(a[:,:2]-.5,axis=1)
    label = (abs(r-.35)<=(.0479 if k==6 else .0704))|((a[:,2]-.5)*(.5-a[:,3])>=(.0598 if k==6 else .0337))
    if k==6:
        label |= a[:,4]+a[:,5]+rng.normal(0,.2,len(a))>=1.4074
    rng.rand(*a.shape)
    p = rng.permutation(d)
    ids = np.random.default_rng(15).permutation(np.arange(167,1000))[128:]
    x = (2*a[ids][:,p]-1).astype(np.float32)
    y = np.where(label[ids],1.,-1.)
    assert digest(dict(x=x,y=y[:,None].astype(np.float32),idx=ids))==hashes["train"]
    assert digest(dict(p=p))==hashes["perm"]
    return x,y,p


def ridge_residual(x,y,base):
    a = x[:,base].astype(float)
    design = np.column_stack([a]+[a[:,i]*a[:,j] for i,j in itertools.combinations_with_replacement(range(len(base)),2)])
    pred = np.zeros_like(y)
    idx = np.random.RandomState(53).permutation(len(y))
    for test in np.array_split(idx,5):
        train = np.setdiff1d(idx,test)
        m = design[train].mean(0)
        s = design[train].std(0)
        s[s==0]=1
        z = (design[train]-m)/s
        t = y[train].mean()
        b = np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@(y[train]-t))
        pred[test] = t+((design[test]-m)/s)@b
    r = y-pred
    return r-r.mean()


def check_maxima(x,r,report):
    # Recompute the score at each reported winning pair, including null draws.
    rng = np.random.default_rng(239)
    signals = [r]+[rng.permutation(r) for _ in range(7)]
    count = 0
    for mode,trace in report["maxima"].items():
        assert len(trace)==8
        for signal,(value,i,j) in zip(signals,trace):
            assert 0<=i<j<x.shape[1]
            parts = []
            for col in [int(i),int(j)]:
                v = x[:,col]
                ordered = np.sort(v)
                u = (np.searchsorted(ordered,v,"left")+np.searchsorted(ordered,v,"right"))/(2.*len(v))
                b = np.minimum(7,(8*(abs(2*u-1) if mode=="distance" else u)).astype(int))
                hot = (b[:,None]==np.arange(8)).astype(float)
                parts.append(hot-hot.mean(0))
            cov = (parts[0].T*signal)@parts[1]
            np.testing.assert_allclose((cov**2).sum(),value,rtol=2e-5,atol=2e-5)
            count += 1
    return count


def audit():
    cfg = read(OUT/"design.json")
    status = read(OUT/"status.json")
    assert status["done"] and sha(OUT/"design.json")==status["design"]==KEY==(OUT/"run.lock").read_text()
    for k,h in cfg["files"].items():
        assert sha(k)==h,k
    for k,h in status["files"].items():
        assert sha(OUT/k)==h,k
    decision = read(OUT/"selection.json")
    winner = decision["candidate"]
    observed = read(OUT/"readouts.json")
    out,checked = [],0
    for g,(task,d,k,seeds) in cfg["specs"].items():
        if g!="dev" and not winner:
            continue
        for s in seeds:
            x,y,p = rebuild(s,d,k,cfg["inputs"][str(s)])
            folder = OUT/str(s)
            info = read(folder/"picks.json")
            assert s==info["seed"] and g==info["group"]
            path = OLD/str(s)/"step_7500.npz" if g=="dev" else folder/"fm.npz"
            with np.load(path) as f:
                score = np.abs(f["gate"])*f["norm"]
            assert np.isfinite(score).all() and score.shape==(d,)
            ranking = sorted(range(d),key=lambda i:-float(score[i]))
            assert score[ranking[k-1]]>score[ranking[k]]
            base = ranking[:k]
            assert base==info["selection"]["fm"]
            basehits = (p[base]<k).sum()
            assert set(info["details"])==set(cfg["variants"] if g=="dev" else [winner])
            for method,pick in info["selection"].items():
                assert len(set(pick))==len(pick)==k
                extra = dict(changed=False,mode="",pair="",ratio="",seconds=0.)
                if method!="fm":
                    trace = info["details"][method]
                    maxima = trace["maxima"]
                    mode = max(maxima,key=lambda m:maxima[m][0][0])
                    value,i,j = maxima[mode][0]
                    null = max(r[0] for ranking0 in maxima.values() for r in ranking0[1:])
                    pair = list(map(int,[i,j]))
                    assert value==trace["score"] and null==trace["control"] and pair==trace["pair"]
                    assert mode==trace["mode"]
                    expected = base
                    if value>null and not set(pair)<=set(base):
                        expected = list(dict.fromkeys(pair+base))[:k]
                    assert pick==expected and len(set(base)-set(pick))<=2
                    assert trace["changed"]==(set(pick)!=set(base))
                    if method in ("label","ridge"):
                        r = ridge_residual(x,y,base) if method=="ridge" else y-y.mean()
                        checked += check_maxima(x,r,trace)
                    extra = dict(changed=trace["changed"],mode=mode,
                                 pair=" ".join(map(str,p[pair])),ratio=value/null,seconds=trace["seconds"])
                cols = p[pick].tolist()
                hits = sum(j<k for j in cols)
                vals = dict(group=g,seed=s,method=method,hits=hits,k=k,gain=int(hits-basehits),
                            exact=int(hits==k),ring=sum(j<2 for j in cols),xor=sum(2<=j<4 for j in cols),
                            sum_pair=sum(4<=j<k for j in cols),columns=cols)
                assert observed[len(out)]==vals
                out.append({**vals,"columns":" ".join(map(str,cols)),**extra})
    assert len(observed)==len(out)
    totals = {m:sum(r["hits"] for r in out if r["method"]==m and r["group"]=="dev") for m in ["fm"]+cfg["variants"]}
    eligible = []
    for m in cfg["variants"]:
        diffs = [r["gain"] for r in out if r["group"]=="dev" and r["method"]==m]
        if sum(diffs)>=2 and sum(a>0 for a in diffs)>sum(a<0 for a in diffs):
            eligible.append(m)
    assert totals==decision["totals"] and max(eligible,key=totals.get,default=None)==winner
    return out,checked

def summarize(rows):
    stats = []
    for g,m in dict.fromkeys((r["group"],r["method"]) for r in rows):
        result = [r for r in rows if r["group"]==g and r["method"]==m]
        num,k = len(result),result[0]["k"]
        hits = [r["hits"] for r in result]
        gain = [r["gain"] for r in result]
        w,l = sum(v>0 for v in gain),sum(v<0 for v in gain)
        p = min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
        stats.append(dict(group=g,method=m,n=num,k=k,hits=sum(hits),possible=num*k,
                          pct=100*sum(hits)/(num*k),gain_pp=100*sum(gain)/(num*k),
                          wins=w,ties=num-w-l,losses=l,sign_p=p if g!="dev" and m!="fm" else "",
                          by_seed=" ".join(map(str,hits)),median_seconds=float(np.median([r["seconds"] for r in result])),
                          **{t:sum(r[t] for r in result) for t in ["changed","exact","ring","xor","sum_pair"]}))
    return stats


def main():
    rows,checked = audit()
    summary = summarize(rows)
    hashes = {}
    for filename,records in [("paired.csv",rows),("summary.csv",summary)]:
        with (OUT/filename).open("w",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        hashes[filename] = sha(OUT/filename)
    report = dict(design=KEY,report=sha(Path(__file__)),status=sha(OUT/"status.json"),
                  files=hashes,readouts=len(rows),scores_checked=checked,boundary_ties=0)
    (OUT/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("Verified",report)


if __name__=="__main__":
    main()
