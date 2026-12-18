"""Recalculate stopping points, paired recovery and held-out error from saved arrays."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean,median
import numpy as np

OUT = Path("results/studies/fm_early_stop_20261213")
FREEZE = "fabf73448e1e863680d2617b55d1d508b9f6fc6793c3de6d4a0ca74e45d6bf9d"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(parts):
    h = hashlib.sha256()
    for k,arr in sorted(parts.items()):
        h.update(repr((k,arr.shape,arr.dtype.str)).encode("ascii"))
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def generate(seed,inputs):
    rng = np.random.RandomState(seed)
    x = rng.rand(1000,512)
    r = np.sqrt((x[:,0]-.5)**2+(x[:,1]-.5)**2)
    label = ((np.abs(r-.35)<=.0479)|((x[:,2]-.5)*(.5-x[:,3])>=.0598)|
             (x[:,4]+x[:,5]+rng.normal(0,.2,1000)>=1.4074))
    rng.rand(1000,512)
    perm = rng.permutation(512)
    assert digest({"p":perm})==inputs["perm"]
    order = np.random.default_rng(15).permutation(np.arange(167,1000))
    groups = dict(train=order[128:],val=order[:128],test=np.arange(167))
    np.testing.assert_array_equal(np.sort(np.concatenate(list(groups.values()))),np.arange(1000))
    for k,idx in groups.items():
        assert digest(dict(x=(2*x[idx][:,perm]-1).astype(np.float32),
                           y=np.where(label[idx,None],1,-1).astype(np.float32),idx=idx))==inputs[k]
    return perm


def policies(loss):
    # Independent reconstruction by scanning the best index of each expanding prefix.
    def choice(start):
        for end in range(start+1,len(loss)+1):
            at = start+int(np.argmin(loss[start:end]))
            if end-1-at>=4 or end==len(loss):
                return 250*end,250*(1+at)
    return {"fixed":(7500,7500),"early":choice(0),"sparse_early":choice(6),
            "minimum":(7500,250*(1+int(np.argmin(loss))))}


def read(name):
    return json.loads((OUT/name).read_bytes())


def table(name):
    with (OUT/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def verify():
    cfg,log,lock = [read(k+".json") for k in ["design","status","decisions"]]
    assert log["done"] and log["trained"]==8 and cfg["seeds"]==list(range(121321,121329))
    assert FREEZE==sha(OUT/"design.json")==log["design"]==lock["design"]==(OUT/"run.lock").read_text()
    assert sha(OUT/"decisions.json")==log["decisions"]==(OUT/"decisions.lock").read_text()
    for name,h in cfg["files"].items():
        assert sha(Path(name))==h
    for name,h in log["files"].items():
        assert sha(OUT/name)==h
    vrows = table("validation.csv")
    val = {(int(r["seed"]),int(r["step"])):float(r["val_mse"]) for r in vrows}
    pairs = table("paired.csv")
    rows = {(int(r["seed"]),r["method"]):r for r in pairs}
    assert len(pairs)==len(rows)==32 and len(vrows)==len(val)==240
    n_models=0
    for seed in cfg["seeds"]:
        perm = generate(seed,cfg["inputs"][str(seed)])
        root = OUT/str(seed)
        saved = lock["choices"][str(seed)]
        assert sha(root/"validation.npz")==saved["val_sha"]
        with np.load(root/"validation.npz") as f:
            ve = f["errors"]
            assert ve.shape==(30,32,128) and np.isfinite(ve).all() and ve.min()>=0
            mse = ve.mean(axis=(1,2))
        assert np.array_equal(mse,[val[seed,s] for s in cfg["steps"]])
        rules = policies(mse)
        assert {str(x[1]) for x in rules.values()}==set(saved["states"])
        n_models += len(saved["states"])
        for k,(stop,restore) in rules.items():
            row = rows[seed,k]
            assert saved["policies"][k]==dict(stop=stop,restore=restore)
            assert (stop,restore)==(int(row["stop"]),int(row["restore"]))
            assert float(row["val_mse"])==mse[restore//250-1]
            assert row["phase"]==("Y" if restore<=1500 else "S")
            with np.load(root/f"step_{restore}.npz") as f:
                e = f["test_errors"]
                assert e.shape==(32,167) and e.min()>=0 and e.mean()==float(row["test_mse"])
                score = abs(f["gate"])*f["norm"]
                order = sorted(range(512),key=lambda j:-float(score[j]))
                assert score[order[5]]>score[order[6]]
                top = perm[order[:6]]
            assert top.tolist()==list(map(int,row["columns"].split()))
            hits = int(sum(top<6))
            assert hits==int(row["hits"]) and hits/6==float(row["recall"])
            assert int(row["exact"])==int(hits==6)
            for i,field in enumerate(["ring","xor","sum_pair"]):
                assert len(set(top)&{2*i,2*i+1})==int(row[field])
    return cfg,rows,n_models


def summary(cfg,rows):
    out=[]
    for k in cfg["methods"]:
        rs=[rows[s,k] for s in cfg["seeds"]]
        base=[rows[s,"fixed"] for s in cfg["seeds"]]
        diff=[int(r["hits"])-int(b["hits"]) for r,b in zip(rs,base)]
        wins,losses=sum(d>0 for d in diff),sum(d<0 for d in diff)
        n=wins+losses
        p=min(1.,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/(2**n))
        total=sum(int(r["hits"]) for r in rs)
        errors=[float(r["test_mse"])-float(b["test_mse"]) for r,b in zip(rs,base)]
        stop=[int(r["stop"]) for r in rs]
        out.append(dict(method=k,hits=total,pct=100*total/48,delta_pp=100*sum(diff)/48,
                        wins=wins,ties=8-n,losses=losses,sign_p=p if k=="early" else "",
                        stop_mean=mean(stop),stop_median=median(stop),stopped_before_cap=sum(v<7500 for v in stop),
                        restore_median=median(int(r["restore"]) for r in rs),
                        restore_Y=sum(r["phase"]=="Y" for r in rs),
                        test_mse=mean(float(r["test_mse"]) for r in rs),test_delta=mean(errors),
                        test_better=sum(x<0 for x in errors),test_ties=errors.count(0),
                        by_seed=" ".join(r["hits"] for r in rs),
                        **{field:sum(int(r[field]) for r in rs) for field in ["ring","xor","sum_pair","exact"]}))
    return out


def main():
    cfg,rows,n = verify()
    result = summary(cfg,rows)
    with (OUT/"summary.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    report = dict(freeze=FREEZE,report_sha=sha(Path(__file__)),status_sha=sha(OUT/"status.json"),
                  summary_sha=sha(OUT/"summary.csv"),validation_points=240,unique_states=n,readouts=len(rows),
                  ties_at_cutoff=0,all_checks_passed=True)
    (OUT/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("Verified",report)


if __name__=="__main__":
    main()
