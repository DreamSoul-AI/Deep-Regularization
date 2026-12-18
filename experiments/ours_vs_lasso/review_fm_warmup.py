"""Read existing scores only. No fitting, network or child processes."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys


def offline(event, args):
    if (event.startswith("socket.") and event!="socket.gethostname") or event in {
            "http.client.connect","urllib.Request","subprocess.Popen","os.system"}:
        raise PermissionError(event)


sys.addaudithook(offline)
sys.path.extend([str(Path(os.environ["APPDATA"])/"Python"/"Python310"/"site-packages"),
                 str(Path(sys.base_prefix)/"Lib"/"site-packages")])
import numpy as np


ROOT = Path("results/studies")
RUN = ROOT/"fm_warmup_20261212"
OUT = RUN/"readout"
GATE = ROOT/"fm_gate_noise_20261212"
FM = ROOT/"fm_label_path_20261212"
ABC = ROOT/"fm_abc_20261212"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def save(name, rows):
    with (OUT/name).open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ranking(path,seed,k,hashvalue):
    assert sha(path)==hashvalue
    with np.load(path) as f:
        s = abs(f["gate"])*f["norm"]
        np.testing.assert_array_equal(s,f["scores"])
        assert np.isfinite(s).all()
    dim = 1024 if k==2 else 512
    assert s.shape==(18,dim)
    rng = np.random.RandomState(seed)
    rng.rand(1000,dim)
    if k==6:
        rng.normal(0,.2,1000)
    rng.rand(1000,dim)
    p = rng.permutation(dim)
    order = np.argsort(-s,axis=1,kind="stable")
    by_rank = np.take_along_axis(s,order,axis=1)
    assert (by_rank[:,k-1]>by_rank[:,k]).all()
    return p[order[:,:k]]


def prior():
    series = []
    for task,k,start,arm,src in [("xor",2,121251,"FM-full",FM),
            ("ring+xor",4,121261,"FM-full",FM),("ring+xor+sum",6,121281,"drop",GATE),
            ("ring+xor+sum",6,121281,"none",GATE)]:
        hashes = read(src/"verification.json")["artifacts"]
        with (src/"trajectory.csv").open() as f:
            history = {(int(r["seed"]),int(r["step"])):r for r in csv.DictReader(f)
                       if r["arm"]==arm and start<=int(r["seed"])<start+6}
        trace = []
        for seed in range(start,start+6):
            name = f"{task}-{seed}" if src==FM else str(seed)
            file = f"{name}/{arm}.npz"
            sets = []
            for i,p in enumerate(ranking(src/file,seed,k,hashes[file]),1):
                record = history[seed,i*500]
                assert list(map(int,record["original_columns"].split()))==p.tolist()
                sets.append(set(int(v) for v in p if v<k))
                assert len(sets[-1])==int(record["hits"])
            trace.append(sets)
        for i in range(18):
            h = [len(t[i]) for t in trace]
            series.append(dict(task=task,k=k,dropout="none" if arm=="none" else "Y",
                        seed_first=start,phase="Y" if i<6 else "S",phase_step=(i+1 if i<6 else i-5)*500,
                        y_and_s=(i+1)*500,hits=sum(h),denominator=k*6,pct=100*sum(h)/(k*6),
                        by_seed=" ".join(map(str,h)),matched_Y3000=sum(t[i]==t[5] for t in trace),
                        gain_to_Y3000=sum(len(t[5]-t[i]) for t in trace) if i<6 else "",
                        loss_to_Y3000=sum(len(t[i]-t[5]) for t in trace) if i<6 else ""))
    save("prior.csv",series)


def partial():
    status = read(RUN/"status.json")
    assert status["design"]==sha(RUN/"design.json")
    assert not status["done"] and not (RUN/"selection.json").exists()
    for path,digest in read(RUN/"design.json")["files"].items():
        assert sha(Path(path))==digest
    files = {(r["seed"],r["arm"]):Path(r["file"]) for r in status["rows"]}
    for a,b in [("S","off"),("YS","Y")]:
        with np.load(files[121281,"1500_3000_"+a]) as x,np.load(files[121281,"1500_3000_"+b]) as y:
            for name in ("gate","norm","scores"):
                np.testing.assert_array_equal(x[name][:6],y[name][:6])
    checked = []
    for r in status["rows"]:
        seed = r["seed"]
        raw = ranking(Path(r["file"]),seed,6,r["sha"])
        assert r["hits"]==int((raw[-1]<6).sum())
        for i in (2,3,5,17):
            checked.append(dict(arm=r["arm"],seed=seed,reused=int(r["reuse"]),y_and_s=500*(i+1),
                               hits=int((raw[i]<6).sum()),original_columns=" ".join(map(str,raw[i]))))
    save("partial.csv",checked)


def pretraining():
    hashes = read(ABC/"comparison/verification.json")["artifacts"]
    comparisons = []
    with (ABC/"comparison/instances.csv").open() as f:
        for row in csv.DictReader(f):
            task,arm = row["task"],row["arm"]
            if task not in ("eye","gesture") or arm not in ("A","B"):
                continue
            rel = f"{task}-{row['percent']}-{row['seed']}/{arm}/scores.npz"
            file = ABC/rel
            assert hashes[rel.replace('/','\\')]==sha(file)
            prefix = "early_" if row["step"]=="3000" else ""
            with np.load(file) as saved:
                score = abs(saved[prefix+"gate"])*saved[prefix+"norm"]
                np.testing.assert_array_equal(score,saved[prefix+"scores"])
                got = np.argsort(-score,kind="stable")[:int(row["k"])]
                assert set(got)==set(map(int,row["selected"].split()))
            assert int(row["noise"])+int(row["hits"])==int(row["k"])
            comparisons.append({k:row[k] for k in ("task","percent","seed","step","arm","noise")})
    assert len(comparisons)==48
    save("X_comparison.csv",comparisons)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    prior()
    partial()
    pretraining()
    print("Verified 432 prior synthetic rankings, all saved partial study results and 48 proxy readouts.")
