"""Rebuild the two distinct real-data comparisons from local inputs; no fitting or downloads."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from statistics import mean
import subprocess

from . import report_label_duration as duration

REV = "f662f68f6b1407ee8fc75be78612366c83cf0193"
PREFIX = "docs/ours-vs-lasso/multiclass"
DATA = Path(".tmp/downstream-baselines-auto-20261211/data/covtype")
MATRIX = Path(".tmp/downstream-expansion-matrix-20261217")
SETS = ("eye", "gesture", "helena", "jannis", "covtype", "otto", "aloi")
DIRECT = SETS[:4]
PARTS = ("train", "val", "test")
check = duration.audit


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def record(path):
    return json.loads(path.read_bytes())


class Snapshot:
    """Read only fixed Git blobs. Never check out or run the other branch."""
    def __enter__(self):
        self.hashes = {}
        self.git = subprocess.Popen(
            ["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0"),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return self

    def __exit__(self, kind, *_):
        self.git.stdin.close()
        self.git.stdout.close()
        code = self.git.wait()
        if kind is None:
            check(code == 0, f"git cat-file exit {code}")

    def raw(self, path):
        self.git.stdin.write(f"{REV}:{PREFIX}/{path}\n".encode())
        self.git.stdin.flush()
        header = self.git.stdout.readline().split()
        check(len(header) == 3 and header[1] == b"blob", path)
        payload = self.git.stdout.read(int(header[2]))
        check(self.git.stdout.read(1) == b"\n", path)
        self.hashes[path] = sha(payload)
        return payload

    def data(self, path):
        return json.loads(self.raw(path + ".json"))

    def arrays(self, path):
        with np.load(io.BytesIO(self.raw(path + ".npz")), allow_pickle=False) as obj:
            return {k: obj[k] for k in obj}

    def table(self, path):
        return list(csv.DictReader(io.StringIO(self.raw(path + ".csv").decode("utf-8-sig"))))


def digest(a):
    return sha(np.ascontiguousarray(a).view(np.uint8))


def split_indices(y):
    from sklearn.model_selection import train_test_split
    development, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=0, stratify=y)
    train, val = train_test_split(development, test_size=.15/.8, random_state=0, stratify=y[development])
    return dict(train=train, val=val, test=test)


def top(scores, columns, k):
    """Use the archived tie choice after checking that it is an admissible top-k."""
    s = np.asarray(scores)
    c = np.asarray(columns)
    check(s.shape == (2*k,) and np.isfinite(s).all(), "scores")
    check(c.shape == (k,) and len(set(c)) == k and 0 <= min(c) <= max(c) < 2*k, "columns")
    check(min(s[c]) >= max(np.delete(s, c)), "columns inconsistent with scores")


def accuracy(pred, labels):
    check(pred.shape == labels.shape and np.issubdtype(pred.dtype, np.integer), "class predictions")
    return float((pred == labels).mean())


def trace_check(trace, step, columns, k):
    check(np.array_equal(trace["step"], np.arange(0, 9001, 250)), "checkpoint grid")
    check(np.isfinite(trace["val_loss"]).all(), "loss")
    check(np.array_equal(np.abs(trace["gate"])*trace["column_norm"], trace["scores"]), "gate score")
    j = int(trace["val_loss"].argmin())
    check(step == 250*j and sorted(trace["selected"][j]) == columns, "validation checkpoint")
    top(trace["scores"][j], columns, k)
    return trace["scores"][j]


def matched_full(git, name, train, test, config):
    """Take a second all-column reference only for the same locked MLP configuration."""
    base = f"paired/search/{name}/random_feats-50"
    lock = git.data(base + "/lock")
    raw = git.raw(base + "/trials.json")
    check(sha(raw.replace(b"\n", b"\r\n")) == lock["sha256"], name)
    ledger = json.loads(raw)
    check(ledger["train"] == train, name)
    winners = {side:int(np.argmax([v["val_acc"] for v in ledger["trials"][side]]))
               for side in ("full", "flow")}
    check(lock["winners"] == winners and winners["flow"] == config, name)
    if winners["full"] != config:
        return None
    result = git.data(base + "/result")
    score = accuracy(git.arrays(base + "/test")["full"], test)
    check(result["winners"] == winners and result["accuracy"]["full"] == score, name)
    return 100*score


def auto_search(git, name, train, k, val, test, frozen, config, table):
    """Audit choices before opening the saved predictions for the test set."""
    parent = f"p0/auto-admm/{name}"
    raw = git.raw(parent + "/lock.json")
    lock = json.loads(raw)
    check((lock["train_hash"], lock["mlp_config"], lock["k"], lock["mlp_seed"]) ==
          (train, config, k, 1), name)
    trials = lock["trials"]
    for t in trials:
        a = git.arrays(f"{parent}/trial-{t['trial']}")
        j = int(a["loss"].argmin())
        check(str(a["train_hash"]) == train and t["step"] == j*250 and t["C"] == float(a["C"])
              and t["active"] == int(np.count_nonzero(a["z"])) and t["masked"] == float(a["masked"]), name)
        top(a["scores"][j], t["columns"], k)
        top(a["scores"][-1], t["terminal"], k)
    eligible = [t for t in trials if 0 < t["active"] < 2*k]
    native = min(eligible, key=lambda t: t["masked"])
    check(native["trial"] == lock["native_trial"], name)
    pred = git.arrays(parent + "/validation")
    options = lock["options"]
    check([x["name"] for x in options] ==
          ["incumbent"] + [f"trial-{t['trial']}" for t in trials] + ["auto-terminal"], name)
    for i, item in enumerate(options):
        check(int((pred[item["name"]] == val).sum()) == item["val_correct"], name)
        if 1 <= i <= len(trials):
            check(all(item[q] == trials[i-1][q] for q in ("columns", "C", "step")), name)
    check(options[-1]["columns"] == native["terminal"] and options[-1]["C"] == native["C"], name)
    winner = max(options, key=lambda x: x["val_correct"])
    check(winner["name"] == lock["winner"] == table["winner"], name)
    result = git.data(parent + "/result")
    # The recorded digests were made on Windows before Git normalized CRLF.
    check(result["lock_sha256"] == sha(raw.replace(b"\n", b"\r\n")), name)
    answers = git.arrays(parent + "/test")
    check(np.array_equal(answers["baseline"], frozen), name)
    row = dict(dataset=name, trials=len(trials), winner=winner["name"], selected_C=winner["C"],
               selected_step=winner["step"], native_C=native["C"])
    for key, ref in (("baseline", "baseline"), ("native", "native"), ("winner", "after")):
        score = accuracy(answers[key], test)
        check(abs(score-result[key]) < 1e-12 and abs(score-float(table[ref])) < 1e-12, name)
        row[key+"_pct"] = 100*score
    return row


def historical(git, name, source, published, auto):
    p = f"p0/matched-selectors/{name}"
    o = f"p0/oracle/{name}"
    info = git.data(f"neurips23/{name}/random_feats-50")
    k = info["k"]
    train = source["inputs"]["random_feats-50"]
    check((info["raw"], info["y"], info["train"], info["d"]) ==
          (source["raw"], source["labels"], train, 2*k), name)
    split = git.arrays(f"neurips23/{name}/split")
    labels = split["labels"]
    check(digest(labels) == source["labels"] and len(np.unique(labels)) == info["classes"], name)
    rebuilt = split_indices(labels)
    for part in PARTS:
        check(np.array_equal(rebuilt[part], split[part]) and len(split[part]) == info["rows"][part], name)
    test, val = labels[split["test"]], labels[split["val"]]
    flow = git.data(o + "/seed-0/selection")
    config = flow["mlp_config"]
    check((flow["train_hash"], flow["k"], flow["selector_seed"], flow["mlp_seed"]) == (train, k, 0, 1), name)
    trace_check(git.arrays(o + "/seed-0/trace"), flow["best_step"], flow["columns"], k)
    fixed = git.arrays(o + "/seed-0/predictions")
    original = git.arrays(o + "/oracle-predictions")
    default = git.arrays(p + "/default-mlp")
    check(str(default["train_hash"]) == str(original["train_hash"]) == train, name)
    check(int(original["mlp_config"]) == config, name)
    predictions = dict(flow=fixed["flow"], oracle=original["test"])
    masks = dict(flow=flow["columns"], oracle=list(range(k)))
    steps = dict(flow=flow["best_step"], oracle=None)
    for arm in (["flex", "direct_ce"] if name in DIRECT else ["flex"]):
        lock = git.data(f"{p}/{arm}/selection")
        check((lock["train_hash"], lock["mlp_seed"], lock["mlp_config"], lock["k"]) == (train, 1, config, k), name)
        outcome = git.arrays(f"{p}/{arm}/predictions")
        cols = lock["selected"]
        top(outcome["scores"], cols, k)
        if arm == "direct_ce":
            expected = trace_check(git.arrays(f"{p}/{arm}/trace"), lock["best_step"], cols, k)
            check(np.array_equal(expected, outcome["scores"]), name)
        else:
            positive = [r for r in lock["history"] if r["penalty"] > 0]
            check(min(positive,key=lambda x:x["val_ce"])["penalty"] == lock["penalty"]
                  and all(v["hierarchy_violation"] <= 1e-6 for v in positive), name)
        masks[arm] = cols
        predictions[arm] = outcome["test"]
        steps[arm] = lock.get("best_step")
    full = git.arrays(f"paired/full/{name}/random_feats-50")
    meta = git.data(f"paired/full/{name}/random_feats-50")
    check((meta["mlp_seed"], meta["train"], meta["d"], meta["mlp"]["d_layers"]) ==
          (1, train, 2*k, [100,100]), name)
    check(accuracy(full["test_pred"], test) == meta["accuracy"]
          and accuracy(full["val_pred"], val) == max(meta["validation"]), name)
    check(all(meta[field] == info[field] for field in ("mlp","hyp","raw","y","normalization")), name)
    result = []
    for head in ("locked", "default"):
        row = dict(dataset=name, head=head, mlp_config=config if head == "locked" else 0,
                   k=k, test_n=len(test), full_pct=None, oracle_pct=None, direct_ce_pct=None,
                   flow_pct=None, flex_pct=None, flow_minus_ce_pp=None, flow_minus_flex_pp=None,
                   flow_minus_full_pp=None, flow_step=steps["flow"], ce_step=steps.get("direct_ce"),
                   flow_noise=None, ce_noise=None, flex_noise=None, flow_C=flow["C"],
                   common_flow_ce=len(set(masks["flow"]) & set(masks["direct_ce"])) if name in DIRECT else None,
                   common_flow_flex=len(set(masks["flow"]) & set(masks["flex"])))
        flow_right = (predictions["flow"] if head == "locked" else default["flow"]) == test
        for arm, mask in masks.items():
            check(sorted(default[arm+"_cols"]) == sorted(mask), name)
            pred = predictions[arm] if head == "locked" else default[arm]
            score = accuracy(pred, test)
            ref = published[name,head,arm]
            noise = sum(i >= k for i in mask)
            check((int(ref["mlp_config"]), int(ref["noise"]), int(ref["k"]), int(ref["n"])) ==
                  (row["mlp_config"], noise, k, len(test)), name)
            check(abs(score-float(ref["accuracy"])) < 1e-12 and
                  int((flow_right & (pred != test)).sum()) == int(ref["flow_only_correct"]) and
                  int((~flow_right & (pred == test)).sum()) == int(ref["comparison_only_correct"]), name)
            row[arm+"_pct"] = 100*score
            if arm != "oracle":
                row[arm.replace("direct_ce","ce")+"_noise"] = noise
        row["full_pct"] = (meta["accuracy"]*100 if head == "default"
                           else matched_full(git,name,train,test,config))
        if row["full_pct"] is not None:
            row["flow_minus_full_pp"] = row["flow_pct"]-row["full_pct"]
        if name in DIRECT:
            row["flow_minus_ce_pp"] = row["flow_pct"]-row["direct_ce_pct"]
        row["flow_minus_flex_pp"] = row["flow_pct"]-row["flex_pct"]
        result.append(row)
    adj = auto_search(git,name,train,k,val,test,fixed["flow"],config,auto[name])
    version = dict(dataset=name, version=source["package"], **info["rows"], classes=info["classes"],
                   k=k, normalization=info["normalization"], raw_sha256=source["raw"],
                   labels_sha256=source["labels"], train_expanded_sha256=train,
                   **{part+"_sha256":digest(split[part]) for part in PARTS})
    columns = [dict(dataset=name, method=arm, k=k, selected_step=steps[arm],
                    original=sum(c < k for c in mask), columns=" ".join(map(str,mask)))
               for arm,mask in masks.items()]
    return version, result, adj, columns


def verify_raw(name, source, split, rtdl, local):
    """Read one task at a time. Check raw identity, split order and 50% noise draw."""
    folder = rtdl/name
    files = source["files"]
    missing = [f for f in files if not (folder/f).is_file()]
    status = dict(source_files_expected=len(files), files_missing=",".join(missing),
                  raw_status="absent", x_match=None, y_match=None, split_match=None,
                  expanded_match=None, local_source_match=None, label_mismatches=None, class_counts_match=None)
    for path, expected in files.items():
        if (folder/path).is_file():
            check(sha((folder/path).read_bytes()) == expected, folder/path)
    if not missing:
        prefix = "N" if source["package"] == "RTDL 2021" else "X_num"
        def parts(key):
            return np.concatenate([np.load(folder/f"{key}_{p}.npy", allow_pickle=False) for p in PARTS])
        x, y = parts(prefix), parts("y")
        status["raw_status"] = "RTDL"
    elif name == "covtype":
        import pandas as pd
        paths = [DATA/f"{p}.csv" for p in PARTS]
        check({f.name:hashlib.sha1(f.read_bytes()).hexdigest() for f in paths} == local["source_sha1"],
              "Covertype CSV digest")
        x = np.empty((len(split["labels"]), 54), dtype=np.float32)
        y = np.empty(len(x), dtype=np.float32)
        i = 0
        for path in paths:
            for batch in pd.read_csv(path, dtype=np.float32, chunksize=8192):
                y[i:i+len(batch)] = batch.pop("target")
                x[i:i+len(batch)] = batch.to_numpy()
                i += len(batch)
        check(i == len(x), "Covertype CSV length")
        status["raw_status"] = "CSV"
        status["local_source_match"] = True
    else:
        return status
    labels = np.unique(y.ravel(), return_inverse=True)[1].astype(np.int64)
    indices = split_indices(labels)
    status.update(x_match=digest(x) == source["raw"], y_match=np.array_equal(labels, split["labels"]),
                  split_match=all(np.array_equal(indices[p], split[p]) for p in PARTS))
    status.update(label_mismatches=int((labels != split["labels"]).sum()),
                  class_counts_match=np.array_equal(np.bincount(labels), np.bincount(split["labels"])))
    rng = np.random.RandomState(0)
    noise = rng.randn(*x.shape)
    h = hashlib.sha256()
    train = indices["train"]
    for start in range(0,len(train),4096):
        rows = train[start:start+4096]
        h.update(np.column_stack((x[rows],noise[rows])).view(np.uint8))
    status["expanded_match"] = h.hexdigest() == source["inputs"]["random_feats-50"]
    if not missing:
        check(all(status[k] for k in ("x_match","y_match","split_match","expanded_match")), name)
    if name == "covtype" and status["raw_status"] == "CSV":
        h = hashlib.sha256()
        for p in sorted(indices):
            a = indices[p]
            h.update(repr((p, a.shape, a.dtype.str)).encode("ascii"))
            h.update(a.view(np.uint8))
        check(h.hexdigest() == local["split_sha256"], "Local CSV split")
        # Same float32 casts and train-only standardization as load_case, in bounded blocks.
        matrix = np.column_stack((x, noise.astype(np.float32)))
        del x, noise
        center, scale = matrix[train].mean(0), matrix[train].std(0)
        scale = np.where(scale > 1e-6,scale,1.)
        for p, idx in indices.items():
            for kind, a in (("y",labels[idx]),("x",matrix[idx])):
                h = hashlib.sha256()
                h.update(repr((a.shape,a.dtype.str)).encode("ascii"))
                for i in range(0,len(a),8192):
                    batch = a[i:i+8192]
                    if kind == "x":
                        batch = (batch-center)/scale
                    h.update(np.ascontiguousarray(batch).view(np.uint8))
                check(h.hexdigest() == local["array_sha256"][kind][p], (p,kind))
    return status


def current():
    """Compare fixed, matched refits only. No new model fitting or selection."""
    data, summary, choices = [], [], []
    outer = duration.WIDE
    manifest = (outer/"manifest.json").read_bytes()
    m = json.loads(manifest)
    check((m["seeds"],m["epochs"],m["hidden"],m["batch"]) ==
          ([1,2,3],[5,20,40],[384,256,128],512), "Different MLP budget")
    cases = sorted(duration.OLD.glob("covtype-*"))
    check({p.name for p in cases} == {f"covtype-{family}_feats-{f}" for family in
          ("random","secondorder") for f in (50,75)}, "Covertype expansion coverage")
    for condition in cases:
        case = condition.name
        protocol = record(outer/case/"protocol.json")
        spec = record(condition/"contract.json")
        meta = spec["metadata"]
        check((spec["classes"],spec["budget"],spec["model_seed"],spec["head_seed"]) == (7,54,0,177), case)
        check(protocol["meta"] == {k:v for k,v in meta.items() if k != "array_sha256"}, case)
        rng, masks, penalties = {}, {}, {}
        for arm in ("all","lassonet","flex","rf","xgb","univariate"):
            path = MATRIX/case/(arm+".json")
            source = record(path)
            check(source["status"] == "ok" and all(source.get(k)==v for k,v in protocol["meta"].items()), path)
            mask = protocol["masks"][arm]
            cols = sorted(source["columns"])
            check(cols == mask["columns"] and mask["source_sha256"] == sha(path.read_bytes()), path)
            sel = source["selector"]
            if arm == "all":
                check(cols == list(range(meta["expanded_width"])), path)
            else:
                scores = np.asarray(sel["scores"])
                check(len(scores)==meta["expanded_width"] and np.isfinite(scores).all(), path)
                check(sorted(np.argsort(-scores,kind="stable")[:54]) == cols, path)
            if arm in ("lassonet", "flex"):
                key = "validation" if arm == "lassonet" else "validation_bce"
                candidates = sel["path"][1:]
                check(len(candidates)==3 and sel["path"][0]["penalty"] == 0, path)
                check(min(candidates,key=lambda x:x[key])["penalty"] == sel["selected_lambda"], path)
                penalties[arm] = sel["selected_lambda"]
            masks[arm] = cols
        for tag, arm in zip(("ce","continuous","discrete"), duration.ARMS, strict=True):
            entry = duration.check_record(Path(".shared/artifacts/flow-steps-20261226")/case, arm, 3000)
            pt = entry["points"]["6000"]
            masks[tag] = sorted(duration.ranked(pt)[:54])
            check(masks[tag] == pt["columns"], case)
            penalties[tag] = entry["selected_c"]
        for tag, cols in masks.items():
            choices.append(dict(case=case,method=tag,budget=len(cols),original=sum(c < 54 for c in cols),
                                common_with_ce=len(set(cols) & set(masks["ce"])),
                                chosen_penalty=penalties.get(tag),columns=" ".join(map(str,cols))))
        aliases = {}
        for seed in (1,2,3):
            row = dict(case=case,seed=seed)
            for tag, cols in masks.items():
                base = tag in protocol["masks"]
                if base:
                    file = outer/case/f"{tag}-seed{seed}.json"
                    item = record(file)
                    contract = item["contract"]
                    check(item["method"] == tag and contract["manifest_sha256"] == sha(manifest)
                          and contract["source_sha256"] == protocol["masks"][tag]["source_sha256"], file)
                else:
                    arm = duration.ARMS[("ce","continuous","discrete").index(tag)]
                    file = condition/"downstream"/f"{arm}-seed{seed}.json"
                row[tag] = duration.read_score(file,meta,cols,rng,base)
                check(aliases.setdefault((seed,tuple(cols)),row[tag]) == row[tag], file)
            data.append(row)
    check(len(data) == 12, "Covertype incomplete")
    for case in sorted({r["case"] for r in data}) + ["macro"]:
        subset = [r for r in data if case in ("macro",r["case"])]
        avg = {k:mean(r[k] for r in subset) for k in list(data[0])[2:]}
        summary.append(dict(case=case, **avg))
    return data, summary, choices


def paired_effects(history):
    for head in ("default","locked"):
        for metric in ("full","direct_ce","flex","oracle"):
            paired = [r for r in history if r["head"] == head and r[metric+"_pct"] is not None]
            delta = [r["flow_pct"]-r[metric+"_pct"] for r in paired]
            yield dict(head=head, comparator=metric, n=len(paired),
                       tasks=" ".join(r["dataset"] for r in paired),
                       flow_pct=mean(r["flow_pct"] for r in paired),
                       comparator_pct=mean(r[metric+"_pct"] for r in paired),
                       difference_pp=mean(delta), wins=sum(v>0 for v in delta),
                       ties=delta.count(0), losses=sum(v<0 for v in delta))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--rtdl-root",type=Path,default=Path(".tmp/neurips23-data"))
    args = cli.parse_args()
    # The Windows host requires the project's torch runtime to load before NumPy.
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    torch.set_num_threads(1)
    global np
    import numpy as np
    versions, historical_rows, searches, legacy_masks = [], [], [], []
    with Snapshot() as git:
        sources = git.data("inputs")
        ref = {(r["dataset"],r["head"],r["arm"]):r for r in git.table("p0/matched-selectors/selector-comparison")}
        compare = {r["dataset"]:r for r in git.table("p0/auto-admm/comparison")}
        check(len(ref)==50 and set(compare)==set(SETS), "Published coverage")
        meta = record(duration.OLD/"covtype-random_feats-50/contract.json")["metadata"]
        for ds in SETS:
            v, rows, adj, selected = historical(git,ds,sources[ds],ref,compare)
            split = git.arrays(f"neurips23/{ds}/split")
            status = verify_raw(ds,sources[ds],split,args.rtdl_root,meta)
            versions.append(dict(**v,**status))
            historical_rows.extend(rows)
            legacy_masks.extend(selected)
            searches.append(adj)
    local, means, choices = current()
    args.output.mkdir(exist_ok=True,parents=True)
    for filename, rows in (("datasets", versions),("historical", historical_rows),("auto",searches),
                           ("historical-columns",legacy_masks),
                           ("historical-pairs",list(paired_effects(historical_rows))),
                           ("covertype",local),("means",means),("columns",choices)):
        duration.dump(args.output/(filename+".csv"), rows)
    receipt = dict(commit=REV,sha256=git.hashes,expected_rtdl=sources,reference_conditions=len(ref),
                   code_sha256=sha(Path(__file__).read_bytes()),local_csv_reference=meta,
                   local_cases=len(means)-1,local_downstream_evaluations=len(local)*(len(local[0])-2),
                   new_training=0)
    (args.output/"audit.json").write_text(json.dumps(receipt, indent=2)+"\n",encoding="utf8")
    print(f"Verified {len(git.hashes)} fixed files, {len(ref)} historical scores plus 7 all-column controls, "
          f"{len(searches)} historical C comparisons, {len(local)} Covertype pairs with {len(choices)//4} arms.")


if __name__=="__main__":
    main()
