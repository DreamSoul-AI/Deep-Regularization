"""Reuse completed, paired baselines without launching duplicate experiments."""
import argparse
import hashlib
import json
import math
from pathlib import Path

TASKS = ("xor", "ring", "ring+xor", "ring+xor+sum")
REGISTRY = {
    "lassoflexnet_reimpl_sequential_feasible": {
        "label": "LassoFlexNet local numerical/binary reimplementation",
        "author_code": False,
        "model_source": "src/lassoflexnet.py",
        "training_source": "experiments/ranking_lassoflexnet.py",
        "ranking": "absolute skip coefficient at the best positive-lambda validation checkpoint",
        "official_repository": "https://github.com/BorealisAI/lassoflexnet",
        "official_source_status": "README says code coming soon; checked 2026-11-30",
        "mode": "sequential_feasible",
    },
    "lassonet": {"label": "LassoNet native path (saved cohort)", "author_code": True,
                 "ranking": "native feature importance along the original path"},
    "rf": {"label": "Random Forest (saved cohort)", "author_code": True,
           "ranking": "saved native feature importance"},
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reuse_completed(repo_root, method="lassoflexnet_reimpl_sequential_feasible"):
    """Load only the old seed-0, p512, four-task/six-fold cohort; verify scores."""
    if method not in REGISTRY:
        raise ValueError(f"Unregistered baseline: {method}")
    root=Path(repo_root)
    source=root/"docs/ranking-dashboard/512/verified_results.jsonl"
    case_path=root/"docs/ranking-dashboard/512/cases.json"
    summary_path=root/"docs/ranking-dashboard/512/summary.json"
    cases=json.loads(case_path.read_text(encoding="utf-8"))
    expected_summary=json.loads(summary_path.read_text(encoding="utf-8"))[method]
    rows=[json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows=[r for r in rows if r.get("method")==method]
    expected={(task,fold) for task in TASKS for fold in range(6)}
    keys=[(r["task"],r["fold"]) for r in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=expected:
        raise ValueError("Completed unique four-task/six-fold evidence required; no partial macro")
    hashed_rows=0
    for row in rows:
        case=cases[f"{row['task']}-fold{row['fold']}"]
        scores=row["scores"]; support=set(case["support"]); k=len(support)
        if (row["status"]!="ok" or row.get("dimensions",512)!=512 or case["dimensions"]!=512
                or len(scores)!=512
                or not all(math.isfinite(s) for s in scores)):
            raise ValueError("Saved case, shape or score identity differs")
        if "data_sha256" in row:
            if row["data_sha256"]!=case["sha256"]:
                raise ValueError("Saved record data hash differs")
            hashed_rows+=1
        elif method=="lassoflexnet_reimpl_sequential_feasible":
            raise ValueError("Local LassoFlexNet requires each saved record's data hash")
        if not support or any(not isinstance(j,int) or not 0<=j<512 for j in support):
            raise ValueError("Invalid saved support metadata")
        order=sorted(range(512),key=lambda j:-scores[j])[:k]
        recall=len(set(order)&support)/k
        if row["metrics"]["top_k"]!=order or abs(row["metrics"]["recall_at_k"]-recall)>1e-12:
            raise ValueError("Saved Top-K result differs from recorded scores")
    recalls={task:sum(r["metrics"]["recall_at_k"] for r in rows if r["task"]==task)/6 for task in TASKS}
    macro=sum(recalls.values())/4
    if (expected_summary["status"]!="complete" or expected_summary["completed"]!=24
            or abs(macro-expected_summary["macro_recall"])>1e-12
            or any(abs(v-expected_summary["tasks"][task]["recall_at_k"])>1e-12 for task,v in recalls.items())):
        raise ValueError("Saved aggregate differs")
    return dict(method=method,definition=REGISTRY[method],status="reused_verified_scores",
        cohort="maoge_seed0_p512_four_tasks_six_folds",new_trainings=0,reused_folds=24,
        matched_to_candidate4_inputs=False,task_recall=recalls,macro_recall=macro,
        identity_verification=dict(record_data_hashes_checked=hashed_rows,
            shared_case_manifest_only=len(rows)-hashed_rows,
            note="Older native records omit per-record hashes; their case association uses the existing cohort manifest"),
        source_hashes={str(p.relative_to(root)).replace("\\","/"):sha(p) for p in (source,case_path,summary_path)},
        implementation_hashes={name:sha(root/name) for key,name in REGISTRY[method].items()
            if key in ("model_source","training_source")},
        record_policy="Preserve archived evaluator and cohort; never relabel these as new matched candidate4 fits")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repository",type=Path,default=Path(__file__).resolve().parents[2])
    ap.add_argument("--method",choices=REGISTRY,default="lassoflexnet_reimpl_sequential_feasible")
    ap.add_argument("--list",action="store_true")
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    result=REGISTRY if args.list else reuse_completed(args.repository,args.method)
    content=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(content,encoding="utf-8")
    print(content)


if __name__=="__main__":
    main()
