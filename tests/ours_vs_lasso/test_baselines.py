import json
import pytest
from experiments.ours_vs_lasso.baselines import reuse_completed,TASKS,REGISTRY


def data(root):
    folder=root/"docs/ranking-dashboard/512"; folder.mkdir(parents=True)
    rows=[]; cases={}
    for task in TASKS:
        for fold in range(6):
            support=[fold,(fold+1)%512]; scores=[0.]*512
            for j in support: scores[j]=1.
            cases[f"{task}-fold{fold}"]=dict(support=support,dimensions=512,sha256=f"case-{task}-{fold}")
            rows.append(dict(method="lassonet",task=task,fold=fold,status="ok",dimensions=512,
                data_sha256=cases[f"{task}-fold{fold}"]["sha256"],scores=scores,
                metrics=dict(top_k=sorted(support),recall_at_k=1.)))
    (folder/"cases.json").write_text(json.dumps(cases))
    (folder/"summary.json").write_text(json.dumps(dict(lassonet=dict(status="complete",completed=24,macro_recall=1.,tasks={t:dict(recall_at_k=1.) for t in TASKS}))))
    return folder,rows


def write(folder,rows):
    (folder/"verified_results.jsonl").write_text("\n".join(map(json.dumps,rows)))


def test_reuse_does_not_train_or_claim_new_pairing(tmp_path):
    folder,rows=data(tmp_path); write(folder,rows)
    result=reuse_completed(tmp_path,"lassonet")
    assert result["new_trainings"]==0 and result["reused_folds"]==24
    assert not result["matched_to_candidate4_inputs"] and result["macro_recall"]==1
    assert REGISTRY["lassoflexnet_reimpl_sequential_feasible"]["author_code"] is False


@pytest.mark.parametrize("damage",["missing","duplicate","hash","score","nan","summary"])
def test_bad_saved_evidence_is_rejected(tmp_path,damage):
    folder,rows=data(tmp_path)
    if damage=="missing": rows.pop()
    if damage=="duplicate": rows.append(rows[0])
    if damage=="hash": rows[0]["data_sha256"]="wrong"
    if damage=="score": rows[0]["scores"][511]=2.
    if damage=="nan": rows[0]["scores"][0]=float("nan")
    if damage=="summary":
        path=folder/"summary.json"; v=json.loads(path.read_text()); v["lassonet"]["macro_recall"]=0.; path.write_text(json.dumps(v))
    write(folder,rows)
    with pytest.raises(ValueError): reuse_completed(tmp_path,"lassonet")


def test_legacy_native_rows_disclose_manifest_only_identity(tmp_path):
    folder,rows=data(tmp_path)
    for row in rows:
        del row["dimensions"]
        del row["data_sha256"]
    write(folder,rows)
    result=reuse_completed(tmp_path,"lassonet")
    assert result["identity_verification"]["record_data_hashes_checked"]==0
    assert result["identity_verification"]["shared_case_manifest_only"]==24


def test_local_flex_does_not_accept_missing_record_hash(tmp_path):
    folder,rows=data(tmp_path)
    method="lassoflexnet_reimpl_sequential_feasible"
    for row in rows:
        row["method"]=method
    del rows[0]["data_sha256"]
    path=folder/"summary.json"; summary=json.loads(path.read_text())
    path.write_text(json.dumps({method:summary["lassonet"]}))
    write(folder,rows)
    with pytest.raises(ValueError,match="requires each"):
        reuse_completed(tmp_path,method)
