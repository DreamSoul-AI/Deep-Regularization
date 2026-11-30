"""Two-fit, no-momentum ADMM-L1 follow-up with four preserved controls."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

SOURCE_ROOT = Path(__file__).resolve().parents[2]
for path in (SOURCE_ROOT, SOURCE_ROOT / "src", SOURCE_ROOT / "vendor"):
    sys.path.insert(0, str(path))
import numpy as np
import torch
from experiments.deep_regularization import candidate4_study as base
from experiments.deep_regularization import candidate4_stable_worker as worker
from experiments.deep_regularization import budget_supervisor as budget
from experiments.deep_regularization.round2_study import stop_owned_child
from deep_regularization.runner import write_json

common, read, inventory = base.common, base.read, base.inventory
STUDY_ID = "candidate4_stability_20261130_v1"
PROTOCOL = "docs/plans/PLAN_20261130_CANDIDATE4_STABILITY_V1.md"
PARENT_FREEZE = "4c31716428514880d7ebce84758657f1224fd0e8611ab0b29b38526597ed9141"


def jobs():
    return [dict(j, study_id=STUDY_ID, protocol_ref=PROTOCOL,
                 arm="admm_l1_no_momentum", job_id=f"xor512_i{j['instance']}_admm_l1_no_momentum",
                 regularized_momentum=0.) for j in base.jobs() if j["arm"] == "admm_l1"]


def stability_matrix(momentum=.0, q=1/3):
    return np.asarray([[1-q, momentum, -q], [-q, momentum, -q], [1-q, momentum, 1-q]])


def numerical_hashes():
    paths = [Path(worker.__file__), Path(__file__), Path(base.__file__), Path(worker.old.__file__),
             SOURCE_ROOT / "experiments/deep_regularization/lassonet_zero_norm.py"]
    paths += list((SOURCE_ROOT / "src/deep_regularization").rglob("*.py"))
    return {p.relative_to(SOURCE_ROOT).as_posix(): common.sha(p) for p in paths}


def prepare(root, verification, timing):
    if root.exists():
        raise FileExistsError("Never overwrite a study")
    checked, proofs = common.validate_verification(verification, "local")
    measured = read(timing)
    if measured["status"] != "passed" or measured["source_hashes"] != numerical_hashes():
        raise ValueError("Timing identity differs")
    if measured["maximum_seconds_with_reserve"] > 6900:
        raise ValueError("Timing exceeds budget")
    parent = SOURCE_ROOT / "results/studies/candidate4_20261129_v1"
    base.verify(parent, PARENT_FREEZE)
    completed = read(parent / "completion.json")
    for name, digest in completed["files"].items():
        if common.sha(parent / name) != digest:
            raise ValueError(f"Parent output differs: {name}")
    before = inventory(parent)
    root.mkdir(parents=True)
    for name in ("inputs", "source_snapshot", "jobs", "accepted", "logs", "preflight", "figures"):
        (root / name).mkdir()
    for j in jobs():
        shutil.copy2(parent / "inputs" / j["input"], root / "inputs" / j["input"])
    for path in (Path(verification), Path(timing), *proofs.values()):
        shutil.copy2(path, root / "preflight" / path.name)
    sources = list((SOURCE_ROOT / "src/deep_regularization").rglob("*.py"))
    sources += list((SOURCE_ROOT / "experiments/deep_regularization").glob("*.py"))
    sources += [SOURCE_ROOT / PROTOCOL, SOURCE_ROOT / "pyproject.toml",
                SOURCE_ROOT / "tests/study/test_candidate4_stability.py"]
    for source in sources:
        name = source.relative_to(SOURCE_ROOT).as_posix()
        expected = checked["test_hashes"] if name.startswith("tests/") else checked["source_hashes"]
        if source.suffix == ".py" and expected.get(name) != common.sha(source):
            raise ValueError(f"Unverified source: {name}")
        target = root / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    import lassonet
    package = Path(lassonet.__file__).parent
    for source in package.rglob("*.py"):
        target = root / "source_snapshot/vendor/lassonet" / source.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for item in importlib.metadata.distribution("lassonet").files or []:
        if item.name.upper().startswith(("LICENSE", "COPYING")):
            shutil.copy2(importlib.metadata.distribution("lassonet").locate_file(item),
                         root / "source_snapshot/vendor/lassonet" / item.name)
    write_json(root / "parent_inventory.json", dict(root=str(parent), files=before))
    controls = read(parent / "summary.json")["rows"]
    write_json(root / "controls.json", controls)
    write_json(root / "study.json", dict(study_id=STUDY_ID, jobs=jobs(), runtime=common.runtime_identity(),
        budget_seconds=7200, work_seconds=6900, new_fits=2, reused_outcomes=4, timing=measured,
        authorization="November30 user explicitly requested stability repair and a new ADMM-L1 comparison",
        change="Regularized primal SGD momentum .9 to 0 only; dense prefix and all other numerical choices fixed"))
    write_json(root / "freeze.json", dict(files=inventory(root)))
    freeze = common.sha(root / "freeze.json")
    write_json(root / "run_status.json", dict(status="prepared", freeze_sha256=freeze, completed_jobs=0,
               total_jobs=2, reused_controls=4, automatic_retry=False))
    if inventory(parent) != before:
        raise ValueError("Parent changed during prepare")
    return dict(freeze_sha256=freeze, frozen_files=len(read(root / "freeze.json")["files"]), parent_files=len(before))


def verify(root, freeze):
    if common.sha(root / "freeze.json") != freeze:
        raise ValueError("Freeze changed")
    for name, digest in read(root / "freeze.json")["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or common.sha(path) != digest:
            raise ValueError(f"Frozen file changed: {name}")
    parent = read(root / "parent_inventory.json")
    if inventory(Path(parent["root"])) != parent["files"]:
        raise ValueError("Parent evidence changed")
    p = read(root / "study.json")
    if p["jobs"] != jobs() or p["new_fits"] != 2 or p["reused_outcomes"] != 4 or p["budget_seconds"] != 7200:
        raise ValueError("Frozen design changed")
    return p


def validate_job(root, job):
    folder = root / "jobs" / job["job_id"]
    for name, digest in read(folder / "completion.json")["files"].items():
        if common.sha(folder / name) != digest:
            raise ValueError(f"Output changed: {name}")
    result = read(folder / "result.json")
    if worker.audit_run(folder, job, root / "inputs" / job["input"], True) != result["audit"]:
        raise ValueError("Independent update audit differs")
    parent = Path(read(root / "parent_inventory.json")["root"])
    for arm in ("native", "admm_l1"):
        control = parent / "jobs" / f"xor512_i{job['instance']}_{arm}"
        for name in ("initial.pt", "warm_start.pt"):
            a = torch.load(folder / name, map_location="cpu", weights_only=False)
            b = torch.load(control / name, map_location="cpu", weights_only=False)
            base.assert_tree_equal(a, b)
        if read(folder / "batch_orders.json") != read(control / "batch_orders.json"):
            raise ValueError("Pairing differs")
    return result


def report(root, rows):
    controls = read(root / "controls.json")
    all_rows = controls + rows
    names = {"native": "原生 LassoNet（复用）", "admm_l1": "原 ADMM-L1（复用）",
             "admm_l1_no_momentum": "修复 ADMM-L1（新训练）"}
    residuals = []
    parent = Path(read(root / "parent_inventory.json")["root"])
    for r in all_rows:
        folder = (root if r["arm"] == "admm_l1_no_momentum" else parent) / "jobs" / r["job_id"]
        b = float(np.linalg.norm(np.load(folder / "actual_norms.npy")[-1]))
        z = float(np.linalg.norm(np.load(folder / "selector_norms.npy")[-1]))
        residuals.append(dict(job_id=r["job_id"], b_norm=b, z_norm=z,
            relative_bz=r["final_diagnostics"]["primal_bz"] / max(b, z, 1e-30)))
    contrasts = []
    for r in rows:
        c = next(c for c in controls if c["arm"] == "admm_l1" and c["instance"] == r["instance"])
        a, b = r["evaluation"], c["evaluation"]
        contrasts.append(dict(instance=r["instance"], lower=a["recall_at_k_lower"]-b["recall_at_k_upper"],
                             upper=a["recall_at_k_upper"]-b["recall_at_k_lower"]))
    write_json(root / "summary.json", dict(status="complete", new_trainings=2, reused_controls=4,
        rows=all_rows, residuals=residuals, contrasts=contrasts, pqi_started=False))
    cell = lambda e: f"{e['recall_at_k_lower']:.0%}–{e['recall_at_k_upper']:.0%}"
    lines = ["# ADMM-L1 稳定性修复对照｜2026年11月30日", "", "## 一、主要结果", "",
        "完成两次新的 ADMM-L1 训练，复用四次已核验对照。主指标为 Recall@2，范围表示精确同分的上下界。", "",
        "| 方法 | 输入 1 | 输入 2 |", "|---|---:|---:|"]
    for arm, name in names.items():
        values = [cell(next(r for r in all_rows if r["arm"] == arm and r["instance"] == i)["evaluation"]) for i in (1,2)]
        lines.append(f"| {name} | {values[0]} | {values[1]} |")
    lines += ["", "原生按实际 B 首次删除排序，ADMM 按副本 Z 首次删除排序；不能混同为实际模型删除。",
        "同分范围不是统计置信区间；固定并列顺序得到的单点值不能覆盖范围。", "",
        "## 二、这轮只改了什么", "", "稀疏阶段的 SGD 动量从 0.9 改为 0；保留稠密 Adam 预训练、",
        "网络、数据、初始化、批次顺序、学习率、rho、lambda 路径和每次 24,000 次更新。",
        "三组副本/对偶更新和 hierarchy 投影未改。两次新训练均从头开始，旧记录完整保留。", "",
        "解析依据：固定正 lambda 的标量零近端分支，在平坦任务损失、W=0、P=B 条件下，",
        "原动量配置的谱半径为1.215389；去掉动量为sqrt(2/3)=0.816497。",
        "局部回归检查消除了该分支的扰动放大，但这不是神经网络全局收敛证明。", "",
        "## 三、一致性诊断（不替代特征恢复率）", "",
        "| 方法/输入 | B-Z 绝对差距 | 相对差距 | 未删除特征数 | 最终 Z 非零列 |",
        "|---|---:|---:|---:|---:|"]
    for r, d in zip(all_rows, residuals):
        if r["arm"] != "native":
            lines.append(f"| {names[r['arm']]} / {r['instance']} | {r['final_diagnostics']['primal_bz']:.6g} | {d['relative_bz']:.2%} | {r['censored_features']} | {r['final_diagnostics']['z_nonzero']} |")
    lines += ["", "相对差距为 B-Z 范数除以 B、Z 范数中的较大值；低残差不自动代表找对特征。", "",
        "## 四、范围和结论边界", "", "只使用此前已观察的两个 XOR512 输入，每个一个配对训练种子。",
        "没有选择新超参数或评价时点，没有独立数据确认，也没有启动 PQI 或下游再训练。",
        "旧 ADMM 对照含有排名并列，其配对差值也必须保留区间。数值稳定与 Top-K 成功分别判断。", "",
        "![特征恢复与一致性](figures/comparison.png)"]
    (root / "SUMMARY.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for i, offset, color in ((1,-.12,"#2069aa"),(2,.12,"#df6b38")):
        for k, arm in enumerate(names):
            r = next(r for r in all_rows if r["arm"]==arm and r["instance"]==i)
            e=r["evaluation"]
            axes[0].plot([k+offset]*2,[e["recall_at_k_lower"],e["recall_at_k_upper"]],c=color,lw=4)
            axes[0].scatter(k+offset,e["recall_at_k"],c=color,label=f"Input {i}" if k==0 else None)
        for arm, style in (("admm_l1","--"),("admm_l1_no_momentum","-")):
            r = next(r for r in all_rows if r["arm"]==arm and r["instance"]==i)
            folder=(parent if arm=="admm_l1" else root)/"jobs"/r["job_id"]
            d=read(folder/"diagnostics.json")
            y=np.asarray([x["primal_bz"] for x in d])
            axes[1].semilogy(np.arange(len(y)),np.where(y>0,y,np.nan),style,c=color,lw=.8,
                label=f"Input {i} {'old' if arm=='admm_l1' else 'fixed'}")
    axes[0].set_xticks(range(3),["Native (saved)","ADMM old (saved)","ADMM no momentum"])
    axes[0].tick_params(axis="x",labelsize=8)
    axes[0].set(ylim=(-.06,1.06),ylabel="Recall@2",title="Primary exact-score tie bounds")
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Update",ylabel="||B-Z||F",title="Consensus diagnostic")
    axes[1].legend(fontsize=8)
    fig.text(.5,.012,"Two new fits, four saved controls. Native B and ADMM Z readouts differ. Log axes omit exact zeros.",ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1))
    for ext in ("png","pdf"):
        fig.savefig(root/"figures"/f"comparison.{ext}",dpi=180)
    plt.close(fig)


def run(root, freeze):
    entry=Path(__file__).resolve()
    if not entry.is_relative_to(root/"source_snapshot"):
        raise RuntimeError("Frozen entry required")
    if not budget.is_coordinator(root,freeze):
        verify(root,freeze)
        return budget.launch_entrypoint(root,freeze,entry,7200)
    p=verify(root,freeze)
    if read(root/"run_status.json")["status"]!="prepared" or list((root/"jobs").iterdir()):
        raise RuntimeError("No retry/resume")
    start=float(os.environ[budget.START]); deadline=start+6900
    state=dict(status="running",controller_pid=os.getpid(),started_wall=start,work_deadline_wall=deadline,
               total_jobs=2,completed_jobs=0,reused_controls=4,freeze_sha256=freeze)
    rows=[]; child=None
    lock=root/"controller.lock"
    with lock.open("x") as f:
        json.dump(dict(pid=os.getpid()),f)
    try:
        for j in p["jobs"]:
            state.update(current_job=j["job_id"],updated_utc=common.utc())
            command=[sys.executable,"-B",str(entry),"worker","--root",str(root),"--job",j["job_id"],"--deadline",str(deadline)]
            with (root/"logs"/f"{j['job_id']}.log").open("x",encoding="utf-8") as log:
                child=subprocess.Popen(command,cwd=root/"source_snapshot",env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"},stdout=log,stderr=subprocess.STDOUT)
                state["worker_pid"]=child.pid; write_json(root/"run_status.json",state)
                code=child.wait(timeout=max(1,deadline-time.time()))
            child=None
            if code:
                raise RuntimeError(f"Worker failed: {j['job_id']}; no retry")
            row=validate_job(root,j); rows.append(row)
            write_json(root/"accepted"/f"{j['job_id']}.json",row)
            state.update(completed_jobs=len(rows),worker_pid=None); write_json(root/"run_status.json",state)
        report(root,rows); verify(root,freeze)
        state.update(status="complete",elapsed_seconds=time.time()-start)
        write_json(root/"run_status.json",state)
        outputs={p.relative_to(root).as_posix():common.sha(p) for p in root.rglob("*") if p.is_file()
                 and p.relative_to(root).parts[0] in ("jobs","accepted","figures") and p.name!="run_status.json"}
        for name in ("summary.json","SUMMARY.md"):
            outputs[name]=common.sha(root/name)
        write_json(root/"completion.json",dict(status="complete",accepted_jobs=2,reused_controls=4,files=outputs,freeze_sha256=freeze))
    except BaseException as error:
        stop_owned_child(child)
        state.update(status="stopped_failure",error=str(error),completed_jobs=len(rows),worker_pid=None,automatic_retry=False)
        write_json(root/"run_status.json",state)
        (root/"controller_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
    finally:
        lock.unlink(missing_ok=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("command",choices=("prepare","run","worker","verify"))
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--verification",type=Path); ap.add_argument("--timing",type=Path)
    ap.add_argument("--freeze"); ap.add_argument("--job"); ap.add_argument("--deadline",type=float)
    args=ap.parse_args(); root=args.root.resolve()
    if args.command=="prepare":
        print(json.dumps(prepare(root,args.verification,args.timing),indent=2))
    elif args.command=="run":
        run(root,args.freeze)
    elif args.command=="worker":
        j=next(j for j in read(root/"study.json")["jobs"] if j["job_id"]==args.job)
        worker.run_job(root/"inputs"/j["input"],root/"jobs"/j["job_id"],j,args.deadline)
    else:
        p=verify(root,args.freeze); completed=read(root/"completion.json")
        for name,digest in completed["files"].items():
            if common.sha(root/name)!=digest:
                raise ValueError(f"Output changed: {name}")
        rows=[validate_job(root,j) for j in p["jobs"]]
        if read(root/"summary.json")["rows"]!=read(root/"controls.json")+rows:
            raise ValueError("Summary differs")
        print(json.dumps(dict(status="verified",accepted_jobs=len(rows),reused_controls=4,output_hashes=len(completed["files"])),indent=2))


if __name__=="__main__":
    main()
