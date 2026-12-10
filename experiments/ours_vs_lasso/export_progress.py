"""Export lightweight research progress without moving or modifying frozen runs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(source_root, output):
    source_root=Path(source_root).resolve(); output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    evidence=output/"evidence"; records=[]; copied={}
    def copy(path):
        name=path.relative_to(source_root).as_posix()
        target=evidence/name
        if path.stat().st_size>20*1024*1024:
            raise ValueError(f"Oversized lightweight artifact: {name}")
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        digest=sha(path)
        if sha(target)!=digest:
            raise ValueError(f"Copy differs: {name}")
        copied[name]=dict(sha256=digest,bytes=path.stat().st_size)
    for study in sorted((source_root/"results/studies").iterdir()):
        if not study.is_dir() or not re.search(r"_2026(?:10|11)\d{2}",study.name):
            continue
        status_path=study/"run_status.json"
        if not status_path.exists():
            continue
        status=json.loads(status_path.read_text(encoding="utf-8"))
        # Running evidence is published only as a status/protocol, never as a completed report.
        if status.get("status") in ("running","prepared"):
            copy(status_path)
            if (study/"freeze.json").exists(): copy(study/"freeze.json")
            records.append(dict(study=study.name,status=status["status"],complete_report=False,
                report=f"evidence/results/studies/{study.name}/run_status.json"))
            continue
        selected={"SUMMARY.md","summary.json","completion.json","freeze.json","run_status.json",
                  "budget_supervisor.json","stage_decision.json"}
        for path in sorted(study.iterdir()):
            if path.is_file() and (path.name in selected or path.suffix==".csv"):
                copy(path)
        for directory in ("figures","plots"):
            for path in sorted((study/directory).glob("*")):
                if path.is_file() and path.suffix in (".png",".pdf",".svg"):
                    copy(path)
        cfg=study/"study.json"
        if cfg.exists():
            raw=json.loads(cfg.read_text(encoding="utf-8"))
            # Runtime installation paths are machine-local; retain scientific settings.
            public={k:v for k,v in raw.items() if k not in ("runtime","timing","source_root","parent_root")}
            target=evidence/study.relative_to(source_root)/"configuration.json"
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(json.dumps(dict(source_sha256=sha(cfg),configuration=public),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        records.append(dict(study=study.name,status=status.get("status"),complete_report=(study/"SUMMARY.md").exists(),
            completed_jobs=status.get("completed_jobs"),total_jobs=status.get("total_jobs"),
            freeze_sha256=sha(study/"freeze.json") if (study/"freeze.json").exists() else None,
            report=f"evidence/results/studies/{study.name}/SUMMARY.md" if (study/"SUMMARY.md").exists() else
                   f"evidence/results/studies/{study.name}/run_status.json"))
    for path in sorted((source_root/"docs/plans").glob("*.md")):
        copy(path)
    for directory in ("src/deep_regularization","experiments/deep_regularization"):
        for path in sorted((source_root/directory).rglob("*.py")):
            copy(path)
    for name in ("tests/study/test_candidate4.py", "tests/study/test_candidate4_stability.py"):
        copy(source_root/name)
    for name in ("pyproject.toml","environments/deep_regularization/README.md"):
        copy(source_root/name)
    for name in ("LASSONET_VS_RATIONORM_20261121.html","EXPLORATORY_MODIFICATIONS_20261127.html"):
        path=source_root/"docs/reports"/name
        if path.exists(): copy(path)
    for folder in sorted((source_root/"results/analyses").iterdir()):
        if not folder.is_dir() or not re.search(r"_2026(?:10|11)\d{2}",folder.name):
            continue
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix in (".md",".json",".csv",".png",".pdf",".py") and path.stat().st_size<5*1024*1024:
                copy(path)
    (output/"study-index.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    lines=["# 已完成与停止的实验记录", "", "本表同步已有研究进展，不重新训练、不将停止记录改成完成。",
        "父研究与接续研究分别保留；各轮新训练/复用数以各自报告为准，不能把表行相加当作独立样本数。", "",
        "| 研究 | 实际状态 | 证据 |", "|---|---|---|"]
    for record in records:
        link=f"[报告或状态]({record['report']})" if "report" in record else "正在执行，结果尚未发布"
        lines.append(f"| {record['study']} | {record['status']} | {link} |")
    lines += ["", "源码、计划与轻量摘要保留在 evidence 的原相对目录。大检查点、逐步状态和完整轨迹留本地。",
        "本次复制核对文件哈希；不会把便携副本的哈希检查说成重新完成了每轮全部模型回放。",
        "冻结报告原文保留，一些链接指向仅在完整本地研究目录存在的证据；当前解释见本目录首页。"]
    (output/"HISTORY.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    manifest=dict(schema=1,kind="lightweight research evidence; not full training archive",studies=len(records),
        source_copies=copied,files={p.relative_to(output).as_posix():sha(p) for p in sorted(evidence.rglob("*")) if p.is_file()})
    (output/"export-manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return dict(studies=len(records),files=len(manifest["files"]),bytes=sum(p.stat().st_size for p in evidence.rglob("*") if p.is_file()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();print(json.dumps(export(args.source_root,args.output),indent=2))


if __name__=="__main__":
    main()
