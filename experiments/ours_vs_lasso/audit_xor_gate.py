"""Audit saved XOR512 gate evidence using only the Python standard library.

Reads JSON, source text and one retained Git object. Never imports model code,
loads checkpoints, evaluates a network, generates data or runs training.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
LEGACY_REVISION = "ef045264204382c8a0f9c66e3716819d5b6f209d"


def audit():
    inputs = {}

    def read(name, lines=False):
        raw = (ROOT / name).read_bytes()
        inputs[name] = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8")
        return [json.loads(line) for line in text.splitlines()] if lines else json.loads(text)

    cases = read("docs/ranking-dashboard/512/cases.json")
    old_cases = read("docs/ranking-dashboard/fixed-threshold-512/readout/cases.json")
    effective_cases = read("docs/记录 Records/研究记录 Research Record/20261128-effective-gate-512/cases.json")
    old_rows = read("docs/ranking-dashboard/fixed-threshold-512/readout/verified_results.jsonl", True)
    effective_rows = read("docs/记录 Records/研究记录 Research Record/20261128-effective-gate-512/verified_results.jsonl", True)
    candidate_rows = read("docs/ranking-dashboard/candidate-followups/verified_folds.jsonl", True)
    polynomial = read("docs/ranking-dashboard/ring-polynomial-512/gate-extension-summary.json")
    old_manifest = read("docs/记录 Records/研究记录 Research Record/20261128-baseline-repairs/512/raw-snapshot-manifest.json")
    effective_manifest = read("docs/记录 Records/研究记录 Research Record/20261128-effective-gate-512/manifest.json")
    certification = read("docs/记录 Records/研究记录 Research Record/20261128-effective-gate-512/checkpoint-verification.json")
    readout_manifest = read("docs/ranking-dashboard/score-readout/512/manifest.json")

    def one(rows, **where):
        found = [r for r in rows if all(r.get(k) == v for k, v in where.items())]
        if len(found) != 1:
            raise ValueError(f"Expected one record: {where}; got {len(found)}")
        return found[0]

    def ranking(row, support):
        scores = row["scores"]
        if len(scores) != 512 or not all(math.isfinite(s) and s >= 0 for s in scores):
            raise ValueError("Expected 512 finite nonnegative saved scores")
        order = sorted(range(512), key=lambda j: (-scores[j], j))
        selected = order[:2]
        recall = len(set(selected) & set(support)) / 2
        if recall != row["metrics"]["recall_at_k"] or selected != row["metrics"]["top_k"]:
            raise ValueError("Saved scores and reported Top-2 disagree")
        return dict(recall=recall, selected=selected, true_ranks=[order.index(j) + 1 for j in support],
                    true_scores=[scores[j] for j in support], nonzero=sum(s > 0 for s in scores),
                    boundary_tie=scores[order[1]] == scores[order[2]])

    paired = []
    coordinate = {f"{stage}/{mode}": [] for stage in ("cold", "warm-start") for mode in ("shared", "effective")}
    for fold in range(6):
        name = f"xor-fold{fold}"
        case = cases[name]
        if not case == old_cases[name] == effective_cases[name]:
            raise ValueError(f"Case identity differs: {name}")
        old = one(old_rows, task="xor", fold=fold, method="readout_column_norm_gate_raw")
        effective = one(effective_rows, task="xor", fold=fold, method="effective_gate_oct9_reference")
        if effective["data_sha256"] != case["sha256"]:
            raise ValueError(f"Effective-gate input differs: {name}")
        baseline = one(candidate_rows, phase="legacy_start", dimension=512, task="xor", fold=fold)
        old_rank = ranking(old, case["support"])
        if old_rank["selected"] != baseline["rankings"]["effective"]["selected"]:
            raise ValueError("Old amplitude readout disagrees with the saved warm-start reference")
        paired.append(dict(fold=fold, support=case["support"], data_sha256=case["sha256"],
                           legacy_A_gate=old_rank, effective_reference=ranking(effective, case["support"])))
        for stage in ("cold", "warm-start"):
            group = [one(candidate_rows, phase="gate_fits", dimension=512, task="xor", fold=fold,
                         stage=stage, mode=mode) for mode in ("shared", "effective")]
            if group[0]["config"] != group[1]["config"] or group[0]["source_sha256"] != group[1]["source_sha256"]:
                raise ValueError("Coordinate pair has unequal configuration or source snapshot")
            for row in group:
                if row["case_sha256"] != case["sha256"] or row["support"] != case["support"]:
                    raise ValueError("Coordinate pair has different data/support")
                if stage == "warm-start":
                    key = f".tmp/all-baselines-512-20261128/cases/{name}-column_norm.pt"
                    if row["warm_checkpoint_sha256"] != readout_manifest["checkpoint_sha256"][key]:
                        raise ValueError("Warm start is not the audited old checkpoint")
                for saved in row["rankings"].values():
                    recall = len(set(saved["selected"]) & set(case["support"])) / 2
                    if recall != saved["recall"]:
                        raise ValueError("Coordinate ranking metadata disagrees with support")
                coordinate[f'{stage}/{row["mode"]}'].append(dict(
                    fold=fold, recall=row["rankings"]["effective"]["recall"],
                    selected=row["rankings"]["effective"]["selected"],
                    active_z=row["active_z_columns"], task_loss=row["final"]["task_loss"],
                    config=row["config"], checkpoint_sha256=row["checkpoint_sha256"],
                    warm_checkpoint_sha256=row.get("warm_checkpoint_sha256"), source_sha256=row["source_sha256"]))

    representations = {}
    for basis in ("linear", "cross"):
        result = polynomial["results"]["xor"][basis]
        if len(result["folds"]) != 6:
            raise ValueError("Incomplete representation comparison")
        for row in result["folds"]:
            if row["case_sha256"] != cases[f'xor-fold{row["fold"]}']["sha256"]:
                raise ValueError("Representation input differs")
        representations[basis] = result["recall"]

    # Source history is checked by content, not a current filename alone.
    legacy_raw = subprocess.check_output(["git", "show", f"{LEGACY_REVISION}:src/feature_selection.py"], cwd=ROOT)
    if hashlib.sha256(legacy_raw).hexdigest() != old_manifest["files"]["src/feature_selection.py"]:
        raise ValueError("Retained legacy source does not match its run manifest")
    sources = {}
    for name in ("src/feature_selection.py", "src/effective_gate.py", "src/global_gate_admm.py",
                 "src/feature_scores.py", "experiments/ranking_candidate_gates.py"):
        raw = (ROOT / name).read_bytes()
        sources[name] = dict(sha256=hashlib.sha256(raw).hexdigest(),
                             lf_sha256=hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest())
    if sources["src/effective_gate.py"]["lf_sha256"] != effective_manifest["source_hashes"]["src/effective_gate.py"]:
        raise ValueError("Effective reference implementation changed")
    warm_sources = coordinate["warm-start/effective"][0]["source_sha256"]
    if any(sources[name]["lf_sha256"] != expected for name, expected in warm_sources.items()):
        raise ValueError("Current continuation source differs from the recorded snapshot")

    return dict(scope="saved evidence and static source audit only; no new training or inference",
                input_sha256=inputs, current_sources=sources, legacy_source_revision=LEGACY_REVISION,
                legacy_source_sha256=hashlib.sha256(legacy_raw).hexdigest(),
                configs=dict(legacy=old_manifest["config"], effective=effective_manifest["config"]),
                same_case_comparison=paired,
                paired_mean_recall={key: sum(r[key]["recall"] for r in paired) / 6
                                    for key in ("legacy_A_gate", "effective_reference")},
                coordinate_comparisons={key: dict(mean_recall=sum(r["recall"] for r in rows) / 6,
                                                  mean_active_z=sum(r["active_z"] for r in rows) / 6,
                                                  records=rows) for key, rows in coordinate.items()},
                xor_representation_recall=representations,
                existing_solver_verification={k: certification[k] for k in ("status", "cases", "certified_updates")},
                limitations=["Existing solver certificates were read, not recomputed.",
                             "No checkpoint or complete training trajectory loaded.",
                             "Cold and warm comparisons have different budgets, rates and source snapshots.",
                             "The candidate coordinate comparison uses an inexact global ratio step, not the canonical solver.",
                             "No single causal component is identified by these confounded comparisons."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional destination for the audit JSON")
    args = parser.parse_args()
    result = audit()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(paired_mean_recall=result["paired_mean_recall"],
                          coordinate_mean_recall={k: v["mean_recall"] for k, v in result["coordinate_comparisons"].items()},
                          status="passed; saved evidence only"), ensure_ascii=False))


if __name__ == "__main__":
    main()
