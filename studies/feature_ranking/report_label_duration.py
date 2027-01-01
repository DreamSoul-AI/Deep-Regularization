"""Reconstruct seed and Fold comparisons without importing the trainer or using the GPU."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from itertools import product

OLD = Path(".tmp/discrete-label-extended-20261219")
WIDE = Path(".tmp/downstream-wide-matrix-20261217")
CROSS = Path(".shared/artifacts/retained/flow-crossed-init-20261220/report/per-fold.csv")
ARMS = ("direct_ce", "gaussian_endpoint_mse", "discrete_posterior_ce")
WARM = (3000, 12000)
POST = (0, 6000, 24000)


def read(path):
    return path.read_text(encoding="utf-8-sig")


def audit(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def dump(dest, rows):
    temp = dest.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(dest)


def read_score(path, info, cols, rng, full=False):
    obj = json.loads(read(path))
    contract = obj["contract"]
    result = obj["result"] if full else obj
    audit(path.stem.endswith(f"seed{contract['seed']}"), path)
    if not full:
        audit(contract["metadata"] == info, path)
    audit(contract["columns"] == cols, path)
    trace = result["validation"]
    audit([v["epoch"] for v in trace] == [5, 20, 40], path)
    streams = (contract["init" if full else "initial_weights_sha256"],
               [(v["dropout"], v["batch_rng"]) for v in trace])
    audit(rng.setdefault(contract["seed"], streams) == streams, path)
    audit(max(trace, key=lambda v: v["scores"]["accuracy"])["epoch"] == result["selected_epoch"], path)
    return result["test"]["accuracy"] * 100


def check_record(folder, arm, warm):
    row = json.loads(read(folder / f"{arm}-{warm}.json"))
    audit((row["case"], row["arm"], row["warm"]) == (folder.name, arm, warm), folder)
    chosen = min(range(3), key=row["losses"].__getitem__)
    audit(row["grid"][chosen] == row["selected_c"], folder)
    if warm == 3000:
        replay = row["replay"]
        audit(max(replay[k] for k in ("model_max_abs", "z_max_abs", "dual_max_abs")) <= 1e-6, replay)
        old = json.loads(read(OLD / folder.name / f"{arm}.json"))
        audit(old["selected"]["scores"] == row["points"]["6000"]["scores"], folder)
        audit(old["warmup"]["scores"] == row["points"]["0"]["scores"], folder)
    audit(abs(row["points"]["6000"]["validation_loss"] - min(row["losses"])) <= 1e-6, folder)
    return row


def ranked(record):
    values = [abs(g)*a for g, a in zip(record["gate"], record["A"], strict=True)]
    audit(all(abs(s-v) <= 1.e-6*max(1., abs(v)) for s, v in zip(record["scores"], values, strict=True)),
          "Mismatch in A times absolute gate")
    return sorted(range(len(values)), key=lambda i: -record["scores"][i])


def covertype(root=None):
    pairs = []
    for case in sorted(OLD.glob("covtype-*")):
        info = json.loads(read(case / "contract.json"))["metadata"]
        rng = {}
        controls = {}
        for seed in (1, 2, 3):
            controls[seed] = read_score(WIDE/case.name/f"all-seed{seed}.json", info,
                                        list(range(info["expanded_width"])), rng, True)
        for warm in WARM if root else [3000]:
            for post in POST if root else [6000]:
                base = root / case.name / f"w{warm}-s{post}" if root else case
                methods = []
                for arm in ARMS:
                    if root:
                        rec = check_record(root/case.name, arm, warm)["points"][str(post)]
                    else:
                        rec = json.loads(read(case/f"{arm}.json"))["selected"]
                    cols = sorted(ranked(rec)[:54])
                    audit(cols == rec["columns"], case)
                    methods.append([read_score(base/"downstream"/f"{arm}-seed{s}.json", info, cols, rng)
                                    for s in (1, 2, 3)])
                for s, (ce, cont, disc) in enumerate(zip(*methods), 1):
                    pairs.append(dict(case=case.name, warm=warm, post=post, seed=s,
                                      full=controls[s], ce=ce, continuous=cont, discrete=disc,
                                      ce_minus_full=ce-controls[s], continuous_minus_ce=cont-ce,
                                      discrete_minus_ce=disc-ce, discrete_minus_continuous=disc-cont))
    audit(len(pairs) == (72 if root else 12), "Incomplete Covertype")
    return pairs


def summarize(pairs):
    cells = []
    for w, p in sorted(set((r["warm"], r["post"]) for r in pairs)):
        for condition in sorted({r["case"] for r in pairs}) + ["macro"]:
            group = [r for r in pairs if (r["warm"], r["post"]) == (w, p)
                     and condition in ("macro", r["case"])]
            cells.append(dict(case=condition, warm=w, post=p,
                              **{k: round(mean(r[k] for r in group), 6) for k in list(pairs[0])[4:]}))
    return cells


def downstream_trajectory(root, pairs):
    """Never choose a training duration using the held-out accuracies."""
    output = []
    for case in sorted({r["case"] for r in pairs}):
        for w, (arm, key) in product(WARM, zip(ARMS, ("ce", "continuous", "discrete"))):
            row = check_record(root/case, arm, w)
            previous = None
            for step in POST:
                point = row["points"][str(step)]
                cols = set(point["columns"])
                scores = sorted(point["scores"], reverse=True)
                test = [r[key] for r in pairs if (r["case"], r["warm"], r["post"]) == (case, w, step)]
                val = []
                for seed in (1, 2, 3):
                    file = root/case/f"w{w}-s{step}"/"downstream"/f"{arm}-seed{seed}.json"
                    obj = json.loads(read(file))
                    val.append(100 * max(v["scores"]["accuracy"] for v in obj["validation"]))
                audit(len(test) == 3 and len(cols) == 54, case)
                output.append(dict(case=case, arm=key, warm=w, post=step,
                                   c=row["selected_c"] if step else "",
                                   selector_val_loss=point["validation_loss"],
                                   original_in_top54=sum(i < 54 for i in cols),
                                   slots_changed=len(cols-previous) if previous is not None else "",
                                   score_gap_54_55=scores[53]-scores[54],
                                   downstream_val_pct=mean(val), downstream_test_pct=mean(test)))
                previous = cols
    return output


def changes(pairs):
    """Paired time effects in percentage points, relative to the frozen original."""
    reference = {(r["case"], r["seed"]): r for r in pairs
                 if (r["warm"], r["post"]) == (3000, 6000)}
    audit(len(reference) == 12, "Missing time reference")
    rows = []
    for w, step in product(WARM, POST):
        if (w, step) == (3000, 6000):
            continue
        for key in ("ce", "continuous", "discrete", "discrete_minus_ce", "discrete_minus_continuous"):
            delta = {(r["case"], r["seed"]): r[key] - reference[r["case"], r["seed"]][key]
                     for r in pairs if (r["warm"], r["post"]) == (w, step)}
            audit(delta.keys() == reference.keys(), "Incomplete duration comparison")
            cases = sorted({case for case, _ in delta})
            by_case = [mean(delta[case, s] for s in (1, 2, 3)) for case in cases]
            rows.append(dict(warm=w, post=step, metric=key, mean_change_pp=mean(by_case),
                             paired_higher=sum(v > 0 for v in delta.values()),
                             paired_lower=sum(v < 0 for v in delta.values()),
                             **dict(zip(cases, by_case))))
    return rows


def verify_export(root, name):
    """Reconcile all per-observation columns with the saved JSON before copying."""
    data = list(csv.DictReader(read(root/f"{name}.csv").splitlines()))
    seen = set()
    for row in data:
        case, arm, w, n = row["case"], row["arm"], row["warm"], row["post"]
        key = (case, arm, w, n, row.get("seed"))
        audit(key not in seen, key)
        seen.add(key)
        selector = json.loads(read(root/case/f"{arm}-{w}.json"))
        point = selector["points"][n]
        audit(row["C"] == (str(selector["selected_c"]) if int(n) else ""), key)
        if name == "ranking":
            pos = [int(row["rank_1"]), int(row["rank_2"])]
            audit(pos == point["truth_ranks"] and int(row["both_top2"]) == int(max(pos) <= 2)
                  and float(row["validation_native"]) == point["validation_loss"], key)
        else:
            file = root/case/f"w{w}-s{n}"/"downstream"/f"{arm}-seed{row['seed']}.json"
            obj = json.loads(read(file))
            audit(int(row["epoch"]) == obj["selected_epoch"]
                  and float(row["accuracy"]) == obj["test"]["accuracy"]
                  and int(row["n_original"]) == sum(i < 54 for i in point["columns"]), key)
    cases = ([f"{task}-1024-fold{i}" for task in ("ring", "xor") for i in range(6)]
             if name == "ranking" else [p.name for p in OLD.glob("covtype-*")])
    steps = (0, 6000, 12000, 18000, 24000) if name == "ranking" else POST
    seeds = (None,) if name == "ranking" else ("1", "2", "3")
    audit(seen == set(product(cases, ARMS, map(str, WARM), map(str, steps), seeds)), name)
    return data


def crossed():
    records = {}
    for r in csv.DictReader(read(CROSS).splitlines()):
        if r["regime"] == "x_only_t0":
            key = tuple(r[field] for field in ("task","arm","data_seed","initialization_seed","fold","stage"))
            audit(key not in records and int(r["both_top2"]) == int({int(r["rank1"]),int(r["rank2"])} == {1, 2}), key)
            records[key] = r
    audit(len(records) == 972, "Incomplete historical cross")
    rows = []
    for task, arm in product(("ring", "xor"), ARMS):
        for field in ("both_top2", "both_clear"):
            paired = [tuple(int(records[task, arm, d, i, f, z][field]) for z in ("short", "long"))
                      for d, i, f in product("012", "012", "012345")]
            rows.append(dict(task=task, arm=arm, metric=field, n=len(paired),
                             at6000=sum(x for x, y in paired), at12000=sum(y for x, y in paired),
                             gain=paired.count((0, 1)), loss=paired.count((1, 0))))
    return rows


def synthetic(root):
    result = []
    for task, arm, w in product(("ring", "xor"), ARMS, WARM):
        hits = {n: [] for n in (0,6000,12000,18000,24000)}
        for fold in range(6):
            case = f"{task}-1024-fold{fold}"
            truth = json.loads(read(OLD/case/"contract.json"))["metadata"]["support"]
            row = check_record(root/case, arm, w)
            for n, values in hits.items():
                rec = row["points"][str(n)]
                ordered = ranked(rec)
                positions = [ordered.index(i)+1 for i in truth]
                audit(rec["truth_ranks"] == positions, case)
                values.append(int(max(positions) <= 2))
        for n, values in hits.items():
            reference = hits[6000]
            result.append(dict(task=task, arm=arm, warm=w, post=n, n=6, hits=sum(values),
                               gained_vs_6000=sum(b > a for a,b in zip(reference, values)),
                               lost_vs_6000=sum(b < a for a,b in zip(reference, values))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--completed", type=Path)
    args = parser.parse_args()
    root = args.completed
    if root:
        receipt = json.loads(read(root/"completed.json"))
        audit(receipt["rank_rows"] == 360 and receipt["downstream_rows"] == 216, receipt)
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = covertype(root)
    summary = summarize(pairs)
    dump(args.output/"paired.csv", pairs)
    dump(args.output/"means.csv", summary)
    if root:
        dump(args.output/"synthetic.csv", synthetic(root))
        dump(args.output/"trajectory.csv", downstream_trajectory(root, pairs))
        dump(args.output/"changes.csv", changes(pairs))
        for name in ("ranking", "downstream"):
            dump(args.output/f"{name}.csv", verify_export(root, name))
    else:
        dump(args.output/"historical-2048.csv", crossed())
    for row in summary:
        if row["case"] == "macro":
            print(row)


if __name__ == "__main__":
    main()
