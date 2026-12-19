"""Recompute the truth-to-noise score margins for the completed 2048-column C sweep."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


def read_paths(index):
    for row in index:
        if float(row["multiplier"]) not in (0, 1, 2):
            continue
        path = Path(row["path"])
        content = path.read_bytes()
        assert sha256(content).hexdigest() == row["sha256"], path
        raw = json.loads(content)
        identity = raw["identity"]
        assert all(str(identity[key]) == row[key] for key in
                   ("task", "seed", "fold", "data_sha256", "split_sha256"))
        assert raw["arm"] == row["arm"] and raw["multiplier"] == float(row["multiplier"])
        points = raw["points"]
        assert len(points) == 31 and points[0]["step"] == 0 and points[-1]["step"] == 6000
        for point in points:
            assert point["ids"][:2] == [1, 2] and point["ids"][2] > 2
        for point,key in ((points[0],"warm"),(points[-1],"final")):
            scores = raw[key]["scores"]
            assert len(scores) == 2048
            noise_scores = scores.copy()
            for value in point["score"][:2]:
                noise_scores.remove(value)
            assert point["score"][2] == max(noise_scores)
            assert point["ranks"][:2] == [sum(s > v for s in scores) + 1 for v in point["score"][:2]]
        yield row, raw


def summarize(index):
    output = []
    trajectories = {}
    for row,raw in read_paths(index):
        points = raw["points"]
        margins = {}
        for point in points:
            weak = min(point["score"][:2])
            noise = point["score"][2]
            assert noise > 0
            gap = weak - noise
            assert (gap > 0) == (max(point["ranks"][:2]) <= 2)
            margins[point["step"]] = (gap, gap/noise)
        first = next((step for step,(_, ratio) in margins.items() if ratio > 0), None)
        ranks = points[-1]["ranks"][:2]
        assert str(int(max(ranks)<=2)) == row["terminal"]
        assert ((row["first_top2"] == "") if first is None else (str(first) == row["first_top2"]))
        output.append(dict(
            task=row["task"], seed=row["seed"], fold=row["fold"], arm=row["arm"],
            multiplier=row["multiplier"], warm_x1=points[0]["ranks"][0],
            warm_x2=points[0]["ranks"][1], warm_gap=margins[0][0], warm_relative_gap=margins[0][1],
            first_top2=first,
            first_relative_gap=margins[first][1] if first is not None else None,
            step2560_relative_gap=margins[2560][1],
            terminal_x1=ranks[0], terminal_x2=ranks[1], terminal_gap=margins[6000][0],
            terminal_relative_gap=margins[6000][1], source=row["path"], sha256=row["sha256"]))
        key = tuple(row[k] for k in ("task","arm","seed","fold","multiplier"))
        assert key not in trajectories
        trajectories[key] = margins
    assert len(output) == 72
    return output, trajectories


def separation(trajectories):
    traces = [v for k,v in trajectories.items() if (k[0],k[1],float(k[4])) == ("xor","G-Time",1)]
    winners = [v for v in traces if v[6000][1] > 0]
    misses = [v for v in traces if v[6000][1] <= 0]
    assert len(winners) == len(misses) == 3
    steps = list(traces[0])
    assert all(list(trace)==steps for trace in traces)
    separated = [min(v[s][1] for v in winners)>max(v[s][1] for v in misses) for s in steps]
    start = next(s for i,s in enumerate(steps) if all(separated[i:]))
    print(f'Persistent separation at observed step {start}')
    for step in (0, 2560, 6000):
        print(step, *(tuple(round(f(v[step][1] for v in g)*100,2) for f in (min,max))
                      for g in (winners, misses)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.index.open(encoding="utf-8") as f:
        rows, trajectories = summarize(csv.DictReader(f))
    separation(trajectories)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
