"""Verify paired rankings for the second LayerNorm and render the comparison."""
import argparse
import csv
from pathlib import Path

from . import compare_flow_g_pre_double_norm as experiment
from .report_flow_g_local_time import load_pairs, plot, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = load_pairs(args.root, experiment)
    stats = summary(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in [('paired', rows), ('summary', stats)]:
        with (args.out / f'{name}.csv').open('w', encoding='utf8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    plot(rows, args.out, title='前置 G 加第二层 LayerNorm', labels=('前置 G', '前置 G + LayerNorm'))
    for row in stats:
        print(row)


if __name__ == '__main__':
    main()
