"""Verify and plot the paired adaptive normalization-position experiments."""
import argparse
import csv
from pathlib import Path

from . import report_flow_g_local_time as report
from . import compare_flow_g_pre_adaln as g
from . import compare_flow_q_pre_adaln as q_adaln
from . import compare_flow_q_pre_rms as q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--baseline',choices=('G','Q','Q-pre-rms'),default='G')
    args = parser.parse_args()
    run,title,labels = {
        'G':(g,'原 G   /   AdaLN 放到 Linear 前面',('Linear → AdaLN','AdaLN → Linear')),
        'Q':(q,'原 Q   /   AdaRMSNorm 放到 Linear 前面',('原 Q\nLinear 先做','前置 Q\nAdaRMSNorm 先做')),
        'Q-pre-rms':(q_adaln,'前置 Q   /   AdaRMSNorm 换成 AdaLN',('前置 AdaRMSNorm','前置 AdaLN')),
    }[args.baseline]
    rows = report.load_pairs(args.root,run)
    stats = report.summary(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('paired',rows),('summary',stats)]:
        renamed = [{k.replace('local','pre',1) if k.startswith('local') else k:v for k,v in r.items()} for r in data]
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(renamed[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(renamed)
    report.plot(rows,args.out,title=title,labels=labels)
    for row in stats:
        print(row)


if __name__=='__main__':
    main()
