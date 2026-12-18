"""Refresh only the local manuscript artifacts as the frozen benchmark run finishes."""
import argparse
import contextlib
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import traceback
from collections import Counter
from datetime import datetime,timezone,timedelta

import paper_benchmark_results as br
import paper_fsb_publish as pub
import paper_fsb_widths as widths

PAPER=pub.PAPER
ORIGINAL=pub.OUT
FOLDER=br.ROOT/'results/analyses/benchmark_completion_20261218'
SHA=ORIGINAL/'paper.sha256'
TZ=timezone(timedelta(hours=8))
clock=lambda t:datetime.fromtimestamp(t,TZ).strftime('%Y-%m-%d %H:%M:%S')
hashes=lambda p:{x.relative_to(p):br.sha(x) for x in p.rglob('*') if x.is_file()}
panels=[Path(prefix)/('panel-'+n+'.tex') for n in ('real','local','multi','hi')
        for prefix in ('assets','icml2027/assets')]
products=[Path('feature-selection'+s) for s in ('.pdf','-figure1-updated.pdf',
          '-icml2027.pdf','-abc.pdf','-icml2027-overleaf.zip','-abc-overleaf.zip')]
managed=set(panels+products+[Path('baseline-coverage.csv')])


def update(file,data):
    tmp=file.with_name(file.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_bytes(data)
    for attempt in range(50):
        try:
            os.replace(tmp,file)
            return
        except PermissionError:
            if attempt==49:
                raise
            time.sleep(.1)


def report(table,info,finished):
    counts=Counter(r['status'] for r in table)
    document=['# 真实数据和增噪数据的 baseline 补测','',
       '北京时间 '+clock(time.time())+'。'+('本轮已结束。' if finished else '本轮进行中。')+
       ' 运行上限至 '+clock(info['deadline'])+'。',
       '', '本轮仅核查正文表 2、3A 和 3B 的新增对照。共 169 个方法与条件组合，8 个沿用已验证的选择和预测，4 个超过内存预算，157 个进入运行队列。',
       '', '正文可报告 **'+str(counts['OK'])+'** 个得分，包括 8 个沿用结果。选列完成且未通过下游核验的任务不计分。',
       '', '| 方法 | 固定真实划分 / 9 | 本地划分 / 2 | 多分类 / 7 | Higgs / 6 | 无效 | 内存受限 | 中断 | 待核验¹ |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,label in (br.GEN|br.NEW).items():
        group=[r for r in table if r['method']==key]
        row=[]
        for cases in (br.RF,br.LOCAL,br.MULTI,br.HI):
            part=[r for r in group if r['dataset'] in cases]
            row.append(str(sum(r['status']=='OK' for r in part)) if part else '—')
        row.extend(str(sum(r['status'] in status for r in group)) for status in [('X',),('M',),('I',),('N','P')])
        document.append('| '+' | '.join([label,*row])+' |')
    document.extend(['','¹ 包含等待训练、正在运行、等待评分或到期没有完成的任务。横线表示该方法不在这一组补测范围内。',
                     '', '训练和评分状态见 [progress.json](../../studies/benchmark_completion_20261218/progress.json)。',
                     '[逐格结果](coverage.csv) · [四小时预算与续跑说明](../../../docs/plans/PLAN_20261218_BENCHMARK_LIMIT.md) · [本地论文](../../../docs/ours-vs-lasso/paper/feature-selection.pdf)',
                     '', '真实数据的 score 采用 0–1 范围，表 2 的九项分数乘以 100。增噪多分类报告准确率和选入高斯列数。Higgs 报告三个固定种子的平均测试 AUROC。这些下游表现不衡量真实支撑集召回率。'])
    interrupted=[r for r in table if r['status']=='I']
    if interrupted:
        document+=['','## 中断记录','']
        for r in interrupted:
            key=r['dataset']+'-'+r['method']
            step='下游评分' if (br.STUDY/'predictions'/(key+'.start')).exists() else '选列'
            document.append('- '+key+' 的'+step+'中断，表中记 I。')
    invalid=[r for r in table if r['status']=='X']
    if invalid:
        document+=['','## 无效记录','']
        for r in invalid:
            key=r['dataset']+'-'+r['method']
            err=next(p for p in (br.STUDY/'raw'/(key+'.error'),br.STUDY/'predictions'/(key+'.error')) if p.exists())
            reason=br.read(err)['trace'].strip().splitlines()[-1][:180]
            document.append('- ['+key+'](../../studies/benchmark_completion_20261218/'+err.parent.name+'/'+err.name+') '+reason)
    update(FOLDER/'RESULTS.md',('\n'.join(document)+'\n').encode('utf8'))


def release(archive,compiler,expected):
    before=hashes(PAPER)
    old_sha=br.sha(SHA)
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        draft=root/'paper'
        shutil.copytree(PAPER,draft)
        pub.PAPER=widths.PAPER=draft
        pub.OUT=widths.OUT=root/'audit'
        pub.publish(archive,compiler,True)
        for name in ('verified.json','cells.csv','folds.csv'):
            assert (pub.OUT/name).read_bytes()==(ORIGINAL/name).read_bytes()
        # Keep local edits intact. If the author changes source while building, retain
        # the complete independently compiled snapshot under the analysis folder.
        changed=hashes(PAPER)!=before or old_sha!=br.sha(SHA) or before!=expected
        target=FOLDER/'paper' if changed else PAPER
        if changed:
            target.mkdir(exist_ok=True)
            for f in draft.rglob('*'):
                if f.is_file():
                    dest=target/f.relative_to(draft)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    update(dest,f.read_bytes())
        else:
            for rel in sorted(managed):
                if (draft/rel).read_bytes()!=(PAPER/rel).read_bytes():
                    update(PAPER/rel,(draft/rel).read_bytes())
            update(SHA,(pub.OUT/'paper.sha256').read_bytes())
        for name in managed:
            assert br.sha(target/name)==br.sha(draft/name)
        update(FOLDER/'publication.json',json.dumps(dict(time=clock(time.time()),target=str(target),
            hashes={str(p):br.sha(target/p) for p in sorted(managed)}),indent=2).encode('utf8'))
        return (expected if changed else hashes(PAPER)),br.sha(draft/'baseline-coverage.csv')


def watch(archive,compiler,keep):
    FOLDER.mkdir(parents=True,exist_ok=True)
    last=None
    expected=hashes(PAPER)
    published=None
    while True:
        progress=br.read(br.STUDY/'progress.json')
        done=(br.STUDY/'done.json').is_file()
        state=(progress['scored'],progress['score_failed'],progress['failed'],done)
        if last!=state:
            rows=list(br.audit().values())
            import io
            buf=io.StringIO()
            writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            data=buf.getvalue().encode('utf8')
            update(FOLDER/'coverage.csv',data)
            report(rows,progress,done)
            print(clock(time.time()),state,flush=True)
            if hashlib.sha256(data).hexdigest()!=published:
                expected,published=release(archive,compiler,expected)
            last=state
        if done or not keep or time.time()>progress['deadline']+180:
            break
        time.sleep(60)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--tectonic',default='tectonic')
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    FOLDER.mkdir(exist_ok=True,parents=True)
    with (FOLDER/'refresh.log').open('a',encoding='utf8') as output,contextlib.redirect_stdout(output):
        print(clock(time.time()),'report process',os.getpid(),flush=True)
        for attempt in range(3):
            try:
                watch(args.archive.resolve(),args.tectonic,args.watch)
                break
            except Exception:
                traceback.print_exc(file=output)
                output.flush()
                if not args.watch or attempt==2:
                    raise
                time.sleep(90)
