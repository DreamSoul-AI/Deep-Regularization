"""Unmodified HiDimStat ModelXKnockoff. Run freeze, run, report with checkout path."""
import csv
import json
import sys
import time
import warnings
import subprocess
from pathlib import Path
import sklearn
import numpy as np
from threadpoolctl import threadpool_limits

import report_generative_bench as common
from report_generative_bench import ROOT, load, sha, support_result, write

SRC=Path(sys.argv[2]).resolve()
sys.path.insert(0,str(SRC/'src'))
import hidimstat
from hidimstat import ModelXKnockoff
OUT=ROOT/'results/studies/fm_modelx_20261216'
PARENT=OUT.with_name('fm_author_20261216')
LOCK=OUT/'design.json'
PLAN=ROOT/'docs/plans/PLAN_20261216_MODELX.md'


def save(p,obj):
    with p.open('x') as stream:
        json.dump(obj,stream,indent=2,allow_nan=False)


def design():
    rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SRC).decode().strip()
    assert rev=='6c0d66519faf23dccce1cc83d68b153ee691bb29'
    assert not subprocess.check_output(['git','--no-optional-locks','status','--porcelain','--','src'],cwd=SRC)
    assert Path(hidimstat.__file__).resolve().is_relative_to(SRC)
    assert sha(PARENT/'design.json')==load(PARENT/'start.json')['design']
    tasks={n:r for n,r in load(PARENT/'design.json')['inputs'].items()
           if r['suite']=='syn' and r['info']['d'] in (128,256)}
    assert len(tasks)==48
    for name,r in tasks.items():
        rec=r['info']
        assert rec['n']*4//5>2*rec['d'] and rec['seed']==51966
        assert r['sha']==sha(PARENT/'data'/(name+'.npz'))
    files=[Path(__file__),Path(common.__file__),PLAN,PARENT/'design.json']
    return dict(revision=rev,numpy=np.__version__,sklearn=sklearn.__version__,
                files={str(p.relative_to(ROOT)):sha(p) for p in files},
                upstream={p.relative_to(SRC).as_posix():sha(p) for p in (SRC/'src/hidimstat').rglob('*.py')},
                cases=tasks,limit=1800)


def run():
    fixed=load(LOCK)
    assert design()==fixed
    raw=OUT/'raw'
    raw.mkdir()
    t=time.time()
    save(OUT/'start.json',dict(start=t,design=sha(LOCK)))
    with threadpool_limits(1):
        for i,(name,r) in enumerate(fixed['cases'].items(),1):
            assert time.time()-t<fixed['limit']
            info=r['info']
            p=raw/(name+'.npz')
            with np.load(PARENT/'data'/p.name) as z:
                x,y=z['x'].astype(np.float64),z['y']
            assert x.shape==(info['n'],info['d']) and len(np.unique(y))==2
            np.random.seed(info['seed'])
            with warnings.catch_warnings(record=True) as notes:
                warnings.simplefilter('always')
                m=ModelXKnockoff(random_state=info['seed'])
                m.fit(x,y)
                m.importance()
                w=m.importances_.copy()
                est,=m.estimators_
                assert w.shape==(1,info['d']) and np.isfinite(w).all()
            with p.open('xb') as stream:
                np.savez_compressed(stream,importance=w[0],coef=est.coef_,alpha=est.alpha_)
            save(p.with_suffix('.json'),dict(record=sha(p),warnings=[
                dict(category=v.category.__name__,message=str(v.message)) for v in notes]))
            if i%12==0:
                print(name,i,time.time()-t)
    assert time.time()-t<fixed['limit'] and design()==fixed
    save(OUT/'done.json',dict(count=i,end=time.time()))


def report():
    assert load(OUT/'done.json')['count']==48 and load(OUT/'start.json')['design']==sha(LOCK)
    assert design()==load(LOCK)
    old=OUT.parent.parent/'analyses/fm_native_20261216'
    assert load(old/'verified.json')['files']['folds.csv']==sha(old/'folds.csv')
    with (old/'folds.csv').open(encoding='utf8') as file:
        truth={r['name']:r for r in csv.DictReader(file) if r['method']=='Flow'}
    rows=[]
    for name,r in load(LOCK)['cases'].items():
        p=OUT/'raw'/(name+'.npz')
        meta=load(p.with_suffix('.json'))
        assert sha(p)==meta['record'] and r['info']['case']==truth[name]['case']
        d,k=r['info']['d'],r['info']['k']
        with np.load(p) as z:
            coef=z['coef']
            w=np.abs(coef[:d])-np.abs(coef[d:])
            np.testing.assert_array_equal(w,z['importance'])
            idx=np.argsort(-w,kind='stable')[:k]
            result=support_result(idx,list(map(int,truth[name]['truth'].split())),w)
            assert len(w)==d and len(idx)==k
            rows.append(dict(name=name,task=r['info']['task'],d=d,k=k,**result,
                             alpha=float(z['alpha']),nonzero=int(np.count_nonzero(w)),
                             warnings=sum(v['category']=='ConvergenceWarning' for v in meta['warnings']),
                             flow=float(truth[name]['recall'])))
    write(OUT/'folds.csv',rows)
    report=['# Model-X 生成对照列 · 同折核验','',
            '采用 [HiDimStat 原版](https://github.com/mind-inria/hidimstat/tree/6c0d66519faf23dccce1cc83d68b153ee691bb29) Gaussian knockoffs 与默认 LassoCV。'
            '按原列和对照列回归系数绝对值之差 W 降序取 K。表内为所有边界并列处理下，折均 Recall@K 的最小值与最大值。'
            '范围反映排名不确定性，不是置信区间。不把恰好排在前面的零分列算作明确命中，不作 FDR 主张。','',
            '| 任务 | 折数 | Recall@K 范围 | 并列折 | W 全零折 | 同折归档 Flow |','|---|---:|---:|---:|---:|---:|']
    for task in ['xor','ring','ring+xor','ring+xor+sum','all']:
        s=[r for r in rows if task=='all' or r['task']==task]
        def avg(key):
            return np.mean([r[key] for r in s])*100
        report.append(f"| {task} | {len(s)} | {avg('low'):.2f}%–{avg('high'):.2f}% | {sum(r['tie'] for r in s)} | {sum(not r['nonzero'] for r in s)} | {avg('flow'):.2f}% |")
    report+=['',f"仅 128、256 维。两种宽度各有四任务、六折。只在合成集运行。收敛警告 {sum(r['warnings'] for r in rows)} 条。"
             '本方法生成匹配的对照列，属于统计生成方法。','',
             '[逐折与稳定排序记录](folds.csv) · [协议与维度限制](../../../docs/plans/PLAN_20261216_MODELX.md)','']
    text='\n'.join(report)
    (OUT/'RESULTS.md').write_text(text,encoding='utf8')
    save(OUT/'verified.json',dict(files={name:sha(OUT/name) for name in ['design.json','folds.csv','RESULTS.md']},parent=sha(old/'folds.csv')))
    print(text)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='freeze':
        cfg=design()
        OUT.mkdir()
        save(LOCK,cfg)
        print(sha(LOCK))
    elif mode=='run':
        run()
    elif mode=='report':
        report()
    else:
        raise ValueError(mode)
