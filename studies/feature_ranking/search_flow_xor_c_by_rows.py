"""Search C separately by training size and confirm locked choices on fresh XOR seeds."""
import argparse
import csv
import math
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from . import compare_flow_xor_training as run
from . import verify_flow_xor_locked_c as locked
from .report_flow_xor_training import read_result


HISTORY = Path('.tmp/flow-xor-locked-c-20261215/results')
FRESH = (21,22,23,24,25,26)
COARSE = {'half':.5, 'below':math.sqrt(.5), 'original':1., 'above':math.sqrt(2), 'double':2., 'upper':math.sqrt(8)}
base = run.base


def cases(cohort):
    if cohort=='search':
        yield from locked.cases('confirmation')
    else:
        with patch.object(locked,'SEEDS',FRESH):
            yield from locked.cases('confirmation')


def protocol():
    history = HISTORY/'manifest.json'
    old = base.read(history)
    assert old==locked.protocol()
    assert not set(FRESH)&set((*run.grid.SEEDS,*run.DEV_SEEDS,*locked.SEEDS))
    cells = {}
    for cohort in ('search','fresh'):
        for name,case,train,dev,extra,identity in cases(cohort):
            for n in run.grid.ROWS:
                key = f'{name}-n{n}'
                x,y,vx,vy = run.inputs(case,train,dev,extra,n)
                source = dict(cohort=cohort,identity=identity,n=n,fit_sha256=run.grid.digest(dict(x=x,y=y)),
                              dev_sha256=run.grid.digest(dict(x=vx,y=vy)))
                if cohort=='search':
                    assert all(source[k]==old['sources'][key][k] for k in ('identity','n','fit_sha256','dev_sha256'))
                    source['archives'] = {arm:base.stamp(HISTORY/f'{key}-{arm}.json') for arm in locked.FIXED}
                cells[key] = source
    assert len(cells)==72
    return dict(source=base.stamp(Path(__file__)),history=base.stamp(history),cells=cells,coarse=COARSE,
                search_seeds=list(locked.SEEDS),fresh_seeds=list(FRESH),
                **{k:old[k] for k in ('gpu','torch','numpy','steps','lr','rho','c','dropout')})


def staged_fit(root,meta,stamp,cohort,grids):
    for name,case,train,dev,extra,_ in cases(cohort):
        for n in run.grid.ROWS:
            key = f'{name}-n{n}'
            source = meta['cells'][key]
            pending = []
            for arm,mult in grids[n].items():
                path = root/f'{key}-{arm}.json'
                tags = dict(**source,arm=arm,c=meta['c']*mult,manifest_sha256=stamp)
                if path.exists():
                    q = base.read(path)
                    assert all(q[k]==v for k,v in tags.items())
                    continue
                pending.append((arm,path,tags))
            if not pending:
                continue
            print('WARM',cohort,key,flush=True)
            x,y,vx,vy = run.inputs(case,train,dev,extra,n)
            assert run.grid.digest(dict(x=x,y=y))==source['fit_sha256'] and run.grid.digest(dict(x=vx,y=vy))==source['dev_sha256']
            device = dict(dtype=torch.float32,device='cuda')
            tx,ty = torch.as_tensor(x,**device),torch.as_tensor(2*y-1,**device)[:,None]
            vx,vy = torch.as_tensor(vx,**device),torch.as_tensor(2*vy-1,**device)[:,None]
            perm = case['permutation']
            model = run.grid.parent.make_model(2048).cuda()
            opt,_ = run.recipe.warmup(model,tx,ty,vx,1500,3000)
            state,opt_state = deepcopy(model.state_dict()),deepcopy(opt.state_dict())
            t,yt = run.recipe.label_noise(vy,691,4)
            warm = run.prior.paired.readout(model,perm,vx,vy,t,yt)
            probe = dict(step=0,**run.prior.permutation_probe(model,vx,vy,perm))
            for _,path,tags in pending:
                arm = tags['arm']
                digest = source.get('archives',{}).get(arm)
                if digest:
                    original = HISTORY/f'{key}-{arm}.json'
                    assert base.stamp(original)==digest
                    old = base.read(original)
                    if old['warm']==warm and old['probes'][0]==probe:
                        base.write_json(path,dict(**tags,reused=True,warm=warm,**{k:old[k] for k in ('final','points','probes','updates')}))
                        print('REUSE',key,arm,flush=True)
                        continue
                model.load_state_dict(state)
                opt.load_state_dict(deepcopy(opt_state))
                q = run.branch(model,opt,arm,tags['c'],tx,ty,vx,vy,perm,t,yt)
                assert q['probes'][0]==probe and q['points'][0]['ranks']==warm['effective']['truth_ranks']
                base.write_json(path,dict(**tags,reused=False,warm=warm,**q))
                print('DONE',key,arm,q['final']['effective']['truth_ranks'],flush=True)
            del model,opt,state,opt_state


def collect(root,meta,stamp,cohort,grids):
    rows = []
    old_manifest = base.read(HISTORY/'manifest.json')
    for name,case,_,_,_,identity in cases(cohort):
        for n in run.grid.ROWS:
            key = f'{name}-n{n}'
            source = meta['cells'][key]
            warm = None
            for arm,mult in grids[n].items():
                path = root/f'{key}-{arm}.json'
                q = base.read(path)
                if q['reused']:
                    archived = HISTORY/f'{key}-{arm}.json'
                    assert base.stamp(archived)==source['archives'][arm]
                    old = read_result(archived,old_manifest['sources'][key],arm,meta['history'],meta['c']*mult,case['permutation'])
                    assert all(q[k]==old[k] for k in ('warm','final','points','probes','updates'))
                    assert all(q[k]==v for k,v in source.items())
                    assert q['arm']==arm and q['c']==meta['c']*mult and q['manifest_sha256']==stamp
                else:
                    q = read_result(path,source,arm,stamp,meta['c']*mult,case['permutation'])
                if warm is None:
                    warm = q['warm'],q['probes'][0]
                assert warm==(q['warm'],q['probes'][0])
                assert tuple(p['step'] for p in q['updates'])==run.PROX_STEPS
                assert all(p['c']==q['c'] for p in q['updates'])
                r1,r2 = q['final']['effective']['truth_ranks']
                last = q['probes'][-1]
                effect = float(np.mean(last['truth']['deltas'])-max(abs(np.mean(z['deltas'])) for z in last['noise']))
                rows.append(dict(**identity,cohort=cohort,n=n,arm=arm,mult=mult,c=q['c'],r1=r1,r2=r2,
                                 hit=int(max(r1,r2)<=2),learned=int(effect>.1),probe_margin=effect,dev=q['final']['dev'],
                                 first_z=q['updates'][0]['active_z'],tail_truth_flips=sum(u['truth_flips'] for u in q['updates'][-32:]),
                                 reused=q['reused'],path=path.as_posix(),sha256=base.stamp(path)))
    return rows


def candidates(rows,grids):
    summary = {n:{} for n in run.grid.ROWS}
    for n,grid in grids.items():
        for arm,mult in grid.items():
            group = [r for r in rows if r['n']==n and r['arm']==arm]
            assert len(group)==18
            summary[n][arm] = dict(n=n,arm=arm,mult=mult,folds=len(group),top2=sum(r['hit'] for r in group),
                                   learned=sum(r['learned'] for r in group),dev=float(np.mean([r['dev'] for r in group])),
                                   tail_truth_flips=sum(r['tail_truth_flips'] for r in group))
    return summary


def sort_key(row):
    return -row['top2'],-row['learned'],row['dev'],abs(math.log(row['mult'])),row['mult']


def refine(summary):
    chosen = {}
    for n,group in summary.items():
        ordered = sorted(group.values(),key=lambda r:r['mult'])
        best = min(ordered,key=sort_key)
        i = ordered.index(best)
        neighbors = ordered[max(0,i-1):i]+ordered[i+1:i+2]
        neighbor = min(neighbors,key=sort_key)
        midpoint = math.sqrt(best['mult']*neighbor['mult'])
        factor = midpoint if 0<i<len(ordered)-1 else best['mult']**2/midpoint
        assert factor not in COARSE.values()
        chosen[n] = {'refined':factor}
    return chosen


def locked_choice(summary):
    return {str(n):min(group.values(),key=sort_key) for n,group in summary.items()}


def write_csv(path,rows):
    with path.open('w',encoding='utf8',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def confirm_report(rows,choices):
    results,pairs = [],[]
    for n in run.grid.ROWS:
        group = [r for r in rows if r['n']==n]
        a = {(r['seed'],r['fold']):r for r in group if r['arm']=='original'}
        key = 'original' if choices[str(n)]['mult']==1. else 'selected'
        b = {(r['seed'],r['fold']):r for r in group if r['arm']==key}
        assert len(a)==18 and a.keys()==b.keys()
        for k,x in a.items():
            y = b[k]
            pairs.append(dict(n=n,seed=k[0],fold=k[1],choice_mult=y['mult'],original_r1=x['r1'],original_r2=x['r2'],
                              selected_r1=y['r1'],selected_r2=y['r2'],hit_delta=y['hit']-x['hit'],
                              learned_delta=y['learned']-x['learned']))
        results.append(dict(n=n,selected_mult=choices[str(n)]['mult'],folds=len(a),original_top2=sum(r['hit'] for r in a.values()),
                            selected_top2=sum(r['hit'] for r in b.values()),gained=sum(b[k]['hit']>x['hit'] for k,x in a.items()),
                            lost=sum(b[k]['hit']<x['hit'] for k,x in a.items()),original_learned=sum(r['learned'] for r in a.values()),
                            selected_learned=sum(r['learned'] for r in b.values()),
                            seed_deltas=' '.join(str(sum(b[k]['hit']-a[k]['hit'] for k in a if k[0]==seed)) for seed in FRESH)))
    return results,pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--report',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    meta = protocol()
    if args.check:
        print('CHECK disjoint search and fresh seed groups with 72 verified cells')
        return
    manifest = args.root/'manifest.json'
    if not args.report and not manifest.exists():
        args.root.mkdir(parents=True,exist_ok=True)
        base.write_json(manifest,meta)
    else:
        assert base.read(manifest)==meta
    stamp = base.stamp(manifest)
    if not args.report:
        assert torch.cuda.get_device_name()==meta['gpu'] and str(torch.__version__)==meta['torch'] and np.__version__==meta['numpy']
        torch.cuda.set_per_process_memory_fraction(.25)
    coarse = {n:COARSE for n in run.grid.ROWS}
    if not args.report:
        staged_fit(args.root,meta,stamp,'search',coarse)
    coarse_rows = collect(args.root,meta,stamp,'search',coarse)
    refine_grid = refine(candidates(coarse_rows,coarse))
    print('REFINE',refine_grid,flush=True)
    if not args.report:
        staged_fit(args.root,meta,stamp,'search',refine_grid)
    search_grid = {n:{**COARSE,**refine_grid[n]} for n in run.grid.ROWS}
    search = collect(args.root,meta,stamp,'search',search_grid)
    overview = candidates(search,search_grid)
    choices = locked_choice(overview)
    choice_path = args.root/'locked-choices.json'
    if not args.report and not choice_path.exists():
        base.write_json(choice_path,choices)
    else:
        assert base.read(choice_path)==choices
    print('LOCK',choices,flush=True)
    fresh = {n:{'original':1.,**({'selected':choices[str(n)]['mult']} if choices[str(n)]['mult']!=1. else {})}
             for n in run.grid.ROWS}
    if not args.report:
        staged_fit(args.root,meta,stamp,'fresh',fresh)
        return
    fresh_rows = collect(args.root,meta,stamp,'fresh',fresh)
    summary,pairs = confirm_report(fresh_rows,choices)
    args.report.mkdir(parents=True,exist_ok=True)
    for name,data in [('search-grid',[r for group in overview.values() for r in group.values()]),('search-folds',search),
                      ('fresh-summary',summary),('fresh-pairs',pairs),('fresh-folds',fresh_rows)]:
        write_csv(args.report/f'{name}.csv',data)
    print(*summary,sep='\n')


if __name__=='__main__':
    main()
