"""Audit the saved 2048 XOR trajectories for each previously successful Fold."""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose, log
from pathlib import Path

ARMS = ('LayerNorm-static', 'RMSNorm-time', 'RMSNorm-static')


def read_result(row):
    data = Path(row['path']).read_bytes()
    assert sha256(data).hexdigest() == row['sha256']
    result = json.loads(data)
    assert result['dim'] == 2048
    identity = result['identity']
    assert identity['task'] == 'xor'
    for k in ('data_sha256','split_sha256'):
        assert identity[k] == row[k]
    for k in ('seed','fold'):
        assert identity[k] == int(row[k])
    points = result['points']
    assert len(points)==31 and points[0]['step']==0 and points[-1]['step']==6000
    for point in points:
        assert point['ids'][:2] == [1,2] and point['ids'][2] > 2
        for g,a,s in zip(point['g'],point['a'],point['score'],strict=True):
            assert isclose(abs(g)*a,s,rel_tol=1e-6,abs_tol=1e-10)
        assert (min(point['score'][:2]) > point['score'][2]) == (max(point['ranks'][:2])<=2)
    for point, snapshot, label in [(points[0],result['warm'],'warm_'),(points[-1],result['final'],'')]:
        order = sorted(range(2048),key=lambda i: -snapshot['scores'][i])
        positions = [order[snapshot['truth_ranks'][i]-1] for i in range(2)]
        assert [snapshot['scores'][i] for i in positions]==point['score'][:2]
        assert snapshot['truth_ranks']==point['ranks'][:2]==[int(row[f'{label}x{i}']) for i in (1,2)]
        assert next(snapshot['scores'][i] for i in order if i not in positions)==point['score'][2]
    return result


def margin(point):
    return min(point['score'][:2])/point['score'][2]


def point_fields(p):
    scalars = dict(rival_id=p['ids'][2],rival_g=p['g'][2],rival_a=p['a'][2],rival_score=p['score'][2],
                   ratio=margin(p),active_z=p['active_z'])
    for i in (0,1):
        for key, field in [('rank','ranks'),('g','g'),('a','a'),('score','score'),
                           ('z','z'),('threshold','threshold'),('prox_input','prox_input')]:
            scalars[f'{key}_x{i+1}'] = p[field][i] if field in p else None
    return scalars


def compare(r, s):
    original, removed = read_result(r), read_result(s)
    assert original['identity']==removed['identity'] and original['c']==removed['c']
    points = list(zip(original['points'],removed['points'],strict=True))
    assert all(a['step']==b['step'] for a,b in points)
    first = next(i for i,(a,_) in enumerate(points) if margin(a)>1)
    assert first>0 and points[first][0]['step']==int(r['first_hit'])
    assert all(margin(b)<1 for _,b in points)
    lead = max((i for i,(a,b) in enumerate(points[:first]) if margin(a)<=margin(b)),default=-1)+1
    peak = max((b for _,b in points),key=margin)
    hit_a, hit_b = points[first]
    key = dict(arm=r['arm'],removed_arm=s['arm'],seed=int(r['seed']),fold=int(r['fold']),
               data_sha256=r['data_sha256'],split_sha256=r['split_sha256'])
    summary = dict(**key, lead_through_first_hit=points[lead][0]['step'], first_hit=hit_a['step'],
                   best_removed_step=peak['step'], best_removed_ratio=margin(peak),
                   original_warm_mse=original['warm']['dev'],removed_warm_mse=removed['warm']['dev'],
                   original_final_mse=original['final']['dev'],removed_final_mse=removed['final']['dev'],
                   original_path=r['path'],removed_path=s['path'],
                   original_sha256=r['sha256'],removed_sha256=s['sha256'])
    for prefix,(a,b) in [('warm',points[0]),('step512',next(d for d in points if d[0]['step']==512)),
                         ('first',points[first]),('end',points[-1])]:
        for label,p in [('original',a),('removed',b)]:
            summary.update({f'{prefix}_{label}_{k}':v for k,v in point_fields(p).items()})
    factors = []
    for i in (0,1):
        gate = abs(hit_a['g'][i]/hit_b['g'][i])
        a = hit_a['a'][i]/hit_b['a'][i]
        rival = hit_b['score'][2]/hit_a['score'][2]
        gain = (hit_a['score'][i]/hit_a['score'][2])/(hit_b['score'][i]/hit_b['score'][2])
        assert isclose(gate*a*rival,gain,rel_tol=1e-6)
        factors.append(dict(**key,step=hit_a['step'],feature=i+1,gate_factor=gate,a_factor=a,
                            rival_factor=rival,score_ratio_factor=gain,
                            largest_log_gain=max(('gate','A','rival'),key=lambda k:log({'gate':gate,'A':a,'rival':rival}[k]))))
    rows = [dict(**key,step=a['step'],side=side,**point_fields(p))
            for a,b in points for side,p in [('original',a),('removed',b)]]
    return summary, factors, rows


def render(out, summaries, rows):
    import torch
    import matplotlib
    torch.set_num_threads(1)
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family'] = 'Microsoft YaHei'
    fig, axes = plt.subplots(2,4,figsize=(14,6.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.085,right=.975,top=.80,bottom=.16,hspace=.42,wspace=.23)
    fig.text(.06,.925,'2048 XOR：原版命中的 Fold，去掉归一化后怎样变化',
             fontsize=18,weight='bold',color='#173650')
    fig.text(.06,.873,'纵轴是较弱真值分数 ÷ 最强噪声分数。超过 1 表示两列真值都进前二。',color='#405e76')
    colors = {'original':'#087167','removed':'#b2603d'}
    labels = {'LayerNorm-static':'LayerNorm + 静态',
              'RMSNorm-time':'RMSNorm + 时间门', 'RMSNorm-static':'RMSNorm + 静态'}
    for axis,item in zip(axes.flat,summaries,strict=True):
        keys = ('arm','seed','fold')
        subset = [r for r in rows if all(r[k]==item[k] for k in keys)]
        for side in colors:
            group = [r for r in subset if r['side']==side]
            axis.plot([r['step'] for r in group],[r['ratio'] for r in group],'.-',
                      color=colors[side],lw=1.25,ms=3.1,label='原版' if side=='original' else '去掉归一化')
        axis.axhline(1,color='#647789',ls='--',lw=.8)
        axis.axvline(item['first_hit'],color='#087167',ls=':',lw=.9)
        axis.set_title(f"{labels[item['arm']]}  {item['seed']}/{item['fold']}",loc='left',fontsize=10.5)
        axis.set_yscale('log')
        axis.grid(axis='y',alpha=.18)
        axis.spines[['top','right']].set_visible(False)
    handles, captions = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,captions,loc='upper right',bbox_to_anchor=(.966,.925),ncol=2,frameon=False)
    fig.text(.06,.05,'横轴为 ADMM 步数，0 表示预热结束。竖线标出原版首次双命中的记录点。',color='#405e76')
    fig.savefig(out/'xor-separation.png',dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paired',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    with args.paired.open(encoding='utf8') as f:
        index = {(r['arm'],r['seed'],r['fold']):r for r in csv.DictReader(f) if r['task']=='xor'}
    summaries,factors,points = [],[],[]
    for arm in ARMS:
        for (a,s,f),row in index.items():
            if a!=arm or row['hit']!='1':
                continue
            removed = index[f"no-norm-{arm.split('-')[1]}",s,f]
            summary, parts, trajectory = compare(row,removed)
            summaries.append(summary)
            factors.extend(parts)
            points.extend(trajectory)
    assert len(summaries)==8 and len(factors)==16 and len(points)==496
    args.out.mkdir(parents=True,exist_ok=True)
    for stem,rows in [('xor-pair-summary',summaries),('xor-first-hit-factors',factors),('xor-trajectories',points)]:
        with (args.out/f'{stem}.csv').open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    render(args.out,summaries,points)
    print('Verified eight matched comparisons and 496 saved trajectory rows.')


if __name__=='__main__':
    main()
