"""CPU-only post-hoc analysis of saved pools; benchmark truth never feeds training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def labels_from_coordinates(task, xy):
    # Inputs were scaled from U[0,1] to [-1,1] before the saved model permutation.
    if task=='ring':
        return (np.abs(np.sqrt(np.square(xy).sum(1))/2-.35)<=.1151).astype(np.int64)
    if task=='xor':
        return (xy[:,0]*(-xy[:,1])>=0).astype(np.int64)
    raise ValueError(task)


def main(root,output):
    torch.set_num_threads(1)
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    protocol=dict(scope='saved selected-final-C models and pools, all 36 paired cases, CPU only',
        exemplars='seed0/fold0 for both tasks fixed before reading pool quality; not chosen by truth',
        evaluation='known benchmark label formula, original-coordinate order; diagnostic only',
        primary_quality='condition Y used by Y auxiliary training versus benchmark label, on true-coordinate in-box rows',
        excluded='no new samples, forward model inference, training, GPU, C selection or outcome replacement',
        contract_sha256=hashlib.sha256((root/'contract.json').read_bytes()).hexdigest(),
        benchmark_source_sha256=hashlib.sha256(Path('src/deep_regularization/feature_selection_data.py').read_bytes()).hexdigest())
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    quality=[];transitions=[];examples={};trajectories=[];source_checks=[]
    for cell in read(root/'cells.json'):
        folder=root/cell['name'];complete=read(folder/'complete.json')
        with np.load(cell['path'],allow_pickle=False) as data:
            permutation=data['permutation'];support=data['support'].tolist()
            original_true=[int(np.flatnonzero(permutation==j)[0]) for j in (0,1)]
            raw=data['x'][:,permutation];y=data['y']
            oracle=labels_from_coordinates(cell['task'],raw[:,original_true])
            assert np.array_equal(oracle,y),'Benchmark formula or scaling does not match original data'
            source_checks.append(dict(case=cell['name'],rows=len(y),formula_matches=True))
            if cell['seed']==cell['fold']==0:
                examples[(cell['task'],'real')]=(raw[cell['fit']][:,original_true],y[cell['fit']],None)
        for selected in complete['arms']:
            arm=selected['arm'];ci=selected['c_index'];record=read(folder/f'{arm}-c{ci}.json')
            rounds=record['rounds'];assert rounds==selected['rounds']
            mapped=[]
            for row in rounds:
                ranks=dict(zip(support,row['truth_ranks']))
                rr=[ranks[j] for j in original_true];mapped.append(rr)
                trajectories.append(dict(task=cell['task'],seed=cell['seed'],fold=cell['fold'],arm=arm,
                    round=row['round'],c_index=ci,c=record['c'],r0=rr[0],r1=rr[1],worse=max(rr),both=int(max(rr)<=2)))
                if not row['round'] or arm=='original':continue
                path=folder/row['checkpoint'];pool_path=path.with_name(path.stem+'-pool.pt')
                pool=torch.load(pool_path,map_location='cpu',weights_only=False)
                sx=pool['x'].numpy();condition=pool['condition_y'].numpy();regenerated=pool['regenerated_y'].numpy()
                assert sx.shape==(512,512) and np.isfinite(sx).all()
                xy=sx[:,original_true];truth=labels_from_coordinates(cell['task'],xy)
                inside=(np.abs(xy)<=1).all(1)
                q=dict(task=cell['task'],seed=cell['seed'],fold=cell['fold'],arm=arm,round=row['round'],
                    c_index=ci,c=record['c'],rows=512,dimension=512,in_box_rows=int(inside.sum()),
                    condition_matches=int((condition==truth).sum()),
                    condition_matches_in_box=int(((condition==truth)&inside).sum()),
                    true_ones_in_box=int((truth*inside).sum()),
                    condition_ones_in_box=int((condition*inside).sum()),
                    true_positive_in_box=int(((condition==1)&(truth==1)&inside).sum()),
                    true_negative_in_box=int(((condition==0)&(truth==0)&inside).sum()),
                    regenerated_matches_in_box=int(((regenerated==truth)&inside).sum()),
                    teacher_condition_matches=int((regenerated==condition).sum()),
                    condition_ones=int(condition.sum()),regenerated_ones=int(regenerated.sum()),
                    entry_outside_box=float((np.abs(sx)>1).mean()),
                    pool_path=str(pool_path),pool_sha256=hashlib.sha256(pool_path.read_bytes()).hexdigest())
                quality.append(q)
                if cell['seed']==cell['fold']==0 and arm=='bootstrap':
                    examples[(cell['task'],row['round'])]=(xy,condition,q)
            for k in (1,2,3):
                previous,current=rounds[k-1],rounds[k]
                noise=[j for j in range(512) if j not in support]
                strongest=max(noise,key=lambda j:current['scores'][j])
                transitions.append(dict(task=cell['task'],seed=cell['seed'],fold=cell['fold'],arm=arm,
                    c_index=ci,c=record['c'],from_round=k-1,to_round=k,
                    previous_ranks=mapped[k-1],current_ranks=mapped[k],
                    previous_worse=max(mapped[k-1]),current_worse=max(mapped[k]),
                    lost=int(max(mapped[k-1])<=2<max(mapped[k])),
                    gained=int(max(mapped[k])<=2<max(mapped[k-1])),
                    previous_gap=previous['weakest_truth_minus_strongest_noise'],
                    current_gap=current['weakest_truth_minus_strongest_noise'],
                    previous_g=[previous['gate'][j] for j in original_true],
                    current_g=[current['gate'][j] for j in original_true],
                    previous_A=[previous['A'][j] for j in original_true],
                    current_A=[current['A'][j] for j in original_true],
                    strongest_noise_model_column=strongest,strongest_noise_original_column=int(permutation[strongest]),
                    checkpoint=current['checkpoint'],checkpoint_sha256=current['checkpoint_sha256']))
    aggregate=[]
    for task in ('ring','xor'):
        for arm in ('real_control','bootstrap'):
            for k in (1,2,3):
                rows=[q for q in quality if q['task']==task and q['arm']==arm and q['round']==k]
                inside=sum(q['in_box_rows'] for q in rows)
                positives=sum(q['true_ones_in_box'] for q in rows)
                negatives=inside-positives
                expected=sum((q['true_ones_in_box']*q['condition_ones_in_box']+
                    (q['in_box_rows']-q['true_ones_in_box'])*(q['in_box_rows']-q['condition_ones_in_box']))/
                    q['in_box_rows'] for q in rows)
                aggregate.append(dict(task=task,arm=arm,round=k,folds=len(rows),rows=sum(q['rows'] for q in rows),
                    in_box_rows=inside,
                    condition_agreement_in_box=sum(q['condition_matches_in_box'] for q in rows)/inside,
                    within_pool_shuffle_expected_agreement=expected/inside,
                    condition_balanced_accuracy_in_box=.5*(sum(q['true_positive_in_box'] for q in rows)/positives+
                        sum(q['true_negative_in_box'] for q in rows)/negatives),
                    regenerated_agreement_in_box=sum(q['regenerated_matches_in_box'] for q in rows)/inside,
                    teacher_condition_agreement=sum(q['teacher_condition_matches'] for q in rows)/sum(q['rows'] for q in rows),
                    entry_outside_box_mean=float(np.mean([q['entry_outside_box'] for q in rows]))))
    changes=[]
    for task in ('ring','xor'):
        for arm in ('original','real_control','bootstrap'):
            for k in (1,2,3):
                rows=[r for r in transitions if r['task']==task and r['arm']==arm and r['to_round']==k]
                changes.append(dict(task=task,arm=arm,to_round=k,lost=sum(r['lost'] for r in rows),
                    gained=sum(r['gained'] for r in rows),
                    rank_improved=sum(r['current_worse']<r['previous_worse'] for r in rows),
                    rank_worsened=sum(r['current_worse']>r['previous_worse'] for r in rows),
                    previous_mean=float(np.mean([r['previous_worse'] for r in rows])),
                    current_mean=float(np.mean([r['current_worse'] for r in rows]))))
    assert len(quality)==216 and len(transitions)==324 and len(source_checks)==36
    for name,rows in [('pool-quality.csv',quality),('rank-transitions.csv',transitions),('trajectories.csv',trajectories)]:
        with (output/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(protocol=protocol,source_checks=source_checks,quality=aggregate,changes=changes,
                 lost_cases=[r for r in transitions if r['lost']],pools_checked=len(quality),
                 no_new_training=True)
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(2,4,figsize=(15,7),constrained_layout=True)
    for ti,task in enumerate(('ring','xor')):
        limit=max(1.1,max(float(np.abs(examples[(task,k)][0]).max()) for k in ('real',1,2,3)))*1.04
        for ki,key in enumerate(('real',1,2,3)):
            xy,labels,q=examples[(task,key)];ax=axes[ti,ki]
            ax.scatter(xy[:,0],xy[:,1],c=labels,cmap='coolwarm',vmin=0,vmax=1,s=8,alpha=.65,linewidths=0)
            ax.plot([-1,1,1,-1,-1],[-1,-1,1,1,-1],color='black',lw=.6,ls='--')
            if task=='ring':
                for radius in (.4698,.9302):ax.add_patch(plt.Circle((0,0),radius,fill=False,color='black',lw=.7))
            else:ax.axhline(0,color='black',lw=.6);ax.axvline(0,color='black',lw=.6)
            title=f'{task.upper()}: real train (n={len(xy)})' if key=='real' else f'{task.upper()}: generated round {key} (n=512)'
            if q:title+=f"\nCondition-label agreement in box: {q['condition_matches_in_box']/q['in_box_rows']:.1%}"
            ax.set(title=title,xlabel='Original true feature X0',ylabel='Original true feature X1',xlim=(-limit,limit),ylim=(-limit,limit))
            ax.set_aspect('equal',adjustable='box')
    fig.suptitle('Saved 512-D samples projected onto the two true coordinates | fixed seed 0, Fold 0\nColors: real Y or condition Y used to train the Y model; outlines: benchmark boundaries',fontsize=12)
    fig.savefig(output/'real-vs-generated.png',dpi=150);fig.savefig(output/'real-vs-generated.svg');plt.close(fig)
    print(json.dumps(dict(pools=len(quality),changes=changes,quality=aggregate),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();main(args.input,args.output)
