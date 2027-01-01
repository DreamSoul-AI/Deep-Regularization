"""Independently validate the seven-task matrix and render the measured comparisons."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def require(value,message):
    if not value:
        raise ValueError(message)


def dump(path,rows,fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def validate_score(record,budget):
    import numpy as np
    score=np.asarray(record['scores'],dtype=np.float32)
    gate=np.asarray(record['gate'],dtype=np.float32)
    norm=np.asarray(record['A'],dtype=np.float32)
    require(np.isfinite(score).all(),'Nonfinite feature score')
    require(np.array_equal(norm*np.abs(gate),score),'Score differs from A|g|')
    columns=sorted(np.argsort(-score,kind='stable')[:budget].tolist())
    require(record['columns']==columns,'Wrong selected columns')


def validate_checkpoint(path,selected,channels,d):
    import torch
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    saved=torch.load(path,map_location='cpu',weights_only=True)
    weights=saved['model']
    prefix='backbone.' if 'backbone.gate' in weights else ''
    gate=weights[prefix+'gate']
    block=weights[prefix+'endpoint.0.weight'][:,:d*channels].reshape(-1,d,channels)
    norm=block.norm(dim=(0,2))
    torch.testing.assert_close(gate,torch.tensor(selected['gate']),rtol=0,atol=0)
    torch.testing.assert_close(norm,torch.tensor(selected['A']),rtol=1e-5,atol=1e-7)
    return digest,float(saved['c'])


def collect(root,allow_incomplete):
    protocol=read(root/'protocol.json')
    for filename,digest in protocol['source_sha256'].items():
        with Path(filename).open('rb') as f:
            require(hashlib.file_digest(f,'sha256').hexdigest()==digest,'Training source changed: '+filename)
    tasks,methods=protocol['datasets'],protocol['methods']
    rows,missing,selections,checkpoints=[],[],[],{}
    for task in tasks:
        folder=root/task
        meta=read(folder/'input.json')
        k=meta['original_width']
        for method in methods:
            path=folder/f'{method}.json'
            if not path.exists():
                missing.append(dict(dataset=task,method=method,part='selector'))
                continue
            selector=read(path)
            chosen=selector['selected']
            columns=chosen['columns']
            budget=meta['expanded_width'] if method=='all' else k
            require(len(columns)==budget and columns==sorted(set(columns)),'Invalid selection budget')
            require(all(0<=v<meta['expanded_width'] for v in columns),'Column outside input')
            if 'scores' in chosen:
                validate_score(chosen,k)
                if 'candidates' in selector:
                    candidates=selector['candidates']
                    losses=[v['validation_loss'] for v in candidates]
                    require(len(losses)==3 and all(math.isfinite(v) for v in losses),'Incomplete Auto path')
                    index=min(range(3),key=lambda i:losses[i])
                    require(index==selector['selected_index'] and selector['grid'][index]==selector['selected_c'],'Auto selection mismatch')
                    require(candidates[index]['scores']==chosen['scores'],'Selected result mismatch')
                checkpoint=folder/f'{method}-selected.pt'
                digest,c=validate_checkpoint(checkpoint,chosen,4 if method.endswith('-raw') else 32,meta['expanded_width'])
                require(c==selector['selected_c'],'Checkpoint penalty mismatch')
                checkpoints[str(checkpoint)]=digest
                if method.endswith('-noadmm'):
                    parent=read(folder/(method.removesuffix('-noadmm')+'.json'))
                    require(selector['warmup']==parent['warmup'],'NoADMM warm checkpoint differs')
                    require(selector['admm_updates']==0 and c==0,'NoADMM changed its definition')
            selections.append(dict(dataset=task,method=method,selected_columns=' '.join(map(str,columns)),
                retained_original=sum(v<k for v in columns),budget=budget,
                selected_c=selector.get('selected_c',selector.get('extra',{}).get('selected_lambda','')),
                selector_seconds=selector.get('seconds','')))
            for seed in (1,2,3):
                file=folder/'downstream'/f'{method}-seed{seed}.json'
                if not file.exists():
                    missing.append(dict(dataset=task,method=method,part=f'downstream seed{seed}'))
                    continue
                r=read(file)
                contract=r['contract']
                require(contract['metadata']==meta and contract['columns']==columns and contract['seed']==seed,'Downstream identity mismatch')
                points=r['validation']
                require([v['epoch'] for v in points]==[5,20,40],'Wrong epoch grid')
                best=max(points,key=lambda v:v['scores']['accuracy'])
                require(best['epoch']==r['selected_epoch'],'Wrong validation epoch')
                accuracy=r['test']['accuracy']
                require(math.isfinite(accuracy) and 0<=accuracy<=1,'Invalid test accuracy')
                signature=[(v['batch_rng'],v['dropout']) for v in points]
                all_file=folder/'downstream'/f'all-seed{seed}.json'
                if all_file.exists():
                    all_record=read(all_file)
                    require(contract['init']==all_record['contract']['init'],'Unmatched initial weights')
                    require(signature==[(v['batch_rng'],v['dropout']) for v in all_record['validation']],'Unmatched batch/dropout random stream')
                rows.append(dict(dataset=task,method=method,seed=seed,accuracy_pct=100*accuracy,
                    selected_epoch=r['selected_epoch'],init=contract['init'],seconds=r.get('seconds','')))
    if not allow_incomplete:
        require(not missing,'Incomplete experiment matrix')
        require(len(rows)==len(tasks)*len(methods)*3,'Wrong result count')
    return protocol,rows,selections,missing,checkpoints


def render(output,tasks,means):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    names=('direct_ce','gaussian_endpoint_mse','discrete_posterior_ce')
    labels=('CE','Continuous Flow','Discrete Flow')
    colors=('#277DA1','#F8961E','#9B5DE5')
    fig,axes=plt.subplots(1,2,figsize=(14,4.5),layout='constrained')
    for name,label,color in zip(names,labels,colors):
        vals=[means[(task,name)]-means[(task,'all')] for task in tasks]
        axes[0].plot(tasks,vals,'o-',label=label,color=color)
        delta=[means[(task,name)]-means[(task,'direct_ce')] for task in tasks]
        axes[1].plot(tasks,delta,'o-',label=label,color=color)
    for ax,title in zip(axes,('Selected features vs all features','Generative objective vs CE selection')):
        ax.axhline(0,color='gray',linewidth=.8)
        ax.set_title(title); ax.set_ylabel('Paired accuracy difference (percentage points)')
        ax.tick_params(axis='x',rotation=30); ax.legend()
    fig.savefig(output/'main.png',dpi=180); fig.savefig(output/'main.svg'); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,4.5),layout='constrained')
    for ax,suffix,title in zip(axes,('-noadmm','-raw'),('ADMM vs same-checkpoint no ADMM','Gaussian mapping vs raw/time mapping')):
        for name,label,color in zip(names,labels,colors):
            vals=[means[(task,name)]-means[(task,name+suffix)] for task in tasks]
            ax.plot(tasks,vals,'o-',label=label,color=color)
        ax.axhline(0,color='gray',linewidth=.8); ax.set_title(title)
        ax.set_ylabel('Paired accuracy difference (percentage points)'); ax.tick_params(axis='x',rotation=30); ax.legend()
    fig.savefig(output/'ablations.png',dpi=180); fig.savefig(output/'ablations.svg'); plt.close(fig)


def main():
    cli=argparse.ArgumentParser(__doc__)
    cli.add_argument('--root',required=True,type=Path)
    cli.add_argument('--output',required=True,type=Path)
    cli.add_argument('--allow-incomplete',action='store_true')
    args=cli.parse_args()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import torch
    torch.set_num_threads(1)
    protocol,rows,selections,missing,checkpoints=collect(args.root,args.allow_incomplete)
    args.output.mkdir(exist_ok=True,parents=True)
    dump(args.output/'paired.csv',rows,['dataset','method','seed','accuracy_pct','selected_epoch','init','seconds'])
    dump(args.output/'selections.csv',selections,['dataset','method','selected_columns','retained_original','budget','selected_c','selector_seconds'])
    dump(args.output/'missing.csv',missing,['dataset','method','part'])
    averages=[]; means={}
    for task in protocol['datasets']:
        for method in protocol['methods']:
            values=[r['accuracy_pct'] for r in rows if r['dataset']==task and r['method']==method]
            if len(values)==3:
                means[task,method]=mean(values)
                averages.append(dict(dataset=task,method=method,accuracy_pct=mean(values),initialization_sd=stdev(values)))
    dump(args.output/'means.csv',averages,['dataset','method','accuracy_pct','initialization_sd'])
    if not missing:
        render(args.output,protocol['datasets'],means)
    (args.output/'audit.json').write_text(json.dumps(dict(complete=not missing,
        evaluated_rows=len(rows),expected_rows=336,missing=len(missing),
        checkpoint_sha256=checkpoints,source_protocol_sha256=hashlib.sha256((args.root/'protocol.json').read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    print(json.dumps(dict(complete=not missing,evaluated_rows=len(rows),missing=len(missing))))


if __name__=='__main__':
    main()
