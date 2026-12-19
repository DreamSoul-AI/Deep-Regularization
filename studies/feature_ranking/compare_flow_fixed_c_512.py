"""A single legacy C across 512-column folds and models; no validation selection."""
import argparse
from pathlib import Path

import torch
import numpy as np

from .compare_flow_backbones_512 import (
    DIM, POST, H3Projection, NormalizedProjection, paired_cases, stamp, read, write_json,
    score_model, core, constant, BASE_LR, label_noise,
)
from .compare_flow_local_time import GaussianEndpoint
from .compare_gaussian_flow_projected_time import GlobalTimeProjection
from .compare_grouped_flow import warmup

C = 0.021935347467660904
MODELS = dict(joint=lambda: NormalizedProjection(DIM,'joint'),
              scalar=lambda: H3Projection(DIM,'scalar'),
              x8=lambda: GaussianEndpoint(8,DIM),
              project=lambda: GlobalTimeProjection(DIM))


def fit(model, x, y, vx, vy, perm, archived):
    opt, xmse = warmup(model,x,y,vx,1500,3000)
    times, noisy = label_noise(vy,691,4)
    truth = np.argsort(perm)[:2].tolist()
    points = []

    @torch.no_grad()
    def evaluate():
        mse = torch.stack([(model(vx,yt,t)-vy).square().mean() for yt,t in zip(noisy,times)])
        return dict(dev=mse.mean().item(), **score_model(model,perm))

    @torch.no_grad()
    def observe(step,z,dual,old_z,old_dual):
        g = model.gate.detach()
        a = model.column_norm()
        scores = g.abs()*a
        ranking = np.argsort(-scores.cpu().numpy(),kind='stable')
        rival = next(j for j in ranking.tolist() if j not in truth)
        idx = truth + [rival]
        values = dict(g=g,a=a,score=scores)
        if step:
            assert old_dual is not None
            threshold = (C/(a+1e-8)).clamp(*core.SOFT_PENALTY_BOUNDS)/core.RHO
            values.update(threshold=threshold,prox_input=g+old_dual,z=z)
        points.append(dict(step=step, ranks=(np.argsort(ranking)[idx]+1).tolist(),
                           ids=(perm[idx]+1).tolist(),active_z=int(z.count_nonzero()) if step else None,
                           **{field:val[idx].cpu().tolist() for field,val in values.items()}))

    initial = evaluate()
    if archived is not None:
        assert archived['warm']['scores']==initial['scores']
        assert archived['warm']['points'][-1]['dev']==initial['dev']
        assert archived['x_validation_mse']==xmse
    core.fit_label_segment_cuda(
        model,x,y,opt,constant(opt),torch.Generator().manual_seed(77),6000,c=C,
        objective=core.clean_y_objective,raw_features=True,observe=observe,observed_steps=(0,*POST))
    final = evaluate()
    assert [p['step'] for p in points]==[0,*sorted(POST)]
    assert points[-1]['ranks'][:2]==final['truth_ranks']
    return dict(x_validation_mse=xmse,warm=initial,final=final,points=points)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.25)
    prev=read(args.previous/'manifest.json')
    assert prev['dimension']==DIM and prev['steps']==[1500,3000,6000]
    assert prev['gpu']==torch.cuda.get_device_name() and prev['torch']==str(torch.__version__)
    assert prev['numpy']==np.__version__ and prev['lr']==BASE_LR and prev['rho']==core.RHO
    for name,sha in prev['sources'].items():
        path=Path('src/deep_regularization')/name if name=='feature_selection_data.py' else Path(__file__).with_name(name)
        assert stamp(path)==sha,name
    manifest=dict(previous=prev,c=C,source=stamp(Path(__file__)),post_dropout=0,warm_dropout=.5)
    args.out.mkdir(parents=True,exist_ok=True)
    mpath=args.out/'manifest.json'
    if mpath.exists():
        assert read(mpath)==manifest
    else:
        write_json(mpath,manifest)
    for task in ('ring','xor'):
        for seed in (8,9,7):
            for case,train,dev,identity in paired_cases(seed,task):
                base=f"{task}-seed{seed}-fold{identity['fold']}"
                perm=case['permutation']
                x=torch.as_tensor(case['x'][:,perm],device='cuda',dtype=torch.float32)
                y=torch.as_tensor(2*case['y']-1,device='cuda',dtype=torch.float32)[:,None]
                for name in (MODELS if task=='ring' else ('joint','scalar')):
                    key=f'{base}-{name}'
                    dest=args.out/f'{key}.json'
                    src=args.previous/f'{key}.json'
                    archive=read(src) if name in ('joint','scalar') else None
                    if archive:
                        assert archive['identity']==identity
                    reference=stamp(src) if archive else None
                    if dest.exists():
                        saved=read(dest)
                        assert saved['identity']==identity and saved['reference']==reference and saved['c']==C
                        continue
                    print('START',key,flush=True)
                    result=fit(MODELS[name]().cuda(),x[train],y[train],x[dev],y[dev],perm,archive)
                    write_json(dest,dict(identity=identity,model=name,c=C,reference=reference,**result))
                    print('DONE',key,result['warm']['truth_ranks'],'->',result['final']['truth_ranks'],
                          result['final']['dev'],flush=True)


if __name__=='__main__':
    main()
