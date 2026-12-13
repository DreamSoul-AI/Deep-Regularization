"""Compare direct Y regression to conditional Y denoising on the same pre-G."""
import argparse
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_g_pre_input_time as pair
from .check_adamw_admm_lr import constant
from .check_flow_fisher_init import score_model
from .compare_grouped_flow import pretrain_x

base = pair.base
prior = pair.prior
ARM = 'G-pre-direct-y'


def cases():
    yield from (case for case in pair.cases() if case[1]==2048)


def fit(model,x,y,vx,vy,perm):
    xmse=pretrain_x(model,x,vx,1500)
    print(f'X pretraining complete: validation MSE {xmse:.6f}',flush=True)
    core=base.core
    opt=core.cuda_optimizer(model.parameters(),learning_rate=base.BASE_LR)
    # Same warm-up dropout, row sequence, and optimizer as the FM reference.
    keep=torch.rand((3000,model.dimension),generator=torch.Generator().manual_seed(19))>.5
    offset=keep.to(x)*2-1
    core.fit_label_segment_cuda(model,x,y,opt,constant(opt),torch.Generator().manual_seed(17),3000,
                                objective=core.clean_y_objective,raw_features=True,supervised=True,
                                gate_noise=offset,relative_gate_noise=True)
    points=[]
    true=np.argsort(perm)[:2].tolist()

    @torch.no_grad()
    def evaluate():
        zero=torch.zeros_like(vy)
        return dict(dev=(model(vx,zero,zero)-vy).square().mean().item(),**score_model(model,perm))

    @torch.no_grad()
    def observe(step,z,dual,old_z,old_dual):
        gate=model.gate.detach()
        column_norm=model.column_norm()
        scores=gate.abs()*column_norm
        order=np.argsort(-scores.cpu().numpy(),kind='stable')
        rivals=[*true,next(j for j in order if perm[j]>=2)]
        values=dict(g=gate,a=column_norm,score=scores)
        if step:
            threshold=(base.C/(column_norm+1e-8)).clamp(*core.SOFT_PENALTY_BOUNDS)/core.RHO
            values.update(threshold=threshold,prox_input=gate+old_dual,z=z)
        points.append(dict(step=step,ids=(perm[rivals]+1).tolist(),
                           ranks=(np.argsort(order)[rivals]+1).tolist(),
                           active_z=int(z.count_nonzero()) if step else None,
                           **{key:v[rivals].cpu().tolist() for key,v in values.items()}))

    warm=evaluate()
    core.fit_label_segment_cuda(model,x,y,opt,constant(opt),torch.Generator().manual_seed(77),6000,
                                c=base.C,objective=core.clean_y_objective,raw_features=True,supervised=True,
                                observe=observe,observed_steps=(0,*base.POST))
    return dict(x_validation_mse=xmse,warm=warm,final=evaluate(),points=points)


def protocol():
    meta=pair.protocol()
    meta['pair_source']=meta['source']
    meta['source']=base.stamp(Path(__file__))
    meta['arm']=ARM
    del meta['arms'],meta['encoder_seed']
    meta['references']={k:v for k,v in meta['references'].items() if k.startswith('2048-')}
    assert len(meta['references'])==12
    return meta


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    meta=protocol()
    model=pair.parent.make_model(2048)
    x=torch.randn(4,2048)
    zero=torch.zeros(4,1)
    inputs=model.first_input(x,zero,model.gate,zero)
    torch.testing.assert_close(model(x,zero,zero),model.endpoint(inputs),rtol=0,atol=0)
    print('CHECK t=0 and Y_t=0 remove the Y bypass; only the fixed X-conditioned model predicts',flush=True)
    if args.check:
        return
    if not args.out:
        ap.error('--out required')
    assert torch.cuda.get_device_name()==meta['gpu']
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest=args.out/'manifest.json'
    if manifest.exists():
        assert base.read(manifest)==meta
    else:
        base.write_json(manifest,meta)
    stamp=base.stamp(manifest)
    del model
    for key,dim,case,train,dev,identity in cases():
        perm=case['permutation']
        ref=meta['references'][key]
        assert identity==ref['identity'] and base.stamp(Path(ref['path']))==ref['sha256']
        path=args.out/f'{key}-{ARM}.json'
        tags=dict(dim=dim,identity=identity,arm=ARM,c=meta['c'],reference=ref['sha256'],manifest_sha256=stamp)
        if path.exists():
            previous=base.read(path)
            assert all(previous[k]==v for k,v in tags.items())
            prior.check_result(previous,perm)
            continue
        print('START',path.stem,flush=True)
        x=torch.as_tensor(case['x'][:,perm],device='cuda',dtype=torch.float32)
        y=torch.as_tensor(2*case['y']-1,device='cuda',dtype=torch.float32)[:,None]
        model=pair.parent.make_model(dim).cuda()
        result=fit(model,x[train],y[train],x[dev],y[dev],perm)
        prior.check_result(result,perm)
        base.write_json(path,dict(**tags,**result))
        print('DONE',path.stem,result['warm']['truth_ranks'],'->',result['final']['truth_ranks'],flush=True)
        del model


if __name__=='__main__':
    main()
