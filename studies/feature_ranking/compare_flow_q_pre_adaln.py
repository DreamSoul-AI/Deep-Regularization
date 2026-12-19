"""Replace only RMSNorm with LayerNorm in pre-normalized Q."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from . import compare_flow_q_pre_rms as reference

prior = reference.prior
base = reference.base
cases = reference.cases
BASE_ARM = reference.ARM
ARM = 'Q-pre-adaln'
REFERENCE = Path('.tmp/flow-q-pre-rms-20261214/results/manifest.json')
INDEX = Path('docs/研究记录 Research Record/20261214-flow-q-pre-rms/paired.csv')


def make_model(dim):
    model = reference.make_model(dim)
    for i in prior.BLOCKS:
        block = model.endpoint[i]
        before = block.norm
        assert isinstance(before,nn.RMSNorm) and not before.elementwise_affine
        block.norm = nn.LayerNorm(before.normalized_shape,eps=before.eps,elementwise_affine=False)
    return model


def verify(dim):
    rms,layer = reference.make_model(dim),make_model(dim)
    torch.testing.assert_close(rms.state_dict(),layer.state_dict(),rtol=0,atol=0)
    torch.testing.assert_close(rms.column_norm(),layer.column_norm(),rtol=0,atol=0)
    x,y,t = torch.randn(5,dim),torch.randn(5,1),torch.rand(5,1)
    torch.testing.assert_close(rms.first_input(x,t,rms.gate,y),layer.first_input(x,t,layer.gate,y),rtol=0,atol=0)
    hidden,embedded_time = torch.randn(5,128)+1,torch.randn(5,16)
    for i in prior.BLOCKS:
        r,a = rms.endpoint[i],layer.endpoint[i]
        assert type(r)==type(a) and isinstance(a.norm,nn.LayerNorm)
        assert r.norm.eps==a.norm.eps and not a.norm.elementwise_affine
        torch.testing.assert_close(r.time_gate(embedded_time),a.time_gate(embedded_time),rtol=0,atol=0)
        torch.testing.assert_close(a.norm(hidden).mean(dim=-1),torch.zeros(len(hidden)),atol=1e-6,rtol=0)
        assert not torch.allclose(r(hidden,embedded_time),a(hidden,embedded_time))
    layer(x,y,t).square().mean().backward()
    for parameter in (layer.gate,layer.endpoint[2].before.weight,layer.endpoint[2].modulation.weight,
                      layer.endpoint[2].time_gate.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.norm()>0
    print('CHECK',dim,'same state, input, A, time gate and epsilon; only normalization changed',flush=True)


def protocol():
    previous = base.read(REFERENCE)
    assert previous==reference.protocol()
    with INDEX.open(encoding='utf-8') as f:
        rows={Path(r['result']).stem:r for r in csv.DictReader(f)}
    manifest_hash = base.stamp(REFERENCE)
    refs = {}
    for label,dim,case,_,_,identity in cases():
        row = rows[f'{label}-{BASE_ARM}']
        path = Path(row['result'])
        raw = base.read(path)
        assert raw['dim']==dim and raw['arm']==BASE_ARM and raw['identity']==identity
        assert raw['c']==previous['c'] and raw['manifest_sha256']==manifest_hash
        assert raw['reference']==previous['references'][label]['sha256']
        assert base.stamp(path)==row['result_sha256']
        prior.check_result(raw,case['permutation'])
        assert raw['final']['truth_ranks']==[int(row['pre_x1']),int(row['pre_x2'])]
        refs[label]=dict(path=path.as_posix(),sha256=row['result_sha256'],identity=identity)
    assert len(refs)==24
    return dict(source=base.stamp(Path(__file__)),previous=manifest_hash,index=base.stamp(INDEX),
                references=refs,arm=ARM,base_arm=BASE_ARM,
                **{k:previous[k] for k in ('gpu','torch','numpy','steps','lr','rho','c','dropout')})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for dim in reference.pairing.DIMS:
        verify(dim)
    meta=protocol()
    print('CHECK 24 archived pre-AdaRMSNorm rankings and pairing identities',flush=True)
    if args.check:
        return
    if not args.out:
        parser.error('--out required')
    assert torch.cuda.get_device_name()==meta['gpu']
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest=args.out/'manifest.json'
    if manifest.exists():
        assert base.read(manifest)==meta
    else:
        base.write_json(manifest,meta)
    stamp=base.stamp(manifest)
    for label,dim,case,train,dev,identity in cases():
        perm=case['permutation']
        ref=meta['references'][label]
        assert identity==ref['identity'] and base.stamp(Path(ref['path']))==ref['sha256']
        path=args.out/f'{label}-{ARM}.json'
        tags=dict(dim=dim,identity=identity,arm=ARM,c=meta['c'],reference=ref['sha256'],manifest_sha256=stamp)
        if path.exists():
            old=base.read(path)
            assert all(old[k]==v for k,v in tags.items())
            prior.check_result(old,perm)
            continue
        print('START',path.stem,flush=True)
        started=monotonic()
        x=torch.as_tensor(case['x'][:,perm],device='cuda',dtype=torch.float32)
        y=torch.as_tensor(2*case['y']-1,device='cuda',dtype=torch.float32)[:,None]
        model=make_model(dim).cuda()
        result=base.fit(model,x[train],y[train],x[dev],y[dev],perm,None)
        prior.check_result(result,perm)
        base.write_json(path,dict(**tags,seconds=monotonic()-started,**result))
        print('DONE',path.stem,result['warm']['truth_ranks'],'->',result['final']['truth_ranks'],flush=True)
        del model


if __name__=='__main__':
    main()
