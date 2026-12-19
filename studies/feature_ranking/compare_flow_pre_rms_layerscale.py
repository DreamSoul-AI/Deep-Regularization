"""Complete the factorial comparison of pre-normalization and residual scaling."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from . import compare_flow_g_pre_adaln as g
from . import compare_flow_q_pre_adaln as q_layer
from . import compare_flow_q_pre_rms as q_rms

prior = g.prior
base = g.base
cases = g.cases
ARM = 'pre-rms-layerscale'
ROOT = Path('docs/研究记录 Research Record')
CONTROLS = {
    'LayerNorm-static': (g, 'flow-g-pre-adaln', g.ARM),
    'LayerNorm-time': (q_layer, 'flow-q-pre-adaln', q_layer.ARM),
    'RMSNorm-time': (q_rms, 'flow-q-pre-rms', q_rms.ARM),
}


def make_model(dim):
    model = g.make_model(dim)
    for i in prior.BLOCKS:
        block = model.endpoint[i]
        norm = block.norm
        block.norm = nn.RMSNorm(norm.normalized_shape,eps=norm.eps,elementwise_affine=False)
    return model


def verify(dim):
    model = make_model(dim)
    static = g.make_model(dim)
    dynamic = q_rms.make_model(dim)
    torch.testing.assert_close(static.state_dict(),model.state_dict(),rtol=0,atol=0)
    new,old = dict(model.named_parameters()),dict(dynamic.named_parameters())
    assert new.keys()-old.keys()=={f'endpoint.{i}.scale' for i in prior.BLOCKS}
    assert old.keys()-new.keys()=={f'endpoint.{i}.time_gate.{k}' for i in prior.BLOCKS for k in ('weight','bias')}
    for name in new.keys()&old.keys():
        torch.testing.assert_close(new[name],old[name],rtol=0,atol=0)
    x,y,t = torch.randn(5,dim),torch.randn(5,1),torch.rand(5,1)
    torch.testing.assert_close(model.first_input(x,t,model.gate,y),dynamic.first_input(x,t,dynamic.gate,y),rtol=0,atol=0)
    torch.testing.assert_close(model.column_norm(),dynamic.column_norm(),rtol=0,atol=0)
    torch.testing.assert_close(model(x,y,t),dynamic(x,y,t),rtol=0,atol=0)
    for i in prior.BLOCKS:
        block,other = model.endpoint[i],dynamic.endpoint[i]
        assert isinstance(block.norm,nn.RMSNorm) and block.norm.eps==other.norm.eps
        h,e = torch.randn(5,128),torch.randn(5,16)
        gamma,beta = block.modulation(e).chunk(2,dim=-1)
        expected = h+block.scale*block.after(block.before(block.norm(h)*(1+gamma)+beta))
        torch.testing.assert_close(block(h,e),expected,rtol=0,atol=0)
        assert block.scale.shape==(128,) and torch.all(block.scale==.1)
    model(x,y,t).square().mean().backward()
    for p in (model.gate,model.endpoint[2].scale,model.endpoint[2].modulation.weight):
        assert torch.isfinite(p.grad).all() and p.grad.norm()>0
    print('CHECK',dim,'Q pre-RMS initial predictions and A match; time modulation remains trainable',flush=True)


def protocol():
    reference=q_layer.protocol()
    specs={}
    indices={}
    for name,(module,folder,arm) in CONTROLS.items():
        path=Path(f'.tmp/{folder}-20261214/results/manifest.json')
        meta=base.read(path)
        assert meta['arm']==arm and meta['source']==base.stamp(Path(module.__file__))
        keys=('gpu','torch','numpy','steps','lr','rho','c','dropout')
        assert all(meta[k]==reference[k] for k in keys)
        index=ROOT/f'20261214-{folder}'/'paired.csv'
        with index.open(encoding='utf8') as f:
            indices[name]={Path(r['result']).stem:r for r in csv.DictReader(f)}
        specs[name]=dict(manifest=path.as_posix(),manifest_sha256=base.stamp(path),
                         index=index.as_posix(),index_sha256=base.stamp(index))
    refs={}
    for label,dim,case,_,_,identity in cases():
        refs[label]={}
        for name,(_,_,arm) in CONTROLS.items():
            row=indices[name][f'{label}-{arm}']
            path=Path(row['result'])
            raw=base.read(path)
            assert raw['dim']==dim and raw['identity']==identity and raw['arm']==arm and raw['c']==reference['c']
            assert raw['manifest_sha256']==specs[name]['manifest_sha256']
            assert base.stamp(path)==row['result_sha256']
            prior.check_result(raw,case['permutation'])
            assert raw['final']['truth_ranks']==[int(row['pre_x1']),int(row['pre_x2'])]
            refs[label][name]=dict(path=path.as_posix(),sha256=row['result_sha256'])
    assert len(refs)==24 and all(len(r)==3 for r in refs.values())
    return dict(source=base.stamp(Path(__file__)),arm=ARM,control_specs=specs,references=refs,
                **{k:reference[k] for k in keys})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for dim in g.matches.DIMS:
        verify(dim)
    meta=protocol()
    print('CHECK 72 archived rankings in the 24 matching folds',flush=True)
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
        path=args.out/f'{label}-{ARM}.json'
        tags=dict(dim=dim,identity=identity,arm=ARM,c=meta['c'],manifest_sha256=stamp)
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
