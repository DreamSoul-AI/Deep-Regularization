"""Move Q's AdaRMSNorm ahead of its Linear, preserving the direct time residual gate."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from . import compare_flow_g_local_time_2048 as pairing

prior = pairing.prior
base = pairing.base
cases = pairing.cases
ARM = 'Q-pre-rms'
BASE_ARM = 'Q'


class PreAdaRMSBlock(prior.q.DirectTimeBlock):
    def forward(self, h, t):
        gamma,beta = self.modulation(t).chunk(2,dim=-1)
        normalized = self.norm(h)*(1+gamma)+beta
        return h+self.time_gate(t)*self.after(self.before(normalized))


def make_model(dim):
    model = prior.model_for(dim,BASE_ARM)
    for i in prior.BLOCKS:
        model.endpoint[i] = PreAdaRMSBlock(model.endpoint[i])
    return model


def verify(dim):
    old,new = prior.model_for(dim,BASE_ARM),make_model(dim)
    torch.testing.assert_close(old.state_dict(),new.state_dict(),rtol=0,atol=0)
    torch.testing.assert_close(old.column_norm(),new.column_norm(),rtol=0,atol=0)
    x,y,t = torch.randn(5,dim),torch.randn(5,1),torch.rand(5,1)
    torch.testing.assert_close(old.first_input(x,t,old.gate,y),new.first_input(x,t,new.gate,y),rtol=0,atol=0)
    for i in prior.BLOCKS:
        block = new.endpoint[i]
        assert isinstance(block.norm,nn.RMSNorm)
        assert isinstance(block.after,nn.SiLU)
        h,e = torch.randn(5,128),torch.randn(5,16)
        assert torch.equal(old.endpoint[i].time_gate(e),block.time_gate(e))
        gamma,beta = block.modulation(e).chunk(2,dim=-1)
        expected = h+block.time_gate(e)*block.after(block.before(block.norm(h)*(1+gamma)+beta))
        torch.testing.assert_close(block(h,e),expected,rtol=0,atol=0)
        assert not torch.allclose(block(h,e),old.endpoint[i](h,e))
    new(x,y,t).square().mean().backward()
    for p in (new.gate,new.endpoint[2].before.weight,new.endpoint[2].modulation.weight,
              new.endpoint[2].time_gate.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0
    print('CHECK',dim,'same init, input, and A, with Q time gate and moved AdaRMSNorm',flush=True)


def protocol():
    previous = base.read(pairing.PREVIOUS)
    assert previous==prior.protocol()
    with pairing.INDEX.open(encoding='utf-8-sig') as f:
        index={Path(r['path']).stem:r for r in csv.DictReader(f)
               if r['arm']==BASE_ARM and int(r['dim']) in pairing.DIMS}
    references = {}
    for label,dim,case,_,_,identity in cases():
        row=index[f'{label}-{BASE_ARM}']
        path=Path(row['path'])
        raw=base.read(path)
        assert raw['dim']==dim and raw['arm']==BASE_ARM
        assert raw['identity']==identity==previous['inputs'][label] and raw['c']==previous['c']
        assert base.stamp(path)==row['sha256']
        prior.check_result(raw,case['permutation'])
        assert raw['final']['truth_ranks']==[int(row['x1']),int(row['x2'])]
        references[label]=dict(path=path.as_posix(),sha256=row['sha256'],identity=identity)
    assert len(references)==24
    return dict(source=base.stamp(Path(__file__)),previous=base.stamp(pairing.PREVIOUS),
                index=base.stamp(pairing.INDEX),references=references,arm=ARM,base_arm=BASE_ARM,
                **{k:previous[k] for k in ('gpu','torch','numpy','steps','lr','rho','c','dropout')})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for dim in pairing.DIMS:
        verify(dim)
    meta=protocol()
    print('CHECK 24 archived Q rankings and shared fold/data identities',flush=True)
    if args.check:
        return
    if not args.out:
        parser.error('--out is required')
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
