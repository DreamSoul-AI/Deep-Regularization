"""Two single-factor follow-ups on the original pre-AdaLN G."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from . import compare_flow_g_pre_adaln as parent
from .compare_flow_adaln import NormalizedProjection

prior = parent.prior
base = parent.base
cases = parent.cases
ARMS = ('G-pre-direct8','G-pre-time-mlp')
INDEX = Path('docs/研究记录 Research Record/20261214-flow-g-pre-adaln/paired.csv')
REFERENCE = Path('.tmp/flow-g-pre-adaln-20261214/results/manifest.json')
TIME_SEED = 1402


class DirectSpatialG(NormalizedProjection):
    def __init__(self, dim):
        super().__init__(dim,'joint')
        self.endpoint=prior.ls.ResidualEndpoint(self.endpoint,'G')
        for i in prior.BLOCKS:
            old=self.endpoint[i]
            block=parent.PreAdaLNBlock((old.before,old.norm,old.modulation,old.after),'G')
            block.scale=old.scale
            self.endpoint[i]=block
        stem=self.endpoint[0]
        weight=stem.weight
        expanded=nn.Linear(dim*8+4,weight.shape[0])
        with torch.no_grad():
            blocks=weight[:,:dim*4].reshape(-1,dim,4).transpose(0,1)
            fused=blocks @ self.column_projection.transpose(1,2)
            expanded.weight[:,:dim*8].copy_(fused.transpose(0,1).reshape(-1,dim*8))
            expanded.weight[:,dim*8:].copy_(weight[:,dim*4:])
            expanded.bias.copy_(stem.bias)
        self.endpoint[0]=expanded
        del self.column_projection

    def first_input(self, x, time, gate, label=None):
        points=x.unsqueeze(-1)
        spatial=torch.cat(((-(points-self.spatial_knots).square()/.65).exp(),points),dim=-1)
        x8=(spatial*gate[:,None]).flatten(1)
        if label is None:
            y4=x.new_zeros(len(x),4)
        else:
            y8=torch.cat(((-(label-self.spatial_knots).square()/.65).exp(),label),dim=1)
            y4=y8@self.y_projection
        return torch.cat((x8,y4,self.time(time)),dim=1)

    @torch.no_grad()
    def column_norm(self):
        weight=self.endpoint[0].weight
        return weight[:,:self.dimension*8].reshape(weight.shape[0],self.dimension,8).norm(dim=(0,2))


def model_for(dim,arm):
    if arm==ARMS[0]:
        return DirectSpatialG(dim)
    assert arm==ARMS[1]
    model=parent.make_model(dim)
    torch.manual_seed(TIME_SEED)
    model.time=nn.Sequential(nn.Linear(1,128),nn.SiLU(),nn.Linear(128,16))
    return model


def verify(dim):
    ref=parent.make_model(dim)
    x,y,t=torch.randn(6,dim),torch.randn(6,1),torch.rand(6,1)
    for arm in ARMS:
        model=model_for(dim,arm)
        raw,variant=dict(ref.named_parameters()),dict(model.named_parameters())
        changed={'endpoint.0.weight','column_projection'} if arm==ARMS[0] else set()
        assert set(raw)-set(variant)==({'column_projection'} if changed else set())
        for name in raw.keys()&variant.keys()-changed:
            torch.testing.assert_close(variant[name],raw[name],rtol=0,atol=0)
        torch.testing.assert_close(model.column_norm(),ref.column_norm())
        torch.testing.assert_close(model(x,y,t),ref(x,y,t),atol=2e-6,rtol=1e-5)
        if changed:
            torch.testing.assert_close(model.first_input(x,t,model.gate,y)[:,-20:],
                                       ref.first_input(x,t,ref.gate,y)[:,-20:],atol=0,rtol=0)
            assert model.endpoint[0].in_features==dim*8+4
        else:
            assert model.endpoint[0].in_features==dim*4+4
            assert model.time(t).shape==(len(x),16)
            # Existing AdaLN time weights start at zero. Open a modulation path
            # in this disposable model to check gradients to the new encoder.
            with torch.no_grad():
                model.endpoint[2].modulation.weight.normal_(0,.01)
        model(x,y,t).square().mean().backward()
        for p in [model.gate,model.endpoint[0].weight]+list(model.time.parameters()):
            assert torch.isfinite(p.grad).all() and p.grad.norm()>0
        print('CHECK',dim,arm,'same initial prediction, score and gradients to the new paths',flush=True)


def protocol():
    previous=base.read(REFERENCE)
    assert previous==parent.protocol()
    stamp=base.stamp(REFERENCE)
    with INDEX.open(encoding='utf8') as file:
        rows={Path(r['result']).stem:r for r in csv.DictReader(file)}
    refs={}
    for label,dim,case,_,_,identity in cases():
        row=rows[f'{label}-{parent.ARM}']
        path=Path(row['result'])
        raw=base.read(path)
        assert raw['manifest_sha256']==stamp and raw['dim']==dim and raw['identity']==identity
        assert raw['c']==previous['c'] and raw['arm']==parent.ARM
        assert base.stamp(path)==row['result_sha256']
        prior.check_result(raw,case['permutation'])
        assert raw['final']['truth_ranks']==[int(row['pre_x1']),int(row['pre_x2'])]
        refs[label]=dict(path=path.as_posix(),sha256=row['result_sha256'],identity=identity)
    assert len(refs)==24
    return dict(source=base.stamp(Path(__file__)),previous=stamp,index=base.stamp(INDEX),
                references=refs,arms=list(ARMS),encoder_seed=TIME_SEED,
                **{k:previous[k] for k in ('gpu','torch','numpy','steps','lr','rho','c','dropout')})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for dim in parent.matches.DIMS:
        verify(dim)
    meta=protocol()
    print('CHECK 24 archived pre-G rankings and whole data/split pairing',flush=True)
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
        x=torch.as_tensor(case['x'][:,perm],device='cuda',dtype=torch.float32)
        y=torch.as_tensor(2*case['y']-1,device='cuda',dtype=torch.float32)[:,None]
        for arm in ARMS:
            path=args.out/f'{label}-{arm}.json'
            tags=dict(dim=dim,identity=identity,arm=arm,c=meta['c'],reference=ref['sha256'],manifest_sha256=stamp)
            if path.exists():
                raw=base.read(path)
                assert all(raw[k]==v for k,v in tags.items())
                prior.check_result(raw,perm)
                continue
            print('START',path.stem,flush=True)
            started=monotonic()
            model=model_for(dim,arm).cuda()
            result=base.fit(model,x[train],y[train],x[dev],y[dev],perm,None)
            prior.check_result(result,perm)
            base.write_json(path,dict(**tags,seconds=monotonic()-started,**result))
            print('DONE',path.stem,result['warm']['truth_ranks'],'->',result['final']['truth_ranks'],flush=True)
            del model


if __name__=='__main__':
    main()
