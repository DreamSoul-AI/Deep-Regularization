"""Move only AdaLN ahead of the linear transform in each original G residual branch."""
import argparse
from pathlib import Path
from time import monotonic

import torch

from . import compare_flow_g_local_time_2048 as matches

prior = matches.prior
base = matches.base
cases = matches.cases
ARM = 'G-pre-adaln'


class PreAdaLNBlock(prior.ls.ResidualBlock):
    def forward(self, h, t):
        gamma, beta = self.modulation(t).chunk(2,dim=-1)
        normalized = self.norm(h) * (1 + gamma) + beta
        return h + self.scale * self.after(self.before(normalized))


def make_model(dim):
    model = prior.model_for(dim,'G')
    for i in prior.BLOCKS:
        old = model.endpoint[i]
        block = PreAdaLNBlock((old.before,old.norm,old.modulation,old.after),'G')
        block.scale = old.scale
        model.endpoint[i] = block
    return model


def verify(dim):
    ref = prior.model_for(dim,'G')
    model = make_model(dim)
    torch.testing.assert_close(model.state_dict(),ref.state_dict(),rtol=0,atol=0)
    torch.testing.assert_close(model.column_norm(),ref.column_norm(),rtol=0,atol=0)
    x,y,t = torch.randn(5,dim),torch.randn(5,1),torch.rand(5,1)
    torch.testing.assert_close(model.first_input(x,t,model.gate,y),
                               ref.first_input(x,t,ref.gate,y),rtol=0,atol=0)
    for i in prior.BLOCKS:
        block = model.endpoint[i]
        h = torch.randn(5,128)
        time = torch.randn(5,16)
        with torch.no_grad():
            block.modulation.bias.copy_(torch.randn_like(block.modulation.bias))
            scale,shift = block.modulation(time).chunk(2,dim=-1)
            expected = h + block.scale*block.after(block.before(block.norm(h)*(1+scale)+shift))
            torch.testing.assert_close(block(h,time),expected,rtol=0,atol=0)
            assert not torch.allclose(block(h,time),prior.ls.ResidualBlock.forward(block,h,time))
    clean = make_model(dim)
    clean(x,y,t).square().mean().backward()
    for p in (clean.gate,clean.endpoint[2].before.weight,clean.endpoint[2].modulation.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0
    print('CHECK',dim,'same parameters, input, initial scores and valid Pre-AdaLN gradients',flush=True)


def protocol():
    info = matches.protocol()
    source = info.pop('source')
    info.pop('anchor')
    return dict(info,arm=ARM,source=base.stamp(Path(__file__)),pairing_source=source,
                order=['AdaLN','Linear','SiLU','LayerScale','add'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for dim in matches.DIMS:
        verify(dim)
    meta = protocol()
    print('CHECK 24 reference ranks and identical pair identities',flush=True)
    if args.check:
        return
    if not args.out:
        parser.error('--out required')
    assert meta['gpu']==torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest = args.out/'manifest.json'
    if manifest.exists():
        assert base.read(manifest)==meta
    else:
        base.write_json(manifest,meta)
    stamp = base.stamp(manifest)
    for name,dim,case,train,dev,identity in cases():
        perm = case['permutation']
        ref = meta['references'][name]
        assert ref['identity']==identity and base.stamp(Path(ref['path']))==ref['sha256']
        dest = args.out/f'{name}-{ARM}.json'
        tags = dict(dim=dim,identity=identity,arm=ARM,c=meta['c'],reference=ref['sha256'],manifest_sha256=stamp)
        if dest.exists():
            result = base.read(dest)
            assert all(result[k]==v for k,v in tags.items())
            prior.check_result(result,perm)
            continue
        print('START',dest.stem,flush=True)
        started = monotonic()
        x = torch.as_tensor(case['x'][:,perm],device='cuda',dtype=torch.float32)
        y = torch.as_tensor(2*case['y']-1,device='cuda',dtype=torch.float32)[:,None]
        model = make_model(dim).cuda()
        result = base.fit(model,x[train],y[train],x[dev],y[dev],perm,None)
        prior.check_result(result,perm)
        base.write_json(dest,dict(**tags,seconds=monotonic()-started,**result))
        print('DONE',dest.stem,result['warm']['truth_ranks'],'->',result['final']['truth_ranks'],flush=True)
        del model


if __name__=='__main__':
    main()
