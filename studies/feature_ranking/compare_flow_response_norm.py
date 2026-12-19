"""Compare weight norm and empirical stem response on identical pre-G checkpoints."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_without_a as paired

base = paired.base
recipe = paired.recipe
DIM = 2048
ARCHIVE = Path('.tmp/flow-without-a-2048-20261214/results/manifest.json')
INDEX = Path('docs/研究记录 Research Record/20261214-flow-without-a-2048/paired.csv')


@torch.no_grad()
def response_norm(model, x):
    w = model.endpoint[0].weight[:,:model.dimension*4].reshape(128,model.dimension,4).transpose(0,1)
    effective = w @ model.column_projection.transpose(1,2)
    result = []
    for block,values in zip(effective.split(128),x.T.split(128),strict=True):
        raw = values.unsqueeze(-1).double()
        phi = torch.cat(((-(raw-model.spatial_knots.double()).square()/.65).exp(),raw),dim=-1)
        moment = phi.transpose(1,2) @ phi / len(x)
        matrix = block.double()
        moment_energy = ((matrix@moment)*matrix).sum(dim=(1,2))
        result.append(moment_energy.clamp_min(0).sqrt())
    return torch.cat(result)


def verify():
    dim = 8
    model = paired.pairing.parent.make_model(dim)
    generator = torch.Generator().manual_seed(29)
    x = torch.rand((17,dim),generator=generator)*2-1
    y,t = torch.rand((17,1),generator=generator),torch.rand((17,1),generator=generator)
    with torch.no_grad():
        ones = torch.ones(dim)
        full = model.endpoint[0](model.first_input(x,t,ones,y)[:,:-16])
        measured = response_norm(model,x)
        for j in range(dim):
            gate = ones.clone()
            gate[j] = 0
            removed = model.endpoint[0](model.first_input(x,t,gate,y)[:,:-16])
            expected = (full-removed).double().square().sum(dim=1).mean().sqrt()
            torch.testing.assert_close(measured[j],expected,rtol=1e-5,atol=1e-7)
    print('CHECK empirical RMS equals the change from zeroing one gate at the stem',flush=True)


def protocol():
    prior = base.read(ARCHIVE)
    assert prior==paired.protocol()
    stamp = base.stamp(ARCHIVE)
    with INDEX.open(encoding='utf8') as f:
        rows = {Path(r['source']).stem:r for r in csv.DictReader(f)
                if r['arm']=='adaptive' and r['readout']=='effective'}
    refs = {}
    for name,dim,case,_,_,identity in paired.cases():
        row = rows[f'{name}-adaptive']
        path = Path(row['source'])
        q = base.read(path)
        sha = base.stamp(path)
        assert sha==row['sha256'] and q['identity']==identity and q['dim']==dim
        assert q['c']==prior['c'] and q['manifest_sha256']==stamp and q['archived_final_exact']
        for key in ('gate','effective'):
            assert paired.ranking(np.asarray(q['final'][key]['scores']),case['permutation'])==q['final'][key]
        refs[name] = dict(path=path.as_posix(),sha256=sha)
    assert len(refs)==12
    return dict(source=base.stamp(Path(__file__)),previous=stamp,references=refs,
                measure='uncentered RMS of the first-linear change from unit to zero gate on fit rows',
                **{k:prior[k] for k in ('gpu','torch','numpy','c','rho','lr','steps','dropout')})


def snapshot(model, train_x, perm, old):
    rms = response_norm(model,train_x).cpu().numpy()
    a = model.column_norm().cpu().numpy()
    g = model.gate.detach().abs().cpu().numpy()
    assert a.tolist()==old['a'] and g.tolist()==old['gate']['scores']
    return dict(
        train_rows=len(train_x),a=a.tolist(),rms=rms.tolist(),g=g.tolist(),
        a_only=paired.ranking(a,perm),rms_only=paired.ranking(rms,perm),
        gate=old['gate'],effective=old['effective'],rms_gate=paired.ranking(rms*g,perm))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    meta=protocol()
    if args.check:
        return
    if args.out is None:
        p.error('--out required')
    assert torch.cuda.get_device_name()==meta['gpu']
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest=args.out/'manifest.json'
    if manifest.exists():
        assert base.read(manifest)==meta
    else:
        base.write_json(manifest,meta)
    stamp=base.stamp(manifest)
    for name,dim,case,train,dev,identity in paired.cases():
        ref=meta['references'][name]
        reference=Path(ref['path'])
        old=base.read(reference)
        assert base.stamp(reference)==ref['sha256'] and old['identity']==identity
        path=args.out/f'{name}-response.json'
        tags=dict(dim=dim,identity=identity,reference=ref['sha256'],manifest_sha256=stamp)
        if path.exists():
            saved=base.read(path)
            assert all(saved[k]==v for k,v in tags.items())
            continue
        print('START',path.stem,flush=True)
        perm=case['permutation']
        x=torch.as_tensor(case['x'][:,perm],dtype=torch.float32,device='cuda')
        y=torch.as_tensor(2*case['y']-1,dtype=torch.float32,device='cuda')[:,None]
        tx,ty,vx,vy=x[train],y[train],x[dev],y[dev]
        model=paired.pairing.parent.make_model(dim).cuda()
        opt,x_mse=recipe.warmup(model,tx,ty,vx,1500,3000)
        times,noisy=recipe.label_noise(vy,691,4)
        warm=paired.readout(model,perm,vx,vy,times,noisy)
        assert warm==old['warm']
        warm_rms=snapshot(model,tx,perm,warm)
        result=paired.finish(model,opt,'adaptive',tx,ty,vx,vy,perm,warm,times,noisy)
        final=result['final']
        assert final==old['final']
        end_rms=snapshot(model,tx,perm,final)
        base.write_json(path,dict(**tags,warm=warm_rms,final=end_rms))
        print('DONE',path.stem,end_rms['gate']['truth_ranks'],end_rms['effective']['truth_ranks'],
              end_rms['rms_gate']['truth_ranks'],flush=True)
        del model,opt


if __name__=='__main__':
    main()
