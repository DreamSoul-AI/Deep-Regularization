"""Compare channel-wise column norms as the denominator of the ADMM threshold."""
import argparse
from copy import deepcopy
import math
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from . import compare_flow_response_threshold as response


base, recipe = response.base, response.recipe
prior = response.prior
ARCHIVE = Path('.tmp/flow-response-threshold-2048-20261215/results')
ARMS = ('column-sum','column-max')


@torch.no_grad()
def column_lengths(model):
    weight = model.endpoint[0].weight
    projection = model.column_projection
    dim, _, width = projection.shape
    blocks = weight[:, :dim*width].reshape(weight.shape[0],dim,width).transpose(0,1)
    effective = torch.bmm(blocks,projection.transpose(1,2))
    return torch.linalg.vector_norm(effective,dim=1)


def sum_scale(lengths):
    return lengths.sum(dim=-1)/math.sqrt(lengths.shape[-1])


def max_scale(lengths):
    return lengths.amax(dim=-1)


SCALES = dict(zip(ARMS,(sum_scale,max_scale),strict=True))


def check():
    response.components.check()
    dense = torch.full((8,),1/math.sqrt(8))
    sparse = torch.zeros_like(dense)
    sparse[0] = 1
    lengths = torch.stack((dense,sparse))
    torch.testing.assert_close(lengths.norm(dim=-1),torch.ones(2))
    torch.testing.assert_close(sum_scale(lengths),torch.tensor([1,1/math.sqrt(8)]))
    torch.testing.assert_close(max_scale(lengths),torch.tensor([1/math.sqrt(8),1]))
    model = prior.paired.pairing.parent.make_model(8)
    torch.testing.assert_close(column_lengths(model).norm(dim=-1),model.column_norm())
    print('CHECK sum and max distinguish equal-Frobenius blocks in opposite directions',flush=True)


def protocol():
    parent = response.protocol()
    archive = ARCHIVE/'manifest.json'
    assert base.read(archive)==parent
    stamp = base.stamp(archive)
    refs = {}
    for name in parent['refs']:
        path = ARCHIVE/f'{name}.json'
        ref = base.read(path)
        assert ref['manifest_sha256']==stamp and ref['arms'][0]['arm']=='live'
        assert tuple(p['step'] for p in ref['arms'][0]['points'])==prior.STAGE_STEPS
        refs[name] = dict(path=path.as_posix(),sha256=base.stamp(path))
    return dict(source=base.stamp(Path(__file__)),archive=stamp,refs=refs,arms=list(ARMS),
                **{k:parent[k] for k in ('core','gpu','torch','numpy','c','rho','lr','steps','dropout','probe_steps')})


def run_branch(model,opt,arm,tx,ty,vx,vy,perm,t,yt,ref):
    scale = SCALES[arm]

    def measure(m, _):
        return scale(column_lengths(m))

    # Reuse the prior intervention driver with only the threshold scale replaced.
    with patch.object(response,'rms_from_moments',measure):
        row = response.run_branch(model,opt,arm,tx,ty,vx,vy,perm,t,yt,None,ref['points'])
    assert row['probes'][0]==ref['probes'][0] and row['points'][0]==ref['points'][0]
    for point in row['points'][1:]:
        point['column_scale'] = point.pop('rms')
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check()
    meta = protocol()
    if args.check:
        return
    if not args.out:
        p.error('--out required')
    assert torch.cuda.get_device_name()==meta['gpu']
    assert str(torch.__version__)==meta['torch'] and np.__version__==meta['numpy']
    torch.cuda.set_per_process_memory_fraction(.25)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest = args.out/'manifest.json'
    if manifest.exists():
        assert base.read(manifest)==meta
    else:
        base.write_json(manifest,meta)
    stamp = base.stamp(manifest)
    for name,dim,case,train,dev,identity in prior.paired.cases():
        if name not in meta['refs']:
            continue
        reference = meta['refs'][name]
        path = Path(reference['path'])
        assert base.stamp(path)==reference['sha256']
        archived = base.read(path)
        frozen = base.read(response.components.ARCHIVE/f'{name}.json')
        assert archived['identity']==frozen['identity']==identity
        tags = dict(dim=dim,identity=identity,reference=reference['sha256'],manifest_sha256=stamp)
        dest = args.out/f'{name}.json'
        if dest.exists():
            saved = base.read(dest)
            assert all(saved[k]==v for k,v in tags.items()) and tuple(a['arm'] for a in saved['arms'])==ARMS
            continue
        perm = case['permutation']
        x = torch.as_tensor(case['x'][:,perm],dtype=torch.float32,device='cuda')
        y = torch.as_tensor(2*case['y']-1,dtype=torch.float32,device='cuda')[:,None]
        tx,ty,vx,vy = x[train],y[train],x[dev],y[dev]
        print('WARM',name,flush=True)
        model = prior.paired.pairing.parent.make_model(dim).cuda()
        opt, xmse = recipe.warmup(model,tx,ty,vx,1500,3000)
        t,yt = recipe.label_noise(vy,691,4)
        assert prior.paired.readout(model,perm,vx,vy,t,yt)==frozen['warm']
        assert xmse==frozen['x_validation_mse']
        lengths = column_lengths(model)
        torch.testing.assert_close(lengths.norm(dim=-1),model.column_norm())
        state,opt_state = deepcopy(model.state_dict()),deepcopy(opt.state_dict())
        live = archived['arms'][0]
        arms = []
        for arm in ARMS:
            print('START',name,arm,flush=True)
            model.load_state_dict(state)
            opt.load_state_dict(deepcopy(opt_state))
            row = run_branch(model,opt,arm,tx,ty,vx,vy,perm,t,yt,live)
            arms.append(row)
            print('DONE',name,arm,row['final']['effective']['truth_ranks'],flush=True)
        base.write_json(dest,dict(**tags,warm_column_lengths=lengths.tolist(),arms=arms))
        del model,opt,state,opt_state


if __name__=='__main__':
    main()
