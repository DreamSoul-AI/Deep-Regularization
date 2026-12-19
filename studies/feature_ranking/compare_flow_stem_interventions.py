"""Pair an X-only quadratic residual and a frozen X projection at the ADMM boundary."""
import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from . import compare_flow_g_pre_adaln as parent
from . import compare_flow_frozen_a as previous
from .report_flow_fixed_backbones import check_result


base, recipe, core = previous.base, previous.recipe, previous.core
RANK = 8
ARMS = ('live', 'quadratic', 'frozen-projection')
ARCHIVE = Path('.tmp/flow-g-pre-adaln-20261214/results')
PROBE_ARCHIVE = Path('.tmp/flow-response-threshold-2048-20261215/results')
PROBE_STEPS = (0, 1024, 2048, 3328, 4096, 5120, 6000)
OBSERVE_STEPS = tuple(sorted({0, *recipe.POST, *PROBE_STEPS}))


class QuadraticStem(nn.ModuleList):
    def __init__(self, original):
        super().__init__(original)
        width = self[0].out_features
        self.x_width = self[0].in_features - 4
        # Keep the six original modules in the list for projection scoring and the head.
        self.append(nn.Linear(width,RANK,bias=False))
        self.append(nn.Linear(RANK,width,bias=False))
        gen = torch.Generator().manual_seed(201)
        with torch.no_grad():
            self[6].weight.uniform_(-width**-.5,width**-.5,generator=gen)
            self[7].weight.zero_()

    def forward(self, inputs):
        stem, time = inputs[:,:-16], inputs[:,-16:]
        # V @ W_X gives the same projected X contribution as V(W_X x),
        # while keeping the original joint X/Y Linear and its gradient path.
        x_weight = self[6].weight @ self[0].weight[:,:self.x_width]
        q = F.linear(stem[:,:self.x_width],x_weight)
        h = self[1](self[0](stem)+self[7](q.square()))
        for i in (2,3,4):
            h = self[i](h,time)
        return self[5](h)


def activate(model, optimizer, arm):
    if arm=='quadratic':
        model.endpoint = QuadraticStem(model.endpoint).to(model.gate)
        optimizer.add_param_group({'params': [model.endpoint[6].weight,model.endpoint[7].weight],
                                   'lr': optimizer.param_groups[0]['lr'].detach().clone()})
    elif arm=='frozen-projection':
        model.column_projection.requires_grad_(False)


def verify():
    ref = parent.make_model(8)
    model = deepcopy(ref)
    model.endpoint = QuadraticStem(model.endpoint)
    rng = torch.Generator().manual_seed(12)
    values = (torch.randn(9,8,generator=rng),torch.randn(9,1,generator=rng),torch.rand(9,1,generator=rng))
    expected, actual = ref(*values), model(*values)
    torch.testing.assert_close(expected,actual,rtol=0,atol=0)
    torch.testing.assert_close(ref.column_norm(),model.column_norm(),rtol=0,atol=0)
    expected.square().mean().backward()
    actual.square().mean().backward()
    for name,old in ref.named_parameters():
        new = dict(model.named_parameters())[name]
        if old.grad is not None:
            torch.testing.assert_close(old.grad,new.grad,rtol=0,atol=0)
    assert model.endpoint[7].weight.grad.norm()>0
    # Open the branch, then verify it uses the same X mask and leaves Y separate.
    with torch.no_grad():
        model.endpoint[7].weight.normal_(generator=rng)
        x,y,t = values
        alternate = x.clone()
        alternate[:,3] = 9
        mask = model.gate.clone()
        mask[3] = 0
        masked = model.predict_from_basis(x,y,t,gate=mask)
        torch.testing.assert_close(masked,model.predict_from_basis(alternate,y,t,gate=mask),rtol=0,atol=0)
        assert not torch.equal(masked,model.predict_from_basis(x,2*y,t,gate=mask))
        assert not torch.equal(model(*values),actual)
    frozen = deepcopy(ref)
    frozen.zero_grad(set_to_none=True)
    activate(frozen,None,'frozen-projection')
    frozen(*values).square().mean().backward()
    assert frozen.column_projection.grad is None and frozen.gate.grad.norm()>0 and frozen.y_projection.grad.norm()>0
    print('CHECK exact start, original gradients, gate masking and selective freeze',flush=True)


def protocol():
    archive = ARCHIVE/'manifest.json'
    old = base.read(archive)
    assert old==parent.protocol()
    archive_sha = base.stamp(archive)
    probe_manifest = PROBE_ARCHIVE/'manifest.json'
    probe_archive = base.read(probe_manifest)
    probe_sha = base.stamp(probe_manifest)
    refs = {}
    for name,dim,case,_,_,identity in parent.cases():
        path = ARCHIVE/f'{name}-{parent.ARM}.json'
        q = base.read(path)
        assert q['identity']==identity and q['manifest_sha256']==archive_sha and q['c']==recipe.C
        check_result(q,case['permutation'])
        refs[name] = dict(path=path.as_posix(),sha256=base.stamp(path),identity=identity)
        if dim==2048 and identity['task']=='xor':
            ref = PROBE_ARCHIVE/f'{name}.json'
            raw = base.read(ref)
            assert raw['identity']==identity and raw['manifest_sha256']==probe_sha
            arm = raw['arms'][0]
            assert arm['arm']=='live' and set(PROBE_STEPS)<={p['step'] for p in arm['probes']}
            assert arm['final']['effective']['scores']==q['final']['scores']
            assert name in probe_archive['refs']
            refs[name].update(probes=ref.as_posix(),probes_sha256=base.stamp(ref))
    assert len(refs)==24
    return dict(source=base.stamp(Path(__file__)),archive=archive_sha,probe_archive=probe_sha,refs=refs,
                arms=list(ARMS),quadratic_rank=RANK,probes=list(PROBE_STEPS),observe=list(OBSERVE_STEPS),
                **{k:old[k] for k in ('c','rho','lr','gpu','torch','numpy','steps','dropout')})


def run_branch(model,opt,arm,tx,ty,vx,vy,perm,t,yt):
    cols = np.argsort(perm)[:2].tolist()
    points, probes = [], []
    start_projection = model.column_projection.detach().clone()

    @torch.no_grad()
    def observe(step,z,u,old_z,old_u):
        g = model.gate.detach()
        a = model.column_norm()
        scores = a*g.abs()
        order = scores.argsort(descending=True,stable=True)
        rival = next(j for j in order[:3].tolist() if j not in cols)
        p = dict(step=step,g=g[cols].tolist(),a=a[cols].tolist(),
                 ranks=(order.argsort()[cols]+1).tolist(),margin=(scores[cols].min()-scores[rival]).item())
        if step:
            threshold = (recipe.C/(a+1e-8)).clamp(*core.SOFT_PENALTY_BOUNDS)/core.RHO
            assert torch.equal((g+old_u).abs()>threshold,z.ne(0))
            p.update(threshold=threshold[cols].tolist(),z=z[cols].tolist(),active_z=int(z.count_nonzero()))
        points.append(p)
        if step in PROBE_STEPS:
            probes.append(dict(step=step,**previous.permutation_probe(model,vx,vy,perm)))

    core.fit_label_segment_cuda(model,tx,ty,opt,recipe.constant(opt),torch.Generator().manual_seed(77),
                               previous.STEPS,c=recipe.C,objective=core.clean_y_objective,raw_features=True,
                               observe=observe,observed_steps=OBSERVE_STEPS)
    final = previous.paired.readout(model,perm,vx,vy,t,yt)
    assert points[-1]['ranks']==final['effective']['truth_ranks']
    assert tuple(p['step'] for p in points)==OBSERVE_STEPS and tuple(p['step'] for p in probes)==PROBE_STEPS
    proj_delta = (model.column_projection.detach()-start_projection).norm(dim=(1,2))
    assert bool(proj_delta.ne(0).any())==(arm!='frozen-projection')
    if arm=='quadratic':
        assert model.endpoint[7].weight.norm()>0
    return dict(arm=arm,final=final,points=points,probes=probes,
                median_projection_change=proj_delta.median().item(),truth_projection_change=proj_delta[cols].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify()
    meta = protocol()
    if args.check:
        return
    if args.out is None:
        parser.error('--out required')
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
    cases = sorted(parent.cases(),key=lambda item:(item[1],item[5]['task']!='ring',item[5]['seed'],item[5]['fold']))
    for name,dim,case,train,dev,identity in cases:
        ref = meta['refs'][name]
        archive = Path(ref['path'])
        assert base.stamp(archive)==ref['sha256'] and ref['identity']==identity
        old = base.read(archive)
        tags = dict(dim=dim,identity=identity,reference=ref['sha256'],manifest_sha256=stamp)
        todo, arms = [], {}
        for arm in ARMS:
            path = args.out/f'{name}-{arm}.json'
            if path.exists():
                q = base.read(path)
                assert all(q[k]==v for k,v in tags.items()) and q['arm']==arm
                arms[arm] = q
            elif arm=='live' and 'probes' in ref:
                path_ref = Path(ref['probes'])
                assert base.stamp(path_ref)==ref['probes_sha256']
                replay = base.read(path_ref)['arms'][0]
                filtered = dict(replay,points=[p for p in replay['points'] if p['step'] in OBSERVE_STEPS],
                                probes=[p for p in replay['probes'] if p['step'] in PROBE_STEPS],
                                reused=ref['probes_sha256'])
                assert tuple(p['step'] for p in filtered['points'])==OBSERVE_STEPS
                base.write_json(path,dict(**tags,**filtered))
                arms[arm] = filtered
            else:
                todo.append((arm,path))
        if not todo:
            continue
        perm = case['permutation']
        x = torch.as_tensor(case['x'][:,perm],dtype=torch.float32,device='cuda')
        y = torch.as_tensor(2*case['y']-1,dtype=torch.float32,device='cuda')[:,None]
        tx,ty,vx,vy = x[train],y[train],x[dev],y[dev]
        print('WARM',name,flush=True)
        model = parent.make_model(dim).cuda()
        opt, xmse = recipe.warmup(model,tx,ty,vx,1500,3000)
        t,yt = recipe.label_noise(vy,691,4)
        warm = previous.paired.readout(model,perm,vx,vy,t,yt)
        assert warm['effective']['scores']==old['warm']['scores'] and warm['dev']==old['warm']['dev']
        assert xmse==old['x_validation_mse']
        state,opt_state = deepcopy(model.state_dict()),deepcopy(opt.state_dict())
        del model,opt
        for arm,path in todo:
            print('START',name,arm,flush=True)
            model = parent.make_model(dim).cuda()
            model.load_state_dict(state)
            opt = core.cuda_optimizer(model.parameters(),learning_rate=recipe.BASE_LR)
            opt.load_state_dict(deepcopy(opt_state))
            activate(model,opt,arm)
            assert previous.paired.readout(model,perm,vx,vy,t,yt)==warm
            result = run_branch(model,opt,arm,tx,ty,vx,vy,perm,t,yt)
            if arm=='live':
                assert result['final']['effective']['scores']==old['final']['scores']
                assert result['final']['dev']==old['final']['dev']
            else:
                live = arms['live']
                assert result['probes'][0]==live['probes'][0]
                for key in ('g','ranks'):
                    assert result['points'][0][key]==live['points'][0][key]
            base.write_json(path,dict(**tags,**result))
            print('DONE',name,arm,result['final']['effective']['truth_ranks'],flush=True)
            arms[arm] = result
            del model,opt
        del state,opt_state


if __name__=='__main__':
    main()
