"""Rebuild controls whose archived warm state differs from the evaluation branches."""
import argparse
from copy import deepcopy
from pathlib import Path

import torch

from . import compare_flow_xor_training as run


def repair(root):
    manifest = root/'manifest.json'
    meta = run.base.read(manifest)
    assert meta==run.protocol()
    stamp = run.base.stamp(manifest)
    choice = run.select_c(root,meta,stamp)
    replay = root/'control-replays'
    replay.mkdir(exist_ok=True)
    for key,case,train,dev,extra,_ in run.cases('evaluation'):
        for n in run.grid.ROWS:
            name = f'{key}-n{n}'
            marker = replay/f'{name}-manifest.json'
            if marker.exists():
                continue
            old = run.base.read(root/f'{name}-original.json')
            reference = run.base.read(root/f'{name}-half.json')
            if old['probes'][0]==reference['probes'][0] and all(
                old['points'][0][k]==reference['points'][0][k] for k in ('ranks','g')
            ):
                continue
            assert old['reused']
            print('WARM REPLAY',name,flush=True)
            source = meta['sources'][name]
            x,y,vx,vy = run.inputs(case,train,dev,extra,n)
            assert run.grid.digest(dict(x=x,y=y))==source['fit_sha256']
            assert run.grid.digest(dict(x=vx,y=vy))==source['dev_sha256']
            device = dict(dtype=torch.float32,device='cuda')
            tx,ty = torch.as_tensor(x,**device),torch.as_tensor(2*y-1,**device)[:,None]
            vx,vy = torch.as_tensor(vx,**device),torch.as_tensor(2*vy-1,**device)[:,None]
            perm = case['permutation']
            model = run.grid.parent.make_model(2048).cuda()
            opt,xmse = run.recipe.warmup(model,tx,ty,vx,1500,3000)
            t,yt = run.recipe.label_noise(vy,691,4)
            warm = run.prior.paired.readout(model,perm,vx,vy,t,yt)
            probe = dict(step=0,**run.prior.permutation_probe(model,vx,vy,perm))
            same = warm==reference['warm'] and probe==reference['probes'][0]
            config = {'original':run.recipe.C} if same else {arm:run.recipe.C*scale for arm,scale in run.FIXED.items()}
            if not same:
                config.update({arm:choice['c'] for arm in run.INTERVENTIONS})
            state,opt_state = deepcopy(model.state_dict()),deepcopy(opt.state_dict())
            replacements = {}
            for arm,c in config.items():
                model.load_state_dict(state)
                opt.load_state_dict(deepcopy(opt_state))
                q = run.branch(model,opt,arm,c,tx,ty,vx,vy,perm,t,yt)
                assert q['probes'][0]==probe and q['points'][0]['ranks']==warm['effective']['truth_ranks']
                path = replay/f'{name}-{arm}.json'
                run.base.write_json(path,dict(**source,arm=arm,c=c,manifest_sha256=stamp,reused=False,
                                              replayed=True,warm=warm,x_validation_mse=xmse,**q))
                replacements[arm] = dict(path=path.name,sha256=run.base.stamp(path))
                print('REPLAY',name,arm,q['final']['effective']['truth_ranks'],flush=True)
            run.base.write_json(marker,dict(manifest_sha256=stamp,matched_warm=same,replacements=replacements))
            del model,opt,state,opt_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.25)
    repair(args.root)


if __name__=='__main__':
    main()
