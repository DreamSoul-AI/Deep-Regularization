"""Five matched MLP candidates and conditional Flow C values. Pick by validation alone."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import multiclass_neurips as mc
from multiclass_full import ALL, ORDER, ROOT, data_for
from higgs_hpo_data import BASE

SEARCH = ROOT / 'search'
# Each tuple specifies hidden sizes, dropout, peak LR, weight decay and Flow C multiplier.
GRID = [([100,100], .10, .001, .0002, 1.),
        ([256,128], .10, .003, .00001, 1.),
        ([512,256,128], .20, .001, .0001, 1.),
        ([128,128], .00, .0015, .0001, .25),
        ([384,256,128], .15, .002, .00001, .25)]
ARMS = ('full','flow')
PLAN = dict(candidates=[dict(layers=w,dropout=p,lr=lr,weight_decay=wd,flow_C=f) for w,p,lr,wd,f in GRID],
            seed=mc.SEED, selector_seed=0, base_C=BASE, tie='first maximum', metric='validation accuracy',
            arms=list(ARMS), version=mc.REV, training_steps=[1500,3000,6000])


def alternate(folder, modules, old, x, y, info, norm):
    path = folder/'weak.npz'
    if not path.exists():
        start = time.monotonic()
        train = mc.preprocess(modules[0], x, y, info, norm)['train']
        fit = mc.fit_multiclass(train, y['train'], seed=0, penalty=BASE*.25, device='cuda', graph=True)
        cfg = fit.pop('config')
        mc.save(path, train=old['train'], config=json.dumps(cfg), elapsed=time.monotonic()-start,
                **{k:v.numpy() for k,v in fit.items()})
        del train,fit
        torch.cuda.empty_cache()
    with np.load(path) as z:
        cfg = json.loads(str(z['config']))
        assert str(z['train']) == old['train'] and cfg['penalty'] == BASE*.25
        assert cfg['steps'] == PLAN['training_steps'] and cfg['seed'] == 0
        scores = z['scores']
        assert np.isfinite(scores).all() and np.ptp(scores)>0
        assert np.array_equal(scores, np.abs(z['gate'])*z['column_norm'])
    return torch.topk(torch.from_numpy(scores),old['k']).indices.numpy()


def val_info(rec):
    return {k:rec[k] for k in ('epochs','best_epoch','val_acc','validation')}


def validation_fit(features, y, modules, classes, i):
    _, mlp, _, model, hyp = modules
    widths, drop, lr, wd, _ = GRID[i]
    cfg = dict(model,d_layers=widths,dropout=drop)
    params = dict(hyp,lr=lr,weight_decay=wd)
    with torch.cuda.stream(torch.cuda.Stream()):
        metrics, pred, weights = mc.evaluate({k:features[k] for k in ('train','val')},
                                           {k:y[k] for k in ('train','val')},classes,mlp,cfg,
                                           params,graph=True,validation_only=True)
    return metrics, pred, weights


@torch.no_grad()
def predict(weights, features, modules, classes, i):
    widths, drop, _, _, _ = GRID[i]
    model = modules[1](features.shape[1], classes, None, modules[3]['d_embedding'], widths, drop)
    model.load_state_dict(weights)
    model.cuda().eval()
    preds = []
    for batch in features.split(4096):
        logits = model(batch.cuda(), None)
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Non-finite winner logits')
        preds.append(logits.argmax(1).cpu())
    return torch.cat(preds).numpy()


def run_case(name, case, modules, check=False):
    tag = mc.case_name(*case)
    folder = SEARCH/name/tag
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists() and not check:
        assert (folder/'test.npz').exists() and (folder/'lock.json').exists()
        return
    print(time.strftime('%H:%M:%S'),'Start',name,tag,flush=True)
    old, x, y, info, norm, cols = data_for(name,case,modules)
    full = mc.read(ALL/name/(tag+'.json'))
    assert all(old[k] == full[k] for k in ('train','raw','mlp_seed','hyp','mlp','rows','y','upstream'))
    assert old['selector']['penalty']==BASE
    original = dict(flow=old, full=full)
    current = None
    def inputs(idx):
        nonlocal current
        if current is None or not np.array_equal(idx, current[0]):
            current = (idx,mc.preprocess(modules[0],x,y,info,norm,idx))
        return current[1]
    if check:
        for side, idx in [('full',np.arange(old['d'])),('flow',cols)]:
            features = inputs(idx)
            metrics, pred, weights = validation_fit(features,y,modules,old['classes'],0)
            assert metrics == val_info(original[side])
            ref = ALL if side=='full' else mc.OUT
            with np.load(ref/name/(tag+'.npz')) as z:
                assert np.array_equal(pred,z['val_pred'])
                assert np.array_equal(predict(weights,features['test'],modules,old['classes'],0),z['test_pred'])
        print('Reproduced default validation histories and both sets of predictions',flush=True)
        return
    weak = alternate(folder,modules,old,x,y,info,norm)
    choices = {'full':[np.arange(old['d'])]*5, 'flow':[cols,cols,cols,weak,weak]}
    ledger = folder/'trials.json'
    initial = dict(train=old['train'],trials={s:[val_info(original[s])] for s in ARMS})
    record = mc.read(ledger) if ledger.exists() else initial
    assert record['train']==old['train']
    winners,states = {},{}
    for side in ARMS:
        trials = record['trials'][side]
        assert trials[0] == val_info(original[side])
        for i in range(len(trials),5):
            start = time.monotonic()
            features = inputs(choices[side][i])
            metrics, pred, weights = validation_fit(features,y,modules,old['classes'],i)
            assert np.mean(pred == y['val']) == metrics['val_acc']
            if metrics['val_acc'] > max(t['val_acc'] for t in trials):
                states[side] = (i,weights)
            mc.save(folder/f'{side}-{i}.npz',val_pred=pred)
            trials.append(dict(**metrics,elapsed=time.monotonic()-start))
            mc.put_json(ledger,record)
            print(time.strftime('%H:%M:%S'),name,tag,side,i,'val',round(metrics['val_acc'],5),
                  'seconds',round(trials[-1]['elapsed'],1),flush=True)
        winners[side] = int(np.argmax([r['val_acc'] for r in trials]))
    lock = dict(winners=winners, sha256=hashlib.sha256(ledger.read_bytes()).hexdigest())
    path = folder/'lock.json'
    if not path.exists():
        mc.put_json(path,lock)
    assert mc.read(path)==lock
    scores, predictions = {},{}
    for side,i in winners.items():
        idx = choices[side][i]
        if i==0:
            ref = ALL if side=='full' else mc.OUT
            with np.load(ref/name/(tag+'.npz')) as z:
                test = z['test_pred']
        else:
            features = inputs(idx)
            if side not in states or states[side][0]!=i:
                metrics, _, weights = validation_fit(features,y,modules,old['classes'],i)
                assert metrics==val_info(record['trials'][side][i])
            else:
                weights = states[side][1]
            with np.load(folder/f'{side}-{i}.npz') as z:
                assert np.array_equal(predict(weights,features['val'],modules,old['classes'],i),z['val_pred'])
            test = predict(weights,features['test'],modules,old['classes'],i)
        predictions[side] = test
        scores[side] = float(np.mean(test==y['test']))
    mc.save(folder/'test.npz', selected=choices['flow'][winners['flow']], **predictions)
    mc.put_json(folder/'result.json',dict(dataset=name,case=tag,winners=winners,accuracy=scores))
    print(time.strftime('%H:%M:%S'),'DONE',name,tag,winners,scores,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--names', nargs='+', choices=ORDER,default=ORDER)
    parser.add_argument('--cases', nargs='+',type=int,choices=range(6),default=range(6))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    modules = mc.upstream(mc.REPO,mc.DATA)
    SEARCH.mkdir(parents=True,exist_ok=True)
    if not (SEARCH/'plan.json').exists():
        mc.put_json(SEARCH/'plan.json',PLAN)
    assert mc.read(SEARCH/'plan.json')==PLAN
    for name in args.names:
        for i in args.cases:
            run_case(name,mc.CASES[i],modules,check=args.check)
