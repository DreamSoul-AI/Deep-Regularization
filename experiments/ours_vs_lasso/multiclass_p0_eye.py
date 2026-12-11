"""Matched Eye Movements objectives, fixed held-out loss probes and independent signal checks."""
import argparse
import copy

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier
from torch.nn import functional as F

import multiclass_flow as mf
from multiclass_p0 import OUT, TAG, BASE, mc, load_case, evaluate, write_csv, write_json


def groups(train, k):
    cardinality = [np.unique(col).size for col in train.T]
    group = np.array(['noise' if j >= k else ('low' if c <= 10 else 'other')
                      for j, c in enumerate(cardinality)])
    assert [(group == g).sum() for g in ('low','other','noise')] == [9,17,26]
    return group, cardinality


def train_val(case, modules):
    old, x, y, info, norm, _, _ = case
    ds = modules[0]['TabularDataset']({part:x[part] for part in ('train','val')},
                                       None, y, info, norm, 'indices', 0, None)
    matrices = ds.preprocess_data()[0]
    assert np.allclose(matrices['train'].numpy().std(0, dtype=np.float64), 1)
    return matrices, y


def signal(case, modules):
    old, x, y, _, _, selected, _ = case
    data, _ = train_val(case, modules)
    train, val = (data[s].numpy() for s in ('train','val'))
    group, card = groups(x['train'], old['k'])
    forest = RandomForestClassifier(n_estimators=256, max_features='sqrt', min_samples_leaf=3,
                                    random_state=0, n_jobs=4).fit(train, y['train'])
    # Freeze the forest. Permute individual validation columns, including the injected controls.
    forest.n_jobs = 1
    perm = permutation_importance(forest, val, y['val'], n_repeats=8, random_state=29,
                                 scoring='accuracy', n_jobs=1)
    with np.load(mc.OUT/'eye'/f'{TAG}-selector.npz') as f:
        scores = f['scores']
    ranks = np.argsort(np.argsort(-scores)) + 1
    rf_ranks = np.argsort(np.argsort(-perm.importances_mean, kind='stable'), kind='stable') + 1
    rows = []
    for j in range(train.shape[1]):
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=32, random_state=0)
        tree.fit(train[:,[j]], y['train'])
        pred = tree.predict(val[:,[j]])
        rows.append(dict(column=j, group=group[j], train_cardinality=card[j], flow_rank=int(ranks[j]),
                         flow_selected=int(j in selected), rf_permutation_rank=int(rf_ranks[j]),
                         rf_val_accuracy_drop=float(perm.importances_mean[j]),
                         rf_drop_sd=float(perm.importances_std[j]),
                         single_val_accuracy=float(np.mean(pred==y['val'])),
                         single_val_balanced_accuracy=float(balanced_accuracy_score(y['val'], pred))))
    write_csv(OUT/'eye-signal.csv', rows)
    write_json(OUT/'eye-signal.json', dict(rf_val_accuracy=float(forest.score(val,y['val'])),
               majority_val_accuracy=float(np.mean(y['val']==np.bincount(y['train']).argmax())),
               n_train=len(train), n_val=len(val), k=old['k'], repeats=8, forest_seed=0))


def direct_logits(model, basis, t, codes):
    # K-1 unrestricted contrasts span all K-class softmax probabilities. No Y_t enters the model.
    x = (basis * model.gate[:, None]).flatten(1)
    zeros = t.new_zeros(len(t), codes.shape[1])
    return model.endpoint(torch.cat((x, model.time(t), zeros), dim=1)) @ codes.T


def probes(matrices, y, codes):
    # A fixed list of train rows, the entire validation partition, and four fixed t/noise draws per row.
    rng = torch.Generator().manual_seed(413)
    result = {}
    for part in ('train','val'):
        ix = torch.arange(len(y[part]))
        if part == 'train':
            ix = ix[torch.randperm(len(ix), generator=rng)[:len(y['val'])]]
        ix = ix.repeat(4)
        data = matrices[part][ix].float().cuda()
        labels = torch.as_tensor(y[part], dtype=torch.long)[ix].cuda()
        t = torch.rand((len(ix),1), generator=rng).cuda()
        eps = torch.randn((len(ix),codes.shape[1]), generator=rng).cuda()
        result[part] = (mf.flow.spatial_basis(data), labels, t, torch.lerp(eps,codes[labels],t))
    return result


@torch.no_grad()
def snapshot(model, probeset, codes, arm, step, groups_by_col):
    abs_gate = model.gate.abs()
    scores = abs_gate * model.column_norm()
    chosen = torch.topk(scores,26).indices.cpu().numpy()
    row = dict(objective=arm, label_step=step)
    for name in ('low','other','noise'):
        ids = np.flatnonzero(groups_by_col == name)
        row[name+'_gate'] = float(abs_gate[ids].mean())
        row[name+'_score'] = float(scores[ids].mean())
        row[name+'_top26'] = int(np.isin(chosen,ids).sum())
    for part, (space, labels, times, noisy) in probeset.items():
        total = 0.
        for s in range(0,len(labels),512):
            idx = slice(s,s+512)
            t = times[idx]
            basis = mf.flow.basis32(space[idx],t)
            if arm=='direct_ce':
                loss = F.cross_entropy(direct_logits(model,basis,t,codes),labels[idx],reduction='sum')
            else:
                diff = model.predict_from_basis(basis,noisy[idx],t) - codes[labels[idx]]
                loss = diff.square().mean(dim=1).sum()
            total += float(loss)
        row[part+'_loss'] = total / len(labels)
    return row


def objectives(case, modules):
    old, x, y, _, _, _, _ = case
    data, _ = train_val(case, modules)
    group, _ = groups(x['train'], old['k'])
    features = data['train'].float().cuda()
    codes = mf.simplex(old['classes']).cuda()
    labels = torch.as_tensor(y['train'],dtype=torch.long,device='cuda')
    encoded = codes[labels]
    torch.default_generator.manual_seed(0)
    base_model = mf.VectorEndpoint(features.shape[1],codes.shape[1]).cuda()
    mf.pretrain(base_model,features,256,1500)
    spatial = mf.flow.spatial_basis(features)
    probeset = probes(data,y,codes)
    masks = torch.rand((3000,features.shape[1]),generator=torch.Generator().manual_seed(19))
    masks = (masks>.5).to(features).div_(.5+1e-8)
    for arm in ('denoise','direct_ce'):
        model = copy.deepcopy(base_model)
        opt = torch.optim.AdamW(model.parameters(),lr=torch.tensor(.001,device='cuda'),weight_decay=.0001,
                                fused=True,capturable=True)
        rng = torch.Generator().manual_seed(17)
        history=[]
        def observe(step):
            history.append(snapshot(model,probeset,codes,arm,offset+step,group))
        def direct(model, basis, t, clean):
            return F.cross_entropy(direct_logits(model,basis,t,codes),(clean @ codes.T).argmax(1))
        loss_fn = direct if arm=='direct_ce' else None
        offset=0
        observe(0)
        mf.segment(model,spatial,encoded,opt,rng,3000,256,masks=masks,graph=True,
                   objective=loss_fn,observe=observe)
        offset=3000
        mf.segment(model,spatial,encoded,opt,rng,6000,256,penalty=BASE,graph=True,
                   objective=loss_fn,observe=observe)
        with torch.no_grad():
            scores=(model.column_norm()*model.gate.abs()).cpu().numpy()
        if arm=='denoise':
            with np.load(mc.OUT/'eye'/f'{TAG}-selector.npz') as ref:
                np.testing.assert_allclose(scores,ref['scores'],atol=1e-6,rtol=1e-6)
        write_csv(OUT/f'eye-{arm}-trace.csv',history)
        evaluate('eye',arm,scores,case,modules)
        print(arm,'terminal probe',history[-1],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['signal','objectives'])
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    modules=mc.upstream(mc.REPO,mc.DATA)
    case=load_case('eye',modules)
    if args.mode=='signal':
        signal(case,modules)
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            objectives(case,modules)
