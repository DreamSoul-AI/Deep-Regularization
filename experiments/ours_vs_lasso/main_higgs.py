"""Fixed-setting Higgs controls. All choices precede test scoring."""
import argparse
import copy
import importlib.util
import time
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from higgs_hpo_data import Higgs, ROOT, REPO, put_json, read

OUT = ROOT.parent/'binary-main'/'higgs'
DEFAULT = dict(model=dict(d_embedding=100, d_layers=[100, 100], dropout=.1),
               train=dict(lr=.001, weight_decay=2e-4))
METHODS = ['univariate', 'lasso', 'rf', 'xgb', '1L', 'AGL', 'DeepLasso', 'LassoNet', 'AM']
SEEDS = (0, 1, 2)


def neural(h, method, x, y, xv, yv, device):
    if method == 'AM':
        spec = importlib.util.spec_from_file_location('ft', REPO/'deep_tabular/models/ft_transformer_attention_map.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.FTTransformerAttentionMap(h.d, 1, None, 192, True, 3, 8, 1.3333333333,
                                                 .2, .1, 0., 'reglu', True, 'kaiming', None, None)
    else:
        model = h.mlp(h.d, 1, None, **DEFAULT['model'])
    model.to(device)
    x = x.to(device)
    xv = xv.to(device)
    y = torch.as_tensor(y, dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    attention = method == 'AM'
    bs = 128 if attention else 512
    info = []
    for stage in range(2 if method == 'AGL' else 1):
        if stage:
            weights = model.layers[0].weight.detach().square().sum(0).clamp_min(1e-8).reciprocal()
        opt = torch.optim.AdamW(model.parameters(), **DEFAULT['train'])
        best = -1
        for epoch in range(1, (11 if attention else 41)):
            model.train()
            opt.param_groups[0]['lr'] = .001 * min(1., epoch / 5)
            for ids in torch.randperm(len(x), device=device).split(bs):
                xx = x[ids].requires_grad_(method == 'DeepLasso')
                loss = loss_fn(model(xx, None).view(-1), y[ids])
                if method == 'DeepLasso':
                    grad, = torch.autograd.grad(loss, xx, create_graph=True)
                    loss = .9*loss + .1*(grad.square().sum(0)+1e-8).sqrt().sum()
                elif not attention:
                    norms = (model.layers[0].weight.square().sum(0)+1e-8).sqrt()
                    loss = .9*loss + .1*(norms*weights if stage else norms).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                pred = torch.cat([model(batch, None).view(-1) for batch in xv.split(bs)]).cpu().numpy()
            val = roc_auc_score(yv, pred)
            if val > best:
                best, best_epoch, state = val, epoch, copy.deepcopy(model.state_dict())
            if epoch-best_epoch >= (3 if attention else 6):
                break
        model.load_state_dict(state)
        info.append([best_epoch, best])
    if attention:
        scores = torch.zeros(h.d, device=device)
        def hook(module, args, result):
            scores.add_(result[1]['attention_probs'][:, 0, 1:].sum(0))
        hooks = [layer['attention'].register_forward_hook(hook) for layer in model.layers]
        with torch.no_grad():
            for batch in x.split(bs):
                model(batch, None)
        for handle in hooks:
            handle.remove()
        scores /= len(x)*3*8
    elif method == 'DeepLasso':
        scores = torch.zeros(h.d, device=device)
        for a, b in zip(x.split(bs), y.split(bs)):
            a = a.requires_grad_()
            loss = loss_fn(model(a, None).view(-1), b)
            scores += torch.autograd.grad(loss, a)[0].square().sum(0)
        scores.sqrt_()
    else:
        scores = model.layers[0].weight.detach().norm(dim=0)
    return scores.cpu().numpy(), dict(stages=info)


def fit(h, method, device):
    dest = OUT/f'{h.name}-{method}.json'
    if dest.exists():
        assert read(dest)['input'] == h.fingerprint
        return
    start = time.monotonic()
    torch.manual_seed(1)
    np.random.seed(1)
    z = h.inputs(list(range(h.d)))
    x, v = z['train'].numpy(), z['val'].numpy()
    y, yv = h.y['train'], h.y['val']
    details = {}
    if method == 'univariate':
        scores = f_classif(x, y)[0]
    elif method == 'lasso':
        clf = LogisticRegression(penalty='l1', solver='saga', C=1., random_state=1, max_iter=100)
        scores = abs(clf.fit(x, y).coef_[0])
        details['iterations'] = int(clf.n_iter_[0])
    elif method == 'rf':
        scores = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=1,
                                        n_jobs=1).fit(x, y).feature_importances_
    elif method == 'xgb':
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=2000, tree_method='hist', early_stopping_rounds=50,
                              random_state=1, n_jobs=1, eval_metric='auc')
        model.fit(x, y, eval_set=[(v, yv)], verbose=False)
        details['best_iteration'] = model.best_iteration
        scores = model.feature_importances_
    elif method == 'LassoNet':
        from lassonet import LassoNetClassifier
        clf = LassoNetClassifier(hidden_dims=(32, 32), n_iters=(30, 10), batch_size=512,
                                 path_multiplier=1.5, patience=5, lambda_start=.1, verbose=0,
                                 device=device, random_state=1, torch_seed=1)
        path = clf.path(x, y, X_val=v, y_val=yv, return_state_dicts=False)
        details['path_length'] = len(path)
        scores = clf.feature_importances_.cpu().numpy()
    else:
        scores, details = neural(h, method, z['train'], y, z['val'], yv, device)
    assert np.isfinite(scores).all() and scores.shape == (h.d,)
    rec = dict(case=h.name, method=method, seed=1, input=h.fingerprint, scores=scores.tolist(),
               selected=np.argsort(-scores, kind='stable')[:28].tolist(), details=details,
               device=device, seconds=time.monotonic()-start)
    put_json(dest, rec)
    print(h.name, method, 'fitted', round(rec['seconds'], 1), flush=True)


def evaluate(h, method):
    from higgs_hpo import train
    if method == 'flex':
        with np.load(ROOT/'flex'/f'{h.name}-native.npz') as z:
            cols = z['selected'].tolist()
    elif method == 'flow':
        cols = read(ROOT/'claims'/f'{h.name}-flow.json')['selected']
    elif method == 'all':
        cols = list(range(h.d))
    else:
        rec = read(OUT/f'{h.name}-{method}.json')
        assert rec['input'] == h.fingerprint
        cols = rec['selected']
    assert len(set(cols)) == (h.d if method == 'all' else 28)
    target = OUT/f'{h.name}-{method}-mlp.json'
    if target.exists():
        assert read(target)['selected'] == cols
        return
    x = h.inputs(cols, ('train', 'val', 'test'))
    results, preds = [], []
    for seed in SEEDS:
        res, test = train(h, x, DEFAULT, seed, final=True)
        results.append(dict(res, model_seed=seed))
        preds.append(test)
    np.savez_compressed(target.with_suffix('.npz'), logits=preds, y=h.y['test'], ids=h.rows['test'])
    put_json(target, dict(input=h.fingerprint, selected=cols, cfg=DEFAULT, results=results))
    print(h.name, method, 'evaluated', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--methods', nargs='+', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--cases', type=int, nargs='+', default=list(range(6)))
    p.add_argument('--evaluate', action='store_true')
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for i in args.cases:
        h = Higgs(i)
        for name in args.methods:
            if name == 'AM' and i % 2:
                continue
            if args.evaluate:
                evaluate(h, name)
            else:
                assert name in METHODS
                fit(h, name, args.device)
