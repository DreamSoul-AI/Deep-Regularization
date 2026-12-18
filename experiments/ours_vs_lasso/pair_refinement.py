"""Optional residual interaction search after any feature ranking. No feature identities required."""
import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline


VARIANTS = ("label","ridge","trees")
BINS = 8
SHUFFLES = 7


def weights(x,y,anchors,variant):
    t = np.asarray(y,dtype=np.float64).reshape(-1)
    if variant not in VARIANTS or len(x)!=len(t):
        raise ValueError("Unknown method or mismatched labels")
    r = t.copy()
    if variant!="label":
        a = x[:,anchors].astype(np.float64)
        for fold,(train,hold) in enumerate(KFold(5,shuffle=True,random_state=53).split(a)):
            if variant=="ridge":
                model = make_pipeline(PolynomialFeatures(2,include_bias=False),StandardScaler(),
                                      Ridge(alpha=10.0))
            else:
                model = ExtraTreesRegressor(n_estimators=96,min_samples_leaf=5,
                                            random_state=107+fold,n_jobs=1)
            model.fit(a[train],t[train])
            r[hold] -= model.predict(a[hold])
    return r-r.mean()


def rank_bins(x):
    u = (rankdata(x,axis=0,method="average")-.5)/len(x)
    return {mode:np.minimum((v*BINS).astype(np.int64),BINS-1)
            for mode,v in (("rank",u),("distance",np.abs(2*u-1)))}


def shuffled(r):
    rng = np.random.default_rng(239)
    return np.stack([r]+[rng.permutation(r) for _ in range(SHUFFLES)])


@torch.no_grad()
def search(encoded,signals,device,block=128):
    """Blockwise maximum squared norm across i<j, including permutation controls."""
    n,d = encoded.shape
    bins = torch.as_tensor(encoded,dtype=torch.long,device=device)
    code = torch.zeros((n,d,BINS),device=device,dtype=torch.float32)
    code.scatter_(2,bins[:,:,None],1.)
    code -= code.mean(0,keepdim=True)
    flat = code.flatten(1)
    signals = torch.as_tensor(signals,device=device,dtype=flat.dtype)
    if signals.shape[1]!=n or d<2:
        raise ValueError("invalid input shape")
    maxima = []
    for r in signals:
        hits = []
        for lo in range(0,d-1,block):
            hi = min(lo+block,d-1)
            left = flat[:,lo*BINS:hi*BINS]*r[:,None]
            prod = left.T@flat[:,(lo+1)*BINS:]
            value = prod.square_().view(hi-lo,BINS,d-lo-1,BINS).sum((1,3))
            value.triu_()
            best,index = value.flatten().max(0)
            hits.append(torch.stack((best.double(),lo+index//(d-lo-1),lo+1+index%(d-lo-1))))
        hits = torch.stack(hits)
        maxima.append(hits[hits[:,0].argmax()])
    results = torch.stack(maxima).cpu().numpy()
    if not np.isfinite(results).all():
        raise ValueError("non-finite interaction scores")
    return results


def update(order,k,pair,allow):
    base = list(map(int,order[:k]))
    if not allow or set(pair)<=set(base):
        return base
    return (list(pair)+[i for i in base if i not in pair])[:k]


def refine_topk(x,y,scores,k,variant="ridge",device="cpu"):
    """Return k ordered input indices and the train-only pair search record."""
    x = np.asarray(x)
    scores = np.asarray(scores)
    if (x.ndim!=2 or scores.shape!=(x.shape[1],) or not 2<=k<=len(scores)
            or not all(np.isfinite(v).all() for v in (x,y,scores))):
        raise ValueError("invalid inputs")
    order = np.argsort(-scores,kind="stable")
    if len(scores)>k and scores[order[k-1]]==scores[order[k]]:
        raise ValueError("tie at the selection boundary")
    signals = shuffled(weights(x,y,order[:k],variant))
    candidates = {mode:search(encoded,signals,device) for mode,encoded in rank_bins(x).items()}
    mode = max(candidates,key=lambda m:candidates[m][0,0])
    best,i,j = candidates[mode][0]
    pair = [int(i),int(j)]
    control = float(max(c[1:,0].max() for c in candidates.values()))
    picked = update(order,k,pair,best>control)
    assert len(set(picked))==k
    return picked,dict(mode=mode,pair=pair,score=float(best),control=control,
                       changed=set(picked)!=set(order[:k]),maxima={k:v.tolist() for k,v in candidates.items()})
