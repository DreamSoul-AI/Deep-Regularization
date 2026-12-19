"""Frozen XOR checkpoints: paired input permutations, no training or new ranking."""

import argparse
import csv
import gc
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
import numpy as np
from torch.nn import functional as F

from . import compare_discrete_label_gpu as shared
from . import admm_lr_flow_core as core
from .ranking_seed_sweep import generate_cases
from .prepare_discrete_label_comparison import fingerprint
from src.deep_regularization.discrete_label_flow import CategoricalLabelEndpoint

ARMS=shared.ARMS
STAGES=('warm','short','long')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def data_case(meta):
    seed,fold=meta['data_seed'],meta['fold']
    if seed==0:
        source=Path(meta['source_512'])
        assert digest(source)==meta['source_sha256']
        with np.load(source,allow_pickle=False) as f:
            case={k:f[k].copy() for k in ('x','y','train','test')}
    else:
        case=next(c for f,c in enumerate(generate_cases(seed,'xor',512)) if f==fold)
    stock=(2*np.random.default_rng(np.random.SeedSequence([seed,512,0])).random((1000,1536))-1).astype(np.float32)
    raw=np.column_stack((case['x'].astype(np.float32),stock))
    order=np.random.default_rng(15).permutation(case['train'])
    parts=dict(train=order[128:],val=order[:128],test=case['test'])
    assert fingerprint(raw)==meta['raw_x_sha256'] and fingerprint(case['y'])==meta['y_sha256']
    assert {k:fingerprint(v) for k,v in parts.items()}==meta['split_sha256']
    assert np.array_equal((raw[:,0]*raw[:,1]<=0),case['y'].astype(bool))
    x=torch.from_numpy(raw[parts['test']][:,meta['permutation']].copy())
    y=torch.as_tensor(case['y'][parts['test']],dtype=torch.long)
    return x,y


def noise_pair(scores,truth):
    return [j for j in sorted(range(len(scores)),key=lambda j:(-scores[j],j)) if j not in truth][:2]


class AffineProbe:
    """Reuse the stem, but permute spatial values before multiplying row-specific t."""

    def __init__(self,model,arm,x,y,t,epsilon,state,spatial=None):
        self.model,self.arm,self.x,self.y,self.t=model,arm,x,y,t
        self.backbone=model if arm==ARMS[1] else model.backbone
        self.spatial=shared.spatial(x) if spatial is None else spatial
        self.temporal=core.temporal_basis(t)
        self.blocks=self.backbone.endpoint[0].weight[:,:x.shape[1]*32].reshape(128,x.shape[1],32)
        self.noisy=torch.lerp(epsilon,model.label_codes[y],t) if arm==ARMS[1] else None
        self.scale=(t.square()+(1-t).square()).sqrt()
        label=(self.noisy/self.scale if arm==ARMS[1] else
               model.label_codes[state] if arm==ARMS[2] else torch.zeros_like(epsilon))
        basis=(self.spatial[...,None]*self.temporal[:,None,None,:]).flatten(-2)
        features=(basis*model.gate[:,None]).flatten(1)
        self.hidden=self.backbone.endpoint[0](torch.cat((features,self.backbone.time(t),label),1))
        self.state=state
        self.tail=self.backbone.endpoint[1:]
        self.base=self.decode(self.tail(self.hidden))
        self.base_loss=float(self.loss(self.base).mean())

    def decode(self,raw):
        if self.arm!=ARMS[1]:return raw
        return self.t*self.noisy/self.scale.square()+(1-self.t)*raw/self.scale

    def loss(self,prediction):
        if self.arm==ARMS[1]:return (prediction-self.model.label_codes[self.y]).square().mean(-1)
        labels=self.y.repeat(prediction.numel()//(len(self.y)*prediction.shape[-1]))
        return F.cross_entropy(prediction.reshape(-1,prediction.shape[-1]),labels,reduction='none').reshape(prediction.shape[:-1])

    def visible(self,prediction):
        return prediction if self.arm==ARMS[1] else prediction.softmax(-1)

    def changed(self,columns,orders):
        col=torch.tensor(columns,dtype=torch.long)
        spatial_delta=self.spatial[orders[...,None],col[None,None,:]]-self.spatial[:,col]
        basis_delta=(spatial_delta[...,None]*self.temporal[None,:,None,None,:]).flatten(-2)
        basis_delta=basis_delta*self.model.gate[col].reshape(1,1,-1,1)
        delta=torch.einsum('pnkc,hkc->pnh',basis_delta,self.blocks[:,col])
        shape=delta.shape
        raw=self.tail((self.hidden[None]+delta).reshape(-1,shape[-1])).reshape(*shape[:-1],-1)
        return self.decode(raw)

    def reference(self,x,t,epsilon,state):
        if self.arm==ARMS[0]:return self.model.direct_logits(x,t)
        if self.arm==ARMS[2]:return self.model(x,state,t)
        return self.model(x,torch.lerp(epsilon,self.model.label_codes[self.y[:len(x)]],t),t)

    def check(self,columns,orders,epsilon):
        n=min(8,len(self.x))
        baseline=self.reference(self.x[:n],self.t[:n],epsilon[:n],self.state[:n])
        changed=self.x[:n].clone()
        changed[:,columns]=self.x[orders[0,:n]][:,columns]
        expected=self.reference(changed,self.t[:n],epsilon[:n],self.state[:n])
        actual=self.changed(columns,orders[:1])[0,:n]
        torch.testing.assert_close(self.base[:n],baseline,rtol=5e-5,atol=2e-5)
        torch.testing.assert_close(actual,expected,rtol=5e-5,atol=2e-5)
        return max(float((self.base[:n]-baseline).abs().max()),float((actual-expected).abs().max()))


def draws(arm,y,regime):
    n=len(y)
    if regime=='native':
        for draw in range(4):
            rng=torch.Generator().manual_seed(691+draw)
            t=torch.rand((n,1),generator=rng)
            epsilon=torch.randn((n,1),generator=rng)
            source=torch.randint(2,(n,),generator=rng)
            state=torch.where(torch.rand((n,),generator=rng)<t[:,0],y,source)
            yield t,epsilon,state
    elif arm==ARMS[1]:
        rng=torch.Generator().manual_seed(880)
        for _ in range(4):yield torch.zeros(n,1),torch.randn((n,1),generator=rng),torch.zeros_like(y)
    else:
        for source in ((0,1) if arm==ARMS[2] else (0,)):
            yield torch.zeros(n,1),torch.zeros(n,1),torch.full_like(y,source)


def evidence(effects,truth_key,noise_keys,baseline):
    truth=torch.tensor(effects[truth_key]['loss_delta_by_permutation'],dtype=torch.float64)
    worst=max(noise_keys,key=lambda k:abs(np.mean(effects[k]['loss_delta_by_permutation'])))
    noise=torch.tensor(effects[worst]['loss_delta_by_permutation'],dtype=torch.float64)
    sign=1 if float(noise.mean())>=0 else -1
    gap=truth-sign*noise
    se=float(gap.std(unbiased=True)/len(gap)**.5)
    floor=max(.01*abs(baseline),2*se,1e-5)
    excess=float(gap.mean())
    return dict(truth_delta=float(truth.mean()),noise_envelope=float(abs(noise.mean())),
                worst_control=worst,excess=excess,paired_mc_se=se,required_margin=floor,
                clear=bool(excess>floor))


@torch.inference_mode()
def diagnose(model,arm,x,y,truth,fixed_noise,current_noise,random_pairs):
    groups=dict(truth_1=truth[:1],truth_2=truth[1:],truth_pair=truth,
                fixed_noise_1=fixed_noise[:1],fixed_noise_2=fixed_noise[1:],fixed_noise_pair=fixed_noise,
                current_noise_1=current_noise[:1],current_noise_2=current_noise[1:],current_noise_pair=current_noise)
    groups.update({f'random_pair_{i}':p for i,p in enumerate(random_pairs)})
    rng=torch.Generator().manual_seed(4109)
    orders=torch.stack([torch.randperm(len(x),generator=rng) for _ in range(8)])
    spatial=shared.spatial(x)
    original=x.clone();gate=model.gate.clone()
    results={}
    error=0.
    for regime in ('native','x_only_t0'):
        sums={k:torch.zeros(8,dtype=torch.float64) for k in groups}
        response={k:0. for k in groups}
        base_losses=[]
        for i,(t,epsilon,state) in enumerate(draws(arm,y,regime)):
            probe=AffineProbe(model,arm,x,y,t,epsilon,state,spatial)
            if i==0:error=max(error,probe.check(truth,orders,epsilon))
            base_losses.append(probe.base_loss)
            for name,columns in groups.items():
                prediction=probe.changed(columns,orders)
                sums[name]+=(probe.loss(prediction).mean(-1)-probe.base_loss).double()
                response[name]+=float((probe.visible(prediction)-probe.visible(probe.base)).square().mean())
            del probe
        effects={k:dict(columns=v,loss_delta_by_permutation=(sums[k]/len(base_losses)).tolist(),
                        output_rms=(response[k]/len(base_losses))**.5) for k,v in groups.items()}
        baseline=float(np.mean(base_losses))
        single_controls=[k for k in groups if 'noise_' in k and not k.endswith('pair')]
        pair_controls=[k for k in groups if k!='truth_pair' and ('noise_pair' in k or k.startswith('random_pair'))]
        criteria={k:evidence(effects,k,single_controls if k!='truth_pair' else pair_controls,baseline)
                  for k in ('truth_1','truth_2','truth_pair')}
        results[regime]=dict(baseline_loss=baseline,effects=effects,criteria=criteria,
                             both_clear=all(v['clear'] for v in criteria.values()),
                             draws=len(base_losses))
    assert torch.equal(original,x) and torch.equal(gate,model.gate)
    return results,error


@torch.inference_mode()
def self_check(output):
    torch.manual_seed(81)
    x=torch.randn(16,8);y=torch.arange(16)%2
    checks=[]
    for arm in ARMS:
        base=shared.make_gaussian_model(8,2)
        model=base if arm==ARMS[1] else CategoricalLabelEndpoint(base,2)
        result,error=diagnose(model,arm,x,y,[0,1],[2,3],[4,5],[[2,4],[3,5],[6,7],[2,6],[3,7],[4,6],[5,7],[2,7]])
        assert all(np.isfinite(v['baseline_loss']) for v in result.values())
        checks.append(dict(arm=arm,cached_full_max_abs=error))
    e=dict(truth=dict(loss_delta_by_permutation=[5.]*8),noise=dict(loss_delta_by_permutation=[.1]*8))
    assert evidence(e,'truth',['noise'],1.)['clear']
    assert not evidence(e,'noise',['truth'],1.)['clear']
    shared.write_json(output/'self-checks.json',dict(status='passed',checks=checks,input_and_gate_unchanged=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('.tmp/flow-seeds-duration-2048-20261219'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--self-check-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    protocol=dict(device='cpu',threads=1,task='xor',dimension=2048,seeds=[0,1,2],folds=list(range(6)),
                  arms=list(ARMS),stages=list(STAGES),split='entire original outer test,166/167 rows',
                  orders=8,permutation_seed=4109,noise_pairs='CE warm high scores; current high scores; eight fixed random pairs',
                  criterion='truth mean delta > abs noise envelope + max(1% baseline,2 paired permutation MCSE,1e-5); both singles and pair',
                  native_draw_seeds=[691,692,693,694],t0='Gaussian four seed880; discrete both uniform sources; CE zero label slot',
                  input_protocol_sha256=digest(args.input/'protocol.json'),source_sha256=digest(Path(__file__)))
    path=args.output/'protocol.json'
    if path.exists():assert read(path)==protocol,'Cannot resume changed diagnostic'
    else:shared.write_json(path,protocol)
    self_check(args.output)
    if args.self_check_only:return
    for source,h in read(args.input/'protocol.json')['sources'].items():assert digest(Path(source))==h
    manifest_path=Path('docs/研究记录 Research Record/20261219-flow-seed-duration/checkpoints-manifest.csv')
    with manifest_path.open() as f:manifest={r['path']:r['sha256'] for r in csv.DictReader(f)}
    failures=[];count=0
    start=time.perf_counter()
    for seed in range(3):
        for fold in range(6):
            folder=args.input/f'seed{seed}-xor-2048-fold{fold}'
            anchor=read(folder/f'{ARMS[0]}.json')
            meta=anchor['metadata'];truth=meta['support']
            x,y=data_case(meta)
            fixed=noise_pair(anchor['warm']['scores'],truth)
            pool=[j for j in range(2048) if j not in truth]
            choices=np.random.default_rng(4109+6*seed+fold).choice(pool,16,replace=False).reshape(8,2).tolist()
            for arm in ARMS:
                original=read(folder/f'{arm}.json')
                assert original['metadata']==meta
                for stage,budget in (('warm',0),('short',6000),('long',12000)):
                    destination=args.output/f'seed{seed}-fold{fold}-{arm}-{stage}.json'
                    cp_path=Path(original['warm_reference']) if stage=='warm' else folder/f'{arm}-{budget}.pt'
                    cp_hash=digest(cp_path)
                    if stage!='warm':assert cp_hash==manifest[cp_path.relative_to(args.input).as_posix()]
                    elif seed==0:
                        previous=read(Path('.tmp/flow-postwarm-paired-20261219')/f'xor-2048-fold{fold}'/f'{arm}.json')
                        assert cp_hash==previous['warm_checkpoint_sha256']
                    if destination.exists():
                        assert read(destination)['checkpoint_sha256']==cp_hash
                        count+=1;continue
                    try:
                        saved=torch.load(cp_path,map_location='cpu',weights_only=True)
                        saved_meta=saved.get('metadata',saved.get('contract',{}).get('metadata'))
                        assert saved_meta==meta
                        base=shared.make_gaussian_model(2048,2)
                        model=base if arm==ARMS[1] else CategoricalLabelEndpoint(base,2)
                        model.load_state_dict(saved['model']);model.eval()
                        del saved,base
                        state=original[stage]
                        assert model.gate.detach().tolist()==state['gate']
                        current=noise_pair(state['scores'],truth)
                        results,error=diagnose(model,arm,x,y,truth,fixed,current,choices)
                        record=dict(seed=seed,fold=fold,arm=arm,stage=stage,steps=budget,metadata=meta,
                                    source_json_sha256=digest(folder/f'{arm}.json'),
                                    checkpoint=cp_path.as_posix(),checkpoint_sha256=cp_hash,
                                    test_rows=len(x),test_x_sha256=fingerprint(x.numpy()),test_y_sha256=fingerprint(y.numpy()),
                                    truth_ranks=state['truth_ranks'],top2_hits=state['top2_hits'],
                                    fixed_noise=fixed,current_noise=current,random_pairs=choices,
                                    cached_full_max_abs=error,results=results)
                        shared.write_json(destination,record)
                        count+=1
                        print(f'DONE seed{seed}/Fold{fold}/{arm}/{stage}: ranks={state["truth_ranks"]}; t0 both={results["x_only_t0"]["both_clear"]}',flush=True)
                        del model,record
                    except Exception as error:
                        failures.append(dict(seed=seed,fold=fold,arm=arm,stage=stage,error=repr(error)))
                        shared.write_json(args.output/'failures.json',failures)
                        raise
                    gc.collect()
    shared.write_json(args.output/'completed.json',dict(status='completed' if count==162 and not failures else 'incomplete',
                                                      models=count,failures=failures,seconds=time.perf_counter()-start))
    if count!=162 or failures:raise RuntimeError('Incomplete diagnostic')


if __name__=='__main__':main()
