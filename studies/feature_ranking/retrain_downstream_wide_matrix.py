"""Retrain every saved feature selector with the same wide supervised MLP."""

import argparse
import math
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import torch
import numpy as np

from . import compare_downstream_matched_initialization as paired
from . import compare_flow_joint_warmup_fair as fair
from . import run_downstream_baselines as base
from . import run_downstream_expansion_matrix as matrix


METHODS = ("all","flow","lassonet","flex","rf","xgb","univariate")
SEEDS = (1,2,3)
WARMUP_EPOCHS = 5
PEAK_LR = .002
WEIGHT_DECAY = .00001


def metric_for(task):
    return {"binary":"auroc","multiclass":"accuracy","regression":"rmse"}[task]


@torch.no_grad()
def evaluate(model, x, y, meta):
    model.eval()
    logits=torch.cat([model(block) for block in x.split(8192)])
    task=meta["task"]
    if task=="regression":
        scores=dict(rmse=float((logits[:,0]-y).square().mean().sqrt())*meta["target_scale"])
    else:
        scores=dict(accuracy=float((logits.argmax(1)==y).float().mean()))
        if task=="binary":
            scores["auroc"]=float(base.roc_auc_score(y.cpu().numpy(),(logits[:,1]-logits[:,0]).cpu().numpy()))
    if not all(math.isfinite(v) for v in scores.values()):
        raise FloatingPointError("Non-finite supervised MLP metric")
    model.train()
    return scores


def train(model, state, x, y, meta, cols, seed, stream):
    model.load_state_dict(state)
    mask=torch.zeros(meta["expanded_width"],dtype=torch.bool,device="cuda")
    mask[cols]=True
    xx={key:val*mask for key,val in x.items()}
    ids=torch.zeros(fair.LONG_BATCH,dtype=torch.long,device="cuda")
    lr=torch.tensor(PEAK_LR/WARMUP_EPOCHS,device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=WEIGHT_DECAY,fused=True,capturable=True)
    is_regression=meta["task"]=="regression"
    fn=torch.nn.functional.mse_loss if is_regression else torch.nn.functional.cross_entropy

    def train_batch():
        opt.zero_grad(set_to_none=True)
        pred=model(xx["train"][ids])
        loss=fn(pred[:,0] if is_regression else pred,y["train"][ids])
        loss.backward()
        opt.step()
        return loss

    graph=torch.cuda.CUDAGraph()
    generator=torch.Generator(device="cuda").manual_seed(seed)
    torch.cuda.manual_seed(seed)
    metric=metric_for(meta["task"])
    direction=-1 if is_regression else 1
    best=-math.inf
    best_state=None
    best_epoch=None
    evaluations=[]
    model.train()
    for epoch in range(1,fair.LONG_EPOCHS[-1]+1):
        order=torch.randperm(len(y["train"]),generator=generator,device="cuda")
        steps=order[:len(order)//fair.LONG_BATCH*fair.LONG_BATCH].view(-1,fair.LONG_BATCH)
        lr.fill_(PEAK_LR*min(epoch/WARMUP_EPOCHS,1.))
        for index,batch in enumerate(steps):
            ids.copy_(batch)
            if epoch==1 and index<2:
                loss=train_batch()
            else:
                if epoch==1 and index==2:
                    with torch.cuda.graph(graph,stream=stream):
                        loss=train_batch()
                graph.replay()
        if epoch in fair.LONG_EPOCHS:
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite supervised loss at epoch {epoch}")
            scores=evaluate(model,xx["val"],y["val"],meta)
            dropout=paired.tensor_stamp({"dropout":torch.cuda.get_rng_state()})
            batch_hash=paired.tensor_stamp({"batch_random_state":generator.get_state()})
            evaluations.append(dict(epoch=epoch,scores=scores,dropout=dropout,batch_rng=batch_hash))
            if direction*scores[metric]>best:
                best=direction*scores[metric]
                best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
                best_epoch=epoch
    model.load_state_dict(best_state)
    return dict(validation=evaluations,selected_epoch=best_epoch,test=evaluate(model,xx["test"],y["test"],meta))


def case_masks(dataset,name,meta,rank_root,c_root,fair_root):
    rank_dir=rank_root/name
    masks={}
    for method in METHODS:
        path=rank_dir/f"{method}.json"
        r=matrix.checked_result(matrix.read(path),dict(dataset=dataset,method=method,**meta),path)
        masks[method]=dict(columns=sorted(r["columns"]),source_sha256=matrix.stamp(path))
    locked=c_root/name/"c-lock.json"
    masks["flow"]=dict(columns=matrix.read(locked)["columns"],source_sha256=matrix.stamp(locked))
    if dataset in ("higgs_small","covtype"):
        joint=fair_root/name/"joint-ranking.json"
        old=matrix.read(joint)
        masks["flow_joint"]=dict(columns=old["columns"],source_sha256=matrix.stamp(joint),selector_C=old["C"])
    return masks


def previous_wide(meta,name,seed,method,cols,init,fair_root):
    aliases={"all":"all","flow":"frozen","flow_joint":"joint"}
    if name!=fair.LONG_CASE or seed!=1 or method not in aliases:
        return None
    path=fair_root/name/f"wide-{aliases[method]}.json"
    r=matrix.read(path)
    if r["columns"]!=cols or r["init"]!=init:
        return None
    gen=torch.Generator(device="cuda").manual_seed(seed)
    evaluations=[]
    for epoch in range(1,fair.LONG_EPOCHS[-1]+1):
        torch.randperm(meta["split_sizes"]["train"],generator=gen,device="cuda")
        if epoch in fair.LONG_EPOCHS:
            point=next(v for v in r["validation"] if v["epoch"]==epoch)
            evaluations.append(dict(epoch=epoch,scores={"accuracy":point["val"]},dropout=point["dropout"],
                                    batch_rng=paired.tensor_stamp({"batch_random_state":gen.get_state()})))
    return dict(validation=evaluations,selected_epoch=r["selected_epoch"],test={"accuracy":r["test"]},
                historical_sha256=matrix.stamp(path))


def shared_state(folder,width,outs,seed):
    path=folder/f"init-{seed}.pt"
    if path.exists():
        return torch.load(path,map_location="cpu",weights_only=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        state=fair.wide_model(width,outs).state_dict()
    temp=path.with_suffix(".partial")
    torch.save(state,temp)
    temp.replace(path)
    return state


def fit_case(folder,name,x,y,meta,masks,fair_root,replay,manifest_sha):
    outs=1 if meta["task"]=="regression" else int(y["train"].max())+1
    records=[]
    if not replay:
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
    for seed in SEEDS:
        if replay and not (folder/f"init-{seed}.pt").exists():
            raise FileNotFoundError(f"Missing saved initial weights: {folder} seed {seed}")
        state=shared_state(folder,meta["expanded_width"],outs,seed)
        init=paired.tensor_stamp(state)
        seen={}
        for method,mask in masks.items():
            cols=mask["columns"]
            path=folder/f"{method}-seed{seed}.json"
            contract=dict(seed=seed,init=init,manifest_sha256=manifest_sha,**mask)
            if path.exists() or replay:
                record=matrix.read(path)
                if record["contract"]!=contract:
                    raise ValueError(f"Stale checkpoint or mask: {path}")
            else:
                start=perf_counter()
                key=tuple(cols)
                if key in seen:
                    result=seen[key]["result"]
                    evidence=dict(kind="identical_mask",method=seen[key]["method"])
                else:
                    result=previous_wide(meta,name,seed,method,cols,init,fair_root)
                    if result is None:
                        with torch.cuda.stream(stream):
                            xx={key:torch.from_numpy(v).cuda() for key,v in x.items()}
                            yy={key:torch.from_numpy(v).cuda() for key,v in y.items()}
                            model=fair.wide_model(meta["expanded_width"],outs).cuda()
                            result=train(model,state,xx,yy,meta,cols,seed,stream)
                        torch.cuda.current_stream().wait_stream(stream)
                        evidence=dict(kind="trained")
                    else:
                        evidence=dict(kind="verified_prior")
                record=dict(method=method,contract=contract,result=result,evidence=evidence,seconds=perf_counter()-start)
                matrix.write(path,record)
                print("DONE",name,method,seed,result["test"],result["selected_epoch"],
                      evidence["kind"],f"{record['seconds']:.1f}s",flush=True)
            if tuple(cols) in seen and seen[tuple(cols)]["result"]["test"]!=record["result"]["test"]:
                raise ValueError(f"Different metrics for an identical selected mask: {path}")
            seen[tuple(cols)]=record
            records.append(record)
        fingerprints={tuple((p["epoch"],p["dropout"],p["batch_rng"]) for p in r["result"]["validation"])
                      for r in seen.values()}
        if len(fingerprints)!=1:
            raise ValueError(f"Dropout or batch streams diverged: {name} seed {seed}")
    return records


def summarize(meta,dataset,records,masks):
    metric=metric_for(meta["task"])
    out=[]
    for method,mask in masks.items():
        subset=[r for r in records if r["method"]==method]
        scores=[r["result"]["test"][metric] for r in subset]
        out.append(dict(dataset=dataset,expansion=meta["expansion"],fraction=meta["expansion_fraction"],
                        method=method, metric=metric,mean=mean(scores),sd=stdev(scores),seeds=len(scores),
                        original_count=sum(j<meta["original_width"] for j in mask["columns"]),
                        trained=sum(r["evidence"]["kind"]=="trained" for r in subset),
                        prior=sum(r["evidence"]["kind"]=="verified_prior" for r in subset),
                        identical=sum(r["evidence"]["kind"]=="identical_mask" for r in subset)))
    return out


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot",type=Path,required=True)
    cli.add_argument("--rankings",type=Path,required=True)
    cli.add_argument("--c-search",type=Path,required=True)
    cli.add_argument("--fair",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--report",action="store_true")
    args=cli.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest=out/"manifest.json"
    matrix.lock(manifest,dict(code=matrix.stamp(Path(__file__)),wide_reference=matrix.stamp(Path(fair.__file__)),
                             selectors=matrix.stamp(args.rankings/"manifest.json"),
                             selection_C=matrix.stamp(args.c_search/"manifest.json"),
                             joint_reference=matrix.stamp(args.fair/"manifest.json"),
                             seeds=list(SEEDS),epochs=list(fair.LONG_EPOCHS),batch=fair.LONG_BATCH,
                             hidden=[384,256,128],activations="ReLU",dropout=.15,
                             warmup_epochs=WARMUP_EPOCHS,peak_lr=PEAK_LR,weight_decay=WEIGHT_DECAY,
                             checkpoint_rule="pick best of 5, 20, 40 on the validation metric"))
    if not (args.report or args.check):
        torch.cuda.set_per_process_memory_fraction(.35)
    summary=[]
    # Start with Covertype, where the historical downstream budget mattered most.
    for dataset in ("covtype","higgs_small","california_housing"):
        for expansion,fraction in matrix.CASES:
            name=f"{dataset}-{expansion}-{round(100*fraction)}"
            folder=out/name
            folder.mkdir(exist_ok=True)
            x,y,meta=base.load_case(args.pilot/"data",dataset,expansion=expansion,fraction=fraction)
            masks=case_masks(dataset,name,meta,args.rankings,args.c_search,args.fair)
            for method,r in masks.items():
                cols=r["columns"]
                want=meta["expanded_width"] if method=="all" else meta["original_width"]
                if len(set(cols))!=want or not all(0<=c<meta["expanded_width"] for c in cols):
                    raise ValueError(f"Invalid feature mask: {name}/{method}")
            matrix.lock(folder/"protocol.json",dict(meta=meta,masks=masks))
            if args.check:
                print("CHECKED",name,len(masks),meta["split_sha256"],flush=True)
                continue
            records=fit_case(folder,name,x,y,meta,masks,args.fair,args.report,matrix.stamp(manifest))
            summary.extend(summarize(meta,dataset,records,masks))
            paired.csv_write(out/"summary.csv",summary)
    if not args.check and len(summary)!=92:
        raise ValueError(f"Expected the 84 primary and 8 joint-warmup rows, found {len(summary)}")


if __name__=="__main__":
    main()
