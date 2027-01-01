"""Compare Flow gate warmups and a shared wider downstream MLP."""

import argparse
import math
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import torch
import numpy as np

from . import compare_downstream_matched_initialization as paired
from . import run_downstream_baselines as base
from . import run_downstream_expansion_matrix as matrix


LONG_CASE = "covtype-random_feats-50"
LONG_EPOCHS = (5, 20, 40)
LONG_BATCH = 512


def train_joint(folder, reference, x, y, meta, candidate):
    path = folder/"joint-ranking.json"
    if path.is_file():
        return matrix.read(path)
    original_segment = reference.segment
    gate_motion = {}

    def enable_joint(model, spatial, targets, optimizer, rng, steps, batch, **kwargs):
        warm = kwargs.get("masks") is not None and kwargs.get("penalty") is None
        if warm:
            model.gate.requires_grad_(True)
        result = original_segment(model,spatial,targets,optimizer,rng,steps,batch,**kwargs)
        if warm:
            gate_motion["max_abs_change"] = (model.gate.detach()-1).abs().max().item()
        return result

    c = candidate["penalty"]
    with (patch.object(reference,"segment",enable_joint),
          patch.object(base,"flow_penalties",return_value=np.array([c]))):
        scores, record = base.flow_scores(x,y,meta["task"],reference)
    if not gate_motion.get("max_abs_change",0)>0:
        raise RuntimeError(f"Expected joint Y warmup to update the gate: {folder}")
    columns = sorted(np.argsort(-scores,kind="stable")[:meta["original_width"]].tolist())
    result = dict(columns=columns, C=c, gate_motion=gate_motion, selector=record)
    matrix.write(path,result)
    return result


def short_fit(folder, anchor, x, y, data, lr, masks):
    results = {}
    for seed in base.EVAL_SEEDS:
        state,receipt=paired.initial_model(anchor,data["expanded_width"],int(y["train"].max().item())+1,seed)
        generator=torch.Generator(device="cuda").manual_seed(seed)
        batches=torch.randint(len(y["train"]),(base.MLP_STEPS,1024),generator=generator,device="cuda")
        full=matrix.read(anchor/f"all-seed{seed}.json")
        old=full["contract"]
        batch_sha=paired.tensor_stamp({"batches":batches})
        if (batch_sha,receipt["initial_weights_sha256"],lr) != (
            old["batches_sha256"],old["initial_weights_sha256"],old["lr"]
        ):
            raise ValueError("Archived full-input run has a different training stream")
        seed_results={}
        cache={tuple(masks["all"]):full["test"]}
        for method in ("frozen","joint"):
            cols=masks[method]
            path=folder/f"short-{method}-seed{seed}.json"
            contract=dict(columns=cols,lr=lr,seed=seed,batches_sha256=batch_sha,
                          initial_weights_sha256=receipt["initial_weights_sha256"])
            if path.exists():
                saved=matrix.read(path)
                if saved["contract"]!=contract or saved["dropout"]!=full["dropout_final_sha256"]:
                    raise ValueError(f"Stale short-budget result: {path}")
                score=saved["test"]
            else:
                mask=torch.zeros(data["expanded_width"],dtype=torch.bool,device="cuda")
                mask[cols]=True
                model=paired.model_for(data["expanded_width"],state["6.weight"].shape[0]).cuda()
                if tuple(cols) in cache:
                    score,dropout=cache[tuple(cols)],full["dropout_final_sha256"]
                else:
                    score,dropout=paired.fit(model,state,x["train"]*mask,y["train"],x["test"]*mask,
                                             y["test"],batches,seed,lr,data)
                if dropout != full["dropout_final_sha256"]:
                    raise ValueError("Dropout random stream differs from the full-input run")
                matrix.write(path,dict(contract=contract,test=score,dropout=dropout))
            cache[tuple(cols)]=score
            seed_results[method]=score
        results[seed]=dict(all=full["test"],**seed_results)
    return results


def wide_model(width, outputs):
    layers=[]
    for a,b in zip((width,384,256),(384,256,128)):
        layers.extend((torch.nn.Linear(a,b),torch.nn.ReLU(),torch.nn.Dropout(.15)))
    return torch.nn.Sequential(*layers,torch.nn.Linear(128,outputs))


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pred=torch.cat([model(part).argmax(1) for part in x.split(8192)])
        acc=float((pred==y).float().mean())
    model.train()
    return acc


def long_fit(folder, x, y, data, masks):
    seed=1
    width=data["expanded_width"]
    outputs=int(y["train"].max().item())+1
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        state=wide_model(width,outputs).state_dict()
    state_path=folder/"wide-init.pt"
    if state_path.exists():
        saved=torch.load(state_path,map_location="cpu",weights_only=True)
        if paired.tensor_stamp(saved)!=paired.tensor_stamp(state):
            raise ValueError("Wide MLP initialization changed")
    else:
        torch.save(state,state_path)
    results={}
    for method,cols in masks.items():
        path=folder/f"wide-{method}.json"
        if path.exists():
            result=matrix.read(path)
            if result["columns"]!=cols or result["init"]!=paired.tensor_stamp(state):
                raise ValueError("Wide budget result has a different initialization or mask")
            results[method]=result
            continue
        print("WIDE",method,flush=True)
        mask=torch.zeros(width,dtype=torch.bool,device="cuda")
        mask[cols]=True
        xx={part:val*mask for part,val in x.items()}
        model=wide_model(width,outputs).cuda()
        model.load_state_dict(state)
        lr=torch.tensor(.002/5,device="cuda")
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.00001,fused=True,capturable=True)
        ids=torch.zeros(LONG_BATCH,dtype=torch.long,device="cuda")

        def one_step():
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(xx["train"][ids]),y["train"][ids])
            loss.backward()
            opt.step()
            return loss

        cuda_graph=torch.cuda.CUDAGraph()
        generator=torch.Generator(device="cuda").manual_seed(seed)
        torch.cuda.manual_seed(seed)
        epoch_metrics=[]
        best_acc=-math.inf
        best_state=None
        best_epoch=None
        for epoch in range(1,LONG_EPOCHS[-1]+1):
            order=torch.randperm(len(y["train"]),generator=generator,device="cuda")
            lr.fill_(.002*min(epoch/5,1.))
            steps=order[:len(order)//LONG_BATCH*LONG_BATCH].view(-1,LONG_BATCH)
            for index,batch in enumerate(steps):
                ids.copy_(batch)
                if epoch==1 and index<2:
                    loss=one_step()
                else:
                    if epoch==1 and index==2:
                        with torch.cuda.graph(cuda_graph,stream=torch.cuda.current_stream()):
                            loss=one_step()
                    cuda_graph.replay()
            if epoch in LONG_EPOCHS:
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Non-finite wide fit: {method} epoch {epoch}")
                val=accuracy(model,xx["val"],y["val"])
                epoch_metrics.append(dict(epoch=epoch,val=val,
                                          dropout=paired.tensor_stamp({"dropout":torch.cuda.get_rng_state()})))
                if val>best_acc:
                    best_acc,best_epoch=val,epoch
                    best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
                print("WIDE",method,epoch,val,flush=True)
        model.load_state_dict(best_state)
        result=dict(columns=cols,init=paired.tensor_stamp(state),validation=epoch_metrics,
                    selected_epoch=best_epoch,test=accuracy(model,xx["test"],y["test"]))
        matrix.write(path,result)
        results[method]=result
    if len({tuple((p["epoch"],p["dropout"]) for p in r["validation"]) for r in results.values()})!=1:
        raise ValueError("Different wide-training dropout streams")
    return results


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot",type=Path,required=True)
    cli.add_argument("--matched",type=Path,required=True)
    cli.add_argument("--c-search",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--report",action="store_true")
    args=cli.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    reference=base.load_flow_reference(args.pilot)
    matrix.lock(out/"manifest.json",dict(
        source=matrix.stamp(Path(reference.__file__)), pinned_binary=matrix.stamp(reference.SOURCE),
        anchor=matrix.stamp(args.matched/"manifest.json"), c_search=matrix.stamp(args.c_search/"manifest.json"),
        code=matrix.stamp(Path(__file__)), short_seeds=list(base.EVAL_SEEDS),
        short_steps=base.MLP_STEPS, gate_comparison="Y warmup trainable vs frozen",
        wide_case=LONG_CASE, wide_epochs=list(LONG_EPOCHS), wide_seed=1, wide_batch=LONG_BATCH,
        wide_hidden=[384,256,128], wide_dropout=.15, wide_peak_lr=.002, wide_wd=.00001,
    ))
    if not args.report:
        torch.cuda.set_per_process_memory_fraction(.35)
    summary=[]
    for dataset in ("covtype","higgs_small"):
        for expansion,fraction in matrix.CASES:
            name=f"{dataset}-{expansion}-{round(100*fraction)}"
            folder=out/name
            folder.mkdir(exist_ok=True)
            anchor=args.matched/name
            x,y,data=base.load_case(args.pilot/"data",dataset,expansion=expansion,fraction=fraction)
            spec=matrix.read(anchor/"protocol.json")
            if spec["data"]!=data:
                raise ValueError(f"Input split changed: {name}")
            c_index=0 if dataset=="covtype" or expansion=="random_feats" else 1
            c_record=matrix.read(args.c_search/name/"candidates.json")
            frozen=next(c for c in c_record["candidates"] if c["penalty"]==c_record["source"]["new_penalties"][c_index])
            start=perf_counter()
            if args.report:
                joint=matrix.read(folder/"joint-ranking.json")
                short=matrix.read(folder/"short.json")
            else:
                joint=train_joint(folder,reference,x,y,data,frozen)
                x={key:torch.from_numpy(v).cuda() for key,v in x.items()}
                y={key:torch.from_numpy(v).cuda() for key,v in y.items()}
                masks=dict(all=list(range(data["expanded_width"])),frozen=frozen["columns"],joint=joint["columns"])
                short=short_fit(folder,anchor,x,y,data,spec["lr"],masks)
                matrix.write(folder/"short.json",short)
            if joint["C"]!=frozen["penalty"]:
                raise ValueError(f"Different selector C: {name}")
            metric="accuracy" if dataset=="covtype" else "auroc"
            values={method:mean(r[method][metric] for r in short.values()) for method in ("all","frozen","joint")}
            summary.append(dict(case=name,C=joint["C"],metric=metric,**values,
                                overlap=len(set(joint["columns"]) & set(frozen["columns"])),
                                frozen_original=frozen["selected_original"],
                                joint_original=sum(j<data["original_width"] for j in joint["columns"])))
            paired.csv_write(out/"summary.csv",summary)
            print("DONE",name,values,round(perf_counter()-start,1),flush=True)
    if not args.report and not (out/"wide-summary.json").exists():
        folder=out/LONG_CASE
        x,y,data=base.load_case(args.pilot/"data","covtype",expansion="random_feats",fraction=.5)
        joint=matrix.read(folder/"joint-ranking.json")
        frozen=next(c for c in matrix.read(args.c_search/LONG_CASE/"candidates.json")["candidates"]
                    if c["penalty"]==joint["C"])
        masks=dict(all=list(range(data["expanded_width"])),frozen=frozen["columns"],joint=joint["columns"])
        if data != matrix.read(args.matched/LONG_CASE/"protocol.json")["data"]:
            raise ValueError("Wide trainer needs the same covtype data split")
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            x={key:torch.from_numpy(v).cuda() for key,v in x.items()}
            y={key:torch.from_numpy(v).cuda() for key,v in y.items()}
            wide=long_fit(folder,x,y,data,masks)
        torch.cuda.current_stream().wait_stream(stream)
        matrix.write(out/"wide-summary.json",wide)
    if len(summary)!=8 or not (out/"wide-summary.json").exists():
        raise ValueError("Expected eight short and one wide paired comparison")


if __name__=="__main__":
    main()
