"""Compare learning-rate schedules on the same 512-feature gate/ADMM recipe."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import torch
import numpy as np

from .admm_lr_flow_core import (
    STEPS_PER_CANDIDATE, WARMUP, X_STEPS, clean_y_objective, cuda_optimizer,
    fit_label_segment_cuda, make_model, measure, pretrain_x, probe,
)
from .ranking_seed_sweep import digest, generate_cases


BASE_LR = .001
LOW_FLOOR = .00003
HIGH_FLOOR = .0003
BUDGET = WARMUP + STEPS_PER_CANDIDATE
PREFIX = 4992


class HigherFloor:
    def __init__(self, original, optimizer):
        self.original = original
        self.lr = optimizer.param_groups[0]["lr"]
        cosine = 2 * (HIGH_FLOOR-LOW_FLOOR)/(BASE_LR-LOW_FLOOR)-1
        self.crossing = math.ceil(BUDGET * math.acos(cosine) / math.pi)

    def step(self):
        if self.original.last_epoch < self.crossing:
            self.original.step()
            if self.original.last_epoch == self.crossing:
                self.lr.fill_(HIGH_FLOOR)


def constant(optimizer):
    return torch.optim.lr_scheduler.ConstantLR(optimizer,factor=1.,total_iters=BUDGET)


def fit(initial_weights, x, y, heldout_x, heldout_y, c):
    model = make_model(512,"resnet",128).cuda()
    model.load_state_dict(initial_weights)
    optimizer = cuda_optimizer(model.parameters())
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,BUDGET,eta_min=LOW_FLOOR)
    rng = torch.Generator().manual_seed(17)
    fit_label_segment_cuda(model,x,y,optimizer,cosine,rng,WARMUP,objective=clean_y_objective)
    snapshot = (deepcopy(model.state_dict()), deepcopy(optimizer.state_dict()),
                deepcopy(cosine.state_dict()), rng.get_state())
    warmup = measure(model,model.gate,WARMUP)
    warmup["truth_gates"] = model.gate[:2].detach().tolist()
    arms = {}

    def continuation(name,start):
        model.load_state_dict(snapshot[0])
        optimizer.load_state_dict(deepcopy(snapshot[1]))
        cosine.load_state_dict(snapshot[2])
        rng.set_state(snapshot[3])
        assert measure(model,model.gate,WARMUP)["scores"] == warmup["scores"]
        if name == "higher_floor":
            return HigherFloor(cosine,optimizer)
        if name == "constant_admm":
            return constant(optimizer)
        if name == "constant_all":
            model.load_state_dict(initial_weights)
            optimizer.state.clear()
            optimizer.param_groups[0]["lr"].fill_(BASE_LR)
            optimizer.param_groups[0]["initial_lr"] = torch.as_tensor(BASE_LR,device=x.device)
            rng.manual_seed(17)
            schedule = constant(optimizer)
            fit_label_segment_cuda(model,x,y,optimizer,schedule,rng,WARMUP,objective=clean_y_objective)
            start.update(measure(model,model.gate,WARMUP))
            start["truth_gates"] = model.gate[:2].detach().tolist()
            return schedule
        return cosine

    for name in ("original_cosine","higher_floor","constant_admm","constant_all"):
        start = dict(warmup)
        schedule = continuation(name,start)
        history = []
        init_lr = float(optimizer.param_groups[0]["lr"])
        print(name, "ADMM start LR",init_lr,flush=True)

        def record(step,z,dual,previous_z,previous_dual):
            row = measure(model,z,WARMUP+step)
            if step != STEPS_PER_CANDIDATE:
                row.pop("scores")
            row["lr_next"] = float(optimizer.param_groups[0]["lr"])
            row["truth_gates"] = model.gate[:2].detach().tolist()
            row["truth_z"] = z[:2].tolist()
            row["primal_max"] = (model.gate.detach()-z).abs().max().item()
            row["truth_primal_abs"] = (model.gate[:2].detach()-z[:2]).abs().tolist()
            if step in (3008,4992,5504,5760,5984,STEPS_PER_CANDIDATE):
                row["heldout"] = probe(model,heldout_x,heldout_y,93)
            history.append(row)

        fit_label_segment_cuda(model,x,y,optimizer,schedule,rng,STEPS_PER_CANDIDATE,c,
                               objective=clean_y_objective,observe=record,observe_updates=True)
        end = history[-1]
        tail = history[-32:]
        flips = [sum(a["truth_in_z"][j]!=b["truth_in_z"][j] for a,b in zip(tail[1:],tail[:-1]))
                 for j in (0,1)]
        arms[name] = dict(start_lr=init_lr,warmup=start,history=history,tail_switches=flips,
                          tail_both_in_z=sum(all(row["truth_in_z"]) for row in tail))
        print(name,"tail switches",flips,"truth ranks",end["truth_ranks"],"truth Z",end["truth_in_z"],
              "heldout",round(end["heldout"]["accuracy"],4),flush=True)
    return arms


def fit_tail(initial_weights,x,y,heldout_x,heldout_y,c):
    model=make_model(512,"resnet",128).cuda()
    model.load_state_dict(initial_weights)
    optimizer=cuda_optimizer(model.parameters())
    cosine=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,BUDGET,eta_min=LOW_FLOOR)
    rng=torch.Generator().manual_seed(17)
    fit_label_segment_cuda(model,x,y,optimizer,cosine,rng,WARMUP,objective=clean_y_objective)
    high_lr=float(optimizer.param_groups[0]["lr"])
    z,dual=fit_label_segment_cuda(model,x,y,optimizer,cosine,rng,PREFIX,c,objective=clean_y_objective)
    snapshot=(deepcopy(model.state_dict()),deepcopy(optimizer.state_dict()),
              deepcopy(cosine.state_dict()),rng.get_state())
    boundary=measure(model,z,WARMUP+PREFIX)
    boundary["lr_next"]=float(optimizer.param_groups[0]["lr"])
    arms={}
    for name in ("original_cosine","raise_last_1008"):
        model.load_state_dict(snapshot[0])
        optimizer.load_state_dict(deepcopy(snapshot[1]))
        cosine.load_state_dict(snapshot[2])
        rng.set_state(snapshot[3])
        assert measure(model,z,WARMUP+PREFIX)["scores"]==boundary["scores"]
        if name == "raise_last_1008":
            optimizer.param_groups[0]["lr"].fill_(high_lr)
            schedule=constant(optimizer)
        else:
            schedule=cosine
        start_lr=float(optimizer.param_groups[0]["lr"])
        history=[]

        def record(step,local_z,local_dual,previous_z,previous_dual):
            row=measure(model,local_z,WARMUP+PREFIX+step)
            row["lr_next"]=float(optimizer.param_groups[0]["lr"])
            row["truth_gates"]=model.gate[:2].detach().tolist()
            row["truth_z"]=local_z[:2].tolist()
            row["primal_max"]=(model.gate.detach()-local_z).abs().max().item()
            history.append(row)

        fit_label_segment_cuda(model,x,y,optimizer,schedule,rng,STEPS_PER_CANDIDATE-PREFIX,c,
                               objective=clean_y_objective,initial_aux=(z,dual),observe=record,
                               observe_updates=True)
        history[-1]["heldout"]=probe(model,heldout_x,heldout_y,93)
        flips=[sum(a["truth_in_z"][j]!=b["truth_in_z"][j] for a,b in zip(history[1:],history[:-1]))
               for j in (0,1)]
        arms[name]=dict(start_lr=start_lr,history=history,tail_switches=flips,
                        tail_both_in_z=sum(all(row["truth_in_z"]) for row in history))
        print(name,"tail LR",start_lr,"switches",flips,"truth ranks",history[-1]["truth_ranks"],
              "truth Z",history[-1]["truth_in_z"],flush=True)
    return boundary,arms


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    previous = json.loads(args.reference.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    receipt = dict(x_steps=X_STEPS,y_warmup_steps=WARMUP,y_admm_steps=STEPS_PER_CANDIDATE,
                   C=previous["C"],tail_only=args.tail_only,runs=[])
    if args.out.exists():
        receipt = json.loads(args.out.read_text(encoding="utf-8"))
    done = {(row["task"],row["seed"]) for row in receipt["runs"]}
    for seed in args.seeds:
        cases={task:next(generate_cases(seed,task,512)) for task in ("xor","ring")}
        anchor=cases["xor"]
        np.testing.assert_array_equal(anchor["x"],cases["ring"]["x"])
        fit_rows=np.random.default_rng(15).permutation(anchor["train"])[128:]
        test=anchor["test"]
        x=torch.as_tensor(anchor["x"],dtype=torch.float32,device="cuda")
        pretrained=make_model(512,"resnet",128).cuda()
        pretrain_x(pretrained,x[fit_rows],x[test])
        for task,case in cases.items():
            if args.tail_only and task != "xor":
                continue
            if (task,seed) in done:
                continue
            old,=(row for row in previous["runs"] if (row["task"],row["seed"])==(task,seed))
            assert digest(case)==old["data_sha256"]
            y=torch.as_tensor(2*case["y"]-1,dtype=torch.float32,device="cuda")[:,None]
            print(task,seed,flush=True)
            if args.tail_only:
                boundary,arms=fit_tail(pretrained.state_dict(),x[fit_rows],y[fit_rows],x[test],y[test],receipt["C"][task])
                old_end=old["transferred"][-1]
                torch.testing.assert_close(torch.tensor(arms["original_cosine"]["history"][-1]["scores"]),
                                           torch.tensor(old_end["scores"]),atol=1e-6,rtol=1e-5)
                receipt["boundary_step"]=boundary["step"]
            else:
                arms=fit(pretrained.state_dict(),x[fit_rows],y[fit_rows],x[test],y[test],receipt["C"][task])
                assert arms["original_cosine"]["warmup"]["scores"]==old["transferred"][-2]["scores"]
                assert arms["original_cosine"]["history"][-1]["scores"]==old["transferred"][-1]["scores"]
            receipt["runs"].append(dict(task=task,seed=seed,data_sha256=digest(case),arms=arms))
            args.out.write_text(json.dumps(receipt,allow_nan=False,separators=(",", ":"))+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=(4,5))
    parser.add_argument("--tail-only",action="store_true")
    run(parser.parse_args())
