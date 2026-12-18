"""Native Python worker for the unfinished warm-up study. No Internet sockets or children."""
import os
import sys
from pathlib import Path

assert sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode
assert Path.cwd()==Path(__file__).resolve().parents[2]
os.environ.update(POWERSHELL_TELEMETRY_OPTOUT="1", DOTNET_CLI_TELEMETRY_OPTOUT="1",
                  OTEL_SDK_DISABLED="true", DO_NOT_TRACK="1", PYTORCH_DISABLE_TELEMETRY="1",
                  HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1", DISABLE_TELEMETRY="1",
                  PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")


def local_only(event,args):
    if (event.startswith("socket.") and event!="socket.gethostname") or event in {
            "urllib.Request","http.client.connect","subprocess.Popen","os.system",
            "os.spawn","os.exec","os.startfile"}:
        raise PermissionError("No socket or child process allowed in this worker: "+event)


sys.addaudithook(local_only)
sys.path.insert(0,str(Path.cwd()))
from experiments.ours_vs_lasso import fm_gate_noise_offline as guard
from experiments.ours_vs_lasso import fm_warmup as w
from experiments.ours_vs_lasso import report_fm_warmup as report
import torch
import time

OUT,cm = w.OUT,w.cm
torch.set_num_threads(1)


def check():
    for ev in ("socket.__new__","socket.connect","socket.getaddrinfo","subprocess.Popen"):
        try:
            sys.audit(ev,None,None)
        except PermissionError:
            continue
        raise AssertionError(ev)
    assert report.KEY==cm.sha(OUT/"design.json")==(OUT/"run.lock").read_text()
    cfg = cm.read(OUT/"design.json")
    assert cfg==w.design()
    prev = cm.read(OUT/"status.json")
    assert not prev["done"] and prev["design"]==report.KEY
    assert [r["arm"] for r in prev["rows"]]==list(w.ARMS)[:3]
    assert {r["seed"] for r in prev["rows"]}=={w.DEV[0]}
    assert not list(OUT.rglob("*.part"))
    assert [p.name for p in OUT.glob("*/*.npz")]==["1500_3000_S.npz"]
    for item in prev["rows"]:
        assert cm.sha(Path(item["file"]))==item["sha"]
    print("Offline checks passed",cm.sha(Path(__file__)),flush=True)
    return cfg,prev


def continue_study(cfg,prev):
    with (OUT/"continued.lock").open("x") as f:
        f.write(cm.sha(Path(__file__)))
    cm.save(OUT/"interrupted.json",prev)
    deadline = time.monotonic()+cfg["seconds"]-180
    draws,h = w.draws_for(833,512,"cuda")
    assert h==cfg["draws"]
    rows,candidate = [],None
    for stage,seeds in [("dev",w.DEV),("fresh",w.FRESH)]:
        if stage=="fresh" and candidate==w.BASE:
            break
        arms = list(w.ARMS) if stage=="dev" else [w.BASE,candidate]
        for seed in seeds:
            path = OUT/str(seed)
            path.mkdir(exist_ok=seed==w.DEV[0])
            job = w.old.case(seed)
            assert cm.digest(job)==cfg["inputs"][str(seed)]
            x = torch.from_numpy(job["x"]).float().cuda()
            labels = torch.from_numpy(2*job["y"]-1).float().cuda().reshape(-1,1)
            space = w.flow.spatial_basis(x)
            starts = {}
            for a in arms:
                assert time.monotonic()<deadline
                xn,yn,flags = w.ARMS[a]
                ident = (xn,"X" in flags)
                reuse = stage=="dev" and a in w.REUSED
                if ident not in starts:
                    torch.default_generator.manual_seed(0)
                    model = w.flow.ConditionalLabelEndpoint(512).cuda()
                    if stage=="dev" and ident==(1500,False):
                        snap = w.old.load(w.old.OUT/str(seed)/"pretrain.pt")
                        assert snap["design"]==w.PARENT and snap["seed"]==seed
                        model.load_state_dict(snap["state"])
                    else:
                        w.train_x(model,x,xn,draws["X"][:xn] if ident[1] else None)
                    state = cm.digest({k:v.cpu().numpy() for k,v in model.state_dict().items()})
                    starts[ident] = (model,state)
                model,state = starts[ident]
                if reuse:
                    file = w.old.OUT/str(seed)/(w.REUSED[a]+".npz")
                else:
                    file = path/(a+".npz")
                    if len(rows)>=len(prev["rows"]):
                        assert not file.exists()
                        w.old.save_npz(file,w.fit(model,space,labels,draws,yn,flags))
                hits = w.score(file,job["perm"])
                rows.append(dict(stage=stage,seed=seed,arm=a,hits=hits,start=state,reuse=reuse,
                                 file=file.as_posix(),sha=cm.sha(file)))
                if len(rows)<=len(prev["rows"]):
                    assert rows[-1]==prev["rows"][len(rows)-1]
                else:
                    cm.save(OUT/"status.json",dict(design=report.KEY,rows=rows,at=cm.now(),done=False))
                print(cm.now(),len(rows),seed,a,flush=True)
            del starts,model
        if stage=="dev":
            totals = {a:sum(r["hits"] for r in rows if r["arm"]==a) for a in arms}
            candidate = w.choose(totals)
            cm.save(OUT/"selection.json",dict(totals=totals,candidate=candidate))
    assert len(rows)==(51 if candidate==w.BASE else 59)
    assert time.monotonic()<deadline and cfg==w.design()
    cm.save(OUT/"status.json",dict(design=report.KEY,rows=rows,at=cm.now(),done=True))
    print("Complete",len(rows),cm.now(),flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        check()
        with torch.cuda.stream(torch.cuda.Stream()):
            m = w.flow.ConditionalLabelEndpoint(8).cuda()
            x = torch.randn(120,8,device="cuda")
            w.train_x(m,x,8,w.mask(8,8,23,"cuda"))
            print("Checked optimizer",flush=True)
    elif sys.argv[1:]==["continue"]:
        cfg,prev = check()
        with torch.cuda.stream(torch.cuda.Stream()):
            continue_study(cfg,prev)
        report.main()
    elif sys.argv[1:]==["report"]:
        report.main()
    else:
        raise SystemExit("Use check, continue or report")
