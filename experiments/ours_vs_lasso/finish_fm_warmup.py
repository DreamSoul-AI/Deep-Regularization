"""Finish the frozen study from the five verified records. No external services."""
import sys
import time
from pathlib import Path

assert sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode
sys.path.insert(0, str(Path.cwd()))
from experiments.ours_vs_lasso import fm_warmup_local as local
from experiments.ours_vs_lasso.fm_warmup_local import w, report, torch, cm, OUT

PRIOR = "18d8eae9f11e6cffa5ea8aaa0bae5a17e17436b9e84689c0d9b3fb375cf492da"


def verify_inputs():
    for event in ("socket.__new__", "socket.connect", "socket.getaddrinfo", "subprocess.Popen"):
        try:
            sys.audit(event, None, None)
        except PermissionError:
            continue
        raise RuntimeError(event)
    assert cm.sha(Path(local.__file__)) == (OUT/"continued.lock").read_text()
    assert cm.sha(OUT/"design.json") == report.KEY == (OUT/"run.lock").read_text()
    cfg = cm.read(OUT/"design.json")
    assert cfg == w.design()
    status = cm.read(OUT/"status.json")
    assert cm.sha(OUT/"status.json") == PRIOR and status["design"] == report.KEY
    assert not status["done"] and not (OUT/"selection.json").exists()
    prev = status["rows"]
    assert [r["arm"] for r in prev] == list(w.ARMS)[:5]
    assert not list(OUT.rglob("*.part"))
    assert set(OUT.glob("*/*.npz")) == {Path(r["file"]) for r in prev if not r["reuse"]}
    for seed in w.DEV + w.FRESH:
        perm, key = report.original(seed)
        assert key == cfg["inputs"][str(seed)]
        if seed == w.DEV[0]:
            for r in prev:
                file = Path(r["file"])
                assert seed == r["seed"] and cm.sha(file) == r["sha"]
                assert r["hits"] == w.score(file, perm)
    print("Verified offline guard, seven input hashes and five saved rankings", flush=True)
    return cfg, prev


def initial(x, seed, identity, draws):
    n, masked = identity
    torch.default_generator.manual_seed(0)
    model = w.flow.ConditionalLabelEndpoint(512).cuda()
    if seed in w.DEV and identity == (1500,False):
        snapshot = w.old.load(w.old.OUT/str(seed)/"pretrain.pt")
        assert snapshot["design"] == w.PARENT and snapshot["seed"] == seed
        model.load_state_dict(snapshot["state"])
    else:
        w.train_x(model, x, n, draws["X"][:n] if masked else None)
    digest = cm.digest({k:t.cpu().numpy() for k,t in model.state_dict().items()})
    return model, digest


def finish(cfg, rows):
    with (OUT/"finish.lock").open("x") as f:
        f.write(cm.sha(Path(__file__)))
    with (OUT/"interrupted_2.json").open("xb") as f:
        f.write((OUT/"status.json").read_bytes())
    assert cm.sha(OUT/"interrupted_2.json") == PRIOR
    deadline = time.monotonic() + cfg["seconds"] - 300
    draws, key = w.draws_for(833,512,"cuda")
    assert key == cfg["draws"]
    candidate = None
    for stage,seeds in [("dev",w.DEV), ("fresh",w.FRESH)]:
        if stage=="fresh" and candidate==w.BASE:
            break
        arms = list(w.ARMS) if stage=="dev" else [w.BASE,candidate]
        for seed in seeds:
            folder = OUT/str(seed)
            folder.mkdir(exist_ok=(seed==w.DEV[0]))
            job = w.old.case(seed)
            assert cm.digest(job) == cfg["inputs"][str(seed)]
            x = torch.from_numpy(job["x"]).float().cuda()
            labels = torch.from_numpy(2*job["y"]-1).float().cuda().reshape(-1,1)
            space = w.flow.spatial_basis(x)
            cache = {}
            for a in arms:
                assert time.monotonic() < deadline
                xn,yn,flags = w.ARMS[a]
                ident = (xn,"X" in flags)
                if ident not in cache:
                    cache[ident] = initial(x,seed,ident,draws)
                model,state = cache[ident]
                existing = [r for r in rows if r["seed"]==seed and r["arm"]==a]
                if existing:
                    # Reconstruct the unsaved masked-X initialization and require bitwise agreement.
                    assert seed==w.DEV[0] and existing[0]["start"]==state
                    continue
                reuse = stage=="dev" and a in w.REUSED
                if reuse:
                    file = w.old.OUT/str(seed)/(w.REUSED[a]+".npz")
                else:
                    file = folder/(a+".npz")
                    assert not file.exists()
                    w.old.save_npz(file, w.fit(model,space,labels,draws,yn,flags))
                hits = w.score(file,job["perm"])
                rows.append(dict(stage=stage,seed=seed,arm=a,hits=hits,start=state,reuse=reuse,
                                 file=file.as_posix(),sha=cm.sha(file)))
                cm.save(OUT/"status.json",dict(design=report.KEY,rows=rows,at=cm.now(),done=False))
                print(cm.now(), len(rows), seed, a, hits, flush=True)
            del cache, model
        if stage=="dev":
            assert len(rows)==51
            totals = {a:sum(r["hits"] for r in rows if r["arm"]==a) for a in arms}
            candidate = w.choose(totals)
            cm.save(OUT/"selection.json",dict(totals=totals,candidate=candidate))
            print("Pre-specified choice",candidate,flush=True)
    assert len(rows)==(51 if candidate==w.BASE else 59)
    assert time.monotonic()<deadline and cfg==w.design()
    cm.save(OUT/"status.json",dict(design=report.KEY,rows=rows,at=cm.now(),done=True))


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        verify_inputs()
    elif sys.argv[1:]==["finish"]:
        cfg, rows = verify_inputs()
        with torch.cuda.stream(torch.cuda.Stream()):
            finish(cfg,rows)
        report.main()
    else:
        raise SystemExit("Use check or finish")
