"""Complete the untouched arms only. Reuse the one completed power fit."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0,str(Path.cwd()))
    from experiments.ours_vs_lasso import fm_warmup_local as offline_guard

import numpy as np
import torch
from experiments.ours_vs_lasso import fm_basis as b

cm = b.cm
INITIAL = b.OUT
DEST = Path("results/studies/fm_basis_cont_20261213")
PROTOCOL = Path("docs/plans/PLAN_20261213_FM_BASIS_CONT.md")
FIRST = "840605805537b820bf4547bdacfef926284d4425d5481f9fc5c9228b61a14b25"
SNAPSHOT = "9b558f0ee4961e6b0c0fbe87042e523bb17e5e06ab6bf60b52910fc4c09d5a80"
POWER = "aff7cdcc5f844b2620006fc1777cf547d426221a63a50764c219e0eb6d8ac4cc"


def prepare():
    assert cm.sha(INITIAL/"design.json") == FIRST and cm.read(INITIAL/"design.json") == b.design()
    assert cm.sha(INITIAL/"status.json") == SNAPSHOT
    initial = cm.read(INITIAL/"status.json")
    assert initial["fits"] == 1 and not initial["done"] and initial["design"] == FIRST
    assert set(initial["picks"]) == {"121321/fm", "121321/power"}
    assert (INITIAL/"121321/fold.lock").read_text() == FIRST
    assert not (INITIAL/"121321/fold.npz").exists()
    b.check_files(initial["files"])
    assert initial["files"] == {"121321/power.npz": POWER}
    for a in ["power","fm"]:
        f = INITIAL/"121321/power.npz" if a=="power" else b.parent.OUT/"121321/step_7500.npz"
        with np.load(f) as z:
            assert b.ranking(z["gate"],z["norm"]) == initial["picks"]["121321/"+a]
    b.OUT = DEST
    b.ARMS = ["power","soft"]
    b.PLAN = PROTOCOL
    return initial


def main():
    torch.set_num_threads(1)
    state = prepare()
    if sys.argv[1:] == ["test"]:
        assert b.select(dict(fm=[4]*4, power=[4]*4, soft=[5]*4)) == "soft"
        assert b.select(dict(fm=[4]*4, power=[5]*4, soft=[5]*4)) == "power"
        assert b.select(dict(fm=[4]*4, power=[4]*4, soft=[4]*4)) is None
        print("Verified interrupted parent, unchanged input and source hashes, two retained ranks, remaining rules")
    elif sys.argv[1:] == ["freeze"]:
        cfg = b.design()
        DEST.mkdir()
        cm.save(DEST/"design.json", cfg)
        key = cm.sha(DEST/"design.json")
        with (DEST/"run.lock").open("x") as f:
            f.write(key)
        # Carry over outputs only, charging 60s for the interrupted job against the same budget.
        (DEST/"121321").mkdir()
        with (DEST/"121321/power.npz").open("xb") as f:
            f.write((INITIAL/"121321/power.npz").read_bytes())
        state.update(design=key,seconds=state["seconds"]+60,source=FIRST,source_status=SNAPSHOT,
                     continuation=cm.sha(Path(__file__)))
        b.check_files(state["files"])
        cm.save(DEST/"status.json", state)
        print(key,state["continuation"])
    elif sys.argv[1:] == ["run"]:
        lock = cm.read(DEST/"status.json")
        assert lock["continuation"] == cm.sha(Path(__file__)) and lock["source_status"] == SNAPSHOT
        assert lock["fits"] == 1 and lock["picks"] == state["picks"]
        with (DEST/"continuation.lock").open("x") as f:
            f.write(lock["continuation"])
        with torch.cuda.stream(torch.cuda.Stream()):
            b.batch(23)
    else:
        raise SystemExit("test | freeze | run")


if __name__ == "__main__":
    main()
