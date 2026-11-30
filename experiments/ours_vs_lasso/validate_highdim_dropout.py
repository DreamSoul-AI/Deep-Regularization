"""Extend the paired current-method experiment to 1024 and 2048 features."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import numpy as np
import torch

from experiments.ours_vs_lasso.validate_current_dropout import (
    CONFIG, DOC, DROPOUT, ROOT, TASKS, digest, make_cases, sha, worker, write_json,
)

OUT = ROOT / '.tmp/current-dropout-highdim-v1'
DIMENSIONS = (1024, 2048)


def run(workers=6):
    OUT.mkdir(exist_ok=True, parents=True)
    files = [Path(__file__), DOC/'highdim/PROTOCOL.md', ROOT/'src/effective_gate.py',
             ROOT/'src/feature_selection_data.py']
    for name in ('current_method','effective_gate_warmup','effective_gate_legacy_recipe','validate_current_dropout'):
        files.append(Path(__file__).with_name(name+'.py'))
    manifest = dict(dimensions=DIMENSIONS, tasks=TASKS, config=asdict(CONFIG), dropout=asdict(DROPOUT),
                    seed=0, threads_per_fit=1, device='cpu', torch=torch.__version__, numpy=np.__version__,
                    python=platform.python_version(), sources={f.relative_to(ROOT).as_posix():sha(f) for f in files})
    path = OUT/'manifest.json'
    if path.exists():
        assert json.loads(path.read_bytes()) == json.loads(json.dumps(manifest))
    else:
        write_json(path,manifest)
    jobs = []
    for dimension in DIMENSIONS:
        for task in TASKS:
            for fold,case,truth in make_cases(dimension,task,None):
                data = OUT/f'{dimension}-{task}-{fold}.npz'
                case_hash = digest(case)
                if data.exists():
                    with np.load(data,allow_pickle=False) as archive:
                        assert digest(dict(archive)) == case_hash
                else:
                    with data.with_suffix('.partial').open('wb') as stream:
                        np.savez(stream,**case)
                    data.with_suffix('.partial').replace(data)
                jobs.append((dimension,task,fold,data,case_hash,truth))
    start = datetime.now(timezone.utc).isoformat()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(worker,job) for job in jobs]):
            pair = future.result()
            rows.extend(pair)
            r = pair[0]
            write_json(OUT/f"{r['dimension']}-{r['task']}-{r['fold']}.verified.json",pair)
    expected={(d,t,f,a) for d in DIMENSIONS for t in TASKS for f in range(6) for a in ('on','off')}
    assert {(r['dimension'],r['task'],r['fold'],r['arm']) for r in rows} == expected
    assert len(rows)==96 and all(r['source']=='new' for r in rows)
    assert all(sha(ROOT/p)==h for p,h in manifest['sources'].items())
    rows.sort(key=lambda r:(r['dimension'],r['task'],r['fold'],r['arm']))
    result = OUT/'results.jsonl'
    result.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    write_json(OUT/'verification.json',dict(status='passed',fits=len(rows),paired_folds=len(jobs),
               started_utc=start,finished_utc=datetime.now(timezone.utc).isoformat(),workers=workers,
               boundary_ties=sum(r['metrics']['support']['boundary_tie'] for r in rows),results_sha256=sha(result)))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,choices=range(1,7),default=6)
    run(parser.parse_args().workers)
