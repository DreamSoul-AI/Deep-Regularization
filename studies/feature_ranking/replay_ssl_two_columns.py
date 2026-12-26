"""Final isolated B replay. prepare and train run in different processes."""
from pathlib import Path
import json
import os

import torch
import numpy as np

from . import ssl_two_columns as s

PREP = 'ssl-two-columns-20261226-redacted'
FIELDS = {'labeled_x','labeled_y','unlabeled_x','test_x'}


def prepare(approved):
    E = approved.resolve(strict=True)
    # This process exits before the worker starts. Hidden labels cannot be in its input.
    dest = s.output_path(E, PREP)
    all_cases = s.all_inputs()
    dest.mkdir()
    records = []
    for c, x, y, split in all_cases:
        seed = s.case_seed(c)
        few, other = s.hide_labels(split['train'], seed)
        test = split['test']
        assert len(few)==70 and len(other) in (635,636)
        assert np.array_equal(np.sort(np.r_[few,other]),np.sort(split['train']))
        assert not np.intersect1d(np.r_[few,other],np.r_[test,split['val']]).size
        path = dest / (c['name']+'.npz')
        with path.open('xb') as f:
            np.savez(f,labeled_x=x[few],labeled_y=y[few],unlabeled_x=x[other],test_x=x[test])
        records.append(dict(name=c['name'],seed=seed,sha=s.sha(path)))
    s.save_json(dest/'manifest.json',records)
    print(len(records), dest, s.sha(dest/'manifest.json'), torch.cuda.is_initialized())


def inputs(approved):
    E = approved.resolve(strict=True)
    assert s.SHARED.resolve(strict=True)==E
    rows = json.loads((E/PREP/'manifest.json').read_text(encoding='utf-8'))
    assert len(rows)==36 and len({r['name'] for r in rows})==36
    for r in rows:
        path = E/PREP/(r['name']+'.npz')
        assert path.resolve(strict=True).parent == E/PREP and s.sha(path)==r['sha']
        with np.load(path, allow_pickle=False) as a:
            assert set(a.files)==FIELDS and a['labeled_y'].shape == (70,)
            assert a['labeled_x'].shape==(70,2) and a['unlabeled_x'].shape in [(635,2),(636,2)]
            assert a['test_x'].shape in [(166,2),(167,2)]
    return rows


def prohibited(*args,**kwargs):
    raise RuntimeError('Forbidden data source or generator in isolated replay')


def execute(approved,name,rows,job):
    E = approved.resolve(strict=True)
    assert job.startswith(f'pid:{os.getpid()}@')
    dest = s.output_path(approved,name)
    dest.mkdir()
    s.generate = s.labels_from_coordinates = s.load_case = s.all_inputs = s.run_case = prohibited
    records=[]
    for r in rows:
        path = E/PREP/(r['name']+'.npz')
        assert s.sha(path)==r['sha']
        with np.load(path, allow_pickle=False) as a:
            tensor=lambda k:torch.as_tensor(a[k],device='cuda')
            init=s.classifier(r['seed']+3)
            models, trace=s.fit_group(init,tensor('labeled_x'),tensor('labeled_y'),
                                      tensor('unlabeled_x'),r['seed']+5)
            with torch.no_grad():
                test=tensor('test_x')
                logits=torch.stack([m(test) for m in models]).cpu().numpy()
        assert np.isfinite(logits).all()
        file=dest/(r['name']+'.npy')
        with file.open('xb') as f:
            np.save(f,logits,allow_pickle=False)
        records.append(dict(**r,logits=s.sha(file),trace={k:s.fingerprint(a) for k,a in trace.items()}))
        print(len(records),r['name'],flush=True)
    s.save_json(dest/'complete.json',dict(job=job,records=records,model_sha=s.sha(Path(s.__file__)),
        replay_sha=s.sha(Path(__file__)),manifest_sha=s.sha(E/PREP/'manifest.json')))

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--approved", type=Path, required=True)
    root = parser.parse_args().approved
    prepare(root)
    print("redaction checked", len(inputs(root)))
