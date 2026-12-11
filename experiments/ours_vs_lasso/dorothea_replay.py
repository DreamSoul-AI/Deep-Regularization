"""Replay one locked DOROTHEA trajectory. This command does not read official valid rows."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from real_benchmark import digest, load_flow
from retune_real import OUT as REAL, train_only, doro_fit
from wide_refine import ROOT, C, key, save

OUT = REAL.parent/'dorothea-diagnosis'
STEPS = [256,512,768,1024,1280,1536,2048,3072,4000,4992,6000]


def main(base):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    snap = Path('.tmp/binary-main/dorothea-full-seed0/after-warmup.pt')
    if not snap.is_file():
        raise FileNotFoundError('This audit uses the original 800-row post-warmup checkpoint.')
    from sklearn.preprocessing import StandardScaler
    x,y = train_only(base,'dorothea')
    h = digest(x)
    with np.load(ROOT/'refit/evidence/dorothea-flow.npz') as old, np.load(REAL/'dorothea-final.npz') as new:
        assert str(new['xhash'])==h and len(y)==800
        assert str(old['training_hash'])==str(new['training_hash'])==digest(y.astype(np.int64))
        expected = {6000:old['scores'],1024:new['scores']}
    x = StandardScaler().fit_transform(x).astype(np.float32)
    api = load_flow(Path('.tmp/neurips23-cache').resolve())
    original = api.flow.update_ratio_admm
    n = 0
    trace = {}
    def observe(m,z,u,pen):
        nonlocal n
        original(m,z,u,pen)
        n = min(n+api.flow.PROX_INTERVAL,6000)
        if n not in STEPS:
            return
        with torch.no_grad():
            a = m.column_norm().detach().cpu().numpy()
            g = m.gate.detach().cpu().numpy()
            score = (m.gate.abs()*m.column_norm()).detach().cpu().numpy()
            trace[f'z{n}'] = z.detach().cpu().numpy()
            trace[f'g{n}'],trace[f'norm{n}'],trace[f's{n}'] = g,a,score
        print(n,'active',int(np.count_nonzero(trace[f'z{n}'])),'max',float(score.max()),
              'matching archive',np.array_equal(score,expected[n]) if n in expected else '-',flush=True)
    with patch.object(api.flow,'update_ratio_admm',observe):
        states,config = doro_fit(api,x,y,1.,STEPS,True)
    assert config['batch_size']==16 and config['penalty']==C and n==6000
    for s in STEPS:
        assert np.array_equal(states[key(1.,s)],trace[f's{s}'])
        assert np.allclose(trace[f's{s}'],np.abs(trace[f'g{s}'])*trace[f'norm{s}'])
    save(Path('.tmp/binary-main/dorothea-trajectory.npz'),xhash=h,**trace)
    for s,ref in expected.items():
        assert np.array_equal(trace[f's{s}'],ref),f'Archive mismatch at {s}'
    print('Both endpoints match exactly.',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    main(p.parse_args().base)
