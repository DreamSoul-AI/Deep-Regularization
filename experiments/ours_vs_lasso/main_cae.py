"""Use the existing compatible TensorFlow/Keras selector on paired training data."""
import argparse
import contextlib
import os
from pathlib import Path
import random
import time

import numpy as np
from main_synthetic import cases, location, save, TASKS, SEED
import baseline_supplement
import sys

p = argparse.ArgumentParser()
p.add_argument('--benchmark', type=Path, required=True)
p.add_argument('--dims', type=int, nargs='+', default=[128, 256, 1024, 2048])
args = p.parse_args()
sys.path.insert(0, str(args.benchmark.resolve()))
from src import data

for d in args.dims:
    for task in TASKS:
        for meta, (x, y, _, support) in cases(data, task, d):
            if location(meta, 'cae').exists():
                continue
            start = time.monotonic()
            x = (x-x.mean(0))/(x.std(0)+1e-8)
            np.random.seed(SEED)
            random.seed(SEED)
            with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
                score = baseline_supplement.score_model('cae_keras', x, y, len(support), None, None, None)
            save(meta, 'cae', score, support, start, seed=SEED)
