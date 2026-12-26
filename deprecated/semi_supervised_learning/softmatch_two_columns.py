"""SoftMatch on the same label-redacted two-coordinate splits as the FixMatch replay."""
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F
import numpy as np

from . import ssl_two_columns as s

PREP = 'ssl-two-columns-20261226-redacted'
MANIFEST = '6471f19b26cce21d54eda8ae93861444e0035d29a567188624c94da3008a4ddd'
MOMENTUM = .999


class SoftMatch:
    """USB global truncated Gaussian weighting with uniform distribution alignment."""

    def __init__(self):
        self.marginal = None
        self.mu = .5
        self.var = 1.

    @torch.no_grad()
    def targets(self, probs):
        if probs.ndim != 2 or probs.size(1) != 2 or probs.size(0) < 2:
            raise ValueError('Expected a batch of at least two binary predictions')
        m = MOMENTUM
        avg = probs.mean(0)
        self.marginal = avg if self.marginal is None else m * self.marginal + (1 - m) * avg
        aligned = probs * ((.5 + 1e-6) / (self.marginal + 1e-6))
        confidence = (aligned / aligned.sum(-1, keepdim=True)).amax(-1)
        self.mu = m * self.mu + (1 - m) * confidence.mean()
        self.var = m * self.var + (1 - m) * confidence.var(unbiased=True)
        diff = (confidence - self.mu).clamp_max(0)
        weights = torch.exp(-2 * diff.square() / self.var.clamp_min(1e-12))
        # Alignment affects the weight only. Retain the weak-view hard class.
        return probs.argmax(-1), weights


def fit(x, y, aux, seed):
    model = s.classifier(seed + 3)
    init = s.fingerprint(torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy())
    model.to(x.device)
    opt = s.optimizer(model, .01)
    stream = s.rng(seed + 5, x.device)
    size = (s.STEPS, s.BATCH)
    labeled = torch.randint(len(x), size, generator=stream, device=x.device)
    draws = torch.randint(len(aux), size, generator=stream, device=x.device)
    noise = torch.randn((*size, 2), generator=stream, device=x.device)
    weak = aux[draws]
    strong = s.strong_view(weak.reshape(-1, 2), x.std(0).clamp_min(1e-6),
                           noise.reshape(-1, 2)).reshape_as(weak)
    lx, ly = x[labeled], y[labeled]
    probs = x.new_empty((*size, 2))
    weights = x.new_empty(size)
    state = SoftMatch()
    for i in range(s.STEPS):
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            probs[i] = model(weak[i]).softmax(-1)
            pseudo, weights[i] = state.targets(probs[i])
        loss = F.cross_entropy(model(lx[i]), ly[i])
        loss = loss + .25 * s.masked_pseudo_ce(model(strong[i]), pseudo, weights[i])
        loss.backward()
        opt.step()
    trace = dict(labeled=labeled.short(), draws=draws.short(), strong=strong)
    return (model.eval(), init, {k: s.fingerprint(v.cpu().numpy()) for k, v in trace.items()},
            probs.cpu().numpy(), weights.cpu().numpy())


def verify_inputs(approved, rows):
    path = approved / PREP / 'manifest.json'
    if s.sha(path) != MANIFEST or json.loads(path.read_text(encoding='utf-8')) != rows:
        raise ValueError('Redacted inputs changed')
    if (s.STEPS, s.BATCH) != (1200, 128):
        raise ValueError('Training budget changed')


def execute(approved, name, rows, job):
    if not job.startswith(f'pid:{os.getpid()}@'):
        raise RuntimeError('Missing live GPU registration')
    verify_inputs(approved, rows)
    dest = s.output_path(approved, name)
    dest.mkdir()
    records = []
    for row in rows:
        path = approved / PREP / (row['name'] + '.npz')
        if s.sha(path) != row['sha']:
            raise ValueError(path)
        with np.load(path, allow_pickle=False) as a:
            if set(a.files) != {'labeled_x', 'labeled_y', 'unlabeled_x', 'test_x'}:
                raise ValueError('Expected redacted arrays only')
            x, y, aux = (torch.as_tensor(a[k], device='cuda')
                         for k in ('labeled_x', 'labeled_y', 'unlabeled_x'))
            if not torch.all(aux.abs() <= 1):
                raise ValueError('Out-of-support auxiliary X')
            model, init, trace, probs, weights = fit(x, y, aux, row['seed'])
            with torch.no_grad():
                logits = model(torch.as_tensor(a['test_x'], device='cuda')).cpu().numpy()
        if not all(np.isfinite(v).all() for v in (logits, probs, weights)):
            raise FloatingPointError(row['name'])
        file = dest / path.name
        with file.open('xb') as stream:
            np.savez(stream, logits=logits, probs=probs, weights=weights)
        records.append(dict(**row, output=s.sha(file), init_sha256=init, trace=trace))
        print(len(records), row['name'], flush=True)
    s.save_json(dest / 'complete.json', dict(job=job, records=records, model_sha=s.sha(Path(s.__file__)),
                train_sha=s.sha(Path(__file__)), manifest_sha=MANIFEST, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated()))
