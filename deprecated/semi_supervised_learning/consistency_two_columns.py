"""Single-GPU follow-up to the redacted two-column replay. No hidden labels here."""
from copy import deepcopy
import os
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from . import softmatch_two_columns as sm
from . import ssl_two_columns as s

LOW_MOMENTUM = .99
TEACHER_MOMENTUM = .99
XI, EPS = .001, .02 * 2**.5
OUTPUTS = ('vat', 'mt', 'ema', 'soft99')


def divergence(logits, target):
    return F.kl_div(F.log_softmax(logits, -1), target.detach(), reduction='batchmean')


def vat_view(model, weak, std, noise, target):
    """One power iteration in standard-deviation units, with a unit-length fallback."""
    start = F.normalize(noise, dim=-1)
    delta = (XI * start).detach().requires_grad_(True)
    local = divergence(model(weak + std * delta), target)
    grad, = torch.autograd.grad(local, delta)
    small = grad.norm(dim=-1, keepdim=True) <= 1.e-12
    direction = torch.where(small, start, F.normalize(grad, dim=-1))
    return weak + EPS * std * direction, small.sum()


@torch.no_grad()
def update_teacher(teacher, student, step):
    alpha = min(TEACHER_MOMENTUM, 1 - 1 / (step + 1))
    for dst, src in zip(teacher.parameters(), student.parameters(), strict=True):
        dst.lerp_(src, 1 - alpha)


def fit_consistency(x, y, aux, seed):
    initial = s.classifier(seed + 3)
    init = s.fingerprint(nn.utils.parameters_to_vector(initial.parameters()).detach().numpy())
    students = nn.ModuleList([deepcopy(initial), deepcopy(initial)]).to(x.device)
    vat, mt = students
    teacher = deepcopy(mt).eval().requires_grad_(False)
    opt = s.optimizer(students, .01)
    stream = s.rng(seed + 5, x.device)
    size = (s.STEPS, s.BATCH)
    labeled = torch.randint(len(x), size, generator=stream, device=x.device)
    draws = torch.randint(len(aux), size, generator=stream, device=x.device)
    noise = torch.randn((*size, 2), generator=stream, device=x.device)
    std = x.std(0).clamp_min(1.e-6)
    logs = x.new_empty((s.STEPS, 5))
    teacher0 = s.fingerprint(nn.utils.parameters_to_vector(teacher.parameters()).cpu().numpy())

    def backward(index):
        # The pre-capture dry runs do not change the model, optimizer or EMA.
        li = labeled[index].reshape(s.BATCH)
        weak = aux[draws[index].reshape(s.BATCH)]
        random = noise[index].reshape(s.BATCH, 2)
        strong = s.strong_view(weak, std, random)
        with torch.no_grad():
            target = vat(weak).softmax(-1)
            soft = teacher(weak).softmax(-1)
        adv, fallback = vat_view(vat, weak, std, random, target)
        va = divergence(vat(adv), target)
        ma = divergence(mt(strong), soft)
        vx = F.cross_entropy(vat(x[li]), y[li])
        mx = F.cross_entropy(mt(x[li]), y[li])
        loss = (vx + .25 * va) + (mx + .25 * ma)
        values = torch.stack((vx, mx, va, ma, fallback.float())).detach()
        if isinstance(index, int):
            logs[index].copy_(values)
        else:
            logs.index_copy_(0, index, values.unsqueeze(0))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        return loss

    s.graph_updates(backward, opt, s.STEPS, lambda step: update_teacher(teacher, mt, step))
    if teacher0 != init or not all(int(v['step'].item()) == s.STEPS for v in opt.state.values()):
        raise RuntimeError('Teacher initialization or step count mismatch')
    trace = dict(labeled=labeled.short(), draws=draws.short(), strong=aux[draws]+.02*std*noise)
    return ((vat.eval(), mt.eval(), teacher), init,
            {k: s.fingerprint(v.cpu().numpy()) for k, v in trace.items()}, logs.cpu().numpy())


def fit_soft99(x, y, aux, seed):
    # Only this isolated single-worker process sees the temporary setting.
    old = sm.MOMENTUM
    try:
        sm.MOMENTUM = LOW_MOMENTUM
        return sm.fit(x, y, aux, seed)
    finally:
        sm.MOMENTUM = old


def execute(approved, name, rows, job):
    if not job.startswith(f'pid:{os.getpid()}@'):
        raise RuntimeError('Missing live GPU registration')
    sm.verify_inputs(approved, rows)
    dest = s.output_path(approved, name)
    dest.mkdir()
    metadata = dict(job=job, train_sha=s.sha(Path(__file__)), soft_sha=s.sha(Path(sm.__file__)),
                    model_sha=s.sha(Path(s.__file__)), manifest_sha=sm.MANIFEST,
                    momentum=LOW_MOMENTUM, ema=TEACHER_MOMENTUM, xi=XI, eps=EPS,
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(), arms=OUTPUTS)
    records = []
    for row in rows:
        start = time.monotonic()
        path = approved / sm.PREP / (row['name'] + '.npz')
        if s.sha(path) != row['sha']:
            raise ValueError(path)
        with np.load(path, allow_pickle=False) as a:
            if set(a.files) != {'labeled_x', 'labeled_y', 'unlabeled_x', 'test_x'}:
                raise ValueError('Expected redacted arrays only')
            x, y, aux = (torch.as_tensor(a[k], device='cuda')
                         for k in ('labeled_x', 'labeled_y', 'unlabeled_x'))
            if not torch.all(aux.abs() <= 1):
                raise ValueError('Out-of-support auxiliary X')
            models, init, trace, losses = fit_consistency(x, y, aux, row['seed'])
            soft, init2, trace2, probs, weights = fit_soft99(x, y, aux, row['seed'])
            if init != init2 or trace != trace2:
                raise ValueError('Unpaired inputs')
            with torch.no_grad():
                test = torch.as_tensor(a['test_x'], device='cuda')
                logits = torch.stack([m(test) for m in (*models, soft)]).cpu().numpy()
        if not all(np.isfinite(v).all() for v in (logits, probs, weights, losses)):
            raise FloatingPointError(row['name'])
        file = dest / path.name
        with file.open('xb') as stream:
            np.savez(stream, logits=logits, probs=probs, weights=weights, losses=losses)
        record = dict(**row, output=s.sha(file), init_sha256=init, trace=trace,
                      seconds=time.monotonic()-start)
        records.append(record)
        print(len(records), row['name'], round(record['seconds'], 2), flush=True)
    s.save_json(dest/'complete.json', dict(**metadata, records=records,
                peak_bytes=torch.cuda.max_memory_allocated()))
