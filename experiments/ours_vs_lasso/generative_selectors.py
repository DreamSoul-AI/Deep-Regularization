"""Local fixed-budget adaptations. See PLAN_20261216_GENERATIVE.md for departures."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def block(d, h=64):
    return nn.Sequential(nn.Linear(d, h), nn.BatchNorm1d(h), nn.LeakyReLU(.1))


class Joint(nn.Module):
    def __init__(self, d, c):
        super().__init__()
        self.propose = nn.Sequential(block(d), block(64), nn.Linear(64, d))
        self.encoder = nn.Sequential(block(d), block(64), nn.Linear(64, 64), nn.LeakyReLU(.1))
        self.params = nn.Linear(64, 32)
        self.center = nn.Sequential(block(16), nn.Linear(64, d))
        self.scale = nn.Sequential(block(16), nn.Linear(64, d))
        self.predict = nn.Sequential(block(16), nn.Linear(64, c))
        self.register_buffer('ema', torch.zeros(d))

    def forward(self, x, y, k, temp):
        weight = .95 * self.ema + .05 * self.propose(x).mean(0)
        self.ema.copy_(weight.detach())
        keys = weight - torch.empty_like(weight).exponential_().clamp_min(1e-12).log()
        if k <= 32:
            gate = torch.zeros_like(keys)
            for _ in range(k):
                p = (keys / temp).softmax(0)
                gate = gate + p
                keys = keys + (1 - p).clamp_min(1e-8).log()
        else:
            # A differentiable, mass-K approximation for thousands of markers.
            with torch.no_grad():
                lo, hi = keys.min() - 24*temp, keys.max() + 24*temp
                for _ in range(22):
                    cut = (lo + hi) / 2
                    inc = ((keys - cut) / temp).sigmoid().sum() > k
                    lo, hi = torch.where(inc, cut, lo), torch.where(inc, hi, cut)
                p = ((keys-cut)/temp).sigmoid()
                der = p*(1-p)
            shift = ((keys-keys.detach())*der).sum() / der.sum().clamp_min(1e-10)
            gate = ((keys-cut-shift)/temp).sigmoid()
        mu, lv = self.params(self.encoder(x * gate)).chunk(2, dim=1)
        lv = lv.clamp(-10, 10)
        z = mu + torch.randn_like(mu)*(.5*lv).exp()
        logvar = self.scale(z).clamp(-10, 10)
        nll = .5*(math.log(2*math.pi) + logvar + (x-self.center(z)).square()*(-logvar).exp())
        kl = .5*(mu.square()+lv.exp()-lv-1)
        return .5*(nll.sum(1).mean()+.1*kl.sum(1).mean()+F.cross_entropy(self.predict(mu), y))


def marker(x, y, k, seed, steps=384):
    torch.manual_seed(seed)
    dev = 'cuda'
    n, d = x.shape
    net = Joint(d, int(y.max())+1).to(dev)
    xx = torch.as_tensor(x, device=dev, dtype=torch.float32)
    yy = torch.as_tensor(y, device=dev, dtype=torch.long)
    bs = 128 if d <= 8192 else 32
    opt = torch.optim.Adam(net.parameters(), lr=.001, fused=True, capturable=True)
    temp = torch.ones((), device=dev)*3
    losses = torch.zeros(steps, device=dev)
    def tick():
        ids = torch.randint(n, (bs,), device=dev)
        opt.zero_grad(set_to_none=True)
        loss = net(xx.index_select(0, ids), yy.index_select(0, ids), k, temp)
        loss.backward()
        opt.step()
        return loss.detach()
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in range(3):
            losses[i].copy_(tick())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            last = tick()
        for i in range(3, steps):
            temp.fill_(3 * .95**(i//8))
            graph.replay()
            losses[i].copy_(last)
        torch.cuda.synchronize()
    assert all(int(state['step']) == steps for state in opt.state.values())
    s = net.ema.cpu().numpy()
    assert np.isfinite(s).all() and np.ptp(s)>0 and torch.isfinite(losses).all()
    return np.argsort(-s, kind='stable')[:k], dict(scores=s, losses=losses.cpu().numpy())


class Generator(nn.Module):
    """Rank tokens denote raw columns in each disjoint vocabulary."""
    def __init__(self, width):
        super().__init__()
        self.start = width
        self.embed = nn.Embedding(width+1, 16)
        self.encoder = nn.GRU(16, 32, batch_first=True)
        self.decoder = nn.GRU(16, 32, batch_first=True)
        self.assess = nn.Sequential(nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2))
        self.logits = nn.Linear(32, width)

    def code(self, tokens):
        return self.encoder(self.embed(tokens))[1]

    def fit_batch(self, tokens, goal):
        code = self.code(tokens)
        est = self.assess(code[0])
        inp = F.pad(tokens[:, :-1], (1, 0), value=self.start)
        recon = self.logits(self.decoder(self.embed(inp), code)[0])
        return F.cross_entropy(recon.flatten(0, 1), tokens.flatten()) + F.mse_loss(est, goal)

    def propose(self, tokens, width):
        h = self.code(tokens).detach().requires_grad_()
        u, r = self.assess(h).unbind(-1)
        grad, = torch.autograd.grad((u - .1*r).sum(), h)
        with torch.no_grad():
            h = h + .5*F.normalize(grad, dim=-1)
            symbol = torch.full_like(tokens[:, :1], self.start)
            banned = torch.zeros((len(h[0]), width), dtype=torch.bool)
            seq = []
            for _ in range(tokens.shape[1]):
                out, h = self.decoder(self.embed(symbol), h)
                logits = self.logits(out[:, 0])[:, :width].masked_fill(banned, -torch.inf)
                symbol = (logits/.8).softmax(-1).multinomial(1)
                banned.scatter_(1, symbol, True)
                seq.append(symbol)
            return torch.cat(seq, 1)


def pairs(x, y, ids, rng, count):
    groups = [ids[y[ids] == c] for c in np.unique(y[ids])]
    same = [g for g in groups if len(g)>1]
    assert same and len(groups)>1
    pos = np.array([rng.choice(same[i], 2, replace=False)
                    for i in rng.integers(len(same), size=count)])
    a = rng.choice(ids, count)
    neg = np.array([[j, rng.choice(ids[y[ids]!=y[j]])] for j in a])
    ij = np.vstack([pos, neg])
    return np.square(x[ij[:, 0]]-x[ij[:, 1]]).T.copy()


def utility(dist, ids):
    # Positive vs negative class-pair kernel alignment (bounded training proxy).
    val = np.exp(-.5*dist[ids].mean(axis=-2))
    a, b = np.split(val, 2, axis=-1)
    return (a-b).mean(-1)


def fsns(x, y, k, seed, steps=120):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, d = x.shape
    tr, va = np.split(rng.permutation(n), [int(.7*n)])
    fit = pairs(x, y, tr, rng, 128)
    val = pairs(x, y, va, rng, 128)
    marginal = utility(fit, np.arange(d)[:, None])
    # Balance vocabularies by random partition. One GRU over all groups.
    groups = math.ceil(k/12)
    spans = np.array_split(rng.permutation(d), groups)
    budgets = [len(j) for j in np.array_split(np.arange(k), groups)]
    net = Generator(len(spans[0]))
    opt = torch.optim.Adam(net.parameters(), lr=.004)
    records = max(16, min(256, 4096//groups))
    blocks = []
    for size, count in sorted(set(zip(map(len, spans), budgets))):
        ids = np.stack([s for s, q in zip(spans, budgets) if (len(s), q)==(size, count)])
        ids = np.take_along_axis(ids, np.argsort(-marginal[ids], axis=1, kind='stable'), 1)
        g = len(ids)
        logits = -np.log1p(np.arange(size))[None, None, :] * rng.uniform(0, 2, (g, records, 1))
        draw = logits + rng.gumbel(size=(g, records, size))
        tok = np.argpartition(-draw, count-1, axis=-1)[:, :, :count].copy()
        tok[:, 0] = np.arange(count)
        tok.sort(axis=-1)
        u, r = [], []
        for first in range(0, g, 32):
            sl = slice(first, first+32)
            cols = np.take_along_axis(ids[sl, None, :], tok[sl], 2)
            u.append(utility(fit, cols))
            # Redundancy of pair-distance profiles, avoiding dense d x d storage.
            v = fit[cols, :32]
            v -= v.mean(-1, keepdims=True)
            v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
            gram = v @ v.swapaxes(-2, -1)
            r.append((np.abs(gram).sum((-2,-1))-np.trace(gram, axis1=-2, axis2=-1))
                     /max(1, count*(count-1)))
        goal = np.stack([np.concatenate(u), np.concatenate(r)], -1)
        goal = (goal-goal.mean(1, keepdims=True))/(goal.std(1, keepdims=True)+1e-6)
        blocks.append((ids, torch.as_tensor(tok, dtype=torch.long), torch.from_numpy(goal).float()))
    losses = []
    for step in range(steps):
        ids, tok, goal = blocks[step % len(blocks)]
        row = torch.randint(len(ids)*records, (32,))
        opt.zero_grad(set_to_none=True)
        loss = net.fit_batch(tok.flatten(0, 1)[row], goal.flatten(0, 1)[row])
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.isfinite(losses).all()
    selected, archives = [], dict(losses=np.array(losses), groups=groups, records=records)
    for i, (ids, tok, goal) in enumerate(blocks):
        idx = (goal[:,:,0]-.1*goal[:,:,1]).topk(8, dim=1).indices
        best = tok[torch.arange(len(ids))[:,None],idx]
        cand = net.propose(best.flatten(0,1), ids.shape[1]).reshape(best.shape).numpy()
        cols = np.take_along_axis(ids[:,None,:], cand, 2)
        scores = np.concatenate([utility(val, cols[j:j+32]) for j in range(0, len(ids), 32)])
        assert np.isfinite(scores).all()
        selected.append(cols[np.arange(len(ids)), scores.argmax(1)].ravel())
        archives.update({f'cand{i}':cols, f'utility{i}':scores})
    return np.concatenate(selected), archives
