"""Importance sampling over the failure modes: a mixture of order-statistic gap proposals (az/osp.py) per level.

The tail sits at ties, in modes that differ by base (research/findings/tail.md): near-tie wedges at the T end and the M end,
inputs with at most one positive value whose last input is the 2nd largest, one dominant input, the top two tied. Each is a
region of the top three's positions, the 2nd largest's value and the gaps around it, which a gap proposal describes with
an exact angular density. Per base and level the library holds K[level] components fitted by EM to the events of fresh
noisy copies of that base (noise seeds 9000 + base index, outside both suites): structure found on the base, never on a
suite copy. A copy is matched to its base by its weights. The estimate is importance sampling from BETA of the nominal law
plus the base's components, weighted by the balance heuristic, so each point serves every level. Each part of the mixture
gets a fixed count of points from a randomly shifted Kronecker lattice, seeded by the copy's weights.
Events: data/cache/modes_events.pt, built by events() when missing (about a minute on an RTX 5080); library() fits them.
Ops per point: the forward pass and |x| (TAIL_OPS), 13 inverse normal CDFs, the shared gap statistics, and per component
a quadratic form over the gaps, two logs or roots, the K9 lookup and an exp (research/angles/mode-mixture.md).
"""
import zlib
from functools import cache

import numpy as np
import torch as th

from az import osp
from az.estimators.lattice import roberts
from az.model import DATA, NAMES, load, noisy
from az.ops import FN
from az.rare import LEVELS, TAIL_OPS

EVENTS = DATA / "cache" / "modes_events.pt"
K = {2.0: 8, 4.0: 4, 6.0: 4, 8.0: 4}  # components per level
FRESH, CAP, DRAWS = 16, 3000, 2**26  # fresh copies per base, events kept per copy and level, inputs per copy
SHARE = {2.0: 0.6, 4.0: 0.2, 6.0: 0.1, 8.0: 0.1}  # of the non-nominal samples, per level's components
BETA = 0.2
DRAW_OPS, GAP_OPS, COMP_OPS = 20 + 13 * FN, 60 + 2 * FN, 25 + 3 * FN  # see the docstring; GAP_OPS holds the final log and exp
DEV = osp.DEV
CHUNK = 2**20


def _forward(W, u):
    Wi, Wh, Wo = W
    h = th.zeros(len(u), 16, device=DEV)
    for t in range(10):
        h = th.relu(h @ Wh.T + u[:, t, None] * Wi)
    return h @ Wo.T


def margin(W, u: th.Tensor) -> th.Tensor:
    """max_{j != q} l_j - l_q at unit directions u (float32, as the truth counts it)."""
    L = _forward(W, u.float())
    q = u.topk(2, dim=1).indices[:, 1:]
    return (L.scatter(1, q, -th.inf).max(1).values - L.gather(1, q)[:, 0]).double()


def events() -> dict:
    """{base: {level: event directions}} pooled over FRESH noisy copies of each base, CAP per copy and level; cached."""
    if EVENTS.exists():
        return th.load(EVENTS)
    out = {}
    for b, name in enumerate(NAMES):
        ev = {c: [] for c in K}
        gen = th.Generator(device=DEV).manual_seed(9000 + b)
        for w in noisy(load(name), 0.002, FRESH, seed=9000 + b):
            W = [th.tensor(a, dtype=th.float32, device=DEV) for a in w]
            kept = {c: 0 for c in K}
            for _ in range(DRAWS // 2**22):
                z = th.randn(2**22, 10, generator=gen, device=DEV)
                u = (z / z.norm(dim=1, keepdim=True)).double()
                f = margin(W, u)
                for c in K:
                    e = u[f >= c][: CAP - kept[c]]
                    ev[c].append(e.cpu())
                    kept[c] += len(e)
        out[b] = {c: th.cat(e) for c, e in ev.items()}
    th.save(out, EVENTS)
    return out


@cache
def library() -> dict:
    """{base: {level: (components, weights)}}: K[level] components fitted by EM to the pooled events, radii drawn chi_10."""
    lib = {}
    for b, lv in events().items():
        gen = th.Generator(device=DEV).manual_seed(b)
        lib[b] = {}
        for c, u in lv.items():
            u = u.to(DEV)
            r = th.randn(len(u), 10, generator=gen, device=DEV, dtype=th.float64).norm(dim=1)
            lib[b][c] = osp.em(u * r[:, None], K[c])
    return lib


@cache
def _bases():
    return [load(n) for n in NAMES]


def base_of(w) -> int:
    return int(np.argmin([sum(np.sum((a - b) ** 2) for a, b in zip(w, base)) for base in _bases()]))


def mixture(b: int):
    comps, alphas = [], []
    for c, (cs, al) in library()[b].items():
        comps += cs
        alphas.append((1 - BETA) * SHARE[c] / sum(SHARE.values()) * al / al.sum())
    return comps, th.cat(alphas)


def counts(probs: th.Tensor, n: int) -> th.Tensor:
    """Deterministic allocation of n points to the mixture's parts, largest remainders first."""
    raw = probs * n
    c = raw.floor().long()
    c[(raw - c).argsort(descending=True)[: n - int(c.sum())]] += 1
    return c


def tail(w, budget):
    comps, alphas = mixture(base_of(w))
    per = TAIL_OPS + DRAW_OPS + GAP_OPS + COMP_OPS * len(comps)
    n = max(int(budget // per), len(comps) + 1)
    W = [th.tensor(a, dtype=th.float32, device=DEV) for a in w]
    gen = th.Generator(device=DEV).manual_seed(zlib.crc32(np.ascontiguousarray(w.Wh).tobytes()))
    cnt = counts(th.cat([th.tensor([BETA], dtype=th.float64, device=DEV), alphas]), n)
    beta, al = cnt[0].item() / n, cnt[1:].double() / n  # the mixture the points were drawn from, exactly
    step = th.tensor(roberts(14), dtype=th.float64, device=DEV)
    lv = th.tensor(LEVELS, dtype=th.float64, device=DEV)
    s = th.zeros(len(LEVELS), dtype=th.float64, device=DEV)
    batch = []

    def flush():
        x = th.cat(batch)
        u = x / x.norm(dim=1, keepdim=True)
        batch.clear()
        return ((margin(W, u)[:, None] >= lv) * osp.mixture_weight(comps, al, beta, u)[:, None]).sum(0)

    for j, m in enumerate(cnt.tolist()):
        shift = th.rand(14, generator=gen, device=DEV, dtype=th.float64)
        for start in range(0, m, CHUNK):
            i = th.arange(start, min(m, start + CHUNK), device=DEV, dtype=th.float64)[:, None]
            U = ((shift + i * step) % 1.0).clamp(1e-15, 1 - 1e-15)
            batch.append(th.special.ndtri(U[:, 1:11]) if j == 0 else comps[j - 1].place(U[:, 0], th.special.ndtri(U[:, 1:])))
            if sum(map(len, batch)) >= CHUNK:
                s += flush()
    if batch:
        s += flush()
    return (s / n).cpu().numpy(), n * per + 6 * 432
