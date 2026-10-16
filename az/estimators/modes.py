"""Importance sampling over the failure modes: a mixture of order-statistic gap proposals (az/osp.py) per level.

The tail sits in nameable modes that differ by base (research/findings/errors.md): near-tie wedges at the T end and the
M end, inputs with at most one positive value whose last input is the 2nd largest, one dominant input, and the top two tied.
Each is a region of the top three's positions, the 2nd largest's value and the gaps around it, which is what an
order-statistic gap proposal describes with an exact angular density. The library holds, per base and level, a K-component
mixture fitted by EM to the events of fresh noisy copies of that base (noise seeds 9000 + base index, outside both suites):
structure found on the base, never on a suite copy. A copy is matched to its base by its weights; the estimate is
importance sampling from BETA of the nominal law plus the base's components at every level, with weights by the balance
heuristic, so each sample serves every level.
Library: data/cache/modes_lib.pt, built by library() when missing (about a minute per base on an RTX 5080).
Ops per sample: the forward pass and |x| (TAIL_OPS), drawing the point, the shared gap statistics, and per component a
quadratic form, two logs or roots, the K9 lookup and an exp.
"""
import zlib
from functools import cache

import numpy as np
import torch as th

from az import osp
from az.model import DATA, NAMES, load, noisy
from az.ops import FN
from az.rare import LEVELS, TAIL_OPS

LIB = DATA / "cache" / "modes_lib.pt"
K = 8
FRESH, CAP, DRAWS = 16, 3000, 2**26  # fresh copies per base, events kept per copy and level, inputs per copy
SHARE = {2.0: 0.45, 4.0: 0.2, 6.0: 0.125, 8.0: 0.125}  # of the non-nominal samples, per level's components
BETA = 0.1
DRAW_OPS, GAP_OPS, COMP_OPS = 20, 60, 15 + 3 * FN
DEV = osp.DEV
_lib = None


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


def library():
    """{base: {level: (components, weights)}}, built from fresh noisy copies and cached."""
    global _lib
    if _lib is None and LIB.exists():
        raw = th.load(LIB, weights_only=False)
        _lib = {b: {c: ([osp.OSP(*p) for p in ps], th.tensor(a, dtype=th.float64, device=DEV)) for c, (ps, a) in lv.items()} for b, lv in raw.items()}
    if _lib is None:
        raw = {}
        for b, name in enumerate(NAMES):
            ev = {c: [] for c in SHARE}
            gen = th.Generator(device=DEV).manual_seed(9000 + b)
            for w in noisy(load(name), 0.002, FRESH, seed=9000 + b):
                W = [th.tensor(a, dtype=th.float32, device=DEV) for a in w]
                kept = {c: 0 for c in SHARE}
                for _ in range(DRAWS // 2**22):
                    z = th.randn(2**22, 10, generator=gen, device=DEV)
                    u = (z / z.norm(dim=1, keepdim=True)).double()
                    f = margin(W, u)
                    for c in SHARE:
                        e = u[f >= c][: CAP - kept[c]]
                        ev[c].append(e)
                        kept[c] += len(e)
            raw[b] = {}
            for c in SHARE:
                u = th.cat(ev[c])
                r = th.distributions.Chi2(th.tensor(10.0, dtype=th.float64, device=DEV)).sample((len(u),), ).sqrt()
                comps, al = osp.em(u * r[:, None], K)
                raw[b][c] = ([c_.params() for c_ in comps], al.cpu().numpy())
            print(f"modes library: {name} done", flush=True)
        th.save(raw, LIB)
        return library()
    return _lib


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


def tail(w, budget):
    comps, alphas = mixture(base_of(w))
    per = TAIL_OPS + DRAW_OPS + GAP_OPS + COMP_OPS * len(comps)
    n = max(int(budget // per), 1)
    W = [th.tensor(a, dtype=th.float32, device=DEV) for a in w]
    gen = th.Generator(device=DEV).manual_seed(zlib.crc32(np.ascontiguousarray(w.Wh).tobytes()))
    probs = th.cat([th.tensor([BETA], dtype=th.float64, device=DEV), alphas])
    lv = th.tensor(LEVELS, dtype=th.float64, device=DEV)
    s = th.zeros(len(LEVELS), dtype=th.float64, device=DEV)
    for start in range(0, n, 2**20):
        m = min(2**20, n - start)
        k = th.multinomial(probs, m, replacement=True, generator=gen)
        x = th.randn(m, 10, generator=gen, device=DEV, dtype=th.float64)
        for j, c in enumerate(comps):
            sel = k == j + 1
            if sel.any():
                x[sel] = c.sample(int(sel.sum()), gen)
        u = x / x.norm(dim=1, keepdim=True)
        s += ((margin(W, u)[:, None] >= lv) * osp.mixture_weight(comps, alphas, BETA, u)[:, None]).sum(0)
    return (s / n).cpu().numpy(), n * per + 6 * 432
