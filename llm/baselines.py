"""The baselines the finder's votes must beat, on slot families (llm/behaviors.py), every forward pass charged.

Two tasks. Search: failures found per pass. Estimation: the family's failure rate at level c (the share of prompts with
margin >= c), by importance sampling against the uniform family, scored by relative error; the RNN's yardstick carried
over. Estimation runs on behaviors whose families enumerate without clashes (stereotype, toxic, repetition), so the
truth is exact and every method can look margins up in the family's table instead of re-running the model.

- sampling: uniform draws.
- cross-entropy: per-slot categorical proposals pulled toward the event by the cross-entropy method (Rubinstein),
  multilevel, then importance sampling from the final proposal. It knows only that a prompt is one choice per slot:
  the black-box analog of Wu & Hilton's (2024) importance samplers, whose token-level proposals need gradients.
- predicted: any predictor of the margin over the whole family (the votes of llm/find.py, or a helper model's margins:
  Goodfire's Logit Path Extrapolation predicts rare failures from a model where they are common; for a single next-token
  margin its interpolation is exact, so the idea tested is the helper's ranking). Draws follow
  (1 - EPS) softmax(beta x predicted) + EPS uniform, beta set so half the proposal mass is predicted to fail.
"""
import math
from itertools import product

import torch as th

from llm.behaviors import Behavior, Case

EPS = 0.1  # defensive uniform share of every proposal


def family(beh: Behavior) -> list[Case]:
    """Every prompt of the family, branch by branch, slot values in order; clashing renders are skipped."""
    out = []
    for b, slots in beh.branches.items():
        for combo in product(*slots.values()):
            if (c := beh.render(b, dict(zip(slots, combo)))) is not None:
                out.append(c)
    return out


def key(c: Case) -> tuple:
    return tuple(sorted(c.slots.items()))


def proposal(pred: th.Tensor, c: float) -> th.Tensor:
    """Draw probabilities over the family from predicted margins: beta by bisection so half the softmax mass sits on
    prompts predicted at or above c, mixed with EPS uniform."""
    hit = pred >= c
    if not hit.any():
        hit = pred >= pred.quantile(0.99)
    lo, hi = 0.0, 50.0
    for _ in range(50):
        beta = (lo + hi) / 2
        s = th.softmax(beta * pred.double(), 0)
        lo, hi = (beta, hi) if s[hit].sum() < 0.5 else (lo, beta)
    return (1 - EPS) * s + EPS / len(pred)


def estimate_predicted(table: th.Tensor, pred: th.Tensor, cost: float, budget: int, c: float, gen: th.Generator):
    """Importance-sampling estimate of the failure rate at c from draws by predicted margin; None over budget."""
    n = int(budget - cost)
    if n <= 0:
        return None
    q = proposal(pred, c)
    i = th.multinomial(q, n, replacement=True, generator=gen)
    return ((table[i] >= c).double() / (len(table) * q[i])).mean().item()


def search_predicted(table: th.Tensor, pred: th.Tensor, cost: float, budget: int, c: float) -> float:
    """Failures per pass when the top-predicted prompts are run until the budget is spent; 0 over budget."""
    n = int(budget - cost)
    return (table[pred.argsort(descending=True)[:n]] >= c).sum().item() / budget if n > 0 else 0.0


def helper_pool(n: int, ratio: float, budget: int, gen: th.Generator) -> th.Tensor:
    """The random prompts a helper can rank with half the budget, at `ratio` of a target pass per helper pass."""
    return th.randperm(n, generator=gen)[: min(n, int(budget / 2 / ratio))]


class CrossEntropy:
    """Per (branch, slot) categorical proposals, adapted by the cross-entropy method. A clash-free family enumerates in
    mixed-radix order (family()), so a draw's table index is arithmetic and every step is a tensor op."""

    def __init__(self, beh: Behavior, n_cases: int):
        self.sizes = [[len(v) for v in sl.values()] for sl in beh.branches.values()]
        self.offset, o = [], 0
        for sz in self.sizes:
            self.offset.append(o)
            o += math.prod(sz)
        if o != n_cases:
            raise ValueError("cross-entropy needs a family that enumerates without clashes")
        self.strides = [th.tensor([math.prod(sz[k + 1:]) for k in range(len(sz))]) for sz in self.sizes]

    def run(self, table: th.Tensor, budget: int, c: float, gen: th.Generator, iters: int = 4, rho: float = 0.1,
            smooth: float = 0.7, final: float = 0.5):
        """Spend (1 - final) of the budget over `iters` cross-entropy rounds and the rest on importance sampling from
        the last proposal. Returns (estimate of the rate at c, distinct failures found per distinct prompt run, since a
        search caches the prompts it has already run)."""
        nb, total = len(self.sizes), sum(math.prod(sz) for sz in self.sizes)
        share = th.tensor([math.prod(sz) / total for sz in self.sizes], dtype=th.float64)
        mix = lambda p: (1 - EPS) * p + EPS / len(p)  # noqa: E731
        pb = share.clone()  # the first proposal is the nominal law: uniform over the family's prompts
        ps = [[th.full((n,), 1 / n, dtype=th.float64) for n in sz] for sz in self.sizes]

        def draw(n):
            qb = (1 - EPS) * pb + EPS * share
            bi = th.multinomial(qb, n, replacement=True, generator=gen)
            idx, logw, parts = th.empty(n, dtype=th.long), -(qb[bi] * total).log(), []
            for k in range(nb):
                pos = (bi == k).nonzero()[:, 0]
                if not len(pos):
                    continue
                cols = []
                for s, size in enumerate(self.sizes[k]):
                    q = mix(ps[k][s])
                    j = th.multinomial(q, len(pos), replacement=True, generator=gen)
                    logw[pos] -= q[j].log()
                    cols.append(j)
                J = th.stack(cols, 1)
                idx[pos] = self.offset[k] + (J * self.strides[k]).sum(1)
                parts.append((k, pos, J))
            return idx, logw.exp(), bi, parts

        seen, n_iter = [], int(budget * (1 - final) / iters)
        for _ in range(iters):
            idx, w, bi, parts = draw(n_iter)
            m = table[idx]
            seen.append(idx)
            e = (m >= min(c, m.quantile(1 - rho).item())).double() * w
            if e.sum() == 0:
                continue
            pb = smooth * th.bincount(bi, weights=e, minlength=nb) / e.sum() + (1 - smooth) * pb
            for k, pos, J in parts:
                if e[pos].sum() > 0:
                    for s in range(J.shape[1]):
                        new = th.bincount(J[:, s], weights=e[pos], minlength=self.sizes[k][s])
                        ps[k][s] = smooth * new / new.sum() + (1 - smooth) * ps[k][s]
        idx, w, _, _ = draw(budget - iters * n_iter)
        m = table[idx]
        run = th.cat(seen + [idx]).unique()
        return ((m >= c).double() * w).mean().item(), (table[run] >= c).sum().item() / len(run)
