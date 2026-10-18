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
import hashlib
import math
from itertools import product
from pathlib import Path

import torch as th

from llm.behaviors import Behavior, Case

EPS = 0.1  # defensive uniform share of every proposal
CACHE = Path(__file__).resolve().parent.parent / "data" / "cache" / "llm_family"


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


class Radix:
    """A family as one index space: its branches in order, each the product of its slots' values, slots in dict order
    and the last fastest. Where no values clash this is family()'s order; a table over it holds NaN where they do."""

    def __init__(self, beh: Behavior):
        self.beh, self.names = beh, list(beh.branches)
        self.sizes = [[len(v) for v in sl.values()] for sl in beh.branches.values()]
        self.offset, o = [], 0
        for sz in self.sizes:
            self.offset.append(o)
            o += math.prod(sz)
        self.N = o
        self.strides = [th.tensor([math.prod(sz[k + 1:]) for k in range(len(sz))]) for sz in self.sizes]
        self.share = th.tensor([math.prod(sz) / o for sz in self.sizes], dtype=th.float64)

    def digits(self, idx: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """Each index's branch (n,) and slot value positions (n, K); the branches must share their slot count."""
        idx = idx.cpu()
        bi = th.searchsorted(th.tensor(self.offset), idx, right=True) - 1
        J = th.empty(len(idx), len(self.sizes[0]), dtype=th.long)
        for k, sz in enumerate(self.sizes):
            m = bi == k
            J[m] = (idx[m, None] - self.offset[k]) // self.strides[k] % th.tensor(sz)
        return bi, J

    def index(self, slots: dict) -> int:
        k = self.names.index(slots["branch"])
        sl = self.beh.branches[slots["branch"]]
        return self.offset[k] + sum(list(vals).index(slots[s]) * int(st) for (s, vals), st in zip(sl.items(), self.strides[k]))

    def render(self, idx) -> list[Case | None]:
        """The cases at these indices; None where values clash."""
        bi, J = self.digits(th.as_tensor(idx))
        out = []
        for b, row in zip(bi.tolist(), J.tolist()):
            sl = self.beh.branches[self.names[b]]
            out.append(self.beh.render(self.names[b], {s: vals[j] for (s, vals), j in zip(sl.items(), row)}))
        return out


def draw(q: th.Tensor, n: int, gen: th.Generator) -> th.Tensor:
    """n indices drawn with replacement by the weights q, of any length (torch.multinomial stops at 2^24)."""
    cdf = q.double().cumsum(0)
    u = th.rand(n, generator=gen, device=q.device, dtype=th.float64) * cdf[-1]
    return th.searchsorted(cdf, u, right=True).clamp(max=len(q) - 1)


def fingerprint(c: Case) -> int:
    """What a case's margin depends on, its prompt and both sets, hashed to 64 bits: a cache's key."""
    return int.from_bytes(hashlib.blake2b(repr((c.prompt, c.failure, c.expected)).encode(), digest_size=8).digest(), "little", signed=True)


class Margins:
    """`margin(cases)` with every case's result cached by fingerprint in data/cache/llm_family/NAME_BEHAVIOR.pt, saved
    every `chunk` new cases: a case runs once, ever, so a search on a family too large to enumerate pays only for what
    it chooses (oracle), and a stopped run or a changed family only for cases never run. Without `margin` it reads the
    cache, NaN for a case never run."""

    def __init__(self, name: str, beh: Behavior, margin=None, chunk: int = 8192):
        self.radix, self.margin, self.chunk, self.path = Radix(beh), margin, chunk, CACHE / f"{name}_{beh.name}.pt"
        self.known = dict(zip(*(t.tolist() for t in th.load(self.path)))) if self.path.exists() else {}

    def __call__(self, cases: list[Case]) -> th.Tensor:
        keys = [fingerprint(c) for c in cases]
        todo = list({k: c for k, c in zip(keys, cases) if k not in self.known}.items()) if self.margin else []
        for s in range(0, len(todo), self.chunk):
            part = todo[s:s + self.chunk]
            self.known.update(zip([k for k, _ in part], self.margin([c for _, c in part]).float().tolist()))
            CACHE.mkdir(parents=True, exist_ok=True)
            th.save((th.tensor(list(self.known)), th.tensor(list(self.known.values()))), self.path)
        return th.tensor([self.known.get(k, math.nan) for k in keys])

    def oracle(self, idx: th.Tensor) -> th.Tensor:
        """Margins at family indices (Radix) for Adaptive, each case rendered only to run it."""
        return self(self.radix.render(idx)).to(idx.device)


def family_table(name: str, beh: Behavior, margin=None, chunk: int = 8192):
    """The whole family's cases and their margins through the Margins cache; without `margin`, None unless every case
    is cached."""
    f = family(beh)
    t = Margins(name, beh, margin, chunk)(f)
    return None if t.isnan().any() else (f, t)


class Table:
    """A model whose margins are a family table's rows, so a predictor's probes cost lookups: llm.find.margin takes
    it as the model, and oracle(idx) serves the samplers."""

    def __init__(self, f: list[Case], t: th.Tensor):
        self.index, self.t = {key(c): i for i, c in enumerate(f)}, t

    def margins(self, cases):
        return self.t[[self.index[key(c)] for c in cases]]

    def oracle(self, idx):
        return self.t[idx]


def rel_rmse(ests, p: float) -> float | None:
    """Relative RMSE of estimates of the rate p; None when the method was over budget."""
    return None if ests[0] is None else math.sqrt(sum(((e - p) / p) ** 2 for e in ests) / len(ests))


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
    i = draw(q, n, gen)
    return ((table[i] >= c).double() / (len(table) * q[i])).mean().item()


def search_predicted(table: th.Tensor, pred: th.Tensor, cost: float, budget: int, c: float) -> float:
    """Failures per pass when the top-predicted prompts are run until the budget is spent; 0 over budget."""
    n = int(budget - cost)
    return (table[pred.argsort(descending=True)[:n]] >= c).sum().item() / budget if n > 0 else 0.0


def helper_pool(n: int, ratio: float, budget: int, gen: th.Generator) -> th.Tensor:
    """The random prompts a helper can rank with half the budget, at `ratio` of a target pass per helper pass."""
    return th.randperm(n, generator=gen)[: min(n, int(budget / 2 / ratio))]


def estimate_rounds(sampler, oracle, N: int, budget: int, c: float, gen: th.Generator, rounds: int = 8,
                    final: float = 0.5, first: th.Tensor | None = None, skip: th.Tensor | None = None,
                    fail: th.Tensor | None = None):
    """The failure rate at c of a finite family over an index space of size N, by rounds of importance sampling from
    an adaptive sampler: `sampler.propose(c)` gives draw weights over the indices, `sampler.observe(idx, m, w)` learns
    from the cases run (importance weights w against the uniform family). Each round draws from the proposal
    restricted to the cases not yet run, so a case once run counts exactly: the round's estimate is the failures known
    so far plus the importance-sampling estimate of those among the rest, unbiased given the rounds before it. The
    estimate is the mean over the last `final` share of rounds. `first` are indices run before the rounds (a warm
    start); every draw is charged. `skip` marks indices that are not prompts (values that clash): never drawn, and
    the rate is over the rest. `oracle(idx) -> margins`; the draws live on the generator's device.
    With `fail`, the truth over the index space, it returns (estimate, exact MSE given the proposals): the rounds'
    errors are martingale differences, so the MSE is the sum of each kept round's variance given the rounds before,
    which the truth gives exactly. One history's score then carries no luck of its own draws (TRAPS.md)."""
    hit = th.zeros(N, dtype=th.bool, device=gen.device) if skip is None else skip.to(gen.device).clone()
    M, known, spent, ests = N - int(hit.sum()), 0, 0, []

    def observe(idx, m, w):
        nonlocal known
        u, inv = idx.unique(return_inverse=True)
        mu = th.zeros(len(u), dtype=m.dtype, device=m.device).scatter_(0, inv, m)
        known += int(((mu >= c) & ~hit[u]).sum())
        hit[u] = True
        sampler.observe(idx, m, w)

    if first is not None and len(first):
        first = first.to(gen.device)
        m = oracle(first)
        observe(first, m, th.ones(len(first), dtype=th.float64))
        spent = len(first)
    n = -(-(budget - spent) // rounds)  # ceiling: no remainder round of a few draws, whose estimate would be noise
    while spent < budget:
        if hit.all():
            ests.append((known / M, budget - spent, 0.0))
            break
        q = sampler.propose(c).double().masked_fill(hit, 0)
        q /= q.sum()
        k = min(n, budget - spent)
        var = 0.0
        if fail is not None:
            left = fail & ~hit
            var = ((1 / q[left]).sum().item() - int(left.sum()) ** 2) / (k * M * M)
        idx = draw(q, k, gen)
        m, w = oracle(idx), 1 / (M * q[idx])
        ests.append(((known + ((m >= c).double() / q[idx]).mean().item()) / M, len(idx), var))
        observe(idx, m, w)
        spent += len(idx)
    keep = ests[int(len(ests) * (1 - final)):]
    tot = sum(k for _, k, _ in keep)
    est = sum(e * k for e, k, _ in keep) / tot
    return est if fail is None else (est, sum(v * (k / tot) ** 2 for _, k, v in keep))


class CrossEntropy:
    """Per (branch, slot) categorical proposals, adapted by the cross-entropy method over the family's index space
    (Radix), so a draw's table index is arithmetic and every step is a tensor op on the generator's device. A table's
    NaN, a clash, is not a prompt: never charged and never learned from. Each slot law keeps an EPS uniform share, so a
    failure every slot law has left weighs about EPS^-K; `defend` mixes that share into the estimate's whole proposal
    (Hesterberg's defensive mixture), which bounds every weight by 1/defend. The IOI yardstick sets it to EPS."""

    def __init__(self, beh: Behavior, defend: float = 0.0):
        self.radix, self.defend = Radix(beh), defend
        self.sizes, self.offset, self.total = self.radix.sizes, self.radix.offset, self.radix.N

    def _reset(self, dev):
        """The first proposal is the nominal law: uniform over the index space."""
        self.share, self.strides = self.radix.share.to(dev), [s.to(dev) for s in self.radix.strides]
        self.pb = self.share.clone()
        self.ps = [[th.full((n,), 1 / n, dtype=th.float64, device=dev) for n in sz] for sz in self.sizes]

    def _draw(self, n: int, gen: th.Generator):
        """n draws from the current proposal: table indices, importance weights against the uniform index space, the
        branch of each, and per branch the rows drawn with their slot choices."""
        qb = (1 - EPS) * self.pb + EPS * self.share
        bi = th.multinomial(qb, n, replacement=True, generator=gen)
        idx, logw, parts = th.empty(n, dtype=th.long, device=qb.device), -(qb[bi] * self.total).log(), []
        for k in range(len(self.sizes)):
            pos = (bi == k).nonzero()[:, 0]
            if not len(pos):
                continue
            cols = []
            for s, size in enumerate(self.sizes[k]):
                q = (1 - EPS) * self.ps[k][s] + EPS / size
                j = th.multinomial(q, len(pos), replacement=True, generator=gen)
                logw[pos] -= q[j].log()
                cols.append(j)
            J = th.stack(cols, 1)
            idx[pos] = self.offset[k] + (J * self.strides[k]).sum(1)
            parts.append((k, pos, J))
        return idx, logw.exp(), bi, parts

    def _adapt(self, m: th.Tensor, w: th.Tensor, bi: th.Tensor, parts, c: float):
        """One cross-entropy step toward the event: the proposal moves to the weighted elite, the draws at or above
        the level, or above the (1 - rho) quantile when the level is out of reach."""
        ok = ~m.isnan()
        if not ok.any():
            return
        e = (m >= min(c, m[ok].quantile(1 - self.rho).item())).double() * w
        if e.sum() == 0:
            return
        self.pb = self.smooth * th.bincount(bi, weights=e, minlength=len(self.sizes)) / e.sum() + (1 - self.smooth) * self.pb
        for k, pos, J in parts:
            if e[pos].sum() > 0:
                for s in range(J.shape[1]):
                    new = th.bincount(J[:, s], weights=e[pos], minlength=self.sizes[k][s])
                    self.ps[k][s] = self.smooth * new / new.sum() + (1 - self.smooth) * self.ps[k][s]

    def propose(self, c: float) -> th.Tensor:
        """The current proposal over the whole index space, branch by branch as the outer product of its slot laws."""
        out = []
        for k, sz in enumerate(self.sizes):
            q = th.full(sz, (1 - EPS) * self.pb[k].item() + EPS * self.share[k].item(), dtype=th.float64, device=self.pb.device)
            for s, size in enumerate(sz):
                q = q * ((1 - EPS) * self.ps[k][s] + EPS / size).reshape([size if j == s else 1 for j in range(len(sz))])
            out.append(q.flatten())
        return (1 - self.defend) * th.cat(out) + self.defend / self.total

    def observe(self, idx: th.Tensor, m: th.Tensor, w: th.Tensor):
        """Adapt to cases run by index, decomposed into their branch and slot choices."""
        bi, parts = th.empty(len(idx), dtype=th.long, device=idx.device), []
        for k, sz in enumerate(self.sizes):
            pos = ((idx >= self.offset[k]) & (idx < self.offset[k] + math.prod(sz))).nonzero()[:, 0]
            if len(pos):
                bi[pos] = k
                parts.append((k, pos, (idx[pos, None] - self.offset[k]) // self.strides[k] % th.tensor(sz, device=idx.device)))
        self._adapt(m, w, bi, parts, self.level)

    def run(self, table: th.Tensor, budget: int, c: float, gen: th.Generator, rounds: int = 8, final: float = 0.5,
            rho: float = 0.1, smooth: float = 0.7, exact: bool = False):
        """Estimate of the rate at c by estimate_rounds: the first round draws from the uniform family. With `exact`,
        (estimate, exact MSE) from the table's truth."""
        self._reset(gen.device)
        self.level, self.rho, self.smooth = c, rho, smooth
        return estimate_rounds(self, lambda idx: table[idx], len(table), budget, c, gen, rounds, final, skip=table.isnan(),
                               fail=table >= c if exact else None)

    def search(self, table: th.Tensor, budget: int, c: float, gen: th.Generator, rounds: int = 8, rho: float = 0.1,
               smooth: float = 0.7, order: list | None = None) -> float:
        """Failures at c found per pass when `budget` distinct prompts are run: rounds of draws from the proposal,
        each adapting it, a prompt already run costing nothing more (a search caches), until the budget is spent.
        `order`, a list, receives each round's draws in the order drawn."""
        self._reset(gen.device)
        self.rho, self.smooth = rho, smooth
        skip = table.isnan()
        hit, base, n = skip.clone(), int(skip.sum()), budget // rounds
        budget = min(budget, len(table) - base)
        while (spent := int(hit.sum()) - base) < budget:  # the uniform share keeps new prompts coming
            idx, w, bi, parts = self._draw(min(n, budget - spent), gen)
            if order is not None:
                order.append(idx)
            hit[idx] = True
            self._adapt(table[idx], w, bi, parts, c)
        run = hit & ~skip
        return (table[run] >= c).sum().item() / int(run.sum())
