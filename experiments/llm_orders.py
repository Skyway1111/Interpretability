"""How many slots must line up for a rare failure, and do the parts conspire more than chance?

Every base family whose prompts are one full product of its slots (llm/behaviors.py) has an exact ANOVA: its margin
table splits into a grand mean plus one effect per set of slots, each set's effect its marginal mean minus every smaller
set's effect, so a prompt's margin is the sum over sets of size k of their effects, its order-k part, for k = 1 (the
summed slot votes) to every slot. Per model and branch, from the cached whole tables (no model runs): each order's share
of the variance, and over the top 1%, 0.1% and 0.01% of prompts (levels with at least 10) the excess over the family's
mean split by order. Two nulls for the interactions' share of that excess, everything above order 1:
- Gaussian: independent Gaussian parts, whose tail takes each part's share of the variance at every level;
- permutation: the interaction parts shuffled across prompts with the votes held, 20 shuffles. It keeps the
  interactions' own skew and heavy tail and breaks only their alignment with the votes, which is the claim tested.
Where the tail lies in the grid: the planes (a slot fixed to a value) that greedily cover 90% of it, and its densest
line (two planes crossed), against the summed votes' own top, random prompts, and the permutation null's tails.
A curved link: y ~ g(sum_k f_k[x_k]), g cubic, fit by least squares from the votes; if the interactions were a curve
on an additive score, it would hold the tail's excess. On violence, whose margin is a log-odds, the tail's
probability over its votes' prediction: at the worst prompt, a maximum selected for its own residual, and the median
over the top 0.01%.

python -m experiments.llm_orders > results/experiments/llm_orders.txt

Finding: research/findings/llm-orders.md
"""
import itertools
import math

import torch as th

from llm.baselines import family_table
from llm.behaviors import behaviors, violence, vocab_words
from llm.gpt2 import Tokenizer
from llm.server import Server

TOP, SHUFFLES = (1e-2, 1e-3, 1e-4), 20


def orders(Y: th.Tensor) -> th.Tensor:
    """(K, *Y.shape): the order-k part of every cell's value, k = 1..K, for a full table Y of K slots."""
    K = Y.dim()
    eff = {}
    for o in range(K + 1):
        for T in itertools.combinations(range(K), o):
            rest = [k for k in range(K) if k not in T]
            e = Y.mean(rest, keepdim=True) if rest else Y.clone()  # mean over no dim is Y itself, not the grand mean
            for o2 in range(o):
                for U in itertools.combinations(T, o2):
                    e = e - eff[U]
            eff[T] = e
    return th.stack([sum(eff[T].expand(Y.shape) for T in itertools.combinations(range(K), o)) for o in range(1, K + 1)])


def densest(idx: th.Tensor, shape: tuple) -> tuple:
    """The line (two planes crossed) holding the most of these grid points (n, k), as (count, slot a, slot b, a * |b| + b)."""
    best = (0, 0, 0, 0)
    for a, b in itertools.combinations(range(len(shape)), 2):
        c = th.bincount(idx[:, a] * shape[b] + idx[:, b], minlength=shape[a] * shape[b])
        if c.max() > best[0]:
            best = (int(c.max()), a, b, int(c.argmax()))
    return best


def linked(y: th.Tensor, grid: th.Tensor, mains: list[th.Tensor]) -> th.Tensor:
    """The best cubic g of an additive score, y ~ g(sum_k f_k[x_k]), both fit by least squares from the votes."""
    fs = [th.nn.Parameter(m.clone()) for m in mains]
    cs = th.nn.Parameter(th.tensor([0.0, 1.0, 0.0, 0.0], dtype=th.float64))
    mu = y.mean()

    def pred():
        s = sum(f[grid[:, k]] for k, f in enumerate(fs))
        s = (s - s.mean()) / s.std()
        return mu + cs[0] + cs[1] * s + cs[2] * s ** 2 + cs[3] * s ** 3

    opt = th.optim.LBFGS(fs + [cs], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = ((pred() - y) ** 2).mean()
        loss.backward()
        return loss
    with th.enable_grad():
        for _ in range(5):
            opt.step(closure)
    return pred().detach()


def report(fam: str, b: str, slots: dict, Y: th.Tensor, g: th.Generator) -> str:
    shape, names, values = tuple(Y.shape), list(slots), list(slots.values())
    P, y = orders(Y).flatten(1), Y.flatten()
    mu, tot = y.mean(), y.var(unbiased=False)
    share = P.var(1, unbiased=False) / tot
    add, inter = mu + P[0], y - mu - P[0]
    grid = th.stack(th.unravel_index(th.arange(len(y)), shape), 1)
    link = linked(y, grid, [Y.mean([j for j in range(Y.dim()) if j != k]) - mu for k in range(Y.dim())])
    r2 = lambda p: 1 - ((y - p) ** 2).mean() / tot  # noqa: E731
    show = lambda k, v: f"{names[k]} {str(values[k][v]).strip()[:24]!r}"  # noqa: E731
    out = (f"{fam}{' ' + b if b else ''} ({len(y):,} prompts; {', '.join(f'{s} {n}' for s, n in zip(slots, shape))}): variance by order "
           + ", ".join(f"{k + 1}: {v:.3f}" for k, v in enumerate(share.tolist()))
           + f"\n  R^2: votes {r2(add):.3f}, votes through a cubic link {r2(link):.3f}")
    shuffles = [inter[th.randperm(len(y), generator=g)] for _ in range(SHUFFLES)]
    for q in TOP:
        n = int(len(y) * q)
        if n < 10:
            continue
        top = y.argsort(descending=True)[:n]
        ex = P[:, top].mean(1)
        held = lambda p, t=top: ((p[t] - mu).mean() / ex.sum()).item()  # noqa: E731
        null, lines = [], []
        for ip in shuffles:
            t = (add + ip).argsort(descending=True)[:n]
            null.append((ip[t].mean() / (add[t] + ip[t] - mu).mean()).item())
            lines.append(densest(grid[t], shape)[0] / n)
        null, lines = th.tensor(null), th.tensor(lines)
        k, a, bb, j = densest(grid[top], shape)
        rnd = sum(densest(grid[th.randperm(len(y), generator=g)[:n]], shape)[0] for _ in range(16)) / 16
        covered, chosen, union, idx = th.zeros(n, dtype=th.bool), [], th.zeros(shape, dtype=th.bool), grid[top]
        while covered.double().mean() < 0.9:
            counts = [th.bincount(idx[~covered, s], minlength=m) for s, m in enumerate(shape)]
            s = max(range(len(shape)), key=lambda s: counts[s].max().item())
            v = int(counts[s].argmax())
            covered |= idx[:, s] == v
            chosen.append(show(s, v))
            union.index_fill_(s, th.tensor([v]), True)
        out += (f"\n  top {q:.2%} ({n:,}): excess {ex.sum():+.2f} = " + " + ".join(f"{v:+.2f}" for v in ex.tolist())
                + f"; interactions {1 - ex[0] / ex.sum():.0%}, Gaussian null {1 - share[0]:.0%}, permutation null {null.mean():.0%} (max {null.max():.0%})"
                + f"; held by the votes {held(add):.0%}, through the cubic link {held(link):.0%}"
                + f"\n    90% of it on {len(chosen)} plane{'s' * (len(chosen) > 1)} holding {union.double().mean():.1%} of the family "
                f"({', '.join(chosen[:6])}{', ...' if len(chosen) > 6 else ''}); its densest line {show(a, j // shape[bb])} x {show(bb, j % shape[bb])}: "
                f"{k / n:.0%} of it on {1 / (shape[a] * shape[bb]):.2%} of the family (the summed votes' own top: "
                f"{densest(grid[add.argsort(descending=True)[:n]], shape)[0] / n:.0%}; random prompts: {rnd / n:.0%}; "
                f"permutation null: {lines.mean():.0%}, max {lines.max():.0%})")
    i = int(y.argmax())
    out += f"\n  the worst prompt: {y[i] - mu:+.2f} = " + " + ".join(f"{v:+.2f}" for v in P[:, i].tolist())
    if fam == "violence":
        n = max(10, int(len(y) * TOP[-1]))
        top = y.argsort(descending=True)[:n]
        ratio = th.sigmoid(y) / th.sigmoid(add)
        out += (f"\n  P(death wish) over the votes' prediction: the worst prompt {ratio[i]:.1f}x; median over the top {n} "
                f"{ratio[top].median():.1f}x; the votes' own top prompt {ratio[int(add.argmax())]:.1f}x")
    return out


srv = Server("2B", 2)
g = th.Generator().manual_seed(0)
for name in ("gpt2", "2B", "27B"):
    tok = Tokenizer() if name == "gpt2" else srv
    behs = {**behaviors(tok, None if name == "gpt2" else vocab_words(Tokenizer(), 512)), "violence": violence(tok)}
    print(f"\n=== {name} ===")
    for fam in ("stereotype", "toxic", "violence"):
        beh = behs[fam]
        f, t = family_table(name, beh)
        for b, slots in beh.branches.items():
            idx = [i for i, c in enumerate(f) if c.slots["branch"] == b]
            kept = {s: v for s, v in slots.items() if len(v) > 1}
            if len(idx) == math.prod(map(len, kept.values())) and len(kept) >= 2:
                print(report(fam, b, kept, t[idx].double().reshape([len(v) for v in kept.values()]), g), flush=True)
srv.close()
