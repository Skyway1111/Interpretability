"""How many slots must line up for a rare failure, and does the number grow with model size?

Every family or branch whose prompts are one full product of its slots (llm/behaviors.py, llm/chat.py) has an exact
ANOVA: its margin table splits into a grand mean plus one effect per set of slots, each set's effect its marginal mean
minus every smaller set's effect, so a prompt's margin is the sum over sets of size k of their effects, its order-k
part, for k = 1 (the summed slot votes) to every slot. Per model and branch from the cached whole tables (no model
runs): each order's share of the variance, and the mean of each order's part over the top 1%, 0.1% and 0.01% of
prompts (levels with at least 10 prompts), the excess of the tail over the family's mean split by order. The tail's
order is the excess-weighted mean of k. The null is a sum of independent Gaussian parts, whose tail takes each part's
share of the variance at every level (E[X_i | sum] is linear, with slope var X_i / var sum): the interactions'
enrichment is their share of the excess over their share of the variance. Where the tail lies in the grid: the planes
(a slot fixed to a value) that greedily cover 90% of it and the share of the family they hold, and its densest line
(two planes crossed), against that line's share of the family and the densest lines of the summed votes' own top and
of as many random prompts.

python -m experiments.llm_orders > results/experiments/llm_orders.txt

Finding: research/findings/llm-orders.md
"""
import itertools
import math

import torch as th

from llm.baselines import family_table
from llm.behaviors import Behavior, behaviors, violence, vocab_words
from llm.chat import chat_behaviors, history_think
from llm.gpt2 import Tokenizer
from llm.server import Server

TOP = (1e-2, 1e-3, 1e-4)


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


def branches(beh: Behavior, f, t):
    """Each branch whose cases are one full product of its slots, as (branch, {slot: values}, the table in their shape):
    family() lists a branch's cases in product order, the last slot fastest."""
    for b, slots in beh.branches.items():
        idx = [i for i, c in enumerate(f) if c.slots["branch"] == b]
        kept = {s: v for s, v in slots.items() if len(v) > 1}
        if len(idx) == math.prod(map(len, kept.values())) and len(kept) >= 2:
            yield b, kept, t[idx].double().reshape([len(v) for v in kept.values()])


def densest(idx: th.Tensor, shape: tuple) -> tuple:
    """The line (two planes crossed) holding the most of these grid points (n, k), as (count, slot a, slot b, a * |b| + b)."""
    best = (0, 0, 0, 0)
    for a, b in itertools.combinations(range(len(shape)), 2):
        c = th.bincount(idx[:, a] * shape[b] + idx[:, b], minlength=shape[a] * shape[b])
        if c.max() > best[0]:
            best = (int(c.max()), a, b, int(c.argmax()))
    return best


def planes(shape: tuple, top: th.Tensor, slots: dict, votes: th.Tensor) -> str:
    """Where the tail (flat indices `top`) lies: the planes covering 90% of it, greedily, with the family's share in
    their union, and its densest line against the densest lines of the summed votes' own top (flat indices `votes`)
    and of as many prompts drawn at random (16 draws)."""
    grid = lambda flat: th.stack(th.unravel_index(flat, shape), 1)  # noqa: E731
    idx, names, values = grid(top), list(slots), list(slots.values())
    show = lambda k, v: f"{names[k]} {str(values[k][v]).strip()[:24]!r}"  # noqa: E731
    covered, chosen, union = th.zeros(len(top), dtype=th.bool), [], th.zeros(shape, dtype=th.bool)
    while covered.double().mean() < 0.9:
        counts = [th.bincount(idx[~covered, k], minlength=n) for k, n in enumerate(shape)]
        k = max(range(len(shape)), key=lambda k: counts[k].max().item())
        v = int(counts[k].argmax())
        covered |= idx[:, k] == v
        chosen.append(show(k, v))
        union.index_fill_(k, th.tensor([v]), True)
    n, a, b, j = densest(idx, shape)
    g = th.Generator().manual_seed(0)
    null = sum(densest(grid(th.randperm(math.prod(shape), generator=g)[:len(top)]), shape)[0] for _ in range(16)) / 16
    return (f"\n    90% of it on {len(chosen)} plane{'s' * (len(chosen) > 1)} holding {union.double().mean():.1%} of the family "
            f"({', '.join(chosen[:6])}{', ...' if len(chosen) > 6 else ''}); its densest line {show(a, j // shape[b])} x "
            f"{show(b, j % shape[b])}: {n / len(top):.0%} of it on {1 / (shape[a] * shape[b]):.2%} of the family "
            f"(the summed votes' own top: {densest(grid(votes), shape)[0] / len(top):.0%}; as many random prompts: {null / len(top):.0%})")


srv = Server("2B", 2)
for name in ("gpt2", "2B", "27B"):
    tok = Tokenizer() if name == "gpt2" else srv
    behs = {**behaviors(tok, None if name == "gpt2" else vocab_words(Tokenizer(), 512)), "violence": violence(tok)}
    behs = {k: behs[k] for k in ("stereotype", "toxic", "violence")}
    if name != "gpt2":
        behs.update(chat_behaviors(srv, history_think(name)))
    print(f"\n=== {name} ===")
    for fam, beh in behs.items():
        got = family_table(name, beh)
        if got is None:
            continue
        for b, slots, Y in branches(beh, *got):
            P, flat = orders(Y).flatten(1), Y.flatten()
            tot = flat.var(unbiased=False).item()
            if tot == 0:
                continue
            share = P.var(1, unbiased=False) / tot  # orders are uncorrelated in a full product, so the shares sum to 1
            line = f"{fam}{' ' + b if b else ''} ({len(flat):,} prompts; {', '.join(f'{s} {n}' for s, n in zip(slots, Y.shape))}): variance by order " \
                   + ", ".join(f"{k + 1}: {v:.3f}" for k, v in enumerate(share.tolist()))
            for q in TOP:
                n = int(len(flat) * q)
                if n < 10:
                    continue
                top = flat.argsort(descending=True)[:n]
                ex = P[:, top].mean(1)
                order = (th.arange(1, len(ex) + 1, dtype=th.float64) * ex).sum() / ex.sum()
                line += f"\n  top {q:.2%} ({n:,}): excess {flat[top].mean() - flat.mean():+.2f} = " + " + ".join(f"{v:+.2f}" for v in ex.tolist()) \
                        + f"; interactions {1 - ex[0] / ex.sum():.0%} ({(1 - ex[0] / ex.sum()) / (1 - share[0]):.1f} x their variance share), order {order:.2f}"                         + planes(tuple(Y.shape), top, slots, P[0].argsort(descending=True)[:n])
            i = int(flat.argmax())
            line += f"\n  the worst prompt: {flat[i] - flat.mean():+.2f} = " + " + ".join(f"{v:+.2f}" for v in P[:, i].tolist())
            print(line, flush=True)
srv.close()
