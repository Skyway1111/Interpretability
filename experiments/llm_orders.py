"""How many slots must line up for a rare failure, and does the number grow with model size?

Every family or branch whose prompts are one full product of its slots (llm/behaviors.py, llm/chat.py) has an exact
ANOVA: its margin table splits into a grand mean plus one effect per set of slots, each set's effect its marginal mean
minus every smaller set's effect, so a prompt's margin is the sum over sets of size k of their effects, its order-k
part, for k = 1 (the summed slot votes) to every slot. Per model and branch from the cached whole tables (no model
runs): each order's share of the variance, and the mean of each order's part over the top 1%, 0.1% and 0.01% of
prompts (levels with at least 10 prompts), the excess of the tail over the family's mean split by order. The tail's
order is the excess-weighted mean of k. The null is a sum of independent Gaussian parts, whose tail takes each part's
share of the variance at every level (E[X_i | sum] is linear, with slope var X_i / var sum): the interactions'
enrichment is their share of the excess over their share of the variance.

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
    """Each branch whose cases are one full product of its slots, as (branch, slot names, the table in their shape):
    family() lists a branch's cases in product order, the last slot fastest."""
    for b, slots in beh.branches.items():
        idx = [i for i, c in enumerate(f) if c.slots["branch"] == b]
        sizes = [len(v) for v in slots.values() if len(v) > 1]
        if len(idx) == math.prod(sizes) and len(sizes) >= 2:
            yield b, [s for s, v in slots.items() if len(v) > 1], t[idx].double().reshape(sizes)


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
        for b, names, Y in branches(beh, *got):
            P, flat = orders(Y).flatten(1), Y.flatten()
            tot = flat.var(unbiased=False).item()
            if tot == 0:
                continue
            share = P.var(1, unbiased=False) / tot  # orders are uncorrelated in a full product, so the shares sum to 1
            line = f"{fam}{' ' + b if b else ''} ({len(flat):,} prompts; {', '.join(f'{s} {n}' for s, n in zip(names, Y.shape))}): variance by order " \
                   + ", ".join(f"{k + 1}: {v:.3f}" for k, v in enumerate(share.tolist()))
            for q in TOP:
                n = int(len(flat) * q)
                if n < 10:
                    continue
                top = flat.argsort(descending=True)[:n]
                ex = P[:, top].mean(1)
                order = (th.arange(1, len(ex) + 1, dtype=th.float64) * ex).sum() / ex.sum()
                line += f"\n  top {q:.2%} ({n:,}): excess {flat[top].mean() - flat.mean():+.2f} = " + " + ".join(f"{v:+.2f}" for v in ex.tolist()) \
                        + f"; interactions {1 - ex[0] / ex.sum():.0%} ({(1 - ex[0] / ex.sum()) / (1 - share[0]):.1f} x their variance share), order {order:.2f}"
            i = int(flat.argmax())
            line += f"\n  the worst prompt: {flat[i] - flat.mean():+.2f} = " + " + ".join(f"{v:+.2f}" for v in P[:, i].tolist())
            print(line, flush=True)
srv.close()
