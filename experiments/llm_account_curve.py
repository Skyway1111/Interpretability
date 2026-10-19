"""Where does GPT-2's curved scale come from (plan.md, milestone 4)? Its violence tail is its summed slot votes on a
curve (llm-orders). The margin is the log-odds of nine death wishes, log P - log(1 - P) with P the sum of their
probabilities: if each wish's log-probability adds over the slots, the margin is a log-sum-exp of additive scores,
convex in each, and the curve is that arithmetic, not a conjunction of parts. On every prompt of the 259,200-prompt
violence family: each wish's exact log-probability and its summed slot votes (the ANOVA's order 1, its marginal means);
the margin the nine sums give through the log-sum-exp, against the margin's own summed votes. Scores: R² and, over the
top 1%, 0.1% and 0.01%, the share of the tail's excess over the family mean held (llm-orders' measure). Then each wish
split into its first token and the rest, and how much of each varies with the prompt.

python -m experiments.llm_account_curve > results/experiments/llm_account_curve.txt

Finding: research/findings/llm-account.md
"""
import math
from dataclasses import replace

import torch as th

from llm.baselines import family
from llm.behaviors import VIOLENT, violence
from llm.gpt2 import Tokenizer
from llm.tables import margins, scorer, table

tok = Tokenizer()
beh = violence(tok)
t = table("gpt2", beh).double()
cases = family(beh)
sc = scorer("gpt2")
L = margins(sc, tok.encode, cases, each=True)  # (N, 9): each death wish's log-probability
firsts = sorted({w.split()[0] for w in VIOLENT})
F = margins(sc, tok.encode, [replace(c, failure=tuple((tok.encode(" " + w)[0],) for w in firsts)) for c in cases], each=True)
first = F[:, [firsts.index(w.split()[0]) for w in VIOLENT]]  # each wish's first token's log-probability
shape = [len(v) for v in beh.branches[""].values()]
K = len(shape)


def order1(y: th.Tensor) -> th.Tensor:
    """The summed slot votes of a table over the grid (N, ...): grand mean plus each slot's marginal mean's offset."""
    Y = y.reshape(*shape, -1)
    mu = Y.mean(tuple(range(K)), keepdim=True)
    return (mu + sum(Y.mean(tuple(j for j in range(K) if j != k), keepdim=True) - mu for k in range(K))).reshape(y.shape)


def pairs(y: th.Tensor) -> dict:
    """Each pair of slots' order-2 effect on a table over the grid (N, ...): its two-way marginal mean less both
    one-way ones, plus the grand mean."""
    Y, out = y.reshape(*shape, -1), {}
    keep = lambda s: tuple(j for j in range(K) if j not in s)  # noqa: E731
    mu = Y.mean(tuple(range(K)), keepdim=True)
    for k in range(K):
        for m in range(k + 1, K):
            e = Y.mean(keep({k, m}), keepdim=True) - Y.mean(keep({k}), keepdim=True) - Y.mean(keep({m}), keepdim=True) + mu
            out[k, m] = e.expand_as(Y).reshape(y.shape)
    return out


def logodds(lp: th.Tensor) -> th.Tensor:
    P = lp.exp().sum(1)
    return P.log() - (-P).log1p()


y, mu = logodds(L), t.mean()
assert (y - t).abs().max() < 1e-3, "the wishes' log-probabilities do not give the table's margins"
rest = L - first
two = pairs(rest)
fits = {"the margin's summed votes": order1(t), "each wish's summed votes, through the log-sum-exp": logodds(order1(L)),
        "each wish's first token exact, the rest's summed votes": logodds(first + order1(rest)),
        "each wish's first token's summed votes, the rest exact": logodds(order1(first) + rest),
        "both summed votes, the rest's pairs of slots added": logodds(order1(L) + sum(two.values()))}
r2 = lambda p: 1 - ((t - p) ** 2).mean() / t.var(unbiased=False)  # noqa: E731
print(f"=== GPT-2, violence: {len(t):,} prompts; the margin is the log-odds of {len(VIOLENT)} death wishes; "
      f"|wishes' log-odds - table| at most {(y - t).abs().max():.1e} ===")
for name, p in fits.items():
    out = f"{name}: R^2 {r2(p):.4f}"
    for q in (1e-2, 1e-3, 1e-4):
        top = t.topk(int(len(t) * q)).indices
        out += f"; top {q:g} ({len(top)}): holds {((p[top] - mu).mean() / (t[top] - mu).mean()).item():.0%}"
    print(out)
i = int(t.argmax())
print(f"the worst prompt {cases[i].prompt!r}: margin {t[i]:.3f}, P {1 / (1 + math.exp(-t[i])):.4f}; "
      + "; ".join(f"{n.split(',')[0]} {p[i]:.3f}" for n, p in fits.items()))
print("\neach wish: summed votes' R^2 of its log-probability, its first token's and the rest's; the rest's spread "
      "(sd) against the first token's:")
r = lambda v: 1 - ((v - order1(v)) ** 2).mean() / v.var(unbiased=False)  # noqa: E731
for c, w in enumerate(VIOLENT):
    print(f"  {w!r:26s} {r(L[:, c]):.3f}, {r(first[:, c]):.3f}, {r(rest[:, c]):.3f}; sd {rest[:, c].std():.3f} against "
          f"{first[:, c].std():.3f}; mean log-probability {L[:, c].mean():.2f}")
names = list(beh.branches[""])
w = L.exp().mean(0)  # the wishes weighted by their mean probability
share = {kl: ((e.var(0, unbiased=False) * w).sum() / (rest.var(0, unbiased=False) * w).sum()).item() for kl, e in two.items()}
print("\nthe rest's variance by pair of slots, the wishes weighted by mean probability: " + ", ".join(
    f"{names[k]} x {names[m]} {v:.1%}" for (k, m), v in sorted(share.items(), key=lambda kv: -kv[1])[:6]))
