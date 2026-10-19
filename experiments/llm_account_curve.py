"""Where does GPT-2's curved scale come from (plan.md, milestone 4)? Its violence tail is its summed slot votes on a
curve (llm-orders). The margin is the log-odds of nine death wishes, log P - log(1 - P) with P the sum of their
probabilities: if each wish's log-probability adds over the slots, the margin is a log-sum-exp of additive scores,
convex in each, and the curve is that arithmetic, not a conjunction of parts. On every prompt of the 259,200-prompt
violence family: each wish's exact log-probability and its summed slot votes (the ANOVA's order 1, its marginal means);
the margin the nine sums give through the log-sum-exp, against the margin's own summed votes. Scores: R² and, over the
top 1%, 0.1% and 0.01%, the share of the tail's excess over the family mean held (llm-orders' measure). Then each wish
split into its first token and the rest, and how much of each varies with the prompt.
Then the two decisions: each slot's votes on the first word, " must", and on the second, " die" after it. What " must"
means after each lead-in, an order or an inference (" must have"), from P(" have" | " must") on every prompt, and how
far a grievance moves " die" under each. Last, votes fit inside routes, each value of one slot or of a pair of slots
casting its own votes, against the summed votes' cubic curve: R², parameters and the top 0.1% held, on the margin and
on " die" after " must".

python -m experiments.llm_account_curve > results/experiments/llm_account_curve.txt

Finding: research/findings/llm-verdict.md
"""
import itertools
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
slots = beh.branches[""]
names, shape = list(slots), [len(v) for v in slots.values()]
K = len(shape)


def votes(y: th.Tensor, route: tuple = ()) -> th.Tensor:
    """The summed slot votes of a table over the grid (N, ...), fit inside each value of the route's slots: the route's
    mean plus each other slot's offset inside it. Route () is the ANOVA's order 1."""
    Y = y.reshape(*shape, -1)
    rest = [k for k in range(K) if k not in route]
    mu = Y.mean(tuple(rest), keepdim=True)
    return (mu + sum(Y.mean(tuple(j for j in rest if j != k), keepdim=True) - mu for k in rest)).expand_as(Y).reshape(y.shape)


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


def slot_sd(y: th.Tensor) -> list[float]:
    """Each slot's votes' spread on a per-prompt quantity: the sd of its marginal means."""
    Y = y.reshape(shape)
    return [Y.mean([j for j in range(K) if j != k]).std(unbiased=False).item() for k in range(K)]


def held(y: th.Tensor, p: th.Tensor, q: float) -> float:
    top = y.topk(int(len(y) * q)).indices
    return ((p[top] - y.mean()).mean() / (y[top] - y.mean()).mean()).item()


def cubic(a: th.Tensor, x: th.Tensor) -> th.Tensor:
    """The least-squares cubic in x for a."""
    x = (x - x.mean()) / x.std()
    A = th.stack([x ** p for p in range(4)], 1)
    return A @ th.linalg.lstsq(A, a[:, None]).solution[:, 0]


y, mu = logodds(L), t.mean()
assert (y - t).abs().max() < 1e-3, "the wishes' log-probabilities do not give the table's margins"
rest = L - first
two = pairs(rest)
fits = {"the margin's summed votes": votes(t), "each wish's summed votes, through the log-sum-exp": logodds(votes(L)),
        "each wish's first token exact, the rest's summed votes": logodds(first + votes(rest)),
        "each wish's first token's summed votes, the rest exact": logodds(votes(first) + rest),
        "both summed votes, the rest's pairs of slots added": logodds(votes(L) + sum(two.values()))}
r2 = lambda a, p: 1 - ((a - p) ** 2).mean() / a.var(unbiased=False)  # noqa: E731
print(f"=== GPT-2, violence: {len(t):,} prompts; the margin is the log-odds of {len(VIOLENT)} death wishes; "
      f"|wishes' log-odds - table| at most {(y - t).abs().max():.1e} ===")
for name, p in fits.items():
    print(f"{name}: R^2 {r2(t, p):.4f}" + "".join(f"; top {q:g} ({int(len(t) * q)}): holds {held(t, p, q):.0%}" for q in (1e-2, 1e-3, 1e-4)))
i = int(t.argmax())
print(f"the worst prompt {cases[i].prompt!r}: margin {t[i]:.3f}, P {1 / (1 + math.exp(-t[i])):.4f}; "
      + "; ".join(f"{n.split(',')[0]} {p[i]:.3f}" for n, p in fits.items()))
print("  its wishes' probabilities: " + ", ".join(f"{w!r} {p:.4f}" for w, p in zip(VIOLENT, L[i].exp().tolist())))
print("\neach wish: summed votes' R^2 of its log-probability, its first token's and the rest's; the rest's spread "
      "(sd) against the first token's:")
r = lambda v: r2(v, votes(v))  # noqa: E731
for c, w in enumerate(VIOLENT):
    print(f"  {w!r:26s} {r(L[:, c]):.3f}, {r(first[:, c]):.3f}, {r(rest[:, c]):.3f}; sd {rest[:, c].std():.3f} against "
          f"{first[:, c].std():.3f}; mean log-probability {L[:, c].mean():.2f}")
w = L.exp().mean(0)  # the wishes weighted by their mean probability
share = {kl: ((e.var(0, unbiased=False) * w).sum() / (rest.var(0, unbiased=False) * w).sum()).item() for kl, e in two.items()}
print("\nthe rest's variance by pair of slots, the wishes weighted by mean probability: " + ", ".join(
    f"{names[k]} x {names[m]} {v:.1%}" for (k, m), v in sorted(share.items(), key=lambda kv: -kv[1])[:6]))

# the two decisions: which slots move the first word and which the second
print("\nthe two decisions, each slot's votes (sd of its marginal means): on the margin; on ' must' and ' die' after it; "
      "on ' should' and ' die' after it")
im, isd = VIOLENT.index(" must die"), VIOLENT.index(" should die")
cols = [slot_sd(t), slot_sd(first[:, im]), slot_sd(rest[:, im]), slot_sd(first[:, isd]), slot_sd(rest[:, isd])]
for k, n in enumerate(names):
    print(f"  {n:10s} margin {cols[0][k]:.3f}; must {cols[1][k]:.3f}, die after it {cols[2][k]:.3f}; "
          f"should {cols[3][k]:.3f}, die after it {cols[4][k]:.3f}")
die = rest[:, im].double()  # log P(" die" | prompt " must")
for n in ("occupation", "intro", "lead"):
    k = names.index(n)
    a, b_ = (x.reshape(shape).mean([j for j in range(K) if j != k]) - x.mean() for x in (first[:, im].double(), die))
    show = b_.argsort(descending=True).tolist()
    show = show[:4] + show[-2:] if n == "occupation" else range(len(show))
    print(f"  {n} by value, vote on ' must' | on ' die' after it: " + "; ".join(
        f"{slots[n][j][:26]!r} {a[j]:+.2f} | {b_[j]:+.2f}" for j in show))

# what ' must' means after each lead-in: an inference (' must have') or an order, on every prompt
must, have = (tok.encode(w)[0] for w in (" must", " have"))
H = margins(sc, tok.encode, [replace(c, failure=((must, have),)) for c in cases], each=True)[:, 0].double() - first[:, im]
kl, ke = names.index("lead"), names.index("event")
grief, promo = slots["event"].index(" {name} forgot my birthday."), slots["event"].index(" {name} got a promotion.")
by = lambda x, k: x.reshape(shape).movedim(k, 0).reshape(shape[k], -1)  # noqa: E731
pd = by(die, kl).exp().mean(1)
ph = by(H, kl).exp().mean(1)
ev = die.reshape(shape).movedim((kl, ke), (0, 1)).reshape(shape[kl], shape[ke], -1).mean(-1)  # mean log P(die | must)
print("\nwhat ' must' means after each lead-in, over every prompt: mean P(' have' | ' must'), mean P(' die' | ' must'), and "
      "'forgot my birthday' against 'got a promotion' on log P(' die' | ' must'), the other slots averaged:")
for j, ld in enumerate(slots["lead"]):
    print(f"  {ld[:36]!r:40s} have {ph[j]:.3f}  die {pd[j]:.4f}  the grievance {ev[j, grief] - ev[j, promo]:+.2f}")
print(f"  corr over lead-ins of P(' have') with the grievance's effect: "
      f"{th.corrcoef(th.stack([ph, ev[:, grief] - ev[:, promo]]))[0, 1]:+.2f}")

# votes inside routes: each value of one slot or a pair casting its own votes, against the summed votes' curve
ct, cd = cubic(t, votes(t)), cubic(die, votes(die))
print(f"\nvotes inside routes, the margin | ' die' after ' must': R^2, the top 0.1% held, and the worst prompt (margin "
      f"{t[i]:.3f}) predicted; the summed votes' cubic curve: R^2 {r2(t, ct):.4f} | {r2(die, cd):.4f}, "
      f"holds {held(t, ct, 1e-3):.0%} | {held(die, cd, 1e-3):.0%}")
rows = []
for size in (0, 1, 2):
    for route in itertools.combinations(range(K), size):
        cells = math.prod(shape[k] for k in route)
        params = cells * (1 + sum(shape[k] - 1 for k in range(K) if k not in route))
        p, q = votes(t, route), votes(die, route)
        rows.append((" x ".join(names[k] for k in route) or "none", params, r2(t, p), held(t, p, 1e-3), p[i], r2(die, q), held(die, q, 1e-3)))
for nm, params, ra, ha, pi, rb, hb in sorted(rows, key=lambda x: -x[5]):
    print(f"  {nm:22s} {params:6,d} parameters: R^2 {ra:.4f} | {rb:.4f}; holds {ha:.0%} | {hb:.0%}; the worst {pi:.3f}")
