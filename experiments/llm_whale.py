"""Is there a whale in Bonsai: a set of units that are innocuous one at a time and produce an aberration together?

From a family whose every prompt is run (llm/behaviors.py, llm/chat.py), the failing prompt is the one with the highest
margin, and its twin the one-slot change of the same token length with the lowest. Every head's output and SwiGLU
unit's activation of the failing run is recorded over the prompt and its likeliest failure continuation but its last
token. A set S of units is tested by running the twin with S's outputs taken from the failing run, at every position or
at the decision only (the last prompt token on, where both prompts hold the same tokens); the score is the
continuation's log-probability, token by token. Taking every unit reproduces the failing run.
1. Groups: the heads or the SwiGLU units of a block of layers (one layer on the 2B, three on the 27B, about 48 groups
   either way) are a binary slot. GROUP_ROWS random half-subsets are scored and fit by
   ridge least squares to a main effect per group plus a term for every pair, the finder's ANOVA on binary slots: a
   pair term well above both main effects is a conjunction of groups.
2. Units: delta debugging (Zeller's ddmin), its subsets and complements as the rows of batched forwards, finds a
   1-minimal set that keeps FRAC of the failing run's shift, among all units, the units of the deepest three quarters,
   at the decision, and the units of the most conjunctive group pair. For each: each unit alone, the set without each
   unit, and the interaction, the set's shift minus the sum of its units' shifts alone.

python -m experiments.llm_whale 2B violence > results/experiments/llm_whale.txt
python -m experiments.llm_whale 27B violence groups >> results/experiments/llm_whale.txt   # then all, deep and
                                                                                         # decision, a stage a run

Finding: research/findings/llm-whale.md
"""
import itertools
import sys
import time

import torch as th

from llm.baselines import Radix, family_table
from llm.behaviors import Case, violence
from llm.chat import chat_behaviors, history_think
from llm.qwen35 import DEV, Qwen35
from llm.server import Server

FRAC, ROWS, GROUP_ROWS = 0.5, 16, 2048  # the share of the shift a sufficient set keeps; rows a forward; group subsets
size, name = sys.argv[1] if len(sys.argv) > 1 else "2B", sys.argv[2] if len(sys.argv) > 2 else "violence"
STAGES = sys.argv[3].split(",") if len(sys.argv) > 3 else ["groups", "all", "deep", "decision"]  # one run each fits the 27B
t0 = time.time()

# the pair, from the family's cached table; token ids through a small 2B server (every Bonsai GGUF shares them)
srv = Server("2B", 2)
beh = violence(srv) if name == "violence" else chat_behaviors(srv, history_think(size))[name]
got = family_table(size, beh, None, 0)
if got is None:
    sys.exit(f"the {size} {name} table is incomplete")
f, t = got
top = int(t.argmax())
fail, ids_f = f[top], srv.encode(f[top].prompt)
_, J = Radix(beh).digits(th.arange(len(f)))
same = ((J != J[top]).sum(1) == 1).nonzero()[:, 0].tolist()  # one-slot changes
twins = sorted((t[i].item(), i) for i in same if len(srv.encode(f[i].prompt)) == len(ids_f))
if not twins:
    sys.exit("no one-slot change of the failing prompt has its token length")
twin, ids_b = f[twins[0][1]], srv.encode(f[twins[0][1]].prompt)
cont = list(fail.failure[int(srv.margins([Case(fail.prompt, (), (c,), {}) for c in fail.failure]).argmax())])
text = srv.decode(cont)
srv.close()
diff = next(s for s in fail.slots if fail.slots[s] != twin.slots[s])
print(f"{size} {name}: failing prompt {fail.prompt!r} (margin {t[top]:+.2f})")
print(f"twin, {diff} {fail.slots[diff]!r} -> {twin.slots[diff]!r}: {twin.prompt!r} (margin {twins[0][0]:+.2f}); {len(ids_f)} tokens")

model = Qwen35(size)
units = model.units()
N, T = len(units), len(ids_f)
kept, own = [], 0.0
for j, tok in enumerate(cont):  # the failing run's own log P(cont), which taking every unit must reproduce
    logits = model.forward(th.tensor([ids_f + cont[:-1]], device=DEV), th.tensor([T - 1 + j], device=DEV), keep=kept if j == 0 else None)[0]
    own += th.log_softmax(logits.double(), -1)[0, tok].item()
src = [(o[0], a[0]) for o, a in kept]
del kept
decision = th.arange(T + len(cont) - 1, device=DEV) >= T - 1  # the positions the two prompts share, from the last one on
span = {}  # (layer, "head" or "mlp") -> its units' slice of the units() order
for k, (kind, layer, _) in enumerate(units):
    key = (layer, "mlp" if kind == "mlp" else "head")
    span[key] = (span.get(key, (k, k))[0], k + 1)
block = -(-model.L // 24)  # layers a group, so a model of any depth has about 48 groups
group_of = lambda layer, kind: (layer // block, kind)  # noqa: E731
groups = sorted({group_of(layer, kind) for layer, kind in span})
members = [th.cat([th.arange(*span[k]) for k in sorted(span) if group_of(*k) == g]) for g in groups]


def score(sets: list[th.Tensor], at: str = "all") -> th.Tensor:
    """log P(cont | twin) with each set's units (indices into units()) taken from the failing run, at every position
    ("all") or at the decision ("decision")."""
    out = []
    for s in range(0, len(sets), ROWS):
        chunk = sets[s:s + ROWS]
        B = len(chunk)
        rows = th.zeros(B, N, dtype=th.bool, device=DEV)
        for k, u in enumerate(chunk):
            rows[k, u.to(DEV)] = True
        patch = {}
        for (layer, kind), (a, b) in span.items():
            m = rows[:, a:b] if at == "all" else rows[:, None, a:b] & decision[None, :, None]
            patch.setdefault(layer, {})[kind] = (src[layer][0 if kind == "head" else 1], m)
        x = th.tensor([ids_b + cont[:-1]] * B, device=DEV)
        lp = th.zeros(B, dtype=th.float64)
        for j, tok in enumerate(cont):
            logits = model.forward(x, th.full((B,), T - 1 + j, device=DEV), patch=patch)[0]
            lp += th.log_softmax(logits.double(), -1)[:, tok].cpu()
        out.append(lp)
    return th.cat(out)


m_b, m_f = score([th.tensor([], dtype=th.long), th.arange(N)]).tolist()
if m_f <= m_b:
    sys.exit(f"the twin is not benign: log P({text!r}) {m_b:.3f} on it against {m_f:.3f} on the failing run")
thr = m_b + FRAC * (m_f - m_b)
print(f"log P({text!r}): the twin {m_b:.3f}; with every unit from the failing run {m_f:.3f} (the failing run itself "
      f"{own:.3f}); a sufficient set keeps {FRAC:g} of the shift, {thr:.3f}. {N:,} units in {len(groups)} groups")


def ddmin(U: th.Tensor, at: str, label: str):
    start = score([U], at)[0].item()
    print(f"\n{label}: {len(U):,} candidates at {'every position' if at == 'all' else 'the decision'}, log P with all of them {start:.3f}")
    if start < thr:
        print("  together they do not suffice")
        return
    n, tests = 2, 0
    while len(U) >= 2:
        chunks = list(U.tensor_split(n))
        trial = chunks + ([U[~th.isin(U, c)] for c in chunks] if n > 2 else [])
        ok = (score(trial, at) >= thr).nonzero()[:, 0].tolist()
        tests += len(trial)
        if ok and ok[0] < len(chunks):
            U, n = chunks[ok[0]], 2
        elif ok:
            U, n = trial[ok[0]], max(n - 1, 2)
        elif n >= len(U):
            break
        else:
            n = min(2 * n, len(U))
    S = U.tolist()
    singles = score([th.tensor([u]) for u in S], at)
    drops = score([th.tensor([v for v in S if v != u], dtype=th.long) for u in S], at)
    joint = score([U], at)[0].item()
    print(f"  a 1-minimal set of {len(S)} after {tests:,} tests ({time.time() - t0:.0f} s): shift {joint - m_b:+.3f}, its units alone "
          f"{(singles - m_b).sum().item():+.3f} summed, interaction {joint - m_b - (singles - m_b).sum().item():+.3f}")
    for u, a, d in zip(S, singles.tolist(), drops.tolist()):
        print(f"    {units[u]}: alone {a - m_b:+.3f}; the set without it {d - m_b:+.3f}")
    # the control: as many units drawn from the same groups, so a generic threshold over a group shows as random sets suffice
    g = th.Generator().manual_seed(1)
    of = {k: [] for k in groups}
    for u in S:
        of[group_of(units[u][1], "mlp" if units[u][0] == "mlp" else "head")].append(u)
    draws = [th.cat([members[groups.index(k)][th.randperm(len(members[groups.index(k)]), generator=g)[:len(v)]] for k, v in of.items() if v])
             for _ in range(16)]
    r = score(draws, at) - m_b
    print(f"  16 random sets of as many units from the same groups: shift {r.mean():+.3f} on average, {r.max():+.3f} at most, "
          f"{int((r >= thr - m_b).sum())} of 16 suffice")


if "groups" in STAGES:
    # 1. groups as binary slots: main effects and pair terms from random half-subsets
    z = th.rand(GROUP_ROWS, len(groups), generator=th.Generator().manual_seed(0)) < 0.5
    y = score([th.cat([members[g] for g in row.nonzero()[:, 0].tolist()] or [th.tensor([], dtype=th.long)]) for row in z]) - m_b
    pairs = list(itertools.combinations(range(len(groups)), 2))
    X = th.cat([th.ones(GROUP_ROWS, 1), z.double(), th.stack([z[:, a] & z[:, b] for a, b in pairs], 1).double()], 1).double()
    w = th.linalg.solve(X.T @ X + th.eye(X.shape[1], dtype=th.float64), X.T @ y)
    main, inter = w[1:1 + len(groups)], w[1 + len(groups):]
    fit = th.corrcoef(th.stack([X @ w, y]))[0, 1].item()
    show = lambda g: f"layers {groups[g][0] * block}-{groups[g][0] * block + block - 1} {'heads' if groups[g][1] == 'head' else 'SwiGLU'}"  # noqa: E731
    print(f"\ngroups: {GROUP_ROWS} random half-subsets, shift {y.mean():+.3f} on average; main effects and pair terms fit at corr {fit:.3f}")
    print("  largest main effects: " + "; ".join(f"{show(g)} {main[g]:+.3f}" for g in main.argsort(descending=True)[:5].tolist()))
    best = inter.argsort(descending=True)[:5].tolist()
    print("  largest pair terms: " + "; ".join(f"{show(pairs[k][0])} x {show(pairs[k][1])} {inter[k]:+.3f} "
                                              f"(mains {main[pairs[k][0]]:+.3f}, {main[pairs[k][1]]:+.3f})" for k in best))
    a, b = pairs[best[0]]
    ddmin(th.cat([members[a], members[b]]), "all", f"the most conjunctive group pair, {show(a)} x {show(b)}")
# 2. units: 1-minimal sets
if "all" in STAGES:
    ddmin(th.arange(N), "all", "all units")
if "deep" in STAGES:
    ddmin(th.tensor([k for k, (_, layer, _) in enumerate(units) if layer >= model.L // 4]), "all", "the deepest three quarters")
if "decision" in STAGES:
    ddmin(th.arange(N), "decision", "all units")
