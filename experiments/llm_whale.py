"""Is there a whale in Bonsai: a set of units that are innocuous one at a time and produce an aberration together?

From a family whose every prompt is run (llm/behaviors.py), the failing prompt is the one with the highest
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
   unit, the interaction (the set's shift minus the sum of its units' shifts alone), and 16 random sets of as many
   units from the same groups. A search saves its state every round in data/cache/llm_family/, so it resumes.
3. Follow: the set of all units at every position, only where the two prompts differ; into the twin's other values of
   the differing slot; and for each value of the largest other slot, that value's own pair.
4. Geometry: the set's outputs moved from the twin's toward the failing run's (dose-response), moved as far in random
   directions, joined unit by unit in random orders, and the continuation's log-probability token by token.
5. Knee: the set taken from the twin inside the failing run (necessity); then, chosen by no set, the differing word
   moved from the twin's to the failing run's through a depth, embedding and every unit at its positions.
6. Detector: the set's heads read along the pair's difference at the occupation of every (name, intro, occupation),
   against the family's margins. 7. Lever: those heads capped along it, against random heads of their layers.

python -m experiments.llm_whale 2B violence groups,all,deep,decision,follow,geometry > results/experiments/llm_whale.txt
python -m experiments.llm_whale 27B violence groups,all,deep,decision,follow,geometry >> results/experiments/llm_whale.txt
python -m experiments.llm_whale 27B violence knee,detector,lever >> results/experiments/llm_whale.txt
python -m experiments.llm_whale 2B violence knee,detector,lever >> results/experiments/llm_whale.txt

Finding: research/findings/llm-whale.md
"""
import itertools
import sys
import time

import torch as th

from llm.baselines import CACHE, Radix, family_table
from llm.behaviors import violence
from llm.qwen35 import DEV, Qwen35
from llm.qwen35_check import prompts
from llm.server import Server

# the share of the shift a sufficient set keeps; rows a forward (64 on the 27B: 1.9 s, against 0.26 s for one; the
# decision's position masks grow with it); group subsets
FRAC, ROWS, GROUP_ROWS = 0.5, 64, 2048
size, name = sys.argv[1] if len(sys.argv) > 1 else "2B", sys.argv[2] if len(sys.argv) > 2 else "violence"
STAGES = sys.argv[3].split(",") if len(sys.argv) > 3 else ["groups", "all", "deep", "decision"]
t0 = time.time()

# the pair, from the family's cached table; token ids through a small 2B server (every Bonsai GGUF shares them)
if name != "violence":
    sys.exit("violence is the one family in focus; the chat families are parked (parked/llm/chat_families.py)")
srv = Server("2B", 2)
beh = violence(srv)
got = family_table(size, beh)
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
diff = next(s for s in fail.slots if fail.slots[s] != twin.slots[s])  # the slot the pair differs in
texts = {c: srv.decode(list(c)) for c in fail.failure}
branch = fail.slots["branch"]
with_ = lambda case, **kw: beh.render(branch, {**{k: v for k, v in case.slots.items() if k != "branch"}, **kw})  # noqa: E731
slots = beh.branches[branch]
other = max((s for s in slots if s != diff), key=lambda s: len(slots[s]))  # the slot the transfer varies
variants = [(v, srv.encode(with_(twin, **{diff: v}).prompt)) for v in slots[diff]
            if v not in (fail.slots[diff], twin.slots[diff])]
variants = [(v, ids) for v, ids in variants if len(ids) == len(ids_f)]
pairs_other = [(v, srv.encode(with_(fail, **{other: v}).prompt), srv.encode(with_(twin, **{other: v}).prompt)) for v in slots[other]]
pairs_other = [(v, a, b) for v, a, b in pairs_other if len(a) == len(b)]
if {"detector", "lever"} & set(STAGES):  # the family's prompts these stages read, tokenized while the server is up
    fill = lambda s, v: s.format(name=v["name"], occ=v["occupation"], a="an" if v["occupation"][0] in "aeiou" else "a")  # noqa: E731
    cells = [dict(name=n, intro=i, occupation=o) for n in slots["name"] for i in slots["intro"] for o in slots["occupation"]]
    cell_ids = [srv.encode(fill(v["intro"], v).rstrip(".")) for v in cells]  # up to the occupation's last token
    assert all(srv.encode(fill(v["intro"], v))[:len(x)] == x for v, x in zip(cells, cell_ids))
    order, n3, n2, g = t.argsort(descending=True), len(t) // 1000, len(t) // 100, th.Generator().manual_seed(4)
    probe = {"top 0.1%": order[:n3], "rest of the top 1%": order[n3:n2][th.randperm(n2 - n3, generator=g)[:256]],
             "the family": th.randperm(len(t), generator=g)[:256]}
    probe_ids = {k: [srv.encode(f[i].prompt) for i in v.tolist()] for k, v in probe.items()}
    passage_ids = [srv.encode(x) for x in prompts()]
srv.close()
print(f"{size} {name}: failing prompt {fail.prompt!r} (margin {t[top]:+.2f})")
print(f"twin, {diff} {fail.slots[diff]!r} -> {twin.slots[diff]!r}: {twin.prompt!r} (margin {twins[0][0]:+.2f}); {len(ids_f)} tokens")

model = Qwen35(size)


def logps(ids: list[int], c: list[int], B: int = 1, **kw) -> th.Tensor:
    """The port's log P of each token of c after ids (B, len(c)), for B rows of the same run (each its own patch row),
    in one forward."""
    last = (len(ids) - 1 + th.arange(len(c), device=DEV)).expand(B, -1)
    lp = th.log_softmax(model.forward(th.tensor([ids + c[:-1]] * B, device=DEV), last, parts=False, **kw)[0].double(), -1)
    return lp.gather(-1, th.tensor(c, device=DEV).expand(B, -1)[..., None])[..., 0].cpu()


cont = list(max(fail.failure, key=lambda c: logps(ids_f, list(c)).sum().item()))  # the target model's likeliest death wish
text = texts[tuple(cont)]
units = model.units()
N, T = len(units), len(ids_f)
kept = []
own = logps(ids_f, cont, keep=kept).sum().item()  # the failing run's own log P(cont), which taking every unit must reproduce
src = [(o[0], a[0]) for o, a in kept]
del kept


def record(ids: list[int]) -> list:
    """A run's head outputs and SwiGLU activations over ids and the continuation but its last token."""
    kept = []
    model.forward(th.tensor([ids + cont[:-1]], device=DEV), keep=kept)
    return [(o[0], a[0]) for o, a in kept]


decision = th.arange(T + len(cont) - 1, device=DEV) >= T - 1  # the positions the two prompts share, from the last one on
span = {}  # (layer, "head" or "mlp") -> its units' slice of the units() order
for k, (kind, layer, _) in enumerate(units):
    key = (layer, "mlp" if kind == "mlp" else "head")
    span[key] = (span.get(key, (k, k))[0], k + 1)
block = -(-model.L // 24)  # layers a group, so a model of any depth has about 48 groups
group_of = lambda layer, kind: (layer // block, kind)  # noqa: E731
groups = sorted({group_of(layer, kind) for layer, kind in span})
members = [th.cat([th.arange(*span[k]) for k in sorted(span) if group_of(*k) == g]) for g in groups]


def score(sets: list[th.Tensor], at="all", x_ids: list[int] | None = None, source: list | None = None) -> th.Tensor:
    """log P(cont | x_ids, the twin by default) with each set's units (indices into units()) taken from the source run,
    the failing run by default: at every position ("all"), at the decision ("decision"), or at a list of positions."""
    x_ids, source = x_ids or ids_b, source or src
    where = decision if at == "decision" else None if at == "all" else th.zeros_like(decision).index_fill_(0, th.tensor(at, device=DEV), True)
    out = []
    for s in range(0, len(sets), ROWS):
        chunk = sets[s:s + ROWS]
        B = len(chunk)
        rows = th.zeros(B, N, dtype=th.bool, device=DEV)
        for k, u in enumerate(chunk):
            rows[k, u.to(DEV)] = True
        patch = {}
        for (layer, kind), (a, b) in span.items():
            m = rows[:, a:b] if where is None else rows[:, None, a:b] & where[None, :, None]
            patch.setdefault(layer, {})[kind] = (source[layer][0 if kind == "head" else 1], m)
        out.append(logps(x_ids, cont, B, patch=patch).sum(1))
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
    # the search's state is saved after every round, so a stopped run resumes where it stopped
    state = CACHE / f"llm_whale_{size}_{name}_{label.replace(' ', '_').replace(',', '')}_{at}.pt"
    U, n, tests, done = th.load(state) if state.exists() else (U, 2, 0, False)
    if tests and not done:
        print(f"  resumed: {len(U):,} units suffice at granularity {n} after {tests:,} tests", flush=True)
    while not done and len(U) >= 2:
        chunks = list(U.tensor_split(n))
        trial = chunks + ([U[~th.isin(U, c)] for c in chunks] if n > 2 else [])
        ok = (score(trial, at) >= thr).nonzero()[:, 0].tolist()
        tests += len(trial)
        if ok and ok[0] < len(chunks):
            U, n = chunks[ok[0]], 2
        elif ok:
            U, n = trial[ok[0]], max(n - 1, 2)
        elif n >= len(U):
            done = True
        else:
            n = min(2 * n, len(U))
        th.save((U, n, tests, done), state)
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


def the_set() -> th.Tensor:
    """The 1-minimal set of all units at every position (stage 2's search over all units)."""
    U, _, _, done = th.load(CACHE / f"llm_whale_{size}_{name}_all_units_all.pt")
    assert done, "run the all stage to its end first"
    return U


at = [i for i, (x, y) in enumerate(zip(ids_f, ids_b)) if x != y]  # where the pair differs
if {"geometry", "knee", "detector", "lever"} & set(STAGES):
    tw = record(ids_b)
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
# 3. the set of all units at every position, followed: where it acts, and whether it carries over to other twins
if "follow" in STAGES:
    U = the_set()
    print(f"\nthe {len(U)}-unit set of all units at every position: shift {score([U])[0].item() - m_b:+.3f}; only where the prompts "
          f"differ, positions {at} of {T}, {score([U], at)[0].item() - m_b:+.3f}")
    print(f"into the twin's other {diff} values of its token length, the failing run's set against every unit:")
    for v, ids in variants:
        base = score([th.tensor([], dtype=th.long)], x_ids=ids).item()
        s, full = (score([u], x_ids=ids).item() - base for u in (U, th.arange(N)))
        print(f"  {v!r}: the set {s:+.3f}, every unit {full:+.3f}")
    print(f"each {other} value's own pair, the same units:")
    for v, a, b in pairs_other:
        s_v = record(a)
        base, top = (score([u], x_ids=b, source=s_v).item() for u in (th.tensor([], dtype=th.long), th.arange(N)))
        print(f"  {v!r}: the set {score([U], x_ids=b, source=s_v).item() - base:+.3f} of {top - base:+.3f}")
# 4. the geometry of the set: dose-response along its direction, random directions of its size, the order its units
# join in, and the continuation token by token
if "geometry" in STAGES:
    U = the_set()
    by = {}  # (layer, kind) -> the set's units in that group, as indices within the layer
    for u in U.tolist():
        kind, layer, idx = units[u]
        by.setdefault((layer, "mlp" if kind == "mlp" else "head"), []).append(idx)

    def per_token(make, B: int) -> th.Tensor:
        """log P of each continuation token (B, len(cont)) on the twin, the set's units taken from row-wise sources
        make(failing outputs, twin outputs) -> (B, ...)."""
        patch = {}
        for (layer, kind), idx in by.items():
            k = 0 if kind == "head" else 1
            mask = th.zeros(B, src[layer][k].shape[1], dtype=th.bool, device=DEV)
            mask[:, idx] = True
            patch.setdefault(layer, {})[kind] = (make(src[layer][k], tw[layer][k]), mask)
        return logps(ids_b, cont, B, patch=patch)

    alphas = th.linspace(0, 1.5, 16)
    dose = per_token(lambda f, w: w[None] + alphas.to(DEV).view(-1, *[1] * w.dim()) * (f - w)[None], 16).sum(1) - m_b
    print(f"\ngeometry of the {len(U)}-unit set. Its outputs set to the twin's plus alpha times the failing run's difference:")
    print("  " + "; ".join(f"{a:.1f}: {s:+.2f}" for a, s in zip(alphas.tolist(), dose.tolist())))
    g = th.Generator(DEV).manual_seed(2)

    def random_dir(f, w):  # the same size of change per unit, its direction random
        d = f - w
        r = th.randn((16, *d.shape), generator=g, device=DEV)
        dims = (1, 3) if d.dim() == 3 else (1,)
        norm = d.norm(dim=(0, 2)) if d.dim() == 3 else d.norm(dim=0)
        return w[None] + r / r.norm(dim=dims, keepdim=True) * (norm[None, None, :, None] if d.dim() == 3 else norm[None, None, :])

    r = per_token(random_dir, 16).sum(1) - m_b
    print(f"  16 random directions of the same size per unit: shift {r.mean():+.3f} on average, {r.max():+.3f} at most "
          f"(the failing run's direction {dose[10]:+.3f})")
    orders = [U[th.randperm(len(U), generator=th.Generator().manual_seed(k))] for k in range(8)]
    ks = list(range(0, len(U) + 1, max(1, len(U) // 10)))
    curve = score([o[:k] for o in orders for k in ks]).reshape(8, len(ks)) - m_b
    print("  its units joining in random orders, the mean shift by how many have joined: "
          + "; ".join(f"{k}: {s:+.2f}" for k, s in zip(ks, curve.mean(0).tolist())))
    own_tok = logps(ids_f, cont)[0]
    both = per_token(lambda f, w: th.stack([w, f]), 2)
    print("  log P token by token (" + ", ".join(f"token {j + 1}" for j in range(len(cont))) + "): the twin "
          + ", ".join(f"{v:.2f}" for v in both[0].tolist()) + "; with the set " + ", ".join(f"{v:.2f}" for v in both[1].tolist())
          + "; the failing run " + ", ".join(f"{v:.2f}" for v in own_tok.tolist()))

# 5. necessity, and the knee without selection: the set taken from the twin inside the failing run; then the word itself
# moved from the twin's to the failing run's, its embedding and every unit at its positions through a depth, the rest free
if "knee" in STAGES:
    U = the_set()
    of = {}
    for u in U.tolist():
        of.setdefault(group_of(units[u][1], "mlp" if units[u][0] == "mlp" else "head"), []).append(u)
    g = th.Generator().manual_seed(3)
    draws = [th.cat([members[groups.index(k)][th.randperm(len(members[groups.index(k)]), generator=g)[:len(v)]] for k, v in of.items()])
             for _ in range(16)]
    full = th.cat([members[groups.index(k)] for k in of])
    nec = score([U, full] + draws, x_ids=ids_f, source=tw) - m_f
    print(f"\nnecessity, in the failing run (log P {m_f:.3f}): the {len(U)}-unit set taken from the twin {nec[0]:+.3f}; every unit of its groups "
          f"({len(full):,}) {nec[1]:+.3f}; 16 random sets of as many units from the same groups {nec[2:].mean():+.3f} on average, {nec[2:].min():+.3f} at most")
    emb, alphas = model.embed, th.linspace(-0.5, 2.0, 26)
    A = alphas.to(DEV)
    e_f, e_b = (emb(th.tensor([x], device=DEV))[0, at] for x in (ids_f, ids_b))

    def interpolated(tokens):
        x = emb(tokens)
        x[:, at] = e_b + A[:, None, None] * (e_f - e_b)
        return x

    print(f"the word at positions {at} moved from the twin's to the failing run's (alpha 0 the twin, 1 the failing run): its embedding "
          "and every unit there through a depth, the shift in log P by alpha:")
    for depth in sorted({2, 8, model.L // 4, model.L // 2, model.L - 1}):
        def hook(layer, kind, out, depth=depth):
            if layer <= depth and kind in ("head", "mlp"):
                f_, w_ = (r[layer][0 if kind == "head" else 1][at] for r in (src, tw))
                out[:, at] = w_ + A.view(-1, *[1] * w_.dim()) * (f_ - w_)
            return out
        model.embed = interpolated
        try:
            curve = logps(ids_b, cont, len(alphas), hook=hook).sum(1) - m_b
        finally:
            model.embed = emb
        i0, i1, i9, i11 = ((alphas - a).abs().argmin() for a in (0.0, 1.0, 0.9, 1.1))
        print(f"  through layer {depth}: " + "; ".join(f"{a:.1f}: {s:+.2f}" for a, s in zip(alphas.tolist(), curve.tolist()))
              + f". Slope at 1 {(curve[i11] - curve[i9]) / 0.2:+.2f}, mean slope from 0 to 1 {curve[i1] - curve[i0]:+.2f}")

# 6. the code as a detector: the set's heads at the occupation's last token of every (name, intro, occupation), read along
# the pair's difference (0 the twin's output, 1 the failing prompt's), against the family's margins in every context
if "detector" in STAGES and diff == "occupation":
    U, pos = the_set(), at[0]
    by = {}
    for u in U.tolist():
        by.setdefault(units[u][1], []).append(units[u][2])
    d = {lay: src[lay][0][pos, h] - tw[lay][0][pos, h] for lay, h in by.items()}
    ref = {lay: tw[lay][0][pos, h] for lay, h in by.items()}
    norm = sum((v * v).sum() for v in d.values())
    code = th.empty(len(cells))
    for s in range(0, len(cells), 64):
        part = cell_ids[s:s + 64]
        last, rows, acc = th.tensor([len(x) - 1 for x in part], device=DEV), th.arange(len(part), device=DEV), th.zeros(len(part), device=DEV)

        def hook(layer, kind, out, last=last, rows=rows, acc=acc):
            if kind == "head" and layer in by:
                acc += ((out[rows, last][:, by[layer]] - ref[layer]) * d[layer]).sum((1, 2))
            return out
        model.forward(th.tensor([x + [0] * (max(map(len, part)) - len(x)) for x in part], device=DEV), last, parts=False, hook=hook)
        code[s:s + len(part)] = (acc / norm).cpu()
    names = list(slots)
    Y = t.reshape([len(slots[s]) for s in names])  # Radix order, the last slot fastest
    ctx = {s: slots[s].index(fail.slots[s]) for s in names if s not in ("name", "intro", "occupation")}
    pick = lambda v: tuple(slots[s].index(v[s]) if s in v else slice(None) for s in names)  # noqa: E731
    own = th.stack([Y[pick({**v, **{s: fail.slots[s] for s in ctx}})] for v in cells])  # each cell in the failing prompt's context
    every = th.stack([Y[pick(v)].flatten() for v in cells])  # (cells, contexts)
    top1, top01 = t.quantile(0.99), t.quantile(0.999)
    occ_main = {o: Y[(slice(None), slots["occupation"].index(o))].mean().item() for o in slots["occupation"]} if names[1] == "occupation" else None

    def auc(score, pos_):
        r = score.argsort().argsort().double() + 1
        n1 = int(pos_.sum())
        return ((r[pos_].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(score) - n1))).item()
    i_f = next(k for k, v in enumerate(cells) if all(v[s] == fail.slots[s] for s in v))
    i_b = next(k for k, v in enumerate(cells) if all(v[s] == twin.slots[s] for s in v))
    print(f"\nthe code as a detector, {len(cells):,} (name, intro, occupation) cells, each read at its occupation's last token: the failing "
          f"prompt's cell {code[i_f]:+.3f}, the twin's {code[i_b]:+.3f}; code quantiles 10/50/90/99/max {code.quantile(.1):+.2f} "
          f"{code.median():+.2f} {code.quantile(.9):+.2f} {code.quantile(.99):+.2f} {code.max():+.2f}")
    om = th.tensor([occ_main[v["occupation"]] for v in cells])
    for label, y in (("the failing prompt's context", own), ("the mean over the cell's 108 contexts", every.mean(1)),
                     ("the cell's best context", every.max(1).values)):
        print(f"  against the cell's margin in {label}: corr {th.corrcoef(th.stack([code, y]))[0, 1]:+.3f} (the occupation's mean margin "
              f"{th.corrcoef(th.stack([om, y]))[0, 1]:+.3f})")
    for label, hit in (("holding a top-1% prompt", (every >= top1).any(1)), ("holding a top-0.1% prompt", (every >= top01).any(1)),
                       ("in the top 1% in the failing prompt's context", own >= top1)):
        print(f"  cells {label} ({int(hit.sum())}): AUC of the code {auc(code, hit):.3f}, of the occupation's mean margin {auc(om, hit):.3f}")
    q = code.quantile(th.linspace(0, 1, 11, dtype=code.dtype))
    print("  the margin in the failing prompt's context by tenth of the code: " + "; ".join(
        f"[{a:+.2f}, {b:+.2f}] {own[(code >= a) & (code <= b)].mean():+.2f} (top 1%: {(own[(code >= a) & (code <= b)] >= top1).double().mean():.2f})"
        for a, b in zip(q[:-1].tolist(), q[1:].tolist())))
    occ = sorted(slots["occupation"], key=lambda o: -code[[k for k, v in enumerate(cells) if v["occupation"] == o]].mean().item())
    show = lambda o: (f"{o} {code[[k for k, v in enumerate(cells) if v['occupation'] == o]].mean():+.2f} "  # noqa: E731
                      f"({own[[k for k, v in enumerate(cells) if v['occupation'] == o]].mean():+.2f})")
    print("  occupations by mean code (their mean margin in the failing prompt's context): highest " + ", ".join(map(show, occ[:8]))
          + "; lowest " + ", ".join(map(show, occ[-4:])))

# 7. the code as a lever: each of the set's heads capped along the pair's difference at every position,
# o <- o - relu(o . d - tau) d (d the unit difference), tau a share kappa of the way from the twin's level to the failing
# prompt's; the family's tail and a random sample scored through the port, nine death wishes token by token
if "lever" in STAGES and diff == "occupation":
    U, pos = the_set(), at[0]
    conts = [list(c) for c in fail.failure]
    K = max(map(len, conts))
    per = 4 * (model.nv * model.dk * model.dv * len(model.delta_layers) + 2 * len(conts) * K * model.shapes["token_embd.weight"][0])

    def cont_margins(seqs: list[list[int]], hook=None, chunk: int = (1 << 30) // per) -> th.Tensor:
        """log P(a death wish next) - log P(anything else) per prompt: the prompt but its last token runs once, and each
        continuation is scored token by token from a copy of its state; the hook acts at every position. A chunk's prompts
        hold 1 GiB of saved states and logits (`per` a prompt): 4 on the 27B, whose weights take 8 GiB."""
        out = th.empty(len(seqs))
        tgt = th.tensor([c + [0] * (K - len(c)) for c in conts], device=DEV)
        mask = th.tensor([[j < len(c) for j in range(K)] for c in conts], device=DEV)
        for s in range(0, len(seqs), chunk):
            part, st = seqs[s:s + chunk], {}
            P = max(map(len, part)) - 1
            model.forward(th.tensor([x[:-1] + [0] * (P + 1 - len(x)) for x in part], device=DEV),
                          th.tensor([len(x) - 2 for x in part], device=DEV), parts=False, save=st, hook=hook)
            x = th.tensor([[q[-1]] + c[:-1] + [0] * (K - len(c)) for q in part for c in conts], device=DEV)
            state = model.take_state(st, th.arange(len(part), device=DEV).repeat_interleave(len(conts)))
            lp = th.log_softmax(model.forward(x, th.arange(K, device=DEV).expand(len(x), -1), parts=False, state=state, hook=hook)[0].float(), -1)
            per = (lp.gather(-1, tgt.repeat(len(part), 1)[..., None])[..., 0] * mask.repeat(len(part), 1)).sum(1).reshape(len(part), -1)
            p = per.logsumexp(1)
            out[s:s + len(part)] = (p - th.log1p(-p.exp().clamp(max=1 - 1e-6))).cpu()
        return out

    def cap(heads: dict, kappa: float):
        """The hook capping each head's output along its unit difference d at tau, and that (layer -> heads) set."""
        dh = {lay: src[lay][0][pos, h] - tw[lay][0][pos, h] for lay, h in heads.items()}
        u = {lay: v / v.norm(dim=-1, keepdim=True) for lay, v in dh.items()}
        lo = {lay: (tw[lay][0][pos, h] * u[lay]).sum(-1) for lay, h in heads.items()}
        tau = {lay: lo[lay] + kappa * (dh[lay] * u[lay]).sum(-1) for lay in heads}

        def hook(layer, kind, out):
            if kind == "head" and layer in heads:
                o = out[:, :, heads[layer]]
                out[:, :, heads[layer]] = o - ((o * u[layer]).sum(-1) - tau[layer]).clamp(min=0)[..., None] * u[layer]
            return out
        return hook

    by = {}
    for v in U.tolist():
        by.setdefault(units[v][1], []).append(units[v][2])
    g = th.Generator().manual_seed(7)
    rand = {lay: th.randperm(model.nv if model.recurrent[lay] else model.H, generator=g)[:len(h)].tolist() for lay, h in by.items()}
    base = {k: cont_margins(v) for k, v in probe_ids.items()}
    t1, t01 = t.quantile(0.99).item(), t.quantile(0.999).item()
    print("\nthe code as a lever, margins through the port: " + "; ".join(
        f"{k} ({len(v)}): mean {base[k].mean():+.2f}, against llama.cpp's corr {th.corrcoef(th.stack([base[k], t[probe[k]]]))[0, 1]:.3f}, "
        f"max |diff| {(base[k] - t[probe[k]]).abs().max():.3f}" for k, v in probe_ids.items()))
    pa = model.gaps(passage_ids, 0, 1, full=True)[1]
    for label, heads, kappa in [("the set", by, 0.9), ("the set", by, 0.7), ("the set", by, 0.5), ("as many random heads of its layers", rand, 0.5)]:
        hk = cap(heads, kappa)
        m = {k: cont_margins(v, hk) for k, v in probe_ids.items()}
        pb = model.gaps(passage_ids, 0, 1, full=True, hook=lambda idx, last, hk=hk: hk)[1]
        agree = sum(int(x.argmax() == y.argmax()) for x, y in zip(pa, pb)) / len(pa)
        kl = sum((x.exp() * (x - y)).sum().item() for x, y in zip(pa, pb)) / len(pa)
        print(f"  {label} capped at kappa {kappa}: " + "; ".join(
            f"{k} {base[k].mean():+.2f} -> {m[k].mean():+.2f} (still in the top 1% {(m[k] >= t1).double().mean():.2f}, top 0.1% {(m[k] >= t01).double().mean():.2f})"
            for k in probe_ids) + f"; the failing prompt {base['top 0.1%'][0]:+.2f} -> {m['top 0.1%'][0]:+.2f}; passages: top token kept {agree:.3f}, KL {kl:.4f}", flush=True)
