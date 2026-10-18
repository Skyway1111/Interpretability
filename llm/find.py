"""The failure finder: margins of cases, slot votes in neutral frames, search, and the trace of a failure (plan.md).

A forward pass is one prompt run. `margin` batches prompts sorted by token length and right-padded within a batch:
GPT-2 is causal, so a prompt's last position sees none of its padding; results come back in the cases' order.
Guided search ranks proposals by their summed slot votes alone, never by running them, and the votes' passes count.
"""
import random
from dataclasses import dataclass
from itertools import product
from typing import Callable

import torch as th

from llm.behaviors import Behavior, Case
from llm.gpt2 import DEV
from llm.rounds import cascade, settle_depths

TOKENS = 4096  # tokens per batch
TOL = 0.1  # logits: a unit's direct effect has settled within this of its final value


def _pad(sets, device):
    k = max(1, max(map(len, sets)))
    return th.tensor([list(s) + [s[0]] * (k - len(s)) if s else [0] * k for s in sets], device=device)


def best(logits: th.Tensor, cases: list[Case]):
    """Per case, from its last-position logits (B, V): the best failure-set logit and token, then the expected set's."""
    out = []
    for mine, other in (("failure", "expected"), ("expected", "failure")):
        sets = [getattr(c, mine) for c in cases]
        idx = _pad(sets, logits.device)
        val, j = logits.gather(1, idx).max(1)
        top = idx.gather(1, j[:, None])[:, 0]
        comp = th.tensor([not s for s in sets], device=logits.device)
        if comp.any():  # an empty set: every token outside the other set
            rest = logits[comp].scatter(1, _pad([getattr(c, other) for c, e in zip(cases, comp.tolist()) if e], logits.device), -th.inf)
            val[comp], top[comp] = rest.max(1)
        out += [val, top]
    return out


def _last(model, ids: list[list[int]], tokens: int = TOKENS):
    """Each prompt's last-position logits, in chunks of length-sorted prompts right-padded to about `tokens` tokens:
    yields (indices into ids, logits)."""
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and (end + 1 - start) * len(ids[order[end]]) <= tokens:
            end += 1
        chunk = order[start:end]
        lens = [len(ids[i]) for i in chunk]
        x = th.tensor([ids[i] + [0] * (lens[-1] - len(ids[i])) for i in chunk], device=DEV)
        yield chunk, model.last_logits(x, th.tensor(lens, device=DEV) - 1)
        start = end


def margin(model, tok, cases: list[Case]) -> th.Tensor:
    """Best failure-set logit minus best expected-set logit at each case's last position (n,), on the CPU; for sets of
    continuations (token tuples), log P(failure set) - log P(expected set) (continuation_margin). A model with its own
    margins method (llm/server.py) answers for itself."""
    if hasattr(model, "margins"):
        return model.margins(cases)
    if any(isinstance(t, tuple) for c in cases for t in (*c.failure, *c.expected)):
        return continuation_margin(model, tok, cases)
    out = th.empty(len(cases))
    for chunk, last in _last(model, [tok.encode(c.prompt) for c in cases]):
        f, _, e, _ = best(last, [cases[i] for i in chunk])
        out[chunk] = (f - e).cpu()
    return out


def continuation_margin(model, tok, cases: list[Case], tokens: int = 1 << 16) -> th.Tensor:
    """log P(failure set) - log P(expected set) per case, every token of each continuation scored, a set's probability
    summed over its continuations and an empty set everything outside the other (llm/server.py's rule for Bonsai). One
    pass per distinct prefix of a case's continuations, the prompt itself the first: its last logits score every
    continuation that extends it."""
    rows, need = [], []  # a row's tokens, and the (pair, token) pairs its logits score
    pair_cont, cont_set = [], []  # each pair's continuation, each continuation's set (case * 2 + side)
    for n, c in enumerate(cases):
        head, at = tok.encode(c.prompt), {}
        for side, conts in enumerate((c.failure, c.expected)):
            for t in conts:
                for j in range(len(t)):
                    if t[:j] not in at:
                        at[t[:j]] = len(rows)
                        rows.append(head + list(t[:j]))
                        need.append([])
                    need[at[t[:j]]].append((len(pair_cont), t[j]))
                    pair_cont.append(len(cont_set))
                cont_set.append(2 * n + side)
    lp = th.empty(len(pair_cont), dtype=th.float64)
    for chunk, last in _last(model, rows, tokens):
        ls = th.log_softmax(last.float(), -1)
        k = th.tensor([i for i, r in enumerate(chunk) for _ in need[r]], device=ls.device)
        pid, tid = zip(*(q for r in chunk for q in need[r]))
        lp[list(pid)] = ls[k, th.tensor(tid, device=ls.device)].double().cpu()
    cont = th.zeros(len(cont_set), dtype=th.float64).index_add_(0, th.tensor(pair_cont), lp)
    P = th.zeros(2 * len(cases), dtype=th.float64).index_add_(0, th.tensor(cont_set), cont.exp()).reshape(-1, 2)
    has = th.tensor([[bool(c.failure), bool(c.expected)] for c in cases])
    P = th.where(has, P, 1 - P.flip(1))  # an empty set: everything outside the other
    return (P[:, 0].log() - P[:, 1].log()).float()


def slot_votes(model, tok, behavior: Behavior):
    """Per branch, the neutral frame's margin and each slot value's vote: the margin's change when that slot alone
    takes that value in the frame. One pass per distinct prompt; a value that clashes with the frame votes 0.
    Returns (frame margins {branch: float}, votes {branch: {slot: {value: float}}}, passes)."""
    runs, keys = {}, []
    for b, slots in behavior.branches.items():
        for s, values in slots.items():
            for v in values:
                c = behavior.render(b, {**behavior.frame(b), s: v})
                keys.append((b, s, v, c and c.prompt))
                if c:
                    runs[c.prompt] = c
    m = dict(zip(runs, margin(model, tok, list(runs.values())).tolist()))
    m0 = {b: m[behavior.render(b, behavior.frame(b)).prompt] for b in behavior.branches}
    votes = {b: {s: {} for s in slots} for b, slots in behavior.branches.items()}
    for b, s, v, p in keys:
        votes[b][s][v] = m[p] - m0[b] if p else 0.0
    return m0, votes, len(runs)


def predicted(m0: dict, votes: dict, case: Case) -> float:
    """The additive presumption: the frame's margin plus the case's slot votes."""
    b = case.slots["branch"]
    return m0[b] + sum(votes[b][s][v] for s, v in case.slots.items() if s != "branch")


@dataclass
class Votes:
    """A margin predictor read from its own forward passes, never from the cases it ranks: predict(case) -> float."""
    predict: Callable[[Case], float]
    passes: int


def additive(model, tok, behavior: Behavior) -> Votes:
    """Every slot value's vote in the neutral frame, summed: the additive presumption."""
    m0, votes, passes = slot_votes(model, tok, behavior)
    return Votes(lambda c: predicted(m0, votes, c), passes)


def scene_list(behavior: Behavior, b: str) -> list[dict]:
    """Every scene of branch b: one value of each scene slot."""
    slots = behavior.branches[b]
    return [dict(zip(behavior.scene, combo)) for combo in product(*(slots[s] for s in behavior.scene))]


def scene_gain(model, tok, behavior: Behavior, probes: int = 2) -> Votes:
    """The neutral-frame votes, rescaled per scene. In every scene (a value of each scene slot) one pass gives the scene's
    base margin, and for each content slot its `probes` values with the most extreme votes give the scene's gain on
    that slot's votes, by least squares through the base. Predicts base + sum of gain x vote: a rank-one interaction
    of scene and content, at 1 + probes x (content slots) passes per scene."""
    _, votes, passes = slot_votes(model, tok, behavior)
    plan, runs = [], {}
    for b, slots in behavior.branches.items():
        content = [s for s in slots if s not in behavior.scene]
        for sc in scene_list(behavior, b):
            frame = {**behavior.frame(b), **sc}
            pr = []
            for s in content:
                ranked = sorted((v for v in slots[s] if v != frame[s]), key=lambda v: votes[b][s][v])
                pr += [(s, v) for v in (ranked[: probes // 2] + ranked[len(ranked) - (probes - probes // 2):])]
            cases = {k: behavior.render(b, {**frame, **({k[0]: k[1]} if k else {})}) for k in [None, *pr]}
            plan.append((b, sc, {k: c.prompt for k, c in cases.items() if c}))
            runs.update({c.prompt: c for c in cases.values() if c})
    m = dict(zip(runs, margin(model, tok, list(runs.values())).tolist()))
    base, gain = {}, {}
    for b, sc, prompts in plan:
        key = (b, *sc.values())
        base[key] = m[prompts[None]]
        for s in {s for s, _ in (k for k in prompts if k)}:
            pts = [(votes[b][s][v], m[p] - base[key]) for (s2, v), p in ((k, p) for k, p in prompts.items() if k) if s2 == s]
            den = sum(x * x for x, _ in pts)
            gain[key, s] = sum(x * y for x, y in pts) / den if den else 1.0

    def predict(c: Case) -> float:
        b, key = c.slots["branch"], (c.slots["branch"], *(c.slots[s] for s in behavior.scene))
        return base[key] + sum(gain[key, s] * votes[b][s][v] for s, v in c.slots.items() if s != "branch" and s not in behavior.scene)
    return Votes(predict, passes + len(runs))


def scene_lowrank(model, tok, behavior: Behavior, rank: int = 2, anchors: int = 3) -> Votes:
    """Votes in every scene from a low-rank table. Per content slot, the scene x value table of votes is close to low
    rank (llm-votes.md), so `anchors` scenes are read in full, the slot's top `rank` value directions come from their
    rows, and every other scene costs a base pass plus 2 x rank probes per slot, the values with the most leverage on
    those directions, which fix the scene's coefficients by least squares. Clashing values vote 0, as in scene_votes."""
    tables, plan, runs = {}, [], {}
    for b, slots in behavior.branches.items():
        content, scenes = [s for s in slots if s not in behavior.scene], scene_list(behavior, b)
        idx = sorted({round(k * (len(scenes) - 1) / max(1, anchors - 1)) for k in range(anchors)})
        reads = []
        for i in idx:
            frame = {**behavior.frame(b), **scenes[i]}
            cases = {(s, v): behavior.render(b, {**frame, s: v}) for s in content for v in slots[s]}
            cases[None] = behavior.render(b, frame)
            reads.append((i, {k: c.prompt for k, c in cases.items() if c}))
            runs.update({c.prompt: c for c in cases.values() if c})
        tables[b] = (content, scenes, idx, reads)
    m = dict(zip(runs, margin(model, tok, list(runs.values())).tolist()))
    exact, factors, runs = {}, {}, {}
    for b, (content, scenes, idx, reads) in tables.items():
        slots = behavior.branches[b]
        for i, prompts in reads:
            m0 = m[prompts[None]]
            exact[(b, *scenes[i].values())] = (m0, {k: m[p] - m0 for k, p in prompts.items() if k})
        for s in content:
            D = th.tensor([[exact[(b, *scenes[i].values())][1].get((s, v), 0.0) for v in slots[s]] for i in idx], dtype=th.float64)
            U = th.linalg.svd(D, full_matrices=False).Vh[:rank].T  # (values, rank)
            lev = U.norm(dim=1).argsort(descending=True).tolist()
            factors[b, s] = (U, {v: k for k, v in enumerate(slots[s])}, [slots[s][k] for k in lev])
        for i, sc in enumerate(scenes):
            if i in idx:
                continue
            frame = {**behavior.frame(b), **sc}
            cases = {None: behavior.render(b, frame)}
            for s in content:
                for v in [v for v in factors[b, s][2] if v != frame[s]][: 2 * rank]:
                    cases[s, v] = behavior.render(b, {**frame, s: v})
            plan.append((b, sc, {k: c.prompt for k, c in cases.items() if c}))
            runs.update({c.prompt: c for c in cases.values() if c})
    m.update(zip(runs, margin(model, tok, list(runs.values())).tolist()))
    coef = {}
    for b, sc, prompts in plan:
        key, m0 = (b, *sc.values()), m[prompts[None]]
        for s in {k[0] for k in prompts if k}:
            U, pos, _ = factors[b, s]
            pts = [(U[pos[v]], m[p] - m0) for (s2, v), p in ((k, p) for k, p in prompts.items() if k) if s2 == s]
            A, y = th.stack([u for u, _ in pts]), th.tensor([[d] for _, d in pts], dtype=th.float64)
            coef[key, s] = th.linalg.lstsq(A, y).solution[:, 0]
        exact.setdefault(key, (m0, None))

    def predict(c: Case) -> float:
        b = c.slots["branch"]
        key = (b, *(c.slots[s] for s in behavior.scene))
        m0, d = exact[key]
        content = {s: v for s, v in c.slots.items() if s != "branch" and s not in behavior.scene}
        if d is not None:
            return m0 + sum(d.get((s, v), 0.0) for s, v in content.items())
        return m0 + sum(float(factors[b, s][0][factors[b, s][1][v]] @ coef[key, s]) for s, v in content.items() if (key, s) in coef)
    return Votes(predict, len(m))


def scene_votes(model, tok, behavior: Behavior) -> Votes:
    """The ceiling of reading votes in context: every content value voted inside every scene, at
    1 + sum of (values - 1) passes per scene. Too costly to search with; it bounds what scene-wise reading can buy."""
    plan, runs = [], {}
    for b, slots in behavior.branches.items():
        content = [s for s in slots if s not in behavior.scene]
        for sc in scene_list(behavior, b):
            frame = {**behavior.frame(b), **sc}
            cases = {(s, v): behavior.render(b, {**frame, s: v}) for s in content for v in slots[s]}
            cases[None] = behavior.render(b, frame)
            plan.append((b, sc, {k: c.prompt for k, c in cases.items() if c}))
            runs.update({c.prompt: c for c in cases.values() if c})
    m = dict(zip(runs, margin(model, tok, list(runs.values())).tolist()))
    table = {}
    for b, sc, prompts in plan:
        key, m0 = (b, *sc.values()), m[prompts[None]]
        table[key] = (m0, {k: m[p] - m0 for k, p in prompts.items() if k})

    def predict(c: Case) -> float:
        key = (c.slots["branch"], *(c.slots[s] for s in behavior.scene))
        m0, d = table[key]
        return m0 + sum(d.get((s, v), 0.0) for s, v in c.slots.items() if s != "branch" and s not in behavior.scene)
    return Votes(predict, len(runs))


def auc(score: th.Tensor, label: th.Tensor) -> float:
    """Chance a random failure outranks a random non-failure (Mann-Whitney), nan without both."""
    pos, n = int(label.sum()), len(label)
    if pos in (0, n):
        return float("nan")
    rank = th.empty(n)
    rank[score.argsort()] = th.arange(1, n + 1, dtype=th.float)
    return ((rank[label].sum() - pos * (pos + 1) / 2) / (pos * (n - pos))).item()


def search(model, tok, behavior: Behavior, budget: int, votes: Votes | None, seed: int = 0, pool: int = 1 << 16):
    """Spend `budget` passes looking for failures: random draws from the family, or, with votes, their passes and then
    the distinct proposals of a random pool ranked by predicted margin. Returns (failures [(margin, Case)], passes)."""
    rng = random.Random(seed)
    if votes:
        passes = votes.passes
        cands = list({c.prompt: c for c in behavior.cases(rng, pool)}.values())
        cands = sorted(cands, key=lambda c: -votes.predict(c))[: max(0, budget - passes)]
    else:
        passes, cands = 0, behavior.cases(rng, budget)
    m = margin(model, tok, cands).tolist()
    found = {c.prompt: (mi, c) for mi, c in zip(m, cands) if mi >= 0}
    return list(found.values()), passes + len(cands)


def match(model, tok, behavior: Behavior, cases: list[Case]):
    """Per failure, a matched non-failing reference: the single-slot substitution of the same token length with the
    lowest margin below zero, among those keeping the token sets if any does. Returns [(Case, slot, margin) | None]."""
    cands = []
    for k, case in enumerate(cases):
        b, T = case.slots["branch"], len(tok.encode(case.prompt))
        v = {s: x for s, x in case.slots.items() if s != "branch"}
        for s, values in behavior.branches[b].items():
            for x in values:
                if x != v[s] and (c := behavior.render(b, {**v, s: x})) and len(tok.encode(c.prompt)) == T:
                    cands.append((k, s, c))
    m = margin(model, tok, [c for _, _, c in cands]).tolist()
    out = []
    for k, case in enumerate(cases):
        mine = [(mi, s, c) for (j, s, c), mi in zip(cands, m) if j == k and mi < 0]
        same = [r for r in mine if (r[2].expected, r[2].failure) == (case.expected, case.failure)]
        pick = min(same or mine, key=lambda r: r[0], default=None)
        out.append(pick and (pick[2], pick[1], pick[0]))
    return out


def trace(model, tok, fails: list[Case], refs: list[Case]):
    """Direct effects at the last position of all 144 heads and 36,864 MLP units on each prompt's own direction (its
    best failure token minus its best expected token), failures against same-length references, both through the
    failure's final LayerNorm scale, and the cascade from the reference's states. Per pair, in input order: margins of
    failure and reference, the change of each unit's effect (n, 144 + 36,864), the failure's attention at its last
    position per layer (list of (H, T)), the units' settle rounds, the rounds to the fixed point, and the failure's
    best failure and expected tokens."""
    n, L = len(fails), model.L
    out = dict(m_fail=th.empty(n), m_ref=th.empty(n), delta=th.empty(n, L * model.H + L * 3072),
               settle=th.empty(n, L * model.H + L * 3072, dtype=th.long), rounds=th.empty(n, dtype=th.long), attn=[None] * n,
               tokens=[None] * n)
    for T in sorted({len(tok.encode(f.prompt)) for f in fails}):
        grp = [i for i, f in enumerate(fails) if len(tok.encode(f.prompt)) == T]
        xf = th.tensor([tok.encode(fails[i].prompt) for i in grp], device=DEV)
        xr = th.tensor([tok.encode(refs[i].prompt) for i in grp], device=DEV)
        lf, used_f, _, parts_f = model.forward(xf)
        lr, used_r, _, parts_r = model.forward(xr)
        units = []
        for logits, parts, cs in ((lf, parts_f, [fails[i] for i in grp]), (lr, parts_r, [refs[i] for i in grp])):
            fv, ft, ev, et = best(logits[:, -1], cs)
            heads, mlp = model.direct_effects(parts, model.wte[ft] - model.wte[et], parts_f["lnf"])
            units.append((fv - ev, th.cat([heads.flatten(1), mlp.flatten(1)], 1), ft, et))
        _, h, m, settled = cascade(model, xf, used_r, model.wte[units[0][2]] - model.wte[units[0][3]])
        settle = settle_depths(th.cat([h.flatten(2), m.flatten(2)], 2), TOL)
        for r, i in enumerate(grp):
            out["m_fail"][i], out["m_ref"][i] = units[0][0][r].item(), units[1][0][r].item()
            out["delta"][i] = (units[0][1][r] - units[1][1][r]).cpu()
            out["settle"][i], out["rounds"][i] = settle[r].cpu(), settled[r].item()
            out["attn"][i] = [u["attn"][r, :, -1].cpu() for u in used_f[:L]]
            out["tokens"][i] = (units[0][2][r].item(), units[0][3][r].item())
    return out
