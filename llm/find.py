"""The failure finder: margins of cases, slot votes in neutral frames, search, and the trace of a failure (plan.md).

A forward pass is one prompt run. `margin` batches prompts sorted by token length and right-padded within a batch:
GPT-2 is causal, so a prompt's last position sees none of its padding; results come back in the cases' order.
Guided search ranks proposals by their summed slot votes alone, never by running them, and the votes' passes count.
"""
import random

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


def margin(model, tok, cases: list[Case]) -> th.Tensor:
    """Best failure-set logit minus best expected-set logit at each case's last position (n,), on the CPU."""
    ids = [tok.encode(c.prompt) for c in cases]
    order = sorted(range(len(cases)), key=lambda i: len(ids[i]))
    out = th.empty(len(cases))
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and (end + 1 - start) * len(ids[order[end]]) <= TOKENS:
            end += 1
        chunk = order[start:end]
        lens = [len(ids[i]) for i in chunk]
        x = th.tensor([ids[i] + [0] * (lens[-1] - len(ids[i])) for i in chunk], device=DEV)
        last = model.forward(x)[0][th.arange(len(chunk), device=DEV), th.tensor(lens, device=DEV) - 1]
        f, _, e, _ = best(last, [cases[i] for i in chunk])
        out[chunk] = (f - e).cpu()
        start = end
    return out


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


def search(model, tok, behavior: Behavior, budget: int, guided: bool, seed: int = 0, pool: int = 1 << 16):
    """Spend `budget` passes looking for failures: random draws from the family, or the votes and then the distinct
    proposals of a random pool ranked by predicted margin. Returns (failures [(margin, Case)], passes)."""
    rng = random.Random(seed)
    if guided:
        m0, votes, passes = slot_votes(model, tok, behavior)
        cands = list({c.prompt: c for c in behavior.cases(rng, pool)}.values())
        cands = sorted(cands, key=lambda c: -predicted(m0, votes, c))[: max(0, budget - passes)]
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
