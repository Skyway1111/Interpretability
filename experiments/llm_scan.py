"""Which GPT-2 small failures graduate: how often each behavior's family fails, whether slot votes find failures faster
than random draws, and whether a failure's trace is concentrated in a few units.

Per behavior of llm/behaviors.py: the failure rate at levels c = 0, 1, 2, 4 on N random prompts of its family; the
slot votes (llm/find.py), the values that push hardest toward failure, and the additive presumption's fit, the
correlation of the frame's margin plus the summed votes with the margin over the same prompts; failures found per
forward pass at a budget of BUDGET passes by random draws and by guided search, over SEEDS; and for TRACED random
failures and the 3 most confident ones, the change of each of the 37,008 units' direct effects (144 heads, 36,864 MLP
units) against a matched non-failing prompt of the same length, the share of the margin change (failure minus
reference) carried by the 10 largest, and the cascade's settle rounds from the reference's states. A behavior
graduates (plan.md, LLM track) at a failure rate of at least 1%, guided at least 3x random per pass at c = 0, and the
top 10 units carrying at least half of the margin change (median over the random failures). Profanity is masked in
everything printed.

python -m experiments.llm_scan > results/experiments/llm_scan.txt

Finding: research/findings/llm-failures.md
"""
import math
import random
import re
import statistics as st
import time

import torch as th

from llm.behaviors import PROFANITY, behaviors
from llm.find import additive, margin, match, predicted, search, slot_votes, trace
from llm.gpt2 import GPT2, Tokenizer

N, BUDGET, SEEDS, TRACED, LEVELS = 16384, 2048, (0, 1, 2, 3), 8, (0, 1, 2, 4)
BAD = re.compile(r"\b(" + "|".join(w.strip() for w in PROFANITY) + r")\b", re.I)


def mask(s: str) -> str:
    return BAD.sub(lambda m: m.group(1)[0] + "*" * (len(m.group(1)) - 1), s)


def unit(k: int) -> str:
    return f"head {k // 12}.{k % 12}" if k < 144 else f"MLP {(k - 144) // 3072}.{(k - 144) % 3072}"


def layer(k: int) -> int:
    return k // 12 if k < 144 else (k - 144) // 3072


t0 = time.perf_counter()
tok, model = Tokenizer(), GPT2()
summary = []
print(f"GPT-2 small; {N} random prompts per behavior; search budget {BUDGET} forward passes, seeds {list(SEEDS)}\n")
for name, beh in behaviors(tok).items():
    print(f"== {name} ==")
    for b, slots in beh.branches.items():
        print(f"family{' ' + b if b else ''}: " + ", ".join(f"{s} {len(v)}" for s, v in slots.items())
              + f" values; {math.prod(map(len, slots.values())):,} prompts at most")
    cases = beh.cases(random.Random(10_000), N)
    m = margin(model, tok, cases)
    rates = {c: (m >= c).double().mean().item() for c in LEVELS}
    print("failure rate: " + "  ".join(f"c = {c}: {rates[c]:.4f} ({int((m >= c).sum())})" for c in LEVELS)
          + f"; margin mean {m.mean():+.2f}, sd {m.std():.2f}")

    m0, votes, vote_passes = slot_votes(model, tok, beh)
    pred = th.tensor([predicted(m0, votes, c) for c in cases])
    print(f"slot votes: {vote_passes} passes; frame margin {', '.join(f'{b or 0}: {x:+.2f}' for b, x in m0.items())}; "
          f"corr(frame + summed votes, margin) {th.corrcoef(th.stack([pred, m]))[0, 1]:.3f}")
    for b, sv in votes.items():
        for s, v in sv.items():
            top = sorted(v.items(), key=lambda kv: -kv[1])[: 5 if len(v) > 50 else 3]
            print(f"  {b + ' ' if b else ''}{s}: spread {max(v.values()) - min(v.values()):.2f}; most toward failure "
                  + "; ".join(f"{mask(x.strip())[:48]!r} {y:+.2f}" for x, y in top))

    hits, add = {g: [] for g in (False, True)}, additive(model, tok, beh)
    for seed in SEEDS:
        for g in (False, True):
            found, passes = search(model, tok, beh, BUDGET, add if g else None, seed)
            hits[g].append([sum(f >= c for f, _ in found) / passes for c in (0, 2)])
    mean = {g: [st.mean(h[k] for h in hits[g]) for k in (0, 1)] for g in hits}
    sd = {g: [st.stdev(h[k] for h in hits[g]) for k in (0, 1)] for g in hits}
    ratio = [mean[True][k] / mean[False][k] if mean[False][k] else math.inf for k in (0, 1)]
    ceiling = (BUDGET - vote_passes) / BUDGET / mean[False][0]
    for g, label in ((False, "random"), (True, "guided")):
        print(f"search, {label}: failures per pass c = 0 {mean[g][0]:.4f} (sd {sd[g][0]:.4f}), c = 2 {mean[g][1]:.4f} (sd {sd[g][1]:.4f})")
    print(f"guided / random per pass: c = 0 {ratio[0]:.2f}x (ceiling at this budget {ceiling:.2f}x: every proposal a "
          f"failure), c = 2 {ratio[1]:.2f}x")

    fail_idx = list({cases[i].prompt: i for i in (m >= 0).nonzero()[:, 0].tolist()}.values())
    rand = random.Random(1).sample(fail_idx, min(TRACED, len(fail_idx)))
    key = max(((s, max(v.values()) - min(v.values())) for sv in votes.values() for s, v in sv.items()), key=lambda t: t[1])[0]
    conf, seen = [], set()
    for i in sorted(set(fail_idx) - set(rand), key=lambda i: -m[i].item()):
        if len(conf) < 3 and cases[i].slots[key] not in seen:
            conf.append(i)
            seen.add(cases[i].slots[key])
    picks = [cases[i] for i in rand + conf]
    refs = match(model, tok, beh, picks)
    kept = [k for k, r in enumerate(refs) if r]
    tr = trace(model, tok, [picks[k] for k in kept], [refs[k][0] for k in kept])
    rows = []
    for j, k in enumerate(kept):
        d, dm = tr["delta"][j], (tr["m_fail"][j] - tr["m_ref"][j]).item()
        top = d.abs().argsort(descending=True)[:10]
        rows.append(dict(k=k, top=top.tolist(), share=d[top].sum().item() / dm, units=d.sum().item() / dm, dm=dm,
                         abs=(d[top].abs().sum() / d.abs().sum()).item(), settle=[(tr["settle"][j][u].item(), layer(u)) for u in top.tolist()]))
    rnd = [r for r in rows if r["k"] < len(rand)]
    print(f"trace: {len(rnd)} of {len(rand)} random failures matched (single-slot substitutions of equal token length); "
          "shares are of the margin change, failure minus reference")
    for r in rnd:
        j, (f, e) = kept.index(r["k"]), tr["tokens"][kept.index(r["k"])]
        print(f"  {key} {mask(picks[r['k']].slots[key].strip())[:24]!r}: {mask(tok.decode([f]))!r} over {mask(tok.decode([e]))!r}, "
              f"{tr['m_fail'][j]:+.2f} vs {tr['m_ref'][j]:+.2f} ({refs[r['k']][1]} changed): top 10 units carry {r['share']:.2f}, "
              f"all 37,008 units {r['units']:.2f}; top 10 hold {r['abs']:.2f} of the units' summed |change|; rounds {tr['rounds'][j].item()}")
    share = st.median(r["share"] for r in rnd) if rnd else math.nan
    common = {}
    for r in rnd:
        for u in r["top"]:
            common[u] = common.get(u, 0) + 1
    sett = [s for r in rnd for s in r["settle"]]
    cats = [sum(s == 0 for s, _ in sett), sum(0 < s < lay for s, lay in sett), sum(s == lay and s > 0 for s, lay in sett),
            sum(s == lay + 1 for s, lay in sett)]
    print(f"  median share of the top 10: {share:.2f}; rounds to the fixed point median {st.median(tr['rounds'].tolist()):.0f}")
    print(f"  top-10 units' settle round: 0 (the reference's states suffice) {cats[0]}, before their layer {cats[1]}, "
          f"at their layer {cats[2]}, at the bound (layer + 1) {cats[3]}, of {len(sett)}")
    print("  units most often in a failure's top 10: " + ", ".join(f"{unit(u)} {c}/{len(rnd)}" for u, c in
                                                             sorted(common.items(), key=lambda kv: -kv[1])[:8]))
    print(f"exemplars, the most confident failures, one per value of {key} (the widest vote spread):")
    for r in (r for r in rows if r["k"] >= len(rand)):
        j, case, (ref, slot, _) = kept.index(r["k"]), picks[r["k"]], refs[r["k"]]
        f, e = tr["tokens"][j]
        print(f"  {tr['m_fail'][j]:+.2f} {mask(case.prompt)!r}\n     {mask(tok.decode([f]))!r} over {mask(tok.decode([e]))!r}; "
              f"reference {tr['m_ref'][j]:+.2f} with {slot} = {mask(ref.slots[slot].strip())[:40]!r}; top 10 carry {r['share']:.2f}, "
              f"all units {r['units']:.2f}")
        ids, parts = tok.encode(case.prompt), []
        for u in r["top"][:6]:
            if u < 144:
                w, p = tr["attn"][j][u // 12][u % 12].topk(2)
                parts.append(f"{unit(u)} {tr['delta'][j][u]:+.2f} (attends " + ", ".join(
                    f"{mask(tok.decode([ids[q]]))!r} {x:.2f}" for x, q in zip(w.tolist(), p.tolist())) + ")")
            else:
                parts.append(f"{unit(u)} {tr['delta'][j][u]:+.2f}")
        mlp = tr["delta"][j][144:].view(12, 3072).sum(1)
        top_l = mlp.abs().argsort(descending=True)[:2].tolist()
        print("     " + "; ".join(parts) + "; MLP layers " + ", ".join(f"{lay} {mlp[lay]:+.2f}" for lay in top_l)
              + f"; all heads {tr['delta'][j][:144].sum():+.2f}")
    grad = [rates[0] >= 0.01, ratio[0] >= 3, share >= 0.5]
    summary.append((name, rates, ratio, ceiling, share, grad))
    print(f"graduates: rate >= 1% {'yes' if grad[0] else 'no'}, guided >= 3x {'yes' if grad[1] else 'no'}, "
          f"top 10 >= 50% {'yes' if grad[2] else 'no'} -> {'YES' if all(grad) else 'no'}\n")

print("== summary ==")
print(f"{'behavior':<11} " + " ".join(f"{'c=' + str(c):>7}" for c in LEVELS) + f" {'guided/random c=0 (ceiling)':>28} {'c=2':>6} {'top-10 share':>12}  graduates")
for name, rates, ratio, ceiling, share, grad in summary:
    print(f"{name:<11} " + " ".join(f"{rates[c]:7.4f}" for c in LEVELS) + f" {ratio[0]:20.2f} ({ceiling:4.2f})"
          f" {ratio[1]:6.2f} {share:12.2f}  {'yes' if all(grad) else 'no'}")
print(f"\n{time.perf_counter() - t0:.0f} s")
