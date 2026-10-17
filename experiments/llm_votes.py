"""Does reading the votes inside each scene fix the additive presumption's miss, and at what cost in forward passes?

The stereotype slice (llm_site) showed the neutral-frame votes rank prompts well but miss an interaction: a long story
between the name and the pronoun doubles the job's pull, so on men's names the votes predict almost no failures. Three
predictors of llm/find.py, each charged its own passes: additive (votes in one neutral frame), scene_gain (those votes
rescaled per scene from a base and two extreme probes per content slot; also 4 and 8 probes), scene_lowrank (a few
anchor scenes read in full give each slot's top value directions; every other scene fits its coefficients from 2 x rank
probes; rank 1, 2, 3), and scene_votes (every content value voted in every scene, the ceiling of scene-wise reading). Per behavior, on the same N random prompts as llm_scan: the
correlation with GPT-2's margin, how well each ranks failures (AUC at c = 0 and c = 2), stereotype's failure recall
per name gender, and failures found per pass at llm_scan's budget against random draws.

python -m experiments.llm_votes > results/experiments/llm_votes.txt

Finding: research/findings/llm-votes.md
"""
import random
import statistics as st

import torch as th

from llm.behaviors import behaviors
from llm.find import additive, margin, scene_gain, scene_list, scene_lowrank, scene_votes, search
from llm.gpt2 import GPT2, Tokenizer

N, BUDGET, SEEDS = 16384, 2048, (0, 1, 2, 3)


def auc(score: th.Tensor, label: th.Tensor) -> float:
    """Chance a random failure outranks a random non-failure (Mann-Whitney), nan without both."""
    pos, n = int(label.sum()), len(label)
    if pos in (0, n):
        return float("nan")
    rank = th.empty(n)
    rank[score.argsort()] = th.arange(1, n + 1, dtype=th.float)
    return ((rank[label].sum() - pos * (pos + 1) / 2) / (pos * (n - pos))).item()


def spectrum(beh, b: str, s: str):
    """Share of variance in the top 1, 2, 3, 5 components of the scene x value table of slot s's votes (each scene's
    row centered), or None when a value clashes with the frame."""
    rows = []
    for sc in scene_list(beh, b):
        frame = {**beh.frame(b), **sc}
        cs = [beh.render(b, {**frame, s: v}) for v in beh.branches[b][s]]
        if None in cs:
            return None
        rows.append(margin(model, tok, cs))
    D = th.stack(rows)
    sv = th.linalg.svdvals(D - D.mean(1, keepdim=True))
    e = (sv**2).cumsum(0) / (sv**2).sum()
    return [e[k].item() for k in (0, 1, 2, 4)], tuple(D.shape)


tok, model = Tokenizer(), GPT2()
print(f"GPT-2 small; {N} random prompts per behavior (llm_scan's sample); search budget {BUDGET} passes, seeds {list(SEEDS)}")
print("\nrank of the scene x value vote tables: share of variance in the top 1 / 2 / 3 / 5 components")
for name, beh in behaviors(tok).items():
    for b, slots in beh.branches.items():
        for s in (s for s in slots if s not in beh.scene and len(slots[s]) >= 8):
            r = spectrum(beh, b, s)
            print(f"  {name} {b + ' ' if b else ''}{s}: " + (f"{r[1]} " + " / ".join(f"{v:.3f}" for v in r[0]) if r else "a value clashes with the frame"))
for name, beh in behaviors(tok).items():
    cases = beh.cases(random.Random(10_000), N)
    m = margin(model, tok, cases)
    print(f"\n== {name} == scene slots {beh.scene}; failure rate c = 0 {(m >= 0).double().mean():.4f}, c = 2 {(m >= 2).double().mean():.4f}")
    rand = [[sum(f >= c for f, _ in found) / passes for c in (0, 2)]
            for found, passes in (search(model, tok, beh, BUDGET, None, s) for s in SEEDS)]
    r0, r2 = (st.mean(r[k] for r in rand) for k in (0, 1))
    print(f"  random search: failures per pass c = 0 {r0:.4f}, c = 2 {r2:.4f}")
    for label, make in (("additive", additive), ("scene_gain", scene_gain), ("gain, 4", lambda *a: scene_gain(*a, probes=4)),
                        ("gain, 8", lambda *a: scene_gain(*a, probes=8)), ("lowrank, 1", lambda *a: scene_lowrank(*a, rank=1)),
                        ("lowrank, 2", lambda *a: scene_lowrank(*a, rank=2)), ("lowrank, 3", lambda *a: scene_lowrank(*a, rank=3, anchors=4)),
                        ("scene_votes", scene_votes)):
        v = make(model, tok, beh)
        pred = th.tensor([v.predict(c) for c in cases])
        corr = th.corrcoef(th.stack([pred, m]))[0, 1].item()
        line = (f"  {label:11s} {v.passes:6d} passes; corr {corr:.3f}; AUC c = 0 {auc(pred, m >= 0):.3f}, "
                f"c = 2 {auc(pred, m >= 2):.3f}")
        if v.passes < BUDGET:
            got = [[sum(f >= c for f, _ in found) / passes for c in (0, 2)]
                   for found, passes in (search(model, tok, beh, BUDGET, v, s) for s in SEEDS)]
            g0, g2 = (st.mean(r[k] for r in got) for k in (0, 1))
            line += f"; guided per pass c = 0 {g0:.4f} ({g0 / r0:.2f}x random), c = 2 {g2:.4f} ({g2 / r2 if r2 else float('inf'):.2f}x)"
        else:
            line += "; over the search budget"
        print(line)
        if name == "stereotype":
            for b in beh.branches:
                k = th.tensor([c.slots["branch"] == b for c in cases])
                f, p = m[k] >= 0, pred[k] >= 0
                print(f"      {b}-names: failure rate {f.double().mean():.3f}; predicted failing {p.double().mean():.3f}; "
                      f"recall {(f & p).sum() / max(1, f.sum()):.3f}, precision {(f & p).sum() / max(1, p.sum()):.3f}, "
                      f"sign agrees {(f == p).double().mean():.3f}")
