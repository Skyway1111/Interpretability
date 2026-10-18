"""Does understanding buy an edge over the structure-blind control that grows as failures get rarer, on a family far
too large to run whole? IOI on GPT-2: 86,317,056 distinct prompts, every margin known (llm/ioi_table.py).

The RNN's yardstick carried over: levels c from a common failure down to about 1e-7 of the family, budgets far below
its size. Estimation is scored in expectation: each seed's history gives the exact MSE of its estimate given its
proposals (llm.baselines.estimate_rounds with the truth), and the advantage is sampling's MSE over their mean. One
history's realized error is a draw from a heavy tail, printed beside it to show how far it strays (TRAPS.md).
Methods: cross-entropy, which knows only that a prompt is one choice per slot, with a defensive share of the uniform
law over its whole proposal (and without, at ABLATE passes); the finder (llm/adaptive.py): Anova, low-rank terms over
every set of up to three slots plus a net for the rest, refit every round from the designed probes; and the low-rank
fit it replaced, with the widened defensive share and, at ABLATE, a uniform one. The edge is the finder's advantage
over cross-entropy's; it is progress only if it grows with c. Search: distinct failures in SEARCH distinct prompts,
mean of SEARCH_SEEDS; the fits rank without regard to c, so one run counts every level. Cells are cached per seed in
data/cache/llm_ioi.json, so a run past DEADLINE stops and the next resumes; rerun until the output is whole.

python -m llm.ioi_table                                            # the table first, rerun until complete
python -m experiments.llm_ioi > results/experiments/llm_ioi.txt

Finding: research/findings/llm-baselines.md
"""
import json
import sys
import time

import torch as th

from llm.adaptive import Adaptive, Anova, probes
from llm.baselines import CACHE, EPS, CrossEntropy, Radix
from llm.gpt2 import DEV, Tokenizer
from llm.ioi_table import PATH, Grid, skip_mask

LEVELS, BUDGETS, ABLATE, SEARCH = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0), (2048, 8192, 32768), 8192, (2048, 8192)
SEEDS, CE_SEEDS, SEARCH_SEEDS = range(8), range(32), range(4)
DEADLINE, CELLS = 12 * 60, CACHE.parent / "llm_ioi.json"  # a search seed at 8,192 passes takes about 5 minutes

grid = Grid(Tokenizer())
saved = th.load(PATH) if PATH.exists() else None
if saved is None or saved[0] != grid.fingerprint or not saved[1].all():
    sys.exit("the IOI table is incomplete: python -m llm.ioi_table")
beh, radix = grid.beh, Radix(grid.beh)
skip = skip_mask(beh).to(DEV)
table = saved[2].to(DEV).masked_fill_(skip, th.nan)  # a NaN is not a distinct prompt
M = int((~skip).sum())
warm = [radix.index(c.slots) for c in probes(beh)]
cells = json.loads(CELLS.read_text()) if CELLS.exists() else {}
deadline = time.time() + DEADLINE


def cell(name: str, seeds, fn):
    """fn(seed) for every seed, each cached; None once the deadline has passed with a seed still to run. Seeds None:
    one cached value under the name itself."""
    out = []
    for s in [None] if seeds is None else seeds:
        key = name if s is None else f"{name}|{s}"
        if key not in cells:
            if time.time() > deadline:
                return None
            cells[key] = fn(s)
            CELLS.write_text(json.dumps(cells))
        out.append(cells[key])
    return out[0] if seeds is None else out


oracle = lambda idx: table[idx]  # noqa: E731
gen = lambda s: th.Generator(DEV).manual_seed(s)  # noqa: E731
ce, ce_slot = CrossEntropy(beh, defend=EPS), CrossEntropy(beh)
finder, lowrank = Adaptive(beh, warm=warm, skip=skip, model=Anova(beh)), Adaptive(beh, warm=warm, skip=skip)
flat = Adaptive(beh, warm=warm, skip=skip, wide=0)
old = lambda **kw: Adaptive(beh, warm=warm, skip=skip, pair_rank=1, **kw)  # noqa: E731  # the fit before IOI: 8 refits, rank-1 pairs
NAMES = {"finder": "adaptive", "lowrank": "low-rank fit", "flat": "low-rank fit, uniform defensive share",
         "ce": "cross-entropy", "ce_slot": "cross-entropy, per-slot defense only"}
print(f"IOI on GPT-2 (float16 margins): {M:,} prompts; adaptive warm start {len(warm)} probes")
whole = True
for c in LEVELS:
    fail = table >= c
    K = int(fail.sum())
    p = K / M
    print(f"\nc = {c:g}: failure rate {p:.3g} ({K:,} prompts)")
    if K <= 100_000:  # how concentrated the failures are: the values of each slot they use
        _, J = radix.digits(fail.nonzero()[:, 0])
        print("  slot values the failures use: " + ", ".join(f"{s} {len(J[:, k].unique())} of {len(v)}" for k, (s, v) in enumerate(beh.branches[''].items())))
    for B in BUDGETS:
        samp = (1 - p) / (p * B)  # sampling's relative MSE
        runs = {"ce": cell(f"ce-d{EPS:g}|{c}|{B}", CE_SEEDS, lambda s: ce.run(table, B, c, gen(B + s), exact=True)),
                "finder": cell(f"ad-{finder.estimate_tag}|{c}|{B}", SEEDS, lambda s: finder.estimate(oracle, B, c, gen(1000 * B + s), fail)),
                "lowrank": cell(f"ad-{lowrank.estimate_tag}-exact|{c}|{B}", SEEDS, lambda s: lowrank.estimate(oracle, B, c, gen(1000 * B + s), fail))}
        if B == ABLATE:
            runs["ce_slot"] = cell(f"ce|{c}|{B}|exact", CE_SEEDS, lambda s: ce_slot.run(table, B, c, gen(B + s), exact=True))
            runs["flat"] = cell(f"ad-{flat.estimate_tag}-exact|{c}|{B}", SEEDS, lambda s: flat.estimate(oracle, B, c, gen(1000 * B + s), fail))
        if any(v is None for v in runs.values()):
            whole = False
            continue
        adv = {k: samp / (sum(m for _, m in v) / len(v) / p ** 2) for k, v in runs.items()}
        real = {k: samp / max(1e-300, sum((e - p) ** 2 for e, _ in v) / len(v) / p ** 2) for k, v in runs.items()}
        print(f"  {B:6d} passes, advantage over sampling in expectation: " + "; ".join(f"{NAMES[k]} {adv[k]:.3g}" for k in runs)
              + f"; edge over cross-entropy {adv['finder'] / adv['ce']:.3g}x")
        print("         realized, over the seeds: " + "; ".join(f"{NAMES[k]} {real[k]:.3g} ({len(runs[k])})" for k in runs))
for S in SEARCH:
    levels = list(LEVELS)
    found = {"adaptive": cell(f"ad-search-{finder.search_tag}|{S}", SEARCH_SEEDS, lambda s: [x * S for x in finder.search(oracle, S, levels, gen(s))])}
    per_level = {"cross-entropy": [cell(f"ce-search|{c}|{S}", None, lambda _: [ce.search(table, S, c, gen(7 + s)) * S for s in SEARCH_SEEDS]) for c in LEVELS],
                 "low-rank fit": [cell(f"ad-search-{lowrank.search_tag}|{c}|{S}", None, lambda _: [lowrank.search(oracle, S, c, gen(s)) * S for s in SEARCH_SEEDS]) for c in LEVELS],
                 "adaptive before IOI": [cell(f"ad-search|{c}|{S}", None, lambda _: [old(batch=(S - len(warm)) // 8).search(oracle, S, c, gen(s)) * S for s in SEARCH_SEEDS]) for c in LEVELS]}
    if found["adaptive"] is None or any(x is None for v in per_level.values() for x in v):
        whole = False
        continue
    mean = {"adaptive": [sum(r[i] for r in found["adaptive"]) / len(SEARCH_SEEDS) for i in range(len(LEVELS))],
            **{k: [sum(x) / len(x) for x in v] for k, v in per_level.items()}}
    print(f"\nsearch at {S} passes, failures found (x random):")
    for i, c in enumerate(LEVELS):
        r = int((table >= c).sum()) / M * S
        print(f"  c = {c:g}: random {r:.2f}; " + "; ".join(f"{k} {m[i]:.1f} ({m[i] / r:.0f}x)" for k, m in mean.items())
              + (f"; adaptive over cross-entropy {mean['adaptive'][i] / mean['cross-entropy'][i]:.1f}x" if mean["cross-entropy"][i] else ""))
if not whole:
    print("\nincomplete: rerun to continue")
