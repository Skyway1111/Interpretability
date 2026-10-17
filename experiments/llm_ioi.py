"""Does understanding buy an edge over the structure-blind control that grows as failures get rarer, on a family far
too large to run whole? IOI on GPT-2: 86,317,056 distinct prompts, every margin known (llm/ioi_table.py).

The RNN's yardstick carried over: levels c from a common failure down to about 1e-6 of the family, budgets far below
its size, and per level each method's advantage over sampling (sampling's mean squared error over the method's) over
SEEDS seeds: cross-entropy, which knows only that a prompt is one choice per slot, and the adaptive low-rank fit
(llm/adaptive.py), warm-started from the designed probes. The edge is the fit's advantage over cross-entropy's; it is
progress only if it grows with c. Search: distinct failures found in SEARCH distinct prompts. The fit as it stood before
IOI (8 refits, rank-1 pairs) runs beside its defaults at ABLATE passes and in search, and so does the fit with a
uniform defensive share in place of the widened law. Each cell is cached in
data/cache/llm_ioi.json, so a run past DEADLINE stops and the next resumes; rerun until the output is whole.

python -m llm.ioi_table                                            # the table first, rerun until complete
python -m experiments.llm_ioi > results/experiments/llm_ioi.txt

Finding: research/findings/llm-baselines.md
"""
import json
import math
import sys
import time

import torch as th

from llm.adaptive import Adaptive, probes
from llm.baselines import CACHE, CrossEntropy, Radix, rel_rmse
from llm.gpt2 import DEV, Tokenizer
from llm.ioi_table import PATH, Grid, skip_mask

LEVELS, BUDGETS, SEEDS, SEARCH, ABLATE = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0), (2048, 8192, 32768), range(32), (2048, 8192), 8192
DEADLINE, CELLS = 15 * 60, CACHE.parent / "llm_ioi.json"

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


def cell(name: str, fn):
    """A cached list of per-seed results; None once the deadline has passed."""
    if name not in cells:
        if time.time() > deadline:
            return None
        cells[name] = fn()
        CELLS.write_text(json.dumps(cells))
    return cells[name]


oracle = lambda idx: table[idx]  # noqa: E731
ce, ad, flat = CrossEntropy(beh), Adaptive(beh, warm=warm, skip=skip), Adaptive(beh, warm=warm, skip=skip, wide=0)
old = lambda **kw: Adaptive(beh, warm=warm, skip=skip, pair_rank=1, **kw)  # noqa: E731  # the fit before IOI: 8 refits, rank-1 pairs
print(f"IOI on GPT-2 (float16 margins): {M:,} prompts; adaptive warm start {len(warm)} probes")
whole = True
for c in LEVELS:
    K = int((table >= c).sum())
    if K == 0:
        print(f"\nc = {c:g}: no failures")
        continue
    p = K / M
    print(f"\nc = {c:g}: failure rate {p:.3g} ({K:,} prompts)")
    if K <= 100_000:  # how concentrated the failures are: the values of each slot they use
        _, J = radix.digits((table >= c).nonzero()[:, 0])
        print("  slot values the failures use: " + ", ".join(f"{s} {len(J[:, k].unique())} of {len(v)}" for k, (s, v) in enumerate(beh.branches[''].items())))
    for B in BUDGETS:
        samp = math.sqrt((1 - p) / (p * B))
        r = {"cross-entropy": cell(f"ce|{c}|{B}", lambda: [ce.run(table, B, c, th.Generator(DEV).manual_seed(B + s)) for s in SEEDS]),
             "adaptive": cell(f"ad-{ad.estimate_tag}|{c}|{B}", lambda: [ad.estimate(oracle, B, c, th.Generator(DEV).manual_seed(1000 * B + s)) for s in SEEDS])}
        if B == ABLATE:
            r["adaptive, uniform defensive share"] = cell(f"ad-{flat.estimate_tag}|{c}|{B}", lambda: [flat.estimate(oracle, B, c, th.Generator(DEV).manual_seed(1000 * B + s)) for s in SEEDS])
            r["adaptive before IOI"] = cell(f"ad|{c}|{B}", lambda: [old(rounds=8).estimate(oracle, B, c, th.Generator(DEV).manual_seed(1000 * B + s)) for s in SEEDS])
        if any(v is None for v in r.values()):
            whole = False
            continue
        rr = {k: rel_rmse(v, p) for k, v in r.items()}
        adv = {k: (samp / x) ** 2 if x else math.inf for k, x in rr.items()}
        near0 = {k for k, x in rr.items() if x >= 0.9}  # an estimate of about 0 scores near 1 (TRAPS.md): no signal
        print(f"  {B:6d} passes, relative RMSE (advantage over sampling): sampling {samp:.3f}; "
              + "; ".join(f"{k} {rr[k]:.3f} " + ("(estimate near 0)" if k in near0 else f"({adv[k]:.1f}x)") for k in rr)
              + ("" if near0 & {"adaptive", "cross-entropy"} else f"; edge over cross-entropy {adv['adaptive'] / adv['cross-entropy']:.1f}x"))
    for S in SEARCH:
        y = {"cross-entropy": cell(f"ce-search|{c}|{S}", lambda: [ce.search(table, S, c, th.Generator(DEV).manual_seed(7 + s)) * S for s in range(4)]),
             "adaptive": cell(f"ad-search-{ad.search_tag}|{c}|{S}", lambda: [ad.search(oracle, S, c, th.Generator(DEV).manual_seed(s)) * S for s in range(4)]),
             "adaptive before IOI": cell(f"ad-search|{c}|{S}", lambda: [old(batch=(S - len(warm)) // 8).search(oracle, S, c, th.Generator(DEV).manual_seed(s)) * S for s in range(4)])}
        if any(v is None for v in y.values()):
            whole = False
            continue
        print(f"  search at {S} passes, failures found (x random): random {p * S:.2f}; "
              + "; ".join(f"{k} {sum(v) / 4:.1f} ({sum(v) / 4 / (p * S):.0f}x)" for k, v in y.items()))
if not whole:
    print("\nincomplete: rerun to continue")
