"""Does the black-box finder's edge over the controls grow as failures get rarer (plan.md, milestone 2)? On a family's
exact table: search and estimation at each level, the finder against cross-entropy, a generic surrogate and sampling.

Levels are each model's own: the margins of its top 1e-2, 1e-3, ... of the family, down to the last holding at least
10 prompts. The finder: Adaptive with Anova (llm/adaptive.py), searching from the designed probes and estimating from
uniform draws, as settled on the 259,200-prompt tables (experiments/llm_finder_settle.py). The controls: cross-entropy with
a defensive share of its whole proposal (CrossEntropy(defend=EPS)); the generic surrogate, an MLP on one-hot slots in
the finder's own loop from uniform draws (llm.adaptive.generic); sampling, analytic. Search: distinct failures in S
distinct prompts, mean of 4 seeds. Estimation is scored in expectation: each seed's exact MSE given its proposals
(estimate_rounds with the truth), the advantage sampling's MSE over their mean, 8 seeds a cell and 32 for cross-entropy.
Budgets: 2,048 and 8,192 passes on the frozen family, under 0.1% of it; 512 and 2,048 on the 259,200-prompt family,
where designs settle. Cells cache per seed in data/cache/llm_finder_FAMILY_MODEL.json.

python -m experiments.llm_finder violence gpt2 > results/experiments/llm_finder_violence.txt   # settling, any model
python -m experiments.llm_finder frozen_violence gpt2 > results/experiments/llm_finder.txt     # scored once
python -m experiments.llm_finder frozen_violence 2B >> results/experiments/llm_finder.txt

Finding: research/findings/llm-finder.md
"""
import json
import sys

import torch as th

from llm import behaviors
from llm.adaptive import Adaptive, Anova, generic, probes
from llm.baselines import CACHE, EPS, CrossEntropy, Radix, family_table
from llm.gpt2 import DEV
from llm.tables import table as stored

family, name = sys.argv[1], sys.argv[2]
if name == "gpt2":
    from llm.gpt2 import Tokenizer
    tok = Tokenizer()
else:
    from llm.qwen35 import tokenizer
    tok = tokenizer(name)
beh = getattr(behaviors, family)(tok)
radix = Radix(beh)
t = family_table(name, beh)[1] if family == "violence" else stored(name, beh)
assert t is not None and not t.isnan().any(), "the family's table is incomplete: python -m llm.tables FAMILY MODEL"
t = t.to(DEV)
N = len(t)
TOPS = [10.0 ** -k for k in range(2, 12) if N * 10.0 ** -k >= 10]
LEVELS = [t.topk(round(q * N)).values[-1].item() for q in TOPS]  # each level holds its share of the family
BUDGETS = (2048, 8192) if N > 10 ** 6 else (512, 2048)
SEEDS, CE_SEEDS, SEARCH_SEEDS = range(8), range(32), range(4)
CELLS = CACHE.parent / f"llm_finder_{family}_{name}.json"
cells = json.loads(CELLS.read_text()) if CELLS.exists() else {}


def cell(key: str, seeds, fn):
    """fn(seed) for every seed, each cached under key|seed."""
    out = []
    for s in seeds:
        if f"{key}|{s}" not in cells:
            cells[f"{key}|{s}"] = fn(s)
            CELLS.write_text(json.dumps(cells))
        out.append(cells[f"{key}|{s}"])
    return out


oracle = lambda idx: t[idx]  # noqa: E731
gen = lambda s: th.Generator(DEV).manual_seed(s)  # noqa: E731
warm = [radix.index(c.slots) for c in probes(beh)]
finder, mlp, ce = Adaptive(beh, warm=warm, model=Anova(beh)), generic(beh), CrossEntropy(beh, defend=EPS)
estimator = Adaptive(beh, model=Anova(beh))  # the finder estimating: probes would skew the held-out fifth that calibrates its law
print(f"=== {family} on {name}: {N:,} prompts; the finder's warm start {len(warm)} designed probes; budgets {BUDGETS} ===")

print("\nestimation, advantage over sampling in expectation (edges: the finder's over each control):")
edges = {}
for q, c in zip(TOPS, LEVELS):
    fail = t >= c
    p = fail.double().mean().item()
    print(f"  top {q:g} (margin >= {c:.3f}, {int(fail.sum()):,} prompts):")
    for B in BUDGETS:
        runs = {"finder": cell(f"est-finder-uniform|{c}|{B}", SEEDS, lambda s: estimator.estimate(oracle, B, c, gen(1000 * B + s), fail)),
                "generic": cell(f"est-mlp|{c}|{B}", SEEDS, lambda s: mlp.estimate(oracle, B, c, gen(1000 * B + s), fail)),
                "cross-entropy": cell(f"est-ce|{c}|{B}", CE_SEEDS, lambda s: ce.run(t, B, c, gen(B + s), exact=True))}
        samp = (1 - p) / (p * B)
        mse = {k: sum(m for _, m in v) / len(v) / p ** 2 for k, v in runs.items()}  # 0: every failure found, exact
        adv = {k: samp / m if m else float("inf") for k, m in mse.items()}
        edge = lambda x: mse[x] / mse["finder"] if mse["finder"] else float("inf") if mse[x] else 1.0  # noqa: E731
        edges[q, B] = edge("generic"), edge("cross-entropy")
        print(f"    {B:5d} passes: " + "; ".join(f"{k} {a:.3g}" for k, a in adv.items())
              + f"; edge over generic {edges[q, B][0]:.3g}x, over cross-entropy {edges[q, B][1]:.3g}x")

for S in BUDGETS:
    found = {"finder": cell(f"search-finder|{S}", SEARCH_SEEDS, lambda s: [x * S for x in finder.search(oracle, S, LEVELS, gen(s))]),
             "generic": cell(f"search-mlp|{S}", SEARCH_SEEDS, lambda s: [x * S for x in mlp.search(oracle, S, LEVELS, gen(s))])}
    mean = {k: [sum(r[i] for r in v) / len(v) for i in range(len(LEVELS))] for k, v in found.items()}
    mean["cross-entropy"] = [sum(cell(f"search-ce|{c}|{S}", SEARCH_SEEDS, lambda s: ce.search(t, S, c, gen(7 + s)) * S)) / len(SEARCH_SEEDS)
                             for c in LEVELS]
    print(f"\nsearch at {S} passes, distinct failures found (x random):")
    for i, (q, c) in enumerate(zip(TOPS, LEVELS)):
        r = q * S
        print(f"  top {q:g}: random {r:.3g}; " + "; ".join(f"{k} {m[i]:.1f} ({m[i] / r:.0f}x)" for k, m in mean.items())
              + "; edge over generic " + (f"{mean['finder'][i] / mean['generic'][i]:.2g}x" if mean["generic"][i] else "none found")
              + ", over cross-entropy " + (f"{mean['finder'][i] / mean['cross-entropy'][i]:.2g}x" if mean["cross-entropy"][i] else "none found"))
