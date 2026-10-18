"""Should the finder start from the designed probes or from uniform draws? Settled on the 259,200-prompt violence tables
before the frozen family is scored (plan.md): the finder (Adaptive with Anova) from the probes, the same from uniform
draws, and the MLP control (llm.adaptive.generic), which starts from uniform draws.

Estimation in expectation at 2,048 passes, top 1e-2 and 1e-3 of the family, 16 seeds, with the advantage of each half
of the seeds to show the spread; search at 512 and 2,048 passes, distinct failures at the top 1e-2, 1e-3 and 1e-4,
4 seeds. Seeds differ from experiments/llm_finder.py's.

python -m experiments.llm_finder_settle gpt2 > results/experiments/llm_finder_settle.txt
python -m experiments.llm_finder_settle 2B >> results/experiments/llm_finder_settle.txt

Finding: research/findings/llm-finder.md
"""
import sys

import torch as th

from llm.adaptive import Adaptive, Anova, generic, probes
from llm.baselines import Radix, family_table
from llm.behaviors import violence
from llm.gpt2 import DEV

name = sys.argv[1] if len(sys.argv) > 1 else "gpt2"
if name == "gpt2":
    from llm.gpt2 import Tokenizer
    tok = Tokenizer()
else:
    from llm.qwen35 import tokenizer
    tok = tokenizer(name)
beh = violence(tok)
t = family_table(name, beh)[1].to(DEV)
N = len(t)
warm = [Radix(beh).index(c.slots) for c in probes(beh)]
variants = {"finder from probes": Adaptive(beh, warm=warm, model=Anova(beh)), "finder from uniform draws": Adaptive(beh, model=Anova(beh)),
            "MLP control": generic(beh)}
oracle = lambda i: t[i]  # noqa: E731
print(f"\n=== {name}: violence, {N:,} prompts ===")

B = 2048
print(f"estimation at {B} passes, advantage over sampling in expectation, 16 seeds (halves of 8):")
for q in (1e-2, 1e-3):
    c = t.topk(round(q * N)).values[-1].item()
    fail = t >= c
    p = fail.double().mean().item()
    samp = (1 - p) / (p * B)
    out = []
    for label, ad in variants.items():
        m = [ad.estimate(oracle, B, c, th.Generator(DEV).manual_seed(5000 + s), fail)[1] / p ** 2 for s in range(16)]
        half = [samp / (sum(x) / len(x)) for x in (m[:8], m[8:])]
        out.append(f"{label} {samp / (sum(m) / len(m)):.3g} ({half[0]:.3g}, {half[1]:.3g})")
    print(f"  top {q:g}: " + "; ".join(out), flush=True)

tops = (1e-2, 1e-3, 1e-4)
levels = [t.topk(round(q * N)).values[-1].item() for q in tops]
for S in (512, 2048):
    print(f"search at {S} passes, distinct failures found, mean of 4 seeds:")
    rows = {k: [ad.search(oracle, S, levels, th.Generator(DEV).manual_seed(100 + s)) for s in range(4)] for k, ad in variants.items()}
    for j, q in enumerate(tops):
        print(f"  top {q:g} ({round(q * N)} prompts): " + "; ".join(f"{k} {sum(r[j] for r in v) / 4 * S:.1f}" for k, v in rows.items()), flush=True)
