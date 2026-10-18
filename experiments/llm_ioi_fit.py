"""How well does each model class rank IOI's failures on GPT-2 from random observations, and does it rank rarer
failures nearer the top? The low-rank fit (LowRank, rank-4 pairs), Anova's terms alone (every set of up to three
slots), its net alone, and both, each fit to the same uniform observations plus the designed probes: correlation with
the margin over all 86 million prompts, the share of real failures among the top K predicted (K the count at the
level), and the failures' mean rank. Drawing by 1/rank beats sampling by M / (ln M x mean rank), so a mean rank that
falls faster than the count is an estimate whose edge grows with rarity.

python -m experiments.llm_ioi_fit > results/experiments/llm_ioi_fit.txt

Finding: research/findings/llm-baselines.md
"""
import math

import torch as th

from llm.adaptive import Anova, LowRank, probes
from llm.baselines import Radix
from llm.gpt2 import DEV, Tokenizer
from llm.ioi_table import PATH, Grid, skip_mask

LEVELS, SIZES = (2.0, 3.0, 4.0, 5.0), (8192, 32768, 262144)
grid = Grid(Tokenizer())
beh, radix = grid.beh, Radix(grid.beh)
skip = skip_mask(beh).to(DEV)
table = th.load(PATH)[2].to(DEV).masked_fill_(skip, th.nan)
ok = ~skip
y = table[ok].float()
M = len(y)
warm = th.tensor([radix.index(c.slots) for c in probes(beh)], device=DEV)


def report(label, pred):
    pr = pred[ok]
    rank = th.empty(M, device=DEV)
    rank[pr.argsort(descending=True)] = th.arange(1, M + 1, device=DEV, dtype=th.float32)
    corr = th.corrcoef(th.stack([y, pr]))[0, 1].item()
    cols = []
    for c in LEVELS:
        f = y >= c
        K = int(f.sum())
        cols.append(f"c = {c:g}: top-K {(y[pr.topk(K).indices] >= c).float().mean():.3f}, mean rank {rank[f].mean():.3g} "
                    f"(1/rank {M / (math.log(M) * rank[f].mean().item()):.3g}x)")
    print(f"  {label}: corr {corr:.3f}; " + "; ".join(cols), flush=True)


g = th.Generator(DEV).manual_seed(0)
models = {"low-rank fit": lambda: LowRank(beh, pairs=True, pair_rank=4), "terms alone": lambda: Anova(beh, steps=0),
          "net alone": lambda: Anova(beh, order=0), "terms and net (the finder's)": lambda: Anova(beh)}
print(f"IOI on GPT-2, {M:,} prompts; failures at c = " + ", ".join(f"{c:g}: {int((y >= c).sum()):,}" for c in LEVELS))
for n in SIZES:
    keys = th.rand(radix.N, generator=g, device=DEV).masked_fill_(skip, -1)
    obs = th.cat([warm, keys.topk(n).indices])
    print(f"\n{n:,} random observations and {len(warm)} probes")
    for name, make in models.items():
        m = make()
        m.fit(*m.encode(obs), table[obs].cpu(), gen=th.Generator().manual_seed(0))
        report(name, m.predict_all(DEV))
