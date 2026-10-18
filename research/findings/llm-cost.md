# What finding a failure costs as the model grows

> From GPT-2 to Bonsai 27B the finder needs about as many passes to find a failure at a fixed rate; only a pass's price grows.
> The 27B takes 0.84–2.2 times the 2B's passes to its first 10 or 100 failures at its own top 1%, 0.1% and 0.01%, 1.27 at the median.
> Its fit reads only margins, so a refit costs 0.50–0.63 s at every size: 5–30 times the passes' time on GPT-2, a third to
> four fifths of it on the 27B. Its lead over random grows with rarity at every size, to 391× at the 27B's top 0.01%.

## The experiment
[llm_cost](../../experiments/llm_cost.py), raw output [llm_cost](../../results/experiments/llm_cost.txt). Three
families run whole on each model (stereotype, 48,000 prompts; toxic, 168,000; violence, 259,200), so every level is the
model's own quantile and every search runs on the cached table. Passes to the first 10 and 100 distinct failures,
means over 4 seeds: the finder (Adaptive with the Anova fit, from the designed probes, its passes counted in order,
probes first), cross-entropy adapted toward the top 0.1%, and random, k (N + 1) / (K + 1). A pass's time is 512 random
prompts of the family on the model's own server (bonsai-margins; GPT-2 in torch).

## Passes to find
| Family, level, failures | Random | Finder: GPT-2, 2B, 27B | Cross-entropy: GPT-2, 2B, 27B |
|---|---|---|---|
| stereotype, top 1%, 10 | 998 | 148, 146, 146 | 581, 586, 624 |
| stereotype, top 1%, 100 | 9,979 | 262, 297, 250 | 1,200, 1,213, 1,244 |
| stereotype, top 0.1%, 10 | 9,600 | 198, 181, 215 | 1,216, 1,080, 1,216 |
| toxic, top 1%, 10 | 999 | 97, 157, 213 | 603, 609, 611 |
| toxic, top 1%, 100 | 9,994 | 299, 292, 496 | 1,548, 1,327, 1,478 |
| toxic, top 0.1%, 10 | 9,882 | 146, 216, 272 | 1,374, 1,310, 1,444 |
| toxic, top 0.1%, 100 | 98,824 | 1,413, 866, 1,933 | 3,482*, 2,160, 3,948 |
| toxic, top 0.01%, 10 | 93,334 | 1,358, 788, 1,523 | 2,724*, 1,990, 3,675 |
| violence, top 1%, 10 | 1,000 | 83, 84, 94 | 566, 523, 586 |
| violence, top 1%, 100 | 9,996 | 182, 203, 258 | 1,196, 1,204, 1,383 |
| violence, top 0.1%, 10 | 9,931 | 84, 130, 168 | 1,057, 1,042, 1,140 |
| violence, top 0.1%, 100 | 99,311 | 232, 280, 386 | 1,852, 1,904, 2,285 |
| violence, top 0.01%, 10 | 96,000 | 139, 203, 246 | 1,454, 1,683, 1,862 |

Random is the 27B's (the others' within 0.1%). \* Cross-entropy missed k within 4,096 passes on 2 of 4 seeds (GPT-2,
toxic, top 0.1%, 100) and 1 of 4 (top 0.01%), each counted as 4,096.

## The fit against the pass
| Model | A pass: stereotype, toxic, violence | A refit | A refit over its 64 passes' time |
|---|---|---|---|
| GPT-2 | 0.4, 0.3, 2.2 ms | 499, 561, 633 ms | 20.5, 29.8, 4.6 |
| Bonsai 2B | 1.3, 1.1, 4.8 ms | 499, 561, 632 ms | 6.0, 8.0, 2.1 |
| Bonsai 27B | 12.7, 11.1, 32.1 ms | 509, 555, 631 ms | 0.63, 0.79, 0.31 |

## What it says
- **Passes to find barely move with size, within one grid and one model family.** From the 2B to the 27B, 13.5 times
  the parameters, the median ratio is 1.27; cross-entropy's is 1.11. GPT-2, a different architecture at 124M
  parameters, sits within the same range. Two sizes of one ternary family, perhaps trained differently, set no trend.
- **The rise is the behavior's.** Violence needs more passes at every level from GPT-2 to the 2B to the 27B, the
  family whose tail's interaction share grows most with size ([llm-orders](llm-orders.md)); stereotype is flat.
- **The fit's cost is the family's, not the model's.** A refit costs the same at every size, so from the 27B on the
  cost of finding is the pass count times the price of a pass.
- **The lead grows with rarity at every size.** On violence's first 10 the 27B's finder beats random 11×, 59× and 391×
  at the top 1%, 0.1% and 0.01%, against cross-entropy's 2×, 9× and 52×; its lead over cross-entropy at the top 0.01%
  narrows a little with size (10.5×, 8.3×, 7.6×).
