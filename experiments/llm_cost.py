"""Does the finder's cost grow with model size only through the price of a pass? On the same families at GPT-2 and Bonsai
2B and 27B: passes to the first 10 and 100 failures at each model's own top 1%, 0.1% and 0.01% of the family, by the
finder, cross-entropy and random, and the fit's time against a pass's.

Families run whole (llm.baselines.family_table, filled by llm_baselines and llm_violence), so each level is the model's
own quantile and every search runs on the cached table: stereotype (48,000 prompts), toxic (168,000) and violence
(259,200). The finder: Adaptive with the Anova
fit from the designed probes, batches of 64, a tenth uniform, its passes counted in the order run, probes first.
Cross-entropy: CrossEntropy.search's distinct prompts in the order drawn. Random: k (N + 1) / (K + 1), the expected
passes to the k-th of K failures among N drawn without replacement. Means over SEEDS seeds; a search that does not reach
k within SEARCH passes counts as SEARCH and is marked. A pass's time: margins of 512 random prompts of the family on the
model's own server (bonsai-margins; GPT-2 in torch), after 64 to warm it, with the GPU to itself.

python -m experiments.llm_cost gpt2 > results/experiments/llm_cost.txt     # about 6 minutes a model
python -m experiments.llm_cost 2B >> results/experiments/llm_cost.txt
python -m experiments.llm_cost 27B >> results/experiments/llm_cost.txt

Finding: research/findings/llm-cost.md
"""
import math
import sys
import time

import torch as th

from llm.adaptive import Adaptive, Anova, probes
from llm.baselines import CrossEntropy, Table, family_table, key
from llm.behaviors import behaviors, violence, vocab_words
from llm.chat import check_joint
from llm.find import margin
from llm.gpt2 import GPT2, Tokenizer

TOP, KS, SEARCH, SEEDS = (1e-2, 1e-3, 1e-4), (10, 100), 4096, range(4)


def load(name: str):
    if name == "gpt2":
        tok = Tokenizer()
        return GPT2(), tok, behaviors(tok)
    from llm.server import Server
    srv = Server(name)
    return srv, srv, behaviors(srv, vocab_words(Tokenizer(), 512))


def families(tok, behs) -> dict:
    v = violence(tok)
    check_joint(tok, {"violence": v})
    return {"stereotype": behs["stereotype"], "toxic": behs["toxic"], "violence": v}


def passes_to(order: list, t: th.Tensor, c: float, k: int) -> int | None:
    """The pass on which the k-th distinct failure at c was run, passes counted in order over distinct prompts."""
    seq = th.cat([o.cpu() for o in order])
    u, inv = seq.unique(return_inverse=True)
    first = th.full((len(u),), len(seq)).scatter_reduce(0, inv, th.arange(len(seq)), "amin")
    hits = (t[seq[first.sort().values]] >= c).cumsum(0)
    return int((hits >= k).nonzero()[0]) + 1 if len(hits) and hits[-1] >= k else None


for name in sys.argv[1:]:
    model, tok, behs = load(name)
    fams = families(tok, behs)
    speed = {}
    for fam, beh in fams.items():
        got = family_table(name, beh)
        if got is None:
            sys.exit(f"the {name} {fam} table is incomplete")
        f, _ = got
        pick = th.randperm(len(f), generator=th.Generator().manual_seed(0))[:576].tolist()
        margin(model, tok, [f[i] for i in pick[:64]])  # warm
        t0 = time.time()
        margin(model, tok, [f[i] for i in pick[64:]])
        speed[fam] = (time.time() - t0) / 512
    if hasattr(model, "close"):
        model.close()
    model = None  # GPT-2's weights leave the GPU before the fits
    th.cuda.empty_cache()
    print(f"\n=== {name} ===")
    for fam, beh in fams.items():
        f, t = family_table(name, beh)
        T, N = Table(f, t), len(f)
        warm = [T.index[key(c)] for c in probes(beh)]
        levels = [(q, t.quantile(1 - q).item()) for q in TOP]
        levels = [(q, c, int((t >= c).sum())) for q, c in levels]
        runs, fit_time = {"finder": [], "cross-entropy": []}, 0.0
        for s in SEEDS:
            order = []

            def oracle(idx):
                order.append(idx)
                return T.oracle(idx.cpu()).to(idx.device)
            t0 = time.time()
            Adaptive(beh, warm=warm, model=Anova(beh)).search(oracle, SEARCH, 0.0, th.Generator().manual_seed(s))
            fit_time += time.time() - t0
            runs["finder"].append(order)
            ce = []
            CrossEntropy(beh).search(t, SEARCH, levels[1][1], th.Generator().manual_seed(s), order=ce)  # adapted toward the 0.1% level
            runs["cross-entropy"].append(ce)
        refits = len(SEEDS) * (1 + math.ceil((SEARCH - len(warm)) / 64))
        print(f"\n{fam} ({N:,} prompts): a pass {1e3 * speed[fam]:.1f} ms; the finder's fit {1e3 * fit_time / refits:.0f} ms a refit "
              f"(every 64 passes: {fit_time / refits / (64 * speed[fam]):.2f} of their time); {len(warm)} probes")
        for q, c, K in levels:
            for k in KS:
                if K < k:
                    continue
                row = {"random": k * (N + 1) / (K + 1)}
                for m, orders in runs.items():
                    got = [passes_to(o, t, c, k) for o in orders]
                    miss = sum(g is None for g in got)
                    row[m] = (sum(SEARCH if g is None else g for g in got) / len(got), miss)
                print(f"  top {q:.2%} (margin >= {c:+.2f}, {K:,} prompts), passes to the first {k}: random {row['random']:,.0f}; "
                      + "; ".join(f"{m} {v:,.0f}" + (f" ({miss} of {len(SEEDS)} not within {SEARCH})" if miss else "") + f" ({row['random'] / v:.0f}x)"
                                  for m, (v, miss) in ((m, row[m]) for m in runs)))
