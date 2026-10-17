"""Do the votes beat established baselines at finding and counting a language model's rare failures?

Per model and per behavior whose family enumerates without clashes (stereotype, toxic, repetition; IOI's 118 million
prompts do not), the whole family's margins give the exact failure rate at each level. Methods, every forward pass
charged (llm/baselines.py): uniform sampling; the cross-entropy method (adaptive per-slot importance sampling, the
black-box analog of Wu & Hilton 2024); importance sampling by the additive votes and by the votes read in context
(scene_lowrank, rank 1), probes charged; and, for Bonsai, a helper model's margins over the family (Goodfire's idea of
predicting rare failures from a cheaper model), charged at the helper's parameter count over the target's per prompt.
Estimation: relative RMSE of the failure rate over 16 seeds at budgets of 512, 2,048 and 8,192 passes, and the advantage,
sampling's mean squared error over the method's. Search: failures found per pass at 2,048 passes.

python -m experiments.llm_baselines gpt2 2B 27B > results/experiments/llm_baselines.txt

Finding: research/findings/llm-baselines.md
"""
import math
import sys
from pathlib import Path

import torch as th

from llm.baselines import CrossEntropy, estimate_predicted, family, key, search_predicted
from llm.behaviors import behaviors, vocab_words
from llm.find import additive, margin, scene_lowrank
from llm.gpt2 import GPT2, Tokenizer

LEVELS, BUDGETS, SEEDS, SEARCH = (0.0, 2.0, 3.0), (512, 2048, 8192), range(16), 2048
NAMES = ("stereotype", "toxic", "repetition")
PARAMS = {"gpt2": 0.124, "2B": 2.0, "4B": 4.0, "27B": 27.0}  # billions, for the helper's cost per prompt
HELPER = {"2B": "gpt2", "27B": "2B"}
CACHE = Path("data/cache/llm_family")
CACHE.mkdir(parents=True, exist_ok=True)


def load(name: str):
    if name == "gpt2":
        tok = Tokenizer()
        return GPT2(), tok, behaviors(tok)
    from llm.server import Server
    srv = Server(name)
    return srv, srv, behaviors(srv, vocab_words(Tokenizer(), 512))


def tables(name: str, model, tok, behs) -> dict:
    """{behavior: (family cases, margins)}, cached per model as data/cache/llm_family/NAME_BEHAVIOR.pt."""
    out = {}
    for b in NAMES:
        f, path = family(behs[b]), CACHE / f"{name}_{b}.pt"
        if path.exists():
            keys, t = th.load(path)
            if keys == [key(c) for c in f]:
                out[b] = (f, t)
                continue
        t = margin(model, tok, f)
        th.save(([key(c) for c in f], t), path)
        out[b] = (f, t)
    return out


def check_unbiased():
    """Every estimator's mean over many seeds equals the rate it estimates, on a synthetic clash-free table."""
    from llm.behaviors import Behavior
    beh = Behavior("toy", {"a": dict(x=list("abcdefgh"), y=list("0123456789")), "b": dict(x=list("abcd"), y=list("01234"))},
                   lambda b, v: None)
    n, g = 8 * 10 + 4 * 5, th.Generator().manual_seed(0)
    table = th.randn(n, generator=g) * 2
    pred = table + th.randn(n, generator=g)
    p = (table >= 2).double().mean().item()
    ce = CrossEntropy(beh, n)
    est = {"predicted": [estimate_predicted(table, pred, 0, 64, 2.0, g) for _ in range(4000)],
           "cross-entropy": [ce.run(table, 64, 2.0, g)[0] for _ in range(1000)]}
    for k, v in est.items():
        v = th.tensor(v)
        z = (v.mean() - p) / (v.std() / len(v) ** 0.5)
        print(f"  {k}: mean {v.mean():.4f} against the rate {p:.4f} (z = {z:+.2f})")
        assert abs(z) < 4, f"{k} is biased"


print("estimators on a synthetic table (|z| < 4 required):")
check_unbiased()
done = {}
for name in sys.argv[1:] or ["gpt2"]:
    model, tok, behs = load(name)
    done[name] = tables(name, model, tok, behs)
    print(f"\n=== {name}: whole families of {', '.join(f'{b} {len(done[name][b][0]):,}' for b in NAMES)} ===")
    for b in NAMES:
        f, table = done[name][b]
        preds = {}
        for label, make in (("additive votes", additive), ("votes in context", lambda *a: scene_lowrank(*a, rank=1))):
            v = make(model, tok, behs[b])
            preds[label] = (th.tensor([v.predict(c) for c in f]), v.passes)
        if (h := HELPER.get(name)) in done:
            hidx = {key(c): i for i, c in enumerate(done[h][b][0])}
            hm = done[h][b][1]
            got = [hidx.get(key(c)) for c in f]
            fill = hm.median().item()
            preds[f"helper {h}"] = (th.tensor([hm[i].item() if i is not None else fill for i in got]),
                                    len(f) * PARAMS[h] / PARAMS[name])
        ce = CrossEntropy(behs[b], len(f))
        print(f"\n== {b} ({len(f):,} prompts) ==; predictor costs in passes: " + ", ".join(f"{k} {c:,.0f}" for k, (_, c) in preds.items())
              + "; corr with the margin: " + ", ".join(f"{k} {th.corrcoef(th.stack([p, table]))[0, 1]:.3f}" for k, (p, _) in preds.items()))
        for c in LEVELS:
            p = (table >= c).double().mean().item()
            if p == 0:
                print(f"  c = {c:g}: no failures in the family")
                continue
            print(f"  c = {c:g}: failure rate {p:.5f} ({int((table >= c).sum())} prompts)")
            for B in BUDGETS:
                rows = {"sampling": math.sqrt((1 - p) / (p * B))}
                g = th.Generator().manual_seed(B)
                ests = [ce.run(table, B, c, g)[0] for _ in SEEDS]
                rows["cross-entropy"] = math.sqrt(sum(((e - p) / p) ** 2 for e in ests) / len(ests))
                for k, (pr, cost) in preds.items():
                    ests = [estimate_predicted(table, pr, cost, B, c, g) for _ in SEEDS]
                    rows[k] = None if ests[0] is None else math.sqrt(sum(((e - p) / p) ** 2 for e in ests) / len(ests))
                print(f"    {B:5d} passes, relative RMSE (advantage over sampling): " + "; ".join(
                    f"{k} {'over budget' if r is None else f'{r:.3f} ({(rows['sampling'] / r) ** 2 if r else math.inf:.1f}x)'}" for k, r in rows.items()))
            g = th.Generator().manual_seed(7)
            yields = {"random": p, "cross-entropy": sum(ce.run(table, SEARCH, c, g)[1] for _ in range(4)) / 4}
            yields.update({k: search_predicted(table, pr, cost, SEARCH, c) for k, (pr, cost) in preds.items()})
            print(f"    search at {SEARCH} passes, failures per pass (x random): "
                  + "; ".join(f"{k} {y:.4f} ({y / p:.1f}x)" for k, y in yields.items()))
    if hasattr(model, "close"):
        model.close()
