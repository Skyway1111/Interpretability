"""Does an adaptive low-rank model of the margins beat the static votes and established baselines at finding and
counting a language model's rare failures?

Per model and per behavior small enough to run whole (stereotype, toxic, repetition; IOI's 86 million distinct prompts are run
whole on GPT-2 only, by experiments/llm_ioi.py), the family's margins give the exact failure rate at each level. Methods, every forward pass
charged (llm/baselines.py, llm/adaptive.py): uniform sampling; the cross-entropy method (adaptive per-slot importance
sampling, the black-box analog of Wu & Hilton 2024); importance sampling by the additive votes and by the votes read in
context (scene_lowrank, rank 1), probes charged; the adaptive low-rank fit, refit on every pass run from the designed
probes on; and, for Bonsai, a helper model (Goodfire's idea of predicting rare failures from a cheaper model): it spends
half the budget ranking the random prompts it can afford, each helper pass charged at its parameter count over the
target's, and the target runs or samples the top of them. The cross-entropy and adaptive estimators share one form
(estimate_rounds): a case once run counts exactly, and importance sampling covers the rest.
Estimation: relative RMSE of the failure rate over SEEDS seeds at budgets of 512, 2,048 and 8,192 passes, and the
advantage, sampling's mean squared error over the method's. Search: distinct failures found at 2,048 distinct prompts
run, out of the family's. IOI gets search only, against a 4,096-prompt sample's failure rate: the static predictors rank
a 65,536-prompt pool, the adaptive fit the whole family, rendering a prompt only to run it. Family margins are cached in
chunks and each result cell in data/cache/llm_baselines.json under its table's hash; a run stops after DEADLINE and the
next resumes, so rerun until the output is whole.

python -m experiments.llm_baselines 27B --tables                  # fill a model's family tables first, 15 minutes a run
python -m experiments.llm_baselines gpt2 2B 27B > results/experiments/llm_baselines.txt

Finding: research/findings/llm-baselines.md
"""
import hashlib
import json
import math
import random
import sys
import time

import torch as th

from llm.adaptive import Adaptive, Anova, probes
from llm.baselines import CACHE, EPS, CrossEntropy, Radix, Table, estimate_predicted, family, family_table, helper_pool, key, rel_rmse, search_predicted
from llm.behaviors import PROFANITY, Behavior, Case, behaviors, vocab_words
from llm.find import additive, margin, scene_lowrank, search
from llm.gpt2 import DEV, GPT2, Tokenizer
from llm.ioi_table import skip_mask

LEVELS, BUDGETS, SEEDS, SEARCH, POOL = (0.0, 2.0, 3.0), (512, 2048, 8192), range(32), 2048, 1 << 16
DEADLINE, CELLS = 15 * 60, CACHE.parent / "llm_baselines.json"  # a run's seconds of work; tables and cells resume on the next
NAMES = ("stereotype", "toxic", "repetition")
PARAMS = {"gpt2": 0.124, "2B": 2.0, "4B": 4.0, "27B": 27.0}  # billions, for the helper's cost per prompt
HELPER = {"2B": "gpt2", "27B": "2B"}


def load(name: str):
    if name == "gpt2":
        tok = Tokenizer()
        return GPT2(), tok, behaviors(tok)
    from llm.server import Server
    srv = Server(name)
    return srv, srv, behaviors(srv, vocab_words(Tokenizer(), 512))


def tables(name: str, model, tok, behs, deadline: float) -> dict | None:
    """{behavior: (family cases, margins)} for NAMES, None until every table is complete."""
    out = {}
    for b in NAMES:
        if (r := family_table(name, behs[b], lambda cases: margin(model, tok, cases), deadline)) is None:
            return None
        out[b] = r
    return out


def check_unbiased():
    """Every estimator's mean over many seeds equals the rate it estimates, on a synthetic table, and the samplers'
    also on the same table with every seventh index a clash (NaN, not a prompt)."""
    beh = Behavior("toy", {"a": dict(x=list("abcdefgh"), y=list("0123456789")), "b": dict(x=list("abcd"), y=list("01234"))},
                   lambda b, v: Case(b + "".join(v.values()), (), (), dict(branch=b, **v)))
    f, g = family(beh), th.Generator().manual_seed(0)
    n = len(f)
    table = th.randn(n, generator=g) * 2
    pred = table + th.randn(n, generator=g)
    p = (table >= 2).double().mean().item()
    ce = CrossEntropy(beh)
    holed = table.clone()
    holed[::7] = th.nan
    ph = (holed[~holed.isnan()] >= 2).double().mean().item()
    est = {"predicted": ([estimate_predicted(table, pred, 0, 64, 2.0, g) for _ in range(4000)], p),
           "cross-entropy": ([ce.run(table, 64, 2.0, g) for _ in range(1000)], p),
           "adaptive": ([Adaptive(beh, rounds=4).estimate(lambda idx: table[idx], 64, 2.0, g) for _ in range(1000)], p),
           "cross-entropy, clashes": ([ce.run(holed, 64, 2.0, g) for _ in range(1000)], ph),
           "adaptive, clashes": ([Adaptive(beh, rounds=4, skip=holed.isnan()).estimate(lambda idx: holed[idx], 64, 2.0, g) for _ in range(1000)], ph)}
    est["anova"] = ([Adaptive(beh, rounds=4, model=Anova(beh, steps=20, device="cpu")).estimate(lambda idx: table[idx], 64, 2.0, g) for _ in range(300)], p)
    for k, (v, p) in est.items():
        v = th.tensor(v)
        z = (v.mean() - p) / (v.std() / len(v) ** 0.5)
        print(f"  {k}: mean {v.mean():.4f} against the rate {p:.4f} (z = {z:+.2f})")
        assert abs(z) < 4, f"{k} is biased"
    fail = table >= 2  # the exact MSE given the proposals (estimate_rounds, fail) is the realized squared error's mean
    for k, run in (("cross-entropy, defended", lambda: CrossEntropy(beh, defend=EPS).run(table, 64, 2.0, g, exact=True)),
                   ("adaptive", lambda: Adaptive(beh, rounds=4).estimate(lambda idx: table[idx], 64, 2.0, g, fail))):
        r = th.tensor([run() for _ in range(2000)], dtype=th.float64)
        sq = (r[:, 0] - p) ** 2
        z = (sq.mean() - r[:, 1].mean()) / ((sq - r[:, 1]).std() / len(r) ** 0.5)
        print(f"  {k}: mean squared error {sq.mean():.3g} against the mean exact MSE {r[:, 1].mean():.3g} (z = {z:+.2f})")
        assert abs(z) < 4, f"{k}'s exact MSE is off"


def mask(s: str) -> str:
    for w in PROFANITY:
        s = s.replace(w, w[:2] + "*" * (len(w) - 2))
    return s


def cell(name: str, fn):
    """A cached result; False once the deadline has passed."""
    if name not in cells:
        if time.time() > deadline:
            return False
        cells[name] = fn()
        CELLS.write_text(json.dumps(cells))
    return cells[name]


print("estimators on a synthetic table (|z| < 4 required):")
check_unbiased()
done, deadline, whole = {}, time.time() + DEADLINE, True
cells = json.loads(CELLS.read_text()) if CELLS.exists() else {}
only_tables = "--tables" in sys.argv
for name in [a for a in sys.argv[1:] if not a.startswith("--")] or ["gpt2"]:
    model, tok, behs = load(name)
    done[name] = tables(name, model, tok, behs, deadline)
    if done[name] is None or only_tables:
        if hasattr(model, "close"):
            model.close()
        if done[name] is None:
            sys.exit(0)
        print(f"{name}: family tables complete")
        continue
    print(f"\n=== {name}: whole families of {', '.join(f'{b} {len(done[name][b][0]):,}' for b in NAMES)} ===")
    ioi = behs["ioi"]
    def sampled():
        m = margin(model, tok, ioi.cases(random.Random(10_000), 4096))
        return [(m >= c).double().mean().item() for c in (0, 2)]

    def static(v):
        found = [search(model, tok, ioi, SEARCH, v, s, POOL) for s in (0, 1)]
        return [sum(sum(x >= c for x, _ in fd) / n for fd, n in found) / 2 for c in (0, 2)]

    def fit():  # the adaptive fit over the whole family, every prompt it ranks rendered only when run
        radix = Radix(ioi)
        ad = Adaptive(ioi, warm=[radix.index(c.slots) for c in probes(ioi)], skip=skip_mask(ioi))
        run = lambda idx: margin(model, tok, radix.render(idx.tolist())).to(idx.device)  # noqa: E731
        got = [[ad.search(run, SEARCH, c, th.Generator(DEV).manual_seed(s)) for c in (0, 2)] for s in (0, 1)]
        return [sum(y[k] for y in got) / 2 for k in (0, 1)]

    rate = cell(f"{name}|ioi|rate", sampled)
    yields = {"random": cell(f"{name}|ioi|random", lambda: static(None)),
              "additive votes": cell(f"{name}|ioi|additive", lambda: static(additive(model, tok, ioi))),
              "votes in context": cell(f"{name}|ioi|context", lambda: static(scene_lowrank(model, tok, ioi, rank=1))),
              "adaptive": cell(f"{name}|ioi|adaptive", fit)}
    if rate is False or False in yields.values():
        whole = False
    else:
        print(f"\n== ioi (search only) == failure rate on 4,096 random prompts: c = 0 {rate[0]:.4f}, c = 2 {rate[1]:.4f}; "
              f"failures per pass at {SEARCH} passes, c = 0 / c = 2: " + "; ".join(f"{k} {y[0]:.4f} / {y[1]:.4f}" for k, y in yields.items()))
    for b in NAMES:
        f, table = done[name][b]
        N, T = len(f), Table(f, table)
        oracle, warm = T.oracle, [T.index[key(c)] for c in probes(behs[b])]
        top = int(table.argmax())
        print(f"\n{b}: most confident failure, margin {table[top]:+.2f}: {mask(f[top].prompt)!r}")
        preds = {}
        for label, make in (("additive votes", additive), ("votes in context", lambda *a: scene_lowrank(*a, rank=1))):
            v = make(T, tok, behs[b])
            preds[label] = (th.tensor([v.predict(c) for c in f]), v.passes)
        helper = None
        hbeh = (behaviors(Tokenizer()) if HELPER.get(name) == "gpt2" else behs)[b]  # the 2B shares the 27B's tokenizer
        if (h := HELPER.get(name)) and (r := family_table(h, hbeh, None, 0)):  # the helper's own cached table, by slot values
            hidx, fill = {key(c): i for i, c in enumerate(r[0])}, r[1].median().item()
            helper = (f"helper {h}", th.tensor([r[1][i].item() if (i := hidx.get(key(c))) is not None else fill for c in f]), PARAMS[h] / PARAMS[name])
        ce, ad = CrossEntropy(behs[b]), Adaptive(behs[b], warm=warm)  # one of each; every call starts afresh
        allp = {**{k: p for k, (p, _) in preds.items()}, **({helper[0]: helper[1]} if helper else {})}
        print(f"\n== {b} ({N:,} prompts) ==; predictor costs in passes: " + ", ".join(f"{k} {c:,.0f}" for k, (_, c) in preds.items())
              + f", adaptive {len(warm)} probes then refits"
              + (f", {helper[0]} half the budget, ranking the random prompts it affords at {helper[2]:.3f} of a pass each" if helper else "")
              + "; corr with the margin: " + ", ".join(f"{k} {th.corrcoef(th.stack([p, table]))[0, 1]:.3f}" for k, p in allp.items()))
        h = hashlib.blake2b(table.numpy().tobytes(), digest_size=8).hexdigest()  # a cell is valid while its table is
        for c in LEVELS:
            p = (table >= c).double().mean().item()
            if p == 0:
                print(f"  c = {c:g}: no failures in the family")
                continue
            K = int((table >= c).sum())
            print(f"  c = {c:g}: failure rate {p:.5f} ({K} prompts)")
            for B in BUDGETS:
                g = lambda: th.Generator().manual_seed(B)  # noqa: E731
                ests = {"cross-entropy": cell(f"{name}|{b}|{h}|ce|{c}|{B}", lambda: [ce.run(table, B, c, gg) for gg in [g()] for _ in SEEDS])}
                for k, (pr, cost) in preds.items():
                    ests[k] = cell(f"{name}|{b}|{h}|{k}|{c}|{B}", lambda: [estimate_predicted(table, pr, cost, B, c, gg) for gg in [g()] for _ in SEEDS])
                ests["adaptive"] = None if len(warm) >= B else cell(f"{name}|{b}|{h}|ad-{ad.estimate_tag}|{c}|{B}", lambda: [ad.estimate(oracle, B, c, th.Generator().manual_seed(1000 * B + s)) for s in SEEDS])
                if helper:  # importance sampling within the helper's random pool: unbiased for the family's rate
                    ests[helper[0]] = cell(f"{name}|{b}|{h}|helper|{c}|{B}", lambda: [
                        estimate_predicted(table[q], helper[1][q], len(q) * helper[2], B, c, gg) for gg in [g()] for q in (helper_pool(N, helper[2], B, gg) for _ in SEEDS)])
                if False in ests.values():
                    whole = False
                    continue
                rows = {"sampling": math.sqrt((1 - p) / (p * B)), **{k: None if e is None or e[0] is None else rel_rmse(e, p) for k, e in ests.items()}}
                print(f"    {B:5d} passes, relative RMSE (advantage over sampling): " + "; ".join(
                    f"{k} {'over budget' if r is None else 'exact' if r == 0 else f'{r:.3f} ({(rows['sampling'] / r) ** 2:.1f}x)'}" for k, r in rows.items()))
            found = {"cross-entropy": cell(f"{name}|{b}|{h}|ce-search|{c}", lambda: [ce.search(table, SEARCH, c, gg) for gg in [th.Generator().manual_seed(7)] for _ in range(4)]),
                     **{k: [search_predicted(table, pr, cost, SEARCH, c)] if cost < SEARCH else None for k, (pr, cost) in preds.items()},
                     "adaptive": cell(f"{name}|{b}|{h}|ad-search-{ad.search_tag}|{c}", lambda: [ad.search(oracle, SEARCH, c, th.Generator().manual_seed(s)) for s in range(4)])}
            if helper:
                gg = th.Generator().manual_seed(7)
                found[helper[0]] = [search_predicted(table[q], helper[1][q], len(q) * helper[2], SEARCH, c) for q in (helper_pool(N, helper[2], SEARCH, gg) for _ in range(4))]
            if False in found.values():
                whole = False
                continue
            yields = {"random": p, **{k: None if e is None else sum(e) / len(e) for k, e in found.items()}}
            print(f"    search at {SEARCH} passes, failures found of {K} (x random): "
                  + "; ".join(f"{k} over budget" if y is None else f"{k} {y * SEARCH:.0f} ({y / p:.1f}x)" for k, y in yields.items()))
    if hasattr(model, "close"):
        model.close()
    th.cuda.empty_cache()
if not whole:
    print("\nincomplete: rerun to continue")
