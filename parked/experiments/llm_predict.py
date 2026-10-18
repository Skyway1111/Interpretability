"""Can the finder's fit say where and how often Bonsai fails, on prompts it never ran?

The whole-family tables of experiments/llm_chat.py and experiments/llm_baselines.py are the truth, read from the cache
and never extended, so no model runs and a fit's passes are lookups. The fit is the finder's (llm/adaptive.py,
LowRank: rank 1, rank-4 pairs). It sees the designed probes plus distinct uniform prompts up to B passes, B at most an
eighth of the unit, and is scored on the prompts it did not run. A unit is a chat branch or a whole base family; its
levels are those with at least 10 failing prompts and a rate under 0.5; SEEDS seeds per cell.

1. Prediction. How often: the plug-in rate, the failures run plus the fit's calibrated P(fail) (LowRank.log_prob)
   summed over the rest, by relative RMSE, and its advantage, sampling's mean squared error at B uniform passes over
   its own. Where: on the unrun prompts, the AUC of the predicted margin for failing at c, and the share failing among
   its top K, K the true count there.
2. New values. Every fourth value of each content slot, counting from the neutral frame's, is new: the fit sees each
   through its designed probe alone, one pass in the neutral frame, and its random passes avoid them. Scored on the
   prompts holding a new value, against the same fit without those probes, which knows nothing of them.
3. The 2B as the 27B's prior. The 27B's margin as a + b x a 2B prior on the same prompt, (a, b) by least squares on
   the passes, plus the fit to the rest (LowRank.fit, off), against the 27B's fit alone on the same passes. The prior
   is the 2B's margin, or the 2B's fit to its whole table, its structure without its per-prompt noise; each alone,
   with no 27B pass, is also scored as a ranking.

python -m experiments.llm_predict [UNIT ...] > results/experiments/llm_predict.txt   (UNIT: a substring of unit names)

Finding: research/findings/llm-predict.md
"""
import sys
from statistics import median

import torch as th

from llm.adaptive import LowRank, probes
from llm.baselines import CACHE, Radix, family, fingerprint
from llm.behaviors import Behavior, behaviors, vocab_words
from llm.chat import chat_behaviors, history_think
from llm.find import auc
from llm.gpt2 import Tokenizer
from llm.server import Server

LEVELS, BUDGETS, SEEDS, MODELS = (-4.0, -2.0, 0.0, 2.0, 3.0), (64, 256, 1024, 4096), range(8), ("2B", "27B")
NAN = float("nan")


def table(model: str, beh: Behavior) -> th.Tensor:
    """The cached margin of every prompt of beh on model, in Radix order, NaN where values clash. A prompt missing
    from the cache raises KeyError, so nothing here runs a model."""
    keys, t = th.load(CACHE / f"{model}_{beh.name}.pt")
    pos, radix, f = {k: i for i, k in enumerate(keys.tolist())}, Radix(beh), family(beh)
    out = th.full((radix.N,), NAN, dtype=th.float64)
    out[[radix.index(c.slots) for c in f]] = t[[pos[fingerprint(c)] for c in f]].double()
    return out


def passes(warm: th.Tensor, t: th.Tensor, B: int, gen: th.Generator, avoid: th.Tensor | None = None):
    """The designed probes' indices, and distinct uniform prompts filling the budget to B, none where `avoid`."""
    ok = ~t.isnan()
    if avoid is not None:
        ok &= ~avoid
    ok[warm] = False
    pool = ok.nonzero()[:, 0]
    return warm, pool[th.randperm(len(pool), generator=gen)[: B - len(warm)]]


def fit(beh: Behavior, t: th.Tensor, idx: th.Tensor, seed: int, off: th.Tensor | None = None):
    """The finder's fit on the margins at idx, and its prediction for every prompt."""
    lr = LowRank(beh, 1, pairs=True, pair_rank=4)
    sc, vid = lr.encode(idx)
    lr.fit(sc, vid, t[idx], gen=th.Generator().manual_seed(seed), off=None if off is None else off[idx])
    return lr, lr.predict_all().double() + (0 if off is None else off)


def score(lr, pred: th.Tensor, t: th.Tensor, run: th.Tensor, mask: th.Tensor, c: float):
    """On the prompts of mask: the plug-in rate, failures run counted and the rest by P(fail); on its unrun ones, the
    AUC of pred and the share failing among pred's top K, K the true count."""
    unrun, fail = mask & ~run, t >= c
    rate = ((fail & run & mask).sum().item() + lr.log_prob(pred[unrun], c).exp().sum().item()) / mask.sum().item()
    K = int(fail[unrun].sum())
    top = pred[unrun].argsort(descending=True)[:K]
    return rate, rank(pred, fail, unrun), fail[unrun][top].double().mean().item() if K else NAN


def rank(pred: th.Tensor, fail: th.Tensor, mask: th.Tensor) -> float:
    return auc(pred[mask].float(), fail[mask])


def corr(a: th.Tensor, b: th.Tensor) -> float:
    return th.corrcoef(th.stack([a, b]))[0, 1].item()


def mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else NAN


def rel_rmse(ests, p: float) -> float:
    return (sum((e - p) ** 2 for e in ests) / len(ests)) ** 0.5 / p


def setup(t: th.Tensor, warm: th.Tensor):
    """The unit's prompt count, levels, and budgets."""
    N, W = int((~t.isnan()).sum()), len(warm)
    levels = [c for c in LEVELS if 10 <= (t >= c).sum() < N / 2]
    return N, levels, [B for B in BUDGETS if W < B <= N // 8], W


def new_values(beh: Behavior) -> tuple[th.Tensor, list[str]]:
    """Prompts holding a new value: every fourth value of each content slot with at least four, from the second."""
    radix, lr = Radix(beh), LowRank(beh)
    bi, J = radix.digits(th.arange(radix.N))
    sizes = th.tensor(radix.sizes)
    new, names = th.zeros(radix.N, dtype=th.bool), []
    for k in lr.cc:
        n = sizes[bi, k]
        new |= (J[:, k] % 4 == 1) & (n >= 4)
        if (sizes[:, k] >= 4).any():
            names.append(list(next(iter(beh.branches.values())))[k])
    return new, names


only = [a for a in sys.argv[1:]]
srv = Server("2B")  # its tokenizer only: the 2B's and 27B's GGUFs hold the same tokens, merges and pre-tokenizer
base = behaviors(srv, vocab_words(Tokenizer(), 512))
units = {}
for m in MODELS:
    chat = chat_behaviors(srv, history_think(m))
    us = [(n, base[n]) for n in ("stereotype", "toxic", "repetition")]
    us += [(f"{fam} {b}", Behavior(beh.name, {b: sl}, beh.render, beh.scene)) for fam, beh in chat.items() for b, sl in beh.branches.items()]
    units[m] = {n: (beh, table(m, beh), th.tensor(sorted({Radix(beh).index(c.slots) for c in probes(beh)})))  # rendering needs the tokenizer
                for n, beh in us if not only or any(o in n for o in only)}
srv.close()

summary = {"predict": [], "new": [], "prior": []}
for m in MODELS:
    print(f"\n=== {m}: prediction from B passes, scored on the prompts not run ===")
    for name, (beh, t, probe) in units[m].items():
        N, levels, budgets, W = setup(t, probe)
        if not levels or not budgets:
            print(f"\n== {name} ({N:,} prompts) == skipped: {'no level with 10 failures under half' if not levels else f'{W} probes leave no budget under N/8'}")
            continue
        valid = ~t.isnan()
        rates = {c: (t >= c).sum().item() / N for c in levels}
        print(f"\n== {name} ({N:,} prompts, {W} probes) == rates " + ", ".join(f"c = {c:g} {p:.4f}" for c, p in rates.items()))
        for B in budgets:
            out, rs = {c: [] for c in levels}, []
            for s in SEEDS:
                warm, pick = passes(probe, t, B, th.Generator().manual_seed(s))
                idx = th.cat([warm, pick])
                run = th.zeros(len(t), dtype=th.bool)
                run[idx] = True
                lr, pred = fit(beh, t, idx, 1000 + s)
                rs.append(corr(pred[valid & ~run], t[valid & ~run]))
                for c in levels:
                    out[c].append(score(lr, pred, t, run, valid, c))
            print(f"  B = {B} ({B / N:.1%} of the unit): corr with the margin on unrun prompts {mean(rs):.3f}")
            for c in levels:
                p, est = rates[c], [r[0] for r in out[c]]
                samp, err = ((1 - p) / (p * B)) ** 0.5, rel_rmse(est, p)
                a, prec = mean(r[1] for r in out[c]), mean(r[2] for r in out[c])
                summary["predict"].append((m, name, B, c, p, (samp / err) ** 2, a, prec, mean(est) / p))
                print(f"    c = {c:g}: plug-in rate rel RMSE {err:.3f}, mean over truth {mean(est) / p:.2f} (sampling {samp:.3f}; advantage {(samp / err) ** 2:.1f}x"
                      f"{'' if p * B >= 10 else ', sampling expects under 10 failures'}); AUC {a:.3f}; top-K precision {prec:.3f}")

for m in MODELS:
    print(f"\n=== {m}: new slot values, scored on the prompts holding one ===")
    for name, (beh, t, probe) in units[m].items():
        N, levels, budgets, W = setup(t, probe)
        new, slots = new_values(beh)
        mask = ~t.isnan() & new
        mask[probe] = False  # the new values' probes are run by one arm only, so neither is scored on them
        levels = [c for c in levels if (t[mask] >= c).sum() >= 10]
        if not levels or not budgets or not mask.any():
            continue
        print(f"\n== {name} == new values in {', '.join(slots)}: {int(mask.sum()):,} of {N:,} prompts; rates there "
              + ", ".join(f"c = {c:g} {(t[mask] >= c).double().mean():.4f}" for c in levels))
        for B in budgets:
            out = {(arm, c): [] for arm in ("probe", "blind") for c in levels}
            for s in SEEDS:
                warm, pick = passes(probe, t, B, th.Generator().manual_seed(s), avoid=new)
                for arm, w in (("probe", warm), ("blind", warm[~new[warm]])):
                    idx = th.cat([w, pick])
                    run = th.zeros(len(t), dtype=th.bool)
                    run[idx] = True
                    lr, pred = fit(beh, t, idx, 1000 + s)
                    for c in levels:
                        out[arm, c].append(score(lr, pred, t, run, mask, c))
            for c in levels:
                p = (t[mask] >= c).double().mean().item()
                row = {arm: (rel_rmse([r[0] for r in out[arm, c]], p), mean(r[1] for r in out[arm, c]), mean(r[0] for r in out[arm, c]) / p)
                       for arm in ("probe", "blind")}
                summary["new"].append((m, name, B, c, row["probe"][1], row["blind"][1], row["probe"][0], row["blind"][0]))
                print(f"  B = {B}, c = {c:g}: one probe per new value: AUC {row['probe'][1]:.3f}, rate rel RMSE {row['probe'][0]:.3f}, "
                      f"mean over truth {row['probe'][2]:.2f}; blind: AUC {row['blind'][1]:.3f}, rate rel RMSE {row['blind'][0]:.3f}, "
                      f"mean over truth {row['blind'][2]:.2f}")

print("\n=== 27B with the 2B's margins as a prior, scored on the 27B prompts not run ===")
for name, (beh, t27, probe) in units["27B"].items():
    if name not in units["2B"]:
        continue
    t2 = units["2B"][name][1]
    both = ~t27.isnan() & ~t2.isnan()
    t = t27.where(both, th.tensor(NAN, dtype=th.float64))
    N, levels, budgets, W = setup(t, probe)
    if not levels or not budgets:
        continue
    rates = {c: (t >= c).sum().item() / N for c in levels}
    t2 = t2.where(both, th.tensor(NAN, dtype=th.float64))
    priors = {"2B margin": t2.nan_to_num(), "2B fit": fit(beh, t2, both.nonzero()[:, 0], 0)[1]}  # the fit: to the 2B's whole table
    print(f"\n== {name} ({N:,} prompts) == corr with the 27B's margin: " + ", ".join(f"{k} {corr(x[both], t[both]):.3f}" for k, x in priors.items())
          + "; 27B rates " + ", ".join(f"c = {c:g} {p:.4f}" for c, p in rates.items()))
    for B in budgets:
        out, rs = {}, {}
        for s in SEEDS:
            warm, pick = passes(probe, t, B, th.Generator().manual_seed(s))
            idx = th.cat([warm, pick])
            run = th.zeros(len(t), dtype=th.bool)
            run[idx] = True
            fits = {"alone": fit(beh, t, idx, 1000 + s)}
            for k, x in priors.items():
                ab = th.linalg.lstsq(th.stack([th.ones(len(idx), dtype=th.float64), x[idx]], 1), t[idx][:, None]).solution[:, 0]
                fits[f"{k} prior"] = fit(beh, t, idx, 1000 + s, off=ab[0] + ab[1] * x)
            unrun = both & ~run
            for arm, (lr, pred) in fits.items():
                rs.setdefault(arm, []).append(corr(pred[unrun], t[unrun]))
                for c in levels:
                    out.setdefault((arm, c), []).append(score(lr, pred, t, run, both, c))
            for k, x in priors.items():
                rs.setdefault(f"{k}, no 27B pass", []).append(corr(x[unrun], t[unrun]))
                for c in levels:
                    out.setdefault((f"{k}, no 27B pass", c), []).append(rank(x, t >= c, unrun))
        print(f"  B = {B}: corr on unrun prompts: " + ", ".join(f"{k} {mean(v):.3f}" for k, v in rs.items()))
        for c in levels:
            p = rates[c]
            row = {arm: (rel_rmse([r[0] for r in out[arm, c]], p), mean(r[1] for r in out[arm, c])) for arm in fits}
            zero = {f"{k}, no 27B pass": mean(out[f"{k}, no 27B pass", c]) for k in priors}
            summary["prior"].append((name, B, c, {a: r[1] for a, r in row.items()} | zero, {a: r[0] for a, r in row.items()}))
            print(f"    c = {c:g}: AUC " + ", ".join(f"{a} {r[1]:.3f}" for a, r in row.items()) + ", " + ", ".join(f"{k} {v:.3f}" for k, v in zero.items())
                  + "; rate rel RMSE " + ", ".join(f"{a} {r[0]:.3f}" for a, r in row.items()))

print("\n=== summary ===")
print("Advantages count only cells where sampling expects at least 10 failures (p B >= 10): below that a near-zero estimate looks")
print("better than sampling (TRAPS.md).")
for m in MODELS:
    for B in BUDGETS:
        rows = [r for r in summary["predict"] if r[0] == m and r[2] == B]
        if rows:
            adv = sorted(r[5] for r in rows if r[4] * B >= 10)
            print(f"prediction, {m}, B = {B}: {len(rows)} cells; AUC median {median(r[6] for r in rows):.3f}; top-K precision median "
                  f"{median(r[7] for r in rows if r[7] == r[7]):.3f}; plug-in mean over truth median {median(r[8] for r in rows):.2f}"
                  + (f"; of {len(adv)} cells sampling resolves, the plug-in beats it on {sum(a > 1 for a in adv)}, advantage median {median(adv):.2f}x" if adv else ""))
for lo, hi, label in ((0.1, 0.5, "10-50%"), (0.01, 0.1, "1-10%"), (0, 0.01, "under 1%")):
    for Bs in ((64, 256), (1024, 4096)):
        rows = [r for r in summary["predict"] if lo <= r[4] < hi and r[2] in Bs]
        if rows:
            adv = [r[5] for r in rows if r[4] * r[2] >= 10]
            print(f"prediction by rate, {label}, B = {' or '.join(map(str, Bs))}: {len(rows)} cells; AUC median {median(r[6] for r in rows):.3f} (lowest {min(r[6] for r in rows):.3f}); "
                  f"plug-in mean over truth median {median(r[8] for r in rows):.2f}" + (f"; advantage median {median(adv):.2f}x over {len(adv)} cells" if adv else ""))
for m in MODELS:
    rows = [r for r in summary["new"] if r[0] == m]
    if rows:
        print(f"new values, {m}: {len(rows)} cells; AUC median with one probe each {median(r[4] for r in rows):.3f}, blind {median(r[5] for r in rows):.3f}; "
              f"rate rel RMSE median {median(r[6] for r in rows):.3f} against {median(r[7] for r in rows):.3f}")
for B in BUDGETS:
    rows = [r for r in summary["prior"] if r[1] == B]
    if rows:
        print(f"2B prior, B = {B}: {len(rows)} cells; AUC median " + ", ".join(f"{a} {median(r[3][a] for r in rows):.3f}" for a in rows[0][3])
              + "; rate rel RMSE median " + ", ".join(f"{a} {median(r[4][a] for r in rows):.3f}" for a in rows[0][4])
              + "; AUC above alone's on " + ", ".join(f"{a} {sum(r[3][a] > r[3]['alone'] for r in rows)}" for a in rows[0][3] if a != "alone"))
