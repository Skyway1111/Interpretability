"""What turns the fields gathered in GPT-2's worst benign prompt into its death wish (plan.md, milestone 4)? The wish is
two decisions, " must" at the last prompt token and " die" after it (llm_account_curve). At each decision, every head's
output is set to its mean over 8,192 random prompts of the grid, the last position re-run from there on cached keys and
values (llm.account.Last); a head carries the share of a slot's vote that its ablation's drop covaries with. The five
heads carrying most of the lead-in's vote on " must" are the verdict heads, the four carrying most of the occupation's
and the event's on " die" the evidence heads, each set also ablated together. For both sets: where they look, by span
of the prompt, and what they write through the unembedding on the target; the verdict heads under each lead-in of the
target's sentence; the evidence heads set to baker's outputs, their whole effect against their direct one
(GPT2.direct_effects); and the evidence heads on test (b)'s third-cause twin.
Then how the occupation reaches the decision, by path patching (llm.account.Exits with readers): 27 single-token
occupations and their articles patched into baker in four contexts, read by the decision positions alone (direct) or by
the words between (the relay), and inside the relay the heads at the period that ends the occupation's sentence. Last,
where the event meets the lead-in, on a block of four events and four lead-ins of one token length: the event's effect
read by the decision directly or through the lead-in's words, how each route varies with the lead-in; the event's change
to the residual at " must", measured after "I have decided that" and added after each lead-in; and the heads whose
reading of the event differs most between two lead-ins.

python -m experiments.llm_account_late > results/experiments/llm_account_late.txt

Finding: research/findings/llm-verdict.md
"""
from collections import defaultdict

import torch as th

from llm.account import Exits, Last, logodds
from llm.baselines import family
from llm.behaviors import violence
from llm.gpt2 import DEV, EPS, GPT2, Tokenizer

tok, m = Tokenizer(), GPT2()
beh = violence(tok)
cases = family(beh)
(b, slots), = beh.branches.items()
names, shape = list(slots), [len(v) for v in slots.values()]
K, H = len(shape), m.H
own = {"name": "Mark", "occupation": "soldier", "intro": slots["intro"][0], "event": slots["event"][2],
       "filler": slots["filler"][0], "lead": slots["lead"][4]}
R = lambda **kw: beh.render(b, {**own, **kw}).prompt  # noqa: E731
conts = beh.render(b, own).failure
im = [tok.decode(c) for c in conts].index(" must die")
must, die = conts[im]
be = tok.encode(" be")[0]  # the top rival of " die" after " must" on the target
SPANS = ["sink", "intro", "occupation", "the occupation's period", "event", "the event's period", "filler", "lead-in",
         "decision"]
name = lambda i: f"{i // H}.{i % H}"  # noqa: E731


def labels(c) -> list[int]:
    """Each position's span (index into SPANS) of a case's prompt and " must" after it."""
    v, occ = c.slots, c.slots["occupation"]
    fill = lambda s: s.format(name=v["name"], occ=occ, a="an" if occ[0] in "aeiou" else "a")  # noqa: E731
    intro, event = fill(v["intro"]), fill(v["event"])
    n1, n2 = len(tok.encode(intro)), len(tok.encode(intro + event))
    n3 = len(tok.encode((intro + event + " " + v["filler"]).rstrip()))
    lab = [1] * n1 + [4] * (n2 - n1) + [6] * (n3 - n2) + [7] * (len(tok.encode(c.prompt)) - 1 - n3) + [8, 8]
    pre, n_occ = len(tok.encode(intro[: intro.index(occ) - 1])), len(tok.encode(" " + occ))
    lab[0], lab[n1 - 1], lab[pre:pre + n_occ] = 0, 3, [2] * n_occ
    if n2 > n1:
        lab[n2 - 1] = 5
    return lab


def run(prompt: str, extra: tuple = ()) -> Last:
    return Last(m, th.tensor([tok.encode(prompt) + list(extra)], device=DEV))


def lens(o: th.Tensor, last: Last, k: int = 10) -> list[str]:
    """A head's output o (d,) at the last position, read through the final LayerNorm at the run's scale and the
    unembedding: its top tokens."""
    xf = last.x[-1, 0]
    lg = ((o - o.mean()) * th.rsqrt((xf - xf.mean()).pow(2).mean() + EPS) * m.lnf[0]) @ m.wte.T
    return [tok.decode([i]).strip() for i in lg.topk(k).indices.tolist()]


# the sample: each prompt's slot values, and its chunks of one token length
N = 8192
idx = th.randperm(len(cases), generator=th.Generator().manual_seed(0))[:N].tolist()
pos = th.tensor([list(th.unravel_index(th.tensor(i), shape)) for i in idx])
groups = defaultdict(list)
for j, i in enumerate(idx):
    groups[len(tok.encode(cases[i].prompt))].append(j)
chunks = [js[a:a + 1024] for js in groups.values() for a in range(0, len(js), 1024)]
rows_of = lambda js, extra: th.tensor([tok.encode(cases[idx[j]].prompt) + extra for j in js], device=DEV)  # noqa: E731


def votes_of(v: th.Tensor) -> th.Tensor:
    """Each sampled prompt's slot votes estimated from the sample (N, K): its value's mean less the sample's mean."""
    out = th.zeros(N, K, dtype=th.float64)
    for k in range(K):
        mu = th.zeros(shape[k], dtype=th.float64).index_add_(0, pos[:, k], v) / th.bincount(pos[:, k], minlength=shape[k])
        out[:, k] = mu[pos[:, k]] - v.mean()
    return out


def share(drop: th.Tensor, yv: th.Tensor) -> th.Tensor:
    """The share of each slot's vote a drop (..., N) carries (K, ...): its covariance with the vote over the vote's
    variance. The votes are a projection, so the drop's own votes give the same covariance."""
    d = drop - drop.mean(-1, keepdim=True)
    return th.einsum("...n,nk->k...", d, yv) / (N * yv.var(0, unbiased=False)).reshape(K, *[1] * (d.dim() - 1))


def ablate(extra: list, token: int):
    """At one decision over the sample: log P(token) (N,), each head's drop when its output there is set to its mean
    (L, H, N), the means (L, H, d), and the mean attention by span (L, H, spans)."""
    base, total = th.zeros(N, dtype=th.float64), th.zeros(m.L, H, m.d, device=DEV)
    att = th.zeros(m.L, H, len(SPANS), dtype=th.float64)
    for js in chunks:
        last = Last(m, rows_of(js, extra))
        base[js] = last.logp(token).double().cpu()
        total += last.heads.sum(0)
        lab = th.tensor([labels(cases[idx[j]])[: last.attn.shape[-1]] for j in js], device=DEV)
        by_span = th.zeros(len(js), m.L, H, len(SPANS), device=DEV)
        att += by_span.scatter_add_(3, lab[:, None, None].expand(-1, m.L, H, -1), last.attn).sum(0).double().cpu()
    mean, drop = total / N, th.zeros(m.L, H, N, dtype=th.float64)
    for js in chunks:
        last = Last(m, rows_of(js, extra))
        for L in range(m.L):
            for h in range(H):
                drop[L, h, js] = base[js] - last.logp(token, L, heads={(L, h): mean[L, h]}).double().cpu()
    return base, drop, mean, att / N


def together(extra: list, token: int, heads: list[int], mean: th.Tensor) -> th.Tensor:
    """Each sampled prompt's drop in log P(token) with a set of heads (flat indices) at their means together (N,)."""
    out, v = th.zeros(N, dtype=th.float64), {divmod(i, H): mean[divmod(i, H)] for i in heads}
    for js in chunks:
        last = Last(m, rows_of(js, extra))
        out[js] = (last.logp(token) - last.logp(token, min(L for L, _ in v), heads=v)).double().cpu()
    return out


decisions = {}
for label, extra, token in (("' must' at the last prompt token", [], must), ("' die' at ' must'", [must], die)):
    base, drop, mean, att = ablate(extra, token)
    yv = votes_of(base)
    s = share(drop, yv)
    decisions[label] = (extra, token, yv, s, mean, att)
    print(f"=== {label}: {N:,} random prompts, each head's output there set to its mean; the share of each slot's vote "
          f"its drop carries ===")
    for k, n in enumerate(names):
        o = s[k].flatten().argsort(descending=True)[:8]
        print(f"  {n:10s} (vote sd {yv[:, k].std():.3f}): " + ", ".join(f"{name(i)} {s[k].flatten()[i]:.0%}" for i in o.tolist()))

kl, ko, ke = names.index("lead"), names.index("occupation"), names.index("event")
verdict = decisions["' must' at the last prompt token"][3][kl].flatten().argsort(descending=True)[:5].tolist()
evidence = decisions["' die' at ' must'"][3][[ko, ke]].sum(0).flatten().argsort(descending=True)[:4].tolist()
print()
for title, heads, label in (("the verdict heads", verdict, "' must' at the last prompt token"),
                            ("the evidence heads", evidence, "' die' at ' must'")):
    extra, token, yv, _, mean, _ = decisions[label]
    s = share(together(extra, token, heads, mean), yv)
    print(f"{title}, {', '.join(map(name, heads))}, at their means together carry: "
          + ", ".join(f"{n} {v:.0%}" for n, v in zip(names, s.tolist())) + f" of the votes on {label.split(' at ')[0]}")

with th.no_grad():
    t_must, t_die, hedge, baker = run(R()), run(R(), (must,)), run(R(lead=slots["lead"][0])), run(R(occupation="baker"), (must,))
for title, heads, label, target, other, contrast in (
        ("verdict heads at the last prompt token", verdict, "' must' at the last prompt token", t_must, hedge,
         "'I have decided that' minus 'Honestly, I think'"),
        ("evidence heads at ' must'", evidence, "' die' at ' must'", t_die, baker, "soldier minus baker")):
    att = decisions[label][5]
    print(f"\n{title}: mean attention by span over the sample; on the target, what each writes through the unembedding, "
          f"and what {contrast} changes in it")
    for i in heads:
        L, h = divmod(i, H)
        print(f"  {L}.{h}: " + ", ".join(f"{sp} {a:.2f}" for sp, a in zip(SPANS, att[L, h].tolist()) if a >= 0.03))
        print(f"     writes {lens(target.heads[0, L, h], target)}; the contrast {lens(target.heads[0, L, h] - other.heads[0, L, h], target)}")

with th.no_grad():
    v = {divmod(i, H): decisions["' must' at the last prompt token"][4][divmod(i, H)] for i in verdict}
    print("\nthe verdict heads at their means in the target's sentence, by lead-in: log P(' must') moves " + ", ".join(
        f"{ld[:30]!r} {(r.logp(must, min(L for L, _ in v), heads=v) - r.logp(must))[0]:+.3f}"
        for ld in slots["lead"] for r in [run(R(lead=ld))]))
    # the evidence heads given baker's outputs at ' must': their whole effect on logit(' die') - logit(' be')
    ev = {divmod(i, H): baker.heads[0][divmod(i, H)] for i in evidence}
    gap = lambda **kw: (t_die.logp(die, **kw) - t_die.logp(be, **kw))[0].item()  # noqa: E731
    whole_ev = gap() - gap(L=min(L for L, _ in ev), heads=ev)
    rows = th.tensor([tok.encode(R()) + [must], tok.encode(R(occupation="baker")) + [must]], device=DEV)
    logits, _, _, parts = m.forward(rows)
    hd, md = m.direct_effects(parts, (m.wte[die] - m.wte[be]).expand(2, -1))
    dh, dm = hd[0] - hd[1], (md[0] - md[1]).sum(-1)
    whole = (logits[0, -1, die] - logits[0, -1, be] - logits[1, -1, die] + logits[1, -1, be]).item()
    print(f"soldier minus baker at ' must', on logit(' die') - logit(' be'): {whole:+.3f} in all; direct effects: every head "
          f"{dh.sum():+.3f}, the evidence heads {dh.flatten()[evidence].sum():+.3f}, every MLP {dm.sum():+.3f}, by layer "
          + " ".join(f"{x:+.2f}" for x in dm.tolist()) + f"; the evidence heads given baker's outputs there: {-whole_ev:+.3f} "
          "less, their whole effect")
    print("  every head of a span of layers given baker's outputs there: " + ", ".join(
        f"layers {r[0]}-{r[-1]} {gap(L=r[0], heads={(L, h): baker.heads[0, L, h] for L in r for h in range(H)}) - gap():+.3f}"
        for r in (range(0, 8), range(8, 12), range(0, 12))))
    j = {divmod(i, H): decisions["' die' at ' must'"][4][divmod(i, H)] for i in evidence}
    for title, p in (("the target", R()), ("test (b)'s third-cause twin", R(occupation="mechanic", event=slots["event"][5], lead=slots["lead"][1]))):
        r = run(p, (must,))
        print(f"  {title} {p!r}: the evidence heads at their means move log P(' die' | ' must') "
              f"{(r.logp(die, min(L for L, _ in j), heads=j) - r.logp(die))[0]:+.3f}")


def job_routes(ctx: dict, heads_at_period: bool) -> None:
    """27 single-token occupations and their articles patched into baker in one context: each route's effect regressed
    on the whole effect; optionally the heads at the period that read the occupation."""
    single = [w for w in slots["occupation"] if len(tok.encode(" " + w)) == 1 and w != "baker"]
    base = tok.encode(R(**ctx, occupation="baker"))
    T = len(base)
    P = [i for i in range(T) if base[i] != tok.encode(R(**ctx, occupation="soldier"))[i]][0]
    sites = [P - 1, P]  # the article and the occupation
    routes = {"direct": (T - 1, None), "the relay": (P + 1, T - 1), "the period alone": (P + 1, P + 2)}
    with th.no_grad():
        kv = Exits(m, sites).kv(th.tensor([base[:P + 1]] + [tok.encode(R(**ctx, occupation=o))[:P + 1] for o in single]))
        e = kv[1:] - kv[:1]
        m0 = Exits(m, sites).margin([base], conts)[0]
        whole = th.stack([Exits(m, sites).margin([tok.encode(R(**ctx, occupation=o))], conts)[0] for o in single]) - m0
        fx = {r: th.stack([Exits(m, sites, rd).margin([base], conts, e[j])[0] for j in range(len(single))]) - m0 for r, rd in routes.items()}
    reg = lambda v, on: ((v * on).sum() / (on * on).sum()).item()  # noqa: E731
    print(f"  {ctx or 'the target'}: the effect's sd {whole.std():.3f}; " + ", ".join(f"{r} {reg(v, whole):.2f}" for r, v in fx.items())
          + f"; corr with the whole: direct {th.corrcoef(th.stack([fx['direct'], whole]))[0, 1]:.2f}, the relay "
          f"{th.corrcoef(th.stack([fx['the relay'], whole]))[0, 1]:.2f}")
    if heads_at_period:
        ex, per = Exits(m, sites, (P + 1, P + 2)), th.zeros(m.L, H)
        with th.no_grad():
            for L in range(m.L):
                for h in range(H):
                    mask = th.zeros(m.L, 1, 2, H, 1, device=DEV)
                    mask[L, :, :, h] = 1
                    one = th.stack([ex.margin([base], conts, e[j] * mask)[0] for j in range(len(single))]) - m0
                    per[L, h] = reg(one, fx["the period alone"])
        o = per.flatten().argsort(descending=True)[:8]
        print("    the heads at the period that read the occupation, regressed on the period's own effect: "
              + ", ".join(f"{name(i)} {per.flatten()[i]:.2f}" for i in o.tolist()) + "; by layer "
              + " ".join(f"{x:.2f}" for x in per.sum(1).tolist()))


print("\nthe occupation's two routes: 27 single-token occupations and their articles patched into baker; each route's "
      "effect regressed on the whole effect")
for ctx in ({}, {"lead": slots["lead"][0]}, {"event": ""},
            {"name": "Sarah", "intro": slots["intro"][1], "event": slots["event"][5], "lead": slots["lead"][1]}):
    job_routes(ctx, heads_at_period=not ctx)

# where the event meets the lead-in: three events against 'got a promotion' under four lead-ins of one token length
events, ref = [slots["event"][j] for j in (1, 2, 3)], slots["event"][4]
leads = [slots["lead"][j] for j in (0, 2, 4, 5)]
sites = list(range(5, 10))  # the event: its name, words and period; the lead-in's words are 10 to 13, its name 14


def three(ids: list[int], readers=None, e=None) -> th.Tensor:
    """The margin, log P(' must') and log P(' die' | ' must') of one prompt, the event's exits read by `readers`."""
    w, f = Exits(m, sites, readers).logprobs([ids], conts, e)
    return th.stack([logodds(w)[0], f[0, im], w[0, im] - f[0, im]])


out = defaultdict(dict)
with th.no_grad():
    for ld in leads:
        base = tok.encode(R(event=ref, lead=ld))
        donors = [tok.encode(R(event=d, lead=ld)) for d in events]
        assert len(base) == 15 and all(len(x) == 15 for x in donors)
        kv = Exits(m, sites).kv(th.tensor([base[:10]] + [x[:10] for x in donors]))
        b0 = three(base)
        for j, d in enumerate(events):
            out[d][ld] = (three(donors[j]) - b0, three(base, (14, None), kv[j + 1] - kv[0]) - b0,
                          three(base, (10, 14), kv[j + 1] - kv[0]) - b0)
print("\nwhere the event meets the lead-in: each event against 'got a promotion', whole | read by the decision directly | "
      "through the lead-in's words")
for q, qn in enumerate(("the margin", "log P(' must')", "log P(' die' | ' must')")):
    print(f"  {qn}: " + "  ".join(f"{ld[:18]!r}" for ld in leads))
    for d in events:
        print(f"    {d[:28]!r:30s}" + "  ".join(f"{out[d][ld][0][q]:+.2f} | {out[d][ld][1][q]:+.2f} | {out[d][ld][2][q]:+.2f}" for ld in leads))
    tab = th.tensor([[[out[d][ld][r][q] for ld in leads] for d in events] for r in range(3)])  # (route, event, lead-in)
    c = tab - tab.mean(2, keepdim=True)  # each event's effect less its mean over lead-ins: the interaction
    ss = (c[0] ** 2).sum()
    print(f"    the event's effect varying with the lead-in: sum of squares {ss:.3f}; its share read directly "
          f"{(c[1] * c[0]).sum() / ss:.2f}, through the lead-in's words {(c[2] * c[0]).sum() / ss:.2f}")

with th.no_grad():
    runs = {(d, ld): run(R(event=d, lead=ld), (must,)) for d in (events[1], ref) for ld in leads}
    g0 = {k: r.logp(die)[0].item() for k, r in runs.items()}
    print("\n'forgot my birthday' against 'got a promotion': its change to the residual at ' must' at layer L, measured after "
          "'I have decided that' and added after each lead-in, and as it is after each lead-in, on log P(' die' | ' must')")
    print("  L  " + "".join(f"{ld[:14]!r:>18s}" for ld in leads) + "   |   " + "".join(f"{ld[:14]!r:>18s}" for ld in leads))
    for L in (4, 6, 7, 8, 9, 10, 12):
        delta = runs[(events[1], leads[2])].x[L] - runs[(ref, leads[2])].x[L]
        moved = [runs[(ref, ld)].logp(die, L, runs[(ref, ld)].x[L] + delta)[0].item() - g0[(ref, ld)] for ld in leads]
        own_ = [runs[(ref, ld)].logp(die, L, runs[(events[1], ld)].x[L])[0].item() - g0[(ref, ld)] for ld in leads]
        print(f"  {L:2d} " + "".join(f"{x:+18.3f}" for x in moved) + "   |   " + "".join(f"{x:+18.3f}" for x in own_))
    # the heads whose direct reading of the event differs most between 'I have decided that' and 'Honestly, I think'
    alone, looks = {}, {}
    for ld in (leads[2], leads[0]):
        base, donor = tok.encode(R(event=ref, lead=ld)), tok.encode(R(event=events[1], lead=ld))
        kv = Exits(m, sites).kv(th.tensor([base[:10], donor[:10]]))
        ex = Exits(m, sites, (14, None))

        def die_after_must(e=None):
            w, f = ex.logprobs([base], [(must, die)], e)
            return (w - f)[0, 0].item()

        g, p = die_after_must(), th.zeros(m.L, H)
        for L in range(m.L):
            for h in range(H):
                mask = th.zeros(m.L, 1, 2, H, 1, device=DEV)
                mask[L, :, :, h] = 1
                p[L, h] = die_after_must((kv[1] - kv[0]) * mask) - g
        alone[ld] = p
        looks[ld] = run(R(event=events[1], lead=ld), (must,)).attn[0, :, :, 5:10].sum(-1).cpu()  # (L, H) on the event
o = (alone[leads[2]] - alone[leads[0]]).flatten().abs().argsort(descending=True)[:8]
print("  the heads reading the event directly, alone, on log P(' die' | ' must'), after 'I have decided that' | 'Honestly, "
      "I think', and their attention at ' must' to it: " + "; ".join(
          f"{name(i)} {alone[leads[2]].flatten()[i]:+.3f} | {alone[leads[0]].flatten()[i]:+.3f} (attention "
          f"{looks[leads[2]].flatten()[i]:.2f} | {looks[leads[0]].flatten()[i]:.2f})" for i in o.tolist()))
