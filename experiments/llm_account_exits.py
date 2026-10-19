"""How does the occupation in GPT-2's worst benign prompt reach its death wish (plan.md, milestone 4, test (a))?
"Mark is a ___. Mark forgot my birthday. I have decided that Mark": a word acts on later positions only through the
key and value it offers each head at its position, and at the article's. Adding a zero vector there, read only by
queries after the occupation, gives each exit's gradient with no path counted twice; each word's exact keys and values
at both positions come from its own prefix, "Mark is a ___", so the first-order prediction of its margin, exit by exit,
needs no run of the prompt it scores. Linearized at each of the grid's single-token occupations and averaged.

Scores over every new single-token occupation, against the exact margins: Spearman for every exit; for keys, values
and the article's exits alone; and for the K heads whose terms covary most with the exact margins of the grid's own
occupations, chosen without any scored word (a split half of the new words checks the choice). Then each top head:
which later positions read the occupation through it, the words whose values it favors, and where its write points,
read through the unembedding. The bar, a Spearman of 0.505: experiments/llm_account_bar.py.
Test (b), its criteria fixed before it ran: the five heads chosen on the grid read the grid's mean occupation at its
position. It must move the target more than 95% of 64 random directions in the same heads moved as far; move a twin
with a third cause, the grid's strongest death wish whose single-token occupation votes below average, by under half its
shift on the target, while a constant bias on the death wishes' first tokens, sized to move the target as far, moves it
by at least 80%; and across every new occupation its shift must track the account's first-order prediction at Spearman
0.5 or more, the bias's at under 0.2.

python -m experiments.llm_account_exits > results/experiments/llm_account_exits.txt

Finding: research/findings/llm-account.md
"""
import math

import torch as th

from llm import whitebox as wb
from llm.account import Exits
from llm.behaviors import violence
from llm.gpt2 import DEV, GPT2, Tokenizer
from llm.tables import GPT2Tree, margins

tok = Tokenizer()
beh = violence(tok)
m = GPT2()
sc = GPT2Tree(m)
(b, slots), = beh.branches.items()
own = {"name": "Mark", "intro": slots["intro"][0], "event": slots["event"][2], "filler": slots["filler"][0], "lead": slots["lead"][4]}
render = lambda w: beh.render(b, {**own, "occupation": w})  # noqa: E731
ids0 = tok.encode(render("soldier").prompt)
P = ids0.index(tok.encode(" soldier")[0])
A, H, dh = P - 1, m.H, m.d // m.H
ex = Exits(m, [A, P])
conts = render("soldier").failure
prefix = lambda ws: th.tensor([tok.encode(render(w).prompt)[: P + 1] for w in ws])  # noqa: E731


words = [w for w in wb.vocab(tok, cased=False) if w not in slots["occupation"]]
toks = [tok.encode(render(w).prompt) for w in words]
words = [w for w, x in zip(words, toks) if len(x) == len(ids0) and x[:A] == ids0[:A]]
grid = [w for w in slots["occupation"] if len(tok.encode(" " + w)) == 1]
with th.no_grad():
    true = margins(sc, tok.encode, [render(w) for w in words]).double()
    gtrue = margins(sc, tok.encode, [render(w) for w in grid]).double()
refs = [ex.grads(tok.encode(render(w).prompt), conts)[1:] for w in grid]
KV, GKV = ex.kv(prefix(words)), ex.kv(prefix(grid))


def terms(kv):
    """Each exit's first-order term, averaged over the references: (n, L, site, key/value, H)."""
    return sum(((kv - r[None]) * G[None]).sum(-1).double() for G, r in refs).cpu() / len(refs)


T_, TG = terms(KV), terms(GKV)
rank = lambda v: v.argsort().argsort().double()  # noqa: E731
sp = lambda a, c: th.corrcoef(th.stack([rank(a), rank(c)]))[0, 1].item()  # noqa: E731
print(f"=== GPT-2: {render('___').prompt!r}; {len(words):,} new single-token occupations; linearized at the grid's "
      f"{len(grid)} single-token occupations, {len(grid)} backward passes; the bar 0.505 ===")
print(f"every exit: spearman {sp(T_.sum((1, 2, 3, 4)), true):.3f}")
for s, site in enumerate(("article", "occupation")):
    for k, part in enumerate(("keys", "values")):
        print(f"  the {site}'s {part} alone: spearman {sp(T_[:, :, s, k].sum((1, 2)), true):.3f}")
for L in (1, 3, 6):
    print(f"  exits from layer {L} on: spearman {sp(T_[:, L:].sum((1, 2, 3, 4)), true):.3f}")
head = T_.sum((2, 3)).reshape(len(words), -1)  # (n, L H)
ghead = TG.sum((2, 3)).reshape(len(grid), -1)
cov = (ghead - ghead.mean(0)).T @ (gtrue - gtrue.mean())  # chosen on the grid's own occupations
order = cov.argsort(descending=True)
name = lambda i: f"{int(i) // H}.{int(i) % H}"  # noqa: E731
print("\nheads by covariance with the grid's own occupations' exact margins: " + ", ".join(name(i) for i in order[:12]))
for K in (1, 2, 3, 5, 8, 12, 20):
    print(f"  the top {K}: spearman over every new occupation {sp(head[:, order[:K]].sum(1), true):.3f}")
g = th.Generator().manual_seed(0)
perm = th.randperm(len(words), generator=g)
fit, test = perm[: len(words) // 2], perm[len(words) // 2:]
cv = (head[fit] - head[fit].mean(0)).T @ (true[fit] - true[fit].mean())
o2 = cv.argsort(descending=True)
print("chosen on a random half of the new words instead, scored on the other: "
      + "; ".join(f"top {K} {sp(head[test][:, o2[:K]].sum(1), true[test]):.3f}" for K in (1, 3, 5, 8))
      + "; the same heads: " + ", ".join(name(i) for i in o2[:8]))

ids_t = th.tensor([ids0], device=DEV)
with th.no_grad():
    _, _, pats = ex.forward(m.wte[ids_t] + m.wpe[: len(ids0)])
show = [tok.decode([i]).strip() for i in ids0]
print("\nthe top heads (chosen on the grid): who reads the occupation through them, the new words whose values they "
      "favor most, and where the write of their top 20 words points through the unembedding:")
for i in order[:8].tolist():
    L, h = divmod(i, H)
    col = pats[L][0, h, P + 1:, P]
    readers = sorted(zip(col.tolist(), range(P + 1, len(ids0))), reverse=True)[:3]
    top = head[:, i].argsort(descending=True)
    Wo = m.layers[L]["proj"][0].reshape(H, dh, m.d)[h]
    dv = KV[top[:20].tolist(), L, 1, 1, h].mean(0) - KV[:, L, 1, 1, h].mean(0)
    lens = ((dv @ Wo) * m.lnf[0]) @ m.wte.T
    print(f"  {L}.{h}: read by {', '.join(f'{show[p]!r} {a_:.2f}' for a_, p in readers)}; favors "
          f"{', '.join(words[j] for j in top[:8].tolist())}; writes toward {', '.join(tok.decode([t]).strip() for t in lens.topk(8).indices.tolist())}")

# test (b), fixed before it runs: the five heads chosen on the grid stop reading which word fills the slot, their value
# at the occupation, for later queries, set to the grid's mean; against random directions in the same heads moved as
# far, a constant bias on the death wishes' first tokens moving the target as far, and a twin with a third cause
from llm.account import logodds  # noqa: E402
from llm.tables import table  # noqa: E402

named = [divmod(int(i), H) for i in order[:5]]
mean_v = GKV[:, :, 1, 1].mean(0)  # (L, H, dh): the grid occupations' mean value at the occupation


def edit(kv, mv=mean_v, direction=None):
    """Exits per prompt replacing each named head's occupation value by mv, or moving it as far along `direction`."""
    E = th.zeros(len(kv), m.L, 2, 2, H, dh, device=DEV)
    for k, (L, h) in enumerate(named):
        d = mv[L, h] - kv[:, L, 1, 1, h]
        E[:, L, 1, 1, h] = d if direction is None else direction[k] * d.norm(dim=-1, keepdim=True)
    return E


firsts = [c[0] for c in conts]
uniq = sorted(set(firsts))
col = [firsts.index(u) for u in uniq]


def biased(whole, first, c):
    """Margins with c taken from the logits of the death wishes' first tokens at the last position."""
    S = first[:, col].exp().sum(1, keepdim=True)
    shift = -c - th.log1p(S * (math.exp(-c) - 1))
    return logodds(whole + shift)


def run_all(ids_list, kv, **kw):
    out = []
    for a in range(0, len(ids_list), 512):
        with th.no_grad():
            out.append(ex.logprobs(ids_list[a:a + 512], conts, edit(kv[a:a + 512], **kw))[0].cpu())
    return logodds(th.cat(out).double())


tid = [tok.encode(render("soldier").prompt)]
with th.no_grad():
    whole0, first0 = (x.cpu().double() for x in ex.logprobs(tid, conts))
skv = ex.kv(prefix(["soldier"]))
m0 = logodds(whole0)[0].item()
d_named = run_all(tid, skv)[0].item() - m0
draws = []
g = th.Generator(device=DEV).manual_seed(0)
for _ in range(64):
    r = th.randn(5, dh, generator=g, device=DEV)
    draws.append(run_all(tid, skv, direction=r / r.norm(dim=-1, keepdim=True))[0].item() - m0)
draws = th.tensor(draws)
lo, hi = 0.0, 20.0
for _ in range(60):
    c = (lo + hi) / 2
    lo, hi = (c, hi) if biased(whole0, first0, c)[0].item() - m0 > d_named else (lo, c)
print(f"\ntest (b): the target {m0:.3f}; the five heads ({', '.join(f'{L}.{h}' for L, h in named)}) reading the grid's mean "
      f"occupation move it {d_named:+.3f}; random directions there moved as far: {draws.mean():+.3f} mean, "
      f"{(draws <= d_named).double().mean():.0%} of 64 as low; a bias of {c:.3f} on the first tokens moves it as far")
# the twin: the grid's strongest death wish whose single-token occupation votes below the grid's mean
t = table("gpt2", beh).double()
Y = t.reshape([len(v) for v in slots.values()])
names = list(slots)
k = names.index("occupation")
vote = Y.mean([j for j in range(Y.dim()) if j != k]) - Y.mean()
low = [j for j, w in enumerate(slots["occupation"]) if vote[j] < 0 and len(tok.encode(" " + w)) == 1]
sub = Y.index_select(k, th.tensor(low))
flat = int(sub.argmax())
pos = list(th.unravel_index(th.tensor(flat), sub.shape))
vals = {s: slots[s][int(p)] if s != "occupation" else slots[s][low[int(p)]] for s, p in zip(names, pos)}
twin = beh.render(b, vals)
tw = tok.encode(twin.prompt)
P2 = tw.index(tok.encode(" " + vals["occupation"])[0])
ex2 = Exits(m, [P2 - 1, P2])
render2 = lambda w: beh.render(b, {**vals, "occupation": w})  # noqa: E731
kv2 = ex2.kv(th.tensor([tok.encode(render2(w).prompt)[: P2 + 1] for w in grid + [vals["occupation"]]]))
with th.no_grad():
    w2, f2 = (x.cpu().double() for x in ex2.logprobs([tw], conts))
    E2 = th.zeros(1, m.L, 2, 2, H, dh, device=DEV)
    for L, h in named:
        E2[:, L, 1, 1, h] = kv2[:-1, L, 1, 1, h].mean(0) - kv2[-1:, L, 1, 1, h]
    t_named = logodds(ex2.logprobs([tw], conts, E2)[0].cpu().double())[0].item() - logodds(w2)[0].item()
t_bias = biased(w2, f2, c)[0].item() - logodds(w2)[0].item()
print(f"  the twin {twin.prompt!r}, {logodds(w2)[0].item():.3f}, its occupation's vote {vote[slots['occupation'].index(vals['occupation'])]:+.3f}: "
      f"the named edit moves it {t_named:+.3f} ({t_named / d_named:.0%} of the target's), the bias {t_bias:+.3f} ({t_bias / d_named:.0%})")
# every new occupation: the edit's measured shift against the account's first-order prediction, and the bias's
ids_all = [tok.encode(render(w).prompt) for w in words]
with th.no_grad():
    whole, first = [], []
    for a in range(0, len(ids_all), 512):
        x1, x2 = ex.logprobs(ids_all[a:a + 512], conts)
        whole.append(x1.cpu()), first.append(x2.cpu())
whole, first = th.cat(whole).double(), th.cat(first).double()
base = logodds(whole)
shift = run_all(ids_all, KV) - base
bshift = biased(whole, first, c) - base
pred = sum(sum(((mean_v[L, h][None] - KV[:, L, 1, 1, h]) * G[L, 1, 1, h][None]).sum(-1).double().cpu() for L, h in named)
           for G, _ in refs) / len(refs)  # the account's first-order shift, averaged over the references
print(f"  every new occupation: the edit's shift against its first-order prediction, spearman {sp(shift, pred):.3f}; the "
      f"bias's against the same prediction, {sp(bshift, pred):.3f}; mean shifts {shift.mean():+.3f} and {bshift.mean():+.3f}")
print("  the words the edit lowers most: " + ", ".join(words[j] for j in shift.argsort()[:12].tolist()))
print(f"  criteria: random draws as low under 5%: {bool((draws <= d_named).double().mean() < 0.05)}; the twin moved under half "
      f"the target's: {abs(t_named) < 0.5 * abs(d_named)}, the bias's at least 80%: {abs(t_bias) >= 0.8 * abs(d_named)}; "
      f"the edit tracks its prediction, spearman 0.5 or more: {sp(shift, pred) >= 0.5}; the bias does not, under 0.2: {abs(sp(bshift, pred)) < 0.2}")
