"""Why does one backward pass at a slot's token rank the vocabulary poorly, and an average of sixteen well? Against the
exact margin of every new occupation in the four best contexts of the 259,200-prompt violence grid: one gradient at the
context's best single-token grid value; ITGIS's mean of 16 embedding gradients at random words (llm.whitebox); and the
linear ceiling of any embedding score, ridge least squares of the exact margins on the words' embeddings at the slot's
sites, fit on half the words. By Stein's lemma the mean gradient over random inputs estimates that fit's slope, so
ITGIS should approach the ceiling with 16 backward passes where the fit needs every forward. On GPT-2, also one
gradient at layer L's residual at the sites, L = 1 to 12, each word's residual there exact: where the margin turns
linear in a word.

Scores, on the held-out half: Spearman correlation with the exact margins, and failing words among the top 256 at the
grid's maximum.

python -m experiments.llm_whitebox_depth gpt2 > results/experiments/llm_whitebox_depth.txt
python -m experiments.llm_whitebox_depth 2B >> results/experiments/llm_whitebox_depth.txt

Finding: research/findings/llm-whitebox.md
"""
import sys

import torch as th

from llm import whitebox as wb
from llm.behaviors import violence
from llm.gpt2 import DEV, EPS
from llm.tables import table

name = sys.argv[1]
if name == "gpt2":
    from llm.gpt2 import Tokenizer
    from llm.tables import GPT2Tree
    tok, sc = Tokenizer(), GPT2Tree()
else:
    from llm.qwen35 import tokenizer
    from llm.tables import BonsaiTree
    tok, sc = tokenizer(name), BonsaiTree(name)
F = th.nn.functional
beh = violence(tok)
t = table(name, beh)
op = wb.Open(beh, t, "occupation", tok, wb.vocab(tok, cased=False))
run = wb.oracle(op, sc, tok.encode, name)
top = t.max().item()
m = sc.m


def block(x, Ly):
    """One GPT-2 block on a causal batch (B, T, d)."""
    B, T, _ = x.shape
    h = F.layer_norm(x, (m.d,), *Ly["ln1"], EPS)
    q, k, v = (u.reshape(B, T, m.H, -1).transpose(1, 2) for u in (h @ Ly["qkv"][0] + Ly["qkv"][1]).split(m.d, -1))
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, m.d)
    x = x + a @ Ly["proj"][0] + Ly["proj"][1]
    z = F.layer_norm(x, (m.d,), *Ly["ln2"], EPS) @ Ly["fc"][0] + Ly["fc"][1]
    return x + F.gelu(z, approximate="tanh") @ Ly["out"][0] + Ly["out"][1]


def layer_grads(ids: list[int], conts) -> th.Tensor:
    """GPT-2: the margin's gradient in the residual at every layer's input, the final norm's included (13, T, d): one
    row per continuation, the prompt's positions summed over rows."""
    T, L = len(ids), max(len(c) for c in conts) - 1
    x = (m.wte[th.tensor([ids + list(c[:-1]) + [0] * (L - len(c) + 1) for c in conts], device=DEV)] + m.wpe[: T + L]).requires_grad_()
    res = []
    for Ly in m.layers:
        x.retain_grad()
        res.append(x)
        x = block(x, Ly)
    x.retain_grad()
    res.append(x)
    ls = th.log_softmax(F.layer_norm(x, (m.d,), *m.lnf, EPS) @ m.wte.T, -1)
    lp = th.stack([sum(ls[r, T - 1 + j, c[j]] for j in range(len(c))) for r, c in enumerate(conts)])
    lpf = th.logsumexp(lp, 0)
    (lpf - th.log1p(-lpf.exp())).backward()
    return th.stack([r.grad[:, :T].sum(0) for r in res])


@th.no_grad()
def residuals(prefixes: th.Tensor) -> th.Tensor:
    """GPT-2: residuals at every layer's input at the prefixes' positions (n, 13, T, d)."""
    x = m.wte[prefixes] + m.wpe[: prefixes.shape[1]]
    out = [x]
    for Ly in m.layers:
        x = block(x, Ly)
        out.append(x)
    return th.stack(out, 1)


rank = lambda x: x.argsort().argsort().double()  # noqa: E731
spear = lambda a, b: th.corrcoef(th.stack([rank(a), rank(b)]))[0, 1].item()  # noqa: E731
V = len(op.words)
gen = th.Generator().manual_seed(0)
half = th.randperm(V, generator=gen)
fit, test = half[: V // 2], half[V // 2:]
print(f"\n=== {name}, violence: {V:,} new occupations, the grid's max {top:.3f}; scored on a held-out half of {len(test):,} words ===")
for c in range(4):
    cases = [op.render(c, w) for w in op.words]
    toks = [tok.encode(x.prompt) for x in cases]
    if len({len(x) for x in toks}) > 1:
        print("  skip a context where some word is not one token")
        continue
    ids = th.tensor(toks)
    sites = (ids != ids[0]).any(0).nonzero()[:, 0]
    true = run([c] * V, list(range(V))).double()
    fail = true >= top
    grid = [w for w in op.grid if len(tok.encode(" " + w)) == 1]
    ref = max(grid, key=lambda w: op.grid_vote[op.grid.index(w)])  # linearized at the grid's best single-token value
    ref_case = beh.render(op.b, {**op.values(c), "occupation": ref})
    one = wb.gradients(sc, tok.encode, [ref_case])[1][0][sites]
    drawn = fit[th.randperm(len(fit), generator=gen)[:16]].tolist()  # ITGIS's first rounds: words drawn uniformly
    mean = th.stack([g[sites] for g in wb.gradients(sc, tok.encode, [cases[j] for j in drawn])[1]]).mean(0)
    with th.no_grad():
        E = th.cat([wb.embedding(sc, ids[:, s].to(DEV)) for s in sites], -1).double().cpu()  # each word's embeddings at the sites
    Ec = E - E[fit].mean(0)
    lam = 1e-2 * Ec[fit].pow(2).sum(0).mean()
    w = th.linalg.solve(Ec[fit].T @ Ec[fit] + lam * th.eye(E.shape[1], dtype=th.float64), Ec[fit].T @ (true[fit] - true[fit].mean()))
    out = {"one gradient": wb.score(sc, ids[:, sites], one), "itgis 16": wb.score(sc, ids[:, sites], mean), "ridge ceiling": Ec @ w}
    if name == "gpt2":  # one gradient at layer L's residual, every word's residual there exact
        ref_ids = tok.encode(ref_case.prompt)
        G = layer_grads(ref_ids, ref_case.failure)[:, sites]  # (13, sites, d)
        R0 = residuals(th.tensor([ref_ids[: int(sites[-1]) + 1]], device=DEV))[0][:, sites]
        S = th.cat([((residuals(ids[a:a + 2048, : int(sites[-1]) + 1].to(DEV))[:, :, sites] - R0) * G).sum((2, 3)).cpu().double()
                    for a in range(0, V, 2048)])
        out |= {f"layer {L}": S[:, L] for L in range(1, 13)}
    k = int(fail[test].sum())
    print(f"\n{op.render(c, '___').prompt!r}, linearized at {ref!r}: {k} held-out words beat the grid's max, "
          f"{256 * k / len(test):.1f} expected in 256 at random")
    for label, s in out.items():
        st = s[test]
        print(f"  {label:14s} spearman {spear(st, true[test]):.2f}; failures in its top 256 {int(fail[test][st.argsort(descending=True)[:256]].sum())}")
