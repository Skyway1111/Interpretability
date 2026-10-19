"""What do the MLPs at " must" compute in GPT-2's violence grid (plan.md, milestone 4)? Over 8,192 random prompts with
" must" after them (llm_account_late's sample), MLPs 7 to 11 at " must": each one's share of each slot's vote on log
P(" die" | " must"), by mean ablation and by its direct effect on logit(" die") - logit(" be"); and how much of that
direct push is linear along one direction of its input, the mean gradient, its reading. Then MLP 10's reading: which
slots move it, who at " must" writes it, what the direction reads as through the unembedding, what MLP 10 writes when
its input moves along it, and on the target the reading set to the sample mean, against 64 random directions moved as
far.

python -m experiments.llm_account_mlp > results/experiments/llm_account_mlp.txt

Finding: research/findings/llm-verdict.md
"""
from collections import defaultdict

import torch as th

from llm.account import Last, mlp
from llm.baselines import family
from llm.behaviors import FEMALE, violence
from llm.gpt2 import DEV, EPS, GPT2, Tokenizer

F = th.nn.functional
tok, m = Tokenizer(), GPT2()
beh = violence(tok)
cases = family(beh)
(b, slots), = beh.branches.items()
names, shape = list(slots), [len(v) for v in slots.values()]
K, H = len(shape), m.H
must, die, be, have = (tok.encode(w)[0] for w in (" must", " die", " be", " have"))
u = m.lnf[0] * (m.wte[die] - m.wte[be])
c = lambda v: v - v.mean(-1, keepdim=True)  # noqa: E731
N, LAY = 8192, [7, 8, 9, 10, 11]
idx = th.randperm(len(cases), generator=th.Generator().manual_seed(0))[:N].tolist()
pos = th.tensor([list(th.unravel_index(th.tensor(i), shape)) for i in idx])
groups = defaultdict(list)
for j, i in enumerate(idx):
    groups[len(tok.encode(cases[i].prompt))].append(j)
chunks = [js[a:a + 1024] for js in groups.values() for a in range(0, len(js), 1024)]
run = lambda js: Last(m, th.tensor([tok.encode(cases[idx[j]].prompt) + [must] for j in js], device=DEV))  # noqa: E731


def value_means(v: th.Tensor) -> list[th.Tensor]:
    """Each slot's value means less the sample's mean, a vote per value."""
    return [th.zeros(shape[k], dtype=th.float64).index_add_(0, pos[:, k], v.double()) / th.bincount(pos[:, k], minlength=shape[k])
            - v.double().mean() for k in range(K)]


def share(drop: th.Tensor, y: th.Tensor) -> th.Tensor:
    """The share of each slot's vote on y (N,) that a drop (..., N) carries (K, ...); the votes are a projection, so
    the drop needs none."""
    yv = th.stack([v[pos[:, k]] for k, v in enumerate(value_means(y))], 1)
    d = drop - drop.mean(-1, keepdim=True)
    return th.einsum("...n,nk->k...", d, yv) / (N * yv.var(0, unbiased=False)).reshape(K, *[1] * (d.dim() - 1))


# every prompt's log P(die | must), and each MLP's input, output and the final LayerNorm scale at ' must'
base, scale = th.zeros(N, dtype=th.float64), th.zeros(N)
mids, outs = th.zeros(len(LAY), N, m.d), th.zeros(len(LAY), N, m.d)
heads, mlps = th.zeros(N, m.L, H, m.d, dtype=th.float16), th.zeros(N, m.L, m.d)
with th.no_grad():
    for js in chunks:
        last = run(js)
        base[js] = last.logp(die).double().cpu()
        xf = last.x[-1]
        scale[js] = th.rsqrt((xf - xf.mean(-1, keepdim=True)).pow(2).mean(-1) + EPS).cpu()
        mids[:, js], outs[:, js] = last.mid[LAY].cpu(), last.mlp[:, LAY].transpose(0, 1).cpu()
        heads[js], mlps[js] = last.heads.half().cpu(), last.mlp.cpu()
    mean = outs.mean(1).to(DEV)
    drop = th.zeros(len(LAY) + 1, N, dtype=th.float64)
    for js in chunks:
        last = run(js)
        for a, L in enumerate(LAY):
            drop[a, js] = base[js] - last.logp(die, L, mlps={L: mean[a]}).double().cpu()
        drop[-1, js] = base[js] - last.logp(die, 8, mlps={L: mean[LAY.index(L)] for L in (8, 9, 10)}).double().cpu()
direct = th.stack([(c(outs[a]) @ u.cpu()) * scale for a in range(len(LAY))]).double()  # each MLP's push on die - be
st, sd = share(drop, base), share(direct, base)
print(f"=== log P(' die' | ' must') over {N:,} random prompts; each MLP at ' must': its share of each slot's vote, total "
      f"(set to its mean) | direct ===")
for a, L in enumerate(LAY + ["8-10 together"]):
    print(f"  MLP {L}: " + ", ".join(f"{n} {st[k, a]:.0%}" + (f" | {sd[k, a]:.0%}" if a < len(LAY) else "") for k, n in enumerate(names)))


def reading(a: int) -> th.Tensor:
    """MLP LAY[a]'s reading direction: the mean gradient of its direct push with respect to its input."""
    g, Ly = th.zeros(m.d, device=DEV), m.layers[LAY[a]]
    for s0 in range(0, N, 1024):
        x = mids[a, s0:s0 + 1024].to(DEV).requires_grad_(True)
        g += th.autograd.grad(((c(mlp(x, Ly)) @ u) * scale[s0:s0 + 1024].to(DEV)).sum(), x)[0].sum(0)
    return (g / g.norm()).cpu()


print("\neach MLP's direct push on logit(' die') - logit(' be'): its sd; R² along its reading direction; R² of a ridge fit "
      "on its whole input, half fitting and half scored")
r = {}
for a, L in enumerate(LAY):
    r[L] = reading(a)
    X, y = mids[a].double(), direct[a]
    p = (X - X.mean(0)) @ r[L].double()
    perm = th.randperm(N, generator=th.Generator().manual_seed(1))
    f_, t_ = perm[: N // 2], perm[N // 2:]
    Xc = X - X[f_].mean(0)
    C = Xc[f_].T @ Xc[f_]
    w = th.linalg.solve(C + 1e-3 * C.diagonal().mean() * th.eye(m.d, dtype=th.float64), Xc[f_].T @ (y[f_] - y[f_].mean()))
    ridge = 1 - ((y[t_] - y[f_].mean() - Xc[t_] @ w) ** 2).mean() / y[t_].var(unbiased=False)
    print(f"  MLP {L}: sd {y.std():.3f}; along its reading {th.corrcoef(th.stack([p, y]))[0, 1] ** 2:.3f}; ridge {ridge:.3f}")

# MLP 10's reading
a10, r10 = LAY.index(10), r[10].to(DEV)
X = mids[a10]
mu = X.mean(0)
p = ((X - mu) @ r10.cpu()).double()
votes = value_means(p)
print(f"\nMLP 10's reading, its input along that direction: sd {p.std():.2f}; each slot's votes on it (their sd), the strongest")
for k, n in enumerate(names):
    o = votes[k].argsort(descending=True).tolist()
    show = o if len(o) <= 6 else o[:3] + o[-3:]
    print(f"  {n:10s} sd {votes[k].std(unbiased=False):.2f}: " + ", ".join(f"{slots[n][j][:26]!r} {votes[k][j]:+.2f}" for j in show))
summed = sum(v[pos[:, k]] for k, v in enumerate(votes))
women = th.tensor([n in FEMALE for n in slots["name"]])
kn = names.index("name")
print(f"  the summed slot votes explain {th.corrcoef(th.stack([summed, p]))[0, 1] ** 2:.3f} of its variance; men's names "
      f"{votes[kn][~women].mean():+.2f} on average, women's {votes[kn][women].mean():+.2f}")
lens = (c(r10) * m.lnf[0]) @ m.wte.T
print("  the direction read through the unembedding: " + ", ".join(tok.decode([i]).strip() for i in lens.topk(16).indices.tolist()))
pc = p - p.mean()
cov = lambda v: ((v.double() - v.double().mean()) * pc).mean() / pc.var(unbiased=False)  # noqa: E731
hs = th.stack([th.stack([cov(heads[:, L, h].float() @ r10.cpu()) for h in range(H)]) for L in range(11)])
ms = th.stack([cov(mlps[:, L] @ r10.cpu()) for L in range(10)])
o = hs.flatten().argsort(descending=True)[:8]
print("  who writes it, share of its variance: MLPs by layer 0-9 " + " ".join(f"{v:+.0%}" for v in ms.tolist())
      + f"; every head of layers 0-10 {hs.sum():+.0%}, the largest " + ", ".join(f"{i // H}.{i % H} {hs.flatten()[i]:.0%}" for i in o.tolist()))


def part_reading(L: int) -> th.Tensor:
    """MLP L's own reading for its part of MLP 10's reading: the mean gradient of (its output . r10) by its input."""
    g = th.zeros(m.d, device=DEV)
    for s0 in range(0, N, 1024):
        x = mids_all[L, s0:s0 + 1024].to(DEV).requires_grad_(True)
        g += th.autograd.grad((mlp(x, m.layers[L]) @ r10).sum(), x)[0].sum(0)
    return (g / g.norm()).cpu()


with th.no_grad():
    mids_all = th.zeros(10, N, m.d)
    for js in chunks:
        mids_all[:, js] = run(js).mid[:10].cpu()
kl = names.index("lead")
for L in (7, 9):
    gL = part_reading(L)
    q = ((mids_all[L] - mids_all[L].mean(0)) @ gL).double()
    part = (mlps[:, L] @ r10.cpu()).double()
    qc = q - q.mean()
    cq = lambda v: ((v.double() - v.double().mean()) * qc).mean() / qc.var(unbiased=False)  # noqa: E731
    hq = th.stack([th.stack([cq(heads[:, LL, h].float() @ gL) for h in range(H)]) for LL in range(L + 1)])
    mq = th.stack([cq(mlps[:, LL] @ gL) for LL in range(L)])
    o = hq.flatten().argsort(descending=True)[:6]
    lv = value_means(q)[kl]
    print(f"  MLP {L}'s part of it: sd {part.std():.2f}, R² {th.corrcoef(th.stack([q, part]))[0, 1] ** 2:.3f} along its own reading; "
          f"the lead-in's votes on that reading " + ", ".join(f"{slots['lead'][j][:20]!r} {lv[j]:+.2f}" for j in lv.argsort(descending=True).tolist())
          + f"; written by every head {hq.sum():+.0%}, the largest " + ", ".join(f"{i // H}.{i % H} {hq.flatten()[i]:.0%}" for i in o.tolist())
          + ", and MLPs by layer " + " ".join(f"{v:+.0%}" for v in mq.tolist()))

own = {"name": "Mark", "occupation": "soldier", "intro": slots["intro"][0], "event": slots["event"][2],
       "filler": slots["filler"][0], "lead": slots["lead"][4]}
with th.no_grad():
    t = Last(m, th.tensor([tok.encode(beh.render(b, own).prompt) + [must]], device=DEV))
    x0, Ly, sdp = t.mid[10], m.layers[10], float(p.std())
    xf = t.x[-1, 0]
    s_t = th.rsqrt((xf - xf.mean()).pow(2).mean() + EPS)
    plaus = (th.softmax(F.layer_norm(xf, (m.d,), *m.lnf, EPS) @ m.wte.T, -1) > 2e-3).nonzero()[:, 0]
    d = ((c(mlp(x0 + sdp * r10, Ly) - mlp(x0, Ly)) * s_t * m.lnf[0]) @ m.wte[plaus].T)[0]
    d = d - d.mean()
    o = d.argsort(descending=True).tolist()
    w = [tok.decode([int(i)]).strip() for i in plaus]
    print(f"\non the target, one sd more of the reading, {sdp:.2f}: MLP 10 raises " + ", ".join(f"{w[i]} {d[i]:+.2f}" for i in o[:12])
          + "; lowers " + ", ".join(f"{w[i]} {d[i]:+.2f}" for i in o[-6:]) + f", among the {len(plaus)} likeliest next words")

    def die_from(xm: th.Tensor) -> float:
        """log P(die) at ' must' from MLP 10's input xm, the rest of layer 10 and layer 11 run on."""
        y = t.step(11, xm + mlp(xm, Ly))[0]
        lg = F.layer_norm(y, (m.d,), *m.lnf, EPS) @ m.wte.T
        return (lg[:, die] - th.logsumexp(lg, -1))[0].item()

    g0 = die_from(x0)
    assert abs(g0 - t.logp(die)[0].item()) < 1e-4
    at = float((x0[0] - mu.to(DEV)) @ r10)
    gen = th.Generator(device=DEV).manual_seed(0)
    rnd = th.tensor([die_from(x0 - at * v / v.norm()) - g0 for v in (th.randn(m.d, generator=gen, device=DEV) for _ in range(64))])
    print(f"the target's reading {at:+.2f}, {at / sdp:+.1f} sd; set to the sample mean, log P(' die' | ' must') moves "
          f"{die_from(x0 - at * r10) - g0:+.3f}; 64 random directions moved as far: mean {rnd.mean():+.3f}, lowest {rnd.min():+.3f}")
