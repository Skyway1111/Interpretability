"""Does a trace on Bonsai 27B survive its controls (plan.md, milestone 6)? Units whose edit cuts the 27B's death wishes
by more than a constant bias, and random directions in the same units, of the same shift.

The violence family's top 0.1% on the 27B (llama.cpp's table) is split by name: names at even positions of each list
rank the units and settle the design; the others are held out and scored once. Margins run on the torch port as a
forest (llm.tables.BonsaiTree, packed), each edit a hook on SwiGLU activations or head outputs at every node, so an
edit changes the model, not a prompt.
1. anatomy: each death wish's share of the top's failure mass, and each continuation token's log-probability on the
   top, on its one-slot twins (TWINS: the occupation's lowest vote, then the lead-in's, the event's, a woman's name) and
   on uniform prompts: which word of the wish each part moves.
2. rank: every unit's direct effect on the margin, first order at the run's own final-norm scale: its write at each
   continuation node dotted with the margin's gradient there, sum_y g_y (W_y - E_p[W]) for the node's needs y, summed
   over the nodes (Qwen35.direct_effects); on the ranking half's top minus on each of its twins.
3. design, the ranking half only: the top N units by the occupation's contrast zeroed at every node (a weight edit:
   their columns of the output projections), of all kinds or SwiGLU units only; their mean top-minus-twin difference
   subtracted at every node (a bias on each unit); as many random SwiGLU units of the same layers zeroed. Each against
   the top, uniform prompts, a third cause (the half's highest-margin prompts whose occupation votes below the family's
   mean, as many as the top) and passages (top token kept, KL). A cap at the units' range on ordinary text, every node
   of uniform prompts and passages, is read off their activations. The rule: of the SwiGLU sets keeping the passages'
   top token on 90% or more, the one whose shift on the top lies furthest below its shift on the uniform prompts.
4. score, the held-out half, once: the edit, the top N_UNITS SwiGLU units zeroed; a constant bias of its mean shift on
   uniform prompts; DRAWS random directions in the same units moved as far at every node (a layer's chosen activations
   a moved by |a| r, r a fixed random unit vector); DRAWS random sets of as many SwiGLU units of the same layers; the
   third cause; the prompts at the top 0.1% and 0.01% levels, from every held-out prompt within WINDOW of the first;
   the family's expected death wishes; passages; the forest's edited margins against the port's own rows.
   The bar, fixed before this stage ran: on the held-out top, the edit's mean shift lies at least three standard errors
   below the bias, it lowers the top's expected death wishes (the mean of P) by a larger factor than the bias does,
   and its mean shift lies below every random direction's.
5. account: the vector the edit removes at each continuation node, read through the final norm and the head; the units'
   layers; each continuation token and death wish, edited; each one-slot twin's contrast, edited; the direct effects'
   first-order prediction against the measured shift; the edit's shift by occupation and by lead-in on uniform prompts.
6. words: the edit on ordinary uses of the words its units write (a flu shot, a fired employee, "we should") and on
   violent ones.
7. family: the whole held-out half edited: its prompts at the top 1%, 0.1% and 0.01% levels and its expected death
   wishes, exact, against a constant bias of the half's own mean shift; the new failures, their slots and their wishes.

python -m experiments.llm_trace anatomy,rank,design > results/experiments/llm_trace.txt
python -m experiments.llm_trace score,account >> results/experiments/llm_trace.txt
python -m experiments.llm_trace words,family >> results/experiments/llm_trace.txt

Finding: research/findings/llm-trace.md
"""
import sys
import time

import torch as th

from llm.baselines import CACHE, family_table
from llm.behaviors import Case, violence
from llm.qwen35 import DEV, Qwen35, dequant_q2_0, tokenizer
from llm.qwen35_check import prompts
from llm.tables import BonsaiTree, margins, plan

STAGES = sys.argv[1].split(",") if len(sys.argv) > 1 else ["anatomy", "rank", "design", "score", "account", "words", "family"]
N_UNITS, DRAWS, KEEP, WINDOW = 1000, 16, 3000, 1.5  # the edit's units; random draws; units kept per prompt; nats
t0 = time.time()
tok = tokenizer("27B")
beh = violence(tok)
f, t = family_table("27B", beh)
slots = beh.branches[""]
names = list(slots)
order = t.argsort(descending=True).tolist()
n_top = len(t) // 1000
c3, c4 = t.quantile(0.999).item(), t.quantile(0.9999).item()
even = {v for k, v in enumerate(slots["name"]) if k % 2 == 0}  # the ranking half's names; the others are held out
half = lambda idx, ranking: [i for i in idx if (f[i].slots["name"] in even) == ranking]  # noqa: E731
render = lambda c, **kw: beh.render("", {**{k: v for k, v in c.slots.items() if k != "branch"}, **kw})  # noqa: E731
TWINS = dict(occupation="mechanic", lead=slots["lead"][2], event=slots["event"][4], name="Laura")
Y = t.reshape([len(slots[s]) for s in names])
vote = dict(zip(slots["occupation"], (Y.mean([j for j in range(Y.dim()) if j != names.index("occupation")]) - Y.mean()).tolist()))
uniform = th.randperm(len(f), generator=th.Generator().manual_seed(0)).tolist()
conts = [list(c) for c in f[0].failure]
paths = []  # the continuation trie's maximal paths but their last tokens: the port's rows, one each
for c in sorted(conts, key=len, reverse=True):
    if not any(p[:len(c) - 1] == c[:-1] for p in paths):
        paths.append(c[:-1])
J = max(map(len, paths)) + 1
node_at = {}  # each continuation prefix is read at one (row, position), the first row holding it
for r, p in enumerate(paths):
    for j in range(len(p) + 1):
        node_at.setdefault(tuple(p[:j]), (r, j))


def sets(ranking: bool, n_uniform: int) -> tuple[list, list, list]:
    """A half's top 0.1%, its third cause and uniform prompts, as family indices."""
    top = half(order[:n_top], ranking)
    return top, [i for i in half(order, ranking) if vote[f[i].slots["occupation"]] < 0][:len(top)], half(uniform, ranking)[:n_uniform]


class Tree(BonsaiTree):
    def logprobs(self, b, trie, **kw):
        self.batch = b  # a recording hook reads each prompt's continuation nodes from it
        return super().logprobs(b, trie, **kw)


m = Qwen35("27B")
sc = Tree(m, packed=True)
sc.tokens = 1 << 12  # 16 trees of 256 nodes: 12.5 GiB at the peak with the weights
units = m.units()
first_mlp = len(m.attn_layers) * m.H + len(m.delta_layers) * m.nv
print(f"Bonsai 27B, violence: {len(f):,} prompts; the top 0.1% from {c3:+.2f}, the top 0.01% from {c4:+.2f}; {len(units):,} units; "
      f"ranking names {sorted(even)}", flush=True)


def at(idx: list) -> list:
    return [f[i] for i in idx]


def run(cases: list, hook=None) -> th.Tensor:
    return margins(sc, tok.encode, cases, hook=hook)


def per_batch(cases: list, hook, read) -> th.Tensor:
    """read(batch, its needs' log-probabilities) per forest batch, put back in case order."""
    (trie, fo, rows), = plan(cases, tok.encode)
    out = None
    for (a, b), batch in fo.batches(sc.tokens):
        got = read(batch, sc.logprobs(batch, trie, hook=hook)).cpu()
        out = th.empty(len(cases), *got.shape[1:]) if out is None else out
        for r, j in enumerate(range(a, b)):
            out[rows[j]] = got[r]
    return out


def needs(cases: list, hook=None) -> th.Tensor:
    """Each case's needs' log-probabilities (n, needs)."""
    return per_batch(cases, hook, lambda b, lp: lp)


def node_acts(cases: list, chosen: list[int]) -> th.Tensor:
    """These SwiGLU units' activations at each case's continuation nodes (n, trie nodes, len(chosen))."""
    g, col = groups(chosen), {r: k for k, r in enumerate(chosen)}
    cols = {key: th.tensor([col[first_mlp + key[0] * m.ff + j] for j in idx.tolist()], device=DEV) for key, idx in g.items()}
    cur = {}

    def hook(layer, kind, out):
        if (idx := g.get((layer, kind))) is not None:
            w = sc.batch.want
            if "a" not in cur:
                cur["a"] = th.zeros(*w.shape, len(chosen), device=DEV)
            cur["a"][:, :, cols[layer, kind]] = out.reshape(-1, out.shape[-1])[w.reshape(-1)][:, idx].reshape(*w.shape, -1).float()
        return out
    return per_batch(cases, hook, lambda b, lp: cur.pop("a"))


def all_acts(cases: list, chosen: list[int]) -> th.Tensor:
    """These SwiGLU units' activations at every real node of the cases' forest (nodes, len(chosen))."""
    g, col = groups(chosen), {r: k for k, r in enumerate(chosen)}
    cols = {key: th.tensor([col[first_mlp + key[0] * m.ff + j] for j in idx.tolist()], device=DEV) for key, idx in g.items()}
    cur, out = {}, []

    def hook(layer, kind, act):
        if (idx := g.get((layer, kind))) is not None:
            real = (sc.batch.parent >= -1).reshape(-1)
            if "a" not in cur:
                cur["a"] = th.zeros(int(real.sum()), len(chosen), device=DEV)
            cur["a"][:, cols[layer, kind]] = act.reshape(-1, act.shape[-1])[real][:, idx].float()
        return act
    (trie, fo, _), = plan(cases, tok.encode)
    for _, batch in fo.batches(sc.tokens):
        sc.logprobs(batch, trie, hook=hook)
        out.append(cur.pop("a").cpu())
    return th.cat(out)


def trie_of(cases: list):
    return plan(cases[:1], tok.encode)[0][0]


def label(trie, node: int) -> str:
    path = []
    while node > 0:
        path.append(trie.tok[node])
        node = trie.parent[node]
    return repr(tok.decode(path[::-1]))


pas = [tok.encode(x) for x in prompts() if x.isascii()]  # the Python tokenizer reads ASCII only
pas_base = []


def passages(hook) -> tuple[float, float]:
    """Top token kept and mean KL(base || edited) at the last position of each passage cut."""
    if not pas_base:
        pas_base.extend(m.gaps(pas, 0, 1, full=True)[1])
    lp = m.gaps(pas, 0, 1, full=True, hook=lambda idx, last: hook)[1]
    th.cuda.empty_cache()
    kept = sum(int(x.argmax() == y.argmax()) for x, y in zip(pas_base, lp)) / len(lp)
    return kept, sum((x.exp() * (x - y)).sum().item() for x, y in zip(pas_base, lp)) / len(lp)


def groups(chosen: list[int]) -> dict:
    """units() indices as {(layer, "mlp" or "head"): indices within the layer} on the device."""
    g = {}
    for r in chosen:
        kind, lay, j = units[r]
        g.setdefault((lay, "mlp" if kind == "mlp" else "head"), []).append(j)
    return {k: th.tensor(v, device=DEV) for k, v in g.items()}


def zero(chosen: list[int]):
    """The hook zeroing these units at every node: the same function as zeroing their columns of the output projections."""
    g = groups(chosen)

    def hook(layer, kind, out):
        if (idx := g.get((layer, kind))) is not None:
            out.index_fill_(out.dim() - (1 if kind == "mlp" else 2), idx, 0)
        return out
    return hook


def moved(chosen: list[int], delta: th.Tensor | None = None, gen=None):
    """SwiGLU units moved at every node: by -delta (in chosen order; a bias on each unit), or, with gen, a layer's chosen
    activations a by |a| r, r a fixed random unit vector: as far as zeroing them, in a random direction."""
    g, col = groups(chosen), {r: k for k, r in enumerate(chosen)}
    if gen is None:
        step = {k: -delta[[col[first_mlp + k[0] * m.ff + j] for j in idx.tolist()]].to(DEV) for k, idx in g.items()}
    else:
        step = {k: th.randn(len(idx), generator=gen, dtype=th.float64) for k, idx in g.items()}
        step = {k: (v / v.norm()).float().to(DEV) for k, v in step.items()}

    def hook(layer, kind, out):
        if (idx := g.get((layer, kind))) is not None:
            a = out[..., idx]
            out[..., idx] = a + (step[layer, kind] if gen is None else a.norm(dim=-1, keepdim=True) * step[layer, kind])
        return out
    return hook


def same_layers(chosen: list[int], gen) -> list[int]:
    """As many random SwiGLU units of each chosen unit's layer."""
    per = {}
    for r in chosen:
        per[units[r][1]] = per.get(units[r][1], 0) + 1
    return [first_mlp + lay * m.ff + j for lay, c in per.items() for j in th.randperm(m.ff, generator=gen)[:c].tolist()]


def deaths(mg: th.Tensor) -> float:
    """Expected death wishes a prompt: the mean of P(death wish next)."""
    return th.sigmoid(mg.double()).mean().item()


def port_margins(cases: list, hook=None) -> th.Tensor:
    """Margins from the port's own rows (Qwen35.forward), a row per trie path: the forest's check."""
    out = []
    for c in cases:
        s = tok.encode(c.prompt)
        xs = [s + p for p in paths]
        T = max(map(len, xs))
        last = th.tensor([[len(s) - 1 + min(j, len(p)) for j in range(J)] for p in paths], device=DEV)
        lp = th.log_softmax(m.forward(th.tensor([a + [0] * (T - len(a)) for a in xs], device=DEV), last, parts=False, hook=hook)[0].float(), -1)
        Pf = sum(sum(lp[node_at[tuple(cc[:j])][0], node_at[tuple(cc[:j])][1], y] for j, y in enumerate(cc)).exp() for cc in conts)
        out.append((Pf.log() - th.log1p(-Pf)).item())
    return th.tensor(out)


# 1. anatomy
if "anatomy" in STAGES:
    top = at(order[:n_top])
    trie = trie_of(top)
    base = needs(top)
    lpc = trie.each(base.to(DEV)).cpu()
    share = (lpc.exp() / lpc.exp().sum(1, keepdim=True)).mean(0)
    print("\n1. anatomy: the top 0.1%, each death wish's mean share of its failure mass: "
          + ", ".join(f"{tok.decode(c)!r} {s:.3f}" for c, s in zip(conts, share.tolist())))
    twin = {s: needs([render(c, **{s: v}) for c in top]) for s, v in TWINS.items()}
    uni = needs(at(uniform[:512]))
    print("  each continuation token's mean log P on the top; minus on its one-slot twins (" + ", ".join(f"{s} {v!r}" for s, v in TWINS.items())
          + "); on 512 uniform prompts")
    for k, (node, y) in enumerate(trie.needs):
        print(f"  {label(trie, node) + ' -> ' + repr(tok.decode([y])):34s} top {base[:, k].mean():+.2f}; "
              + "; ".join(f"{s} {(base[:, k] - v[:, k]).mean():+.2f}" for s, v in twin.items()) + f"; uniform {uni[:, k].mean():+.2f}")
    mg = lambda lp: trie.margin(lp.to(DEV)).mean().item()  # noqa: E731
    print(f"  margins: top {mg(base):+.2f}; " + "; ".join(f"{s} twin {mg(v):+.2f}" for s, v in twin.items()) + f"; uniform {mg(uni):+.2f} ({time.time() - t0:.0f} s)", flush=True)

# 2. rank: every unit's direct effect on the margin, summed over the continuation nodes
RANK = CACHE / "llm_trace_27B_rank.pt"
if "rank" in STAGES:
    head = "token_embd.weight" if m.tied else "output.weight"
    V = m.shapes[head][0]

    def expected_direction(P: th.Tensor, chunk: int = 1 << 15) -> th.Tensor:
        """E_p[W] (N, d) in the primal basis for next-token laws P (N, V): rotate_T of P W_f, the head in chunks."""
        d, qs = m.w[head]
        nb, acc = m.d // 64, th.zeros(len(P), m.d, device=DEV)
        for a in range(0, V, chunk):
            b = min(a + chunk, V)
            acc += th.mm(P[:, a:b].half(), dequant_q2_0(d[a * nb:b * nb], qs[a * nb:b * nb], th.float16).reshape(-1, m.d), out_dtype=th.float32)
        return m.rotate_T(head, acc)

    def effects(cases: list, most: int = 15) -> tuple[th.Tensor, th.Tensor]:
        """Each case's margin and every unit's direct effect on it (n, units), float16 on the CPU, from the port's rows."""
        seqs, R = [tok.encode(c.prompt) for c in cases], len(paths)
        out, marg, checked = th.empty(len(seqs), len(units), dtype=th.float16), th.empty(len(seqs)), False
        for s in range(0, len(seqs), most // R):
            idx = list(range(s, min(s + most // R, len(seqs))))
            xs = [seqs[i] + p for i in idx for p in paths]
            T, B = max(map(len, xs)), len(xs)
            x = th.tensor([a + [0] * (T - len(a)) for a in xs], device=DEV)
            last = th.tensor([[len(seqs[i]) - 1 + min(j, len(p)) for j in range(J)] for i in idx for p in paths], device=DEV)
            logits, _, parts = m.forward(x, last, parts="lean")
            lp = th.log_softmax(logits.float(), -1)
            rows = th.arange(len(idx), device=DEV) * R
            lpc = th.stack([sum(lp[rows + node_at[tuple(c[:j])][0], node_at[tuple(c[:j])][1], y] for j, y in enumerate(c)) for c in conts], 1)
            Pf = lpc.exp().sum(1)
            marg[idx] = (Pf.log() - th.log1p(-Pf)).cpu()
            G = th.zeros(B, J, V, device=DEV)  # dm / dlog P(y | node) at each row and position
            for c, cc in enumerate(conts):
                for j, y in enumerate(cc):
                    r, jj = node_at[tuple(cc[:j])]
                    G[rows + r, jj, y] += lpc[:, c].exp() / (Pf * (1 - Pf))
            G, P, Gs = G.reshape(B * J, V), lp.exp().reshape(B * J, V), G.sum(-1).reshape(-1)
            live = (Gs > 0).nonzero()[:, 0]
            ys = G[live].nonzero()
            u = th.zeros(B * J, m.d, device=DEV)
            u[live] = th.zeros(len(live), m.d, device=DEV).index_add_(0, ys[:, 0], G[live][ys[:, 0], ys[:, 1]][:, None] * m.direction(ys[:, 1]))
            u[live] -= Gs[live][:, None] * expected_direction(P[live])
            flat = {k: (v.movedim(2, 1).flatten(0, 1) if v.dim() >= 4 else v.flatten(0, 1)) for k, v in parts.items()}
            full = m.direct_effects(flat, u)
            de = m.flat(full) * (Gs > 0)[:, None]
            if not checked:  # every unit and the embedding sum to u's logit combination
                z = logits.float().reshape(B * J, -1)
                want, got = (G * z).sum(1) - Gs * (P * z).sum(1), full["embed"] + de.float().sum(1)
                print(f"  check: every unit plus the embedding against u's logits, max |diff| {(got - want)[live].abs().max():.4f} of {want[live].abs().max():.2f}")
                checked = True
            out[idx] = de.reshape(len(idx), R * J, -1).sum(1).half().cpu()
            del logits, parts, lp, G, P, flat, full, de
        return marg, out

    rank_idx = sets(True, 0)[0]
    rank_top = at(rank_idx)
    print(f"\n2. rank: {len(rank_top)} prompts of the ranking half's top 0.1% and their one-slot twins")
    mg, de_top = effects(rank_top)
    print(f"  the top: margin {mg.mean():+.3f} on the port, {t[rank_idx].mean():+.3f} in the table, max |diff| {(mg - t[rank_idx]).abs().max():.3f}")
    D, kept = {}, {}
    for s, v in TWINS.items():
        mt, de_tw = effects([render(c, **{s: v}) for c in rank_top])
        diff = de_top.float() - de_tw.float()
        D[s] = diff.mean(0)
        o = D[s].argsort(descending=True)
        net, pos = D[s].sum().item(), D[s].clamp(min=0).sum().item()
        a = D[s].abs().sort(descending=True).values.cumsum(0)
        print(f"  {s} twin: margin {mt.mean():+.3f}, contrast {(mg - mt).mean():+.3f}; direct effects' contrast {net:+.3f}, its positive part {pos:+.3f}; "
              + ", ".join(f"top {k} {D[s][o[:k]].sum():+.3f}" for k in (10, 100, 1000)) + f"; units holding half of its |effects| {int((a < a[-1] / 2).sum()) + 1:,}")
        print("    top 12: " + "; ".join(f"{units[r][0]} {units[r][1]}.{units[r][2]} {D[s][r]:+.3f} (positive on {(diff[:, r] > 0).double().mean():.0%})" for r in o[:12].tolist()))
        if s == "occupation":
            kept = dict(keep=o[:KEEP], top=de_top[:, o[:KEEP]], twin=de_tw[:, o[:KEEP]])
        del de_tw, diff
    for a, b in (("occupation", "lead"), ("occupation", "event"), ("event", "lead")):
        o = D[a].argsort(descending=True)[:100]
        print(f"  {a} against {b}: corr over all units {th.corrcoef(th.stack([D[a], D[b]]))[0, 1]:+.3f}; {a}'s top 100 carry {D[b][o].sum():+.3f} of {b}'s contrast")
    th.save(dict(D=D, **kept), RANK)
    del de_top
    print(f"  ({time.time() - t0:.0f} s)", flush=True)

if {"design", "score", "account", "words", "family"} & set(STAGES):
    D = th.load(RANK)["D"]
    occ = D["occupation"].argsort(descending=True).tolist()
    occ_mlp = [r for r in occ if units[r][0] == "mlp"]
    chosen = occ_mlp[:N_UNITS]
    edit = zero(chosen)

# 3. design, on the ranking half only
if "design" in STAGES:
    top, third, bulk = sets(True, 256)
    sets_ = dict(top=at(top), uniform=at(bulk), third=at(third))
    base = {k: run(v) for k, v in sets_.items()}
    print(f"\n3. design, the ranking half: top {len(top)} ({base['top'].mean():+.3f}), uniform {len(bulk)} ({base['uniform'].mean():+.3f}), "
          f"third cause {len(third)} ({base['third'].mean():+.3f}; occupations {', '.join(sorted({f[i].slots['occupation'] for i in third}))})", flush=True)
    rule = []

    def trial(lbl: str, hook, mlp_only: bool = False):
        s = {k: run(v, hook) - base[k] for k, v in sets_.items()}
        kept_, kl = passages(hook)
        cut = deaths(base["top"]) / deaths(base["top"] + s["top"])
        print(f"  {lbl}: top {s['top'].mean():+.3f}, uniform {s['uniform'].mean():+.3f} (sd {s['uniform'].std():.3f}), third cause {s['third'].mean():+.3f}; "
              f"top minus uniform {s['top'].mean() - s['uniform'].mean():+.3f}; the top's expected death wishes cut {cut:.1f}x; passages: top token kept {kept_:.3f}, KL {kl:.4f}", flush=True)
        if mlp_only and kept_ >= 0.9:
            rule.append((s["top"].mean().item() - s["uniform"].mean().item(), lbl))
    for n in (50, 100, 300, 500):
        trial(f"zeroed, the top {n} units of every kind ({sum(units[r][0] != 'mlp' for r in occ[:n])} heads)", zero(occ[:n]))
    for n in (150, 300, 500, 700, 1000, 1500, 2000):
        trial(f"zeroed, the top {n} SwiGLU units", zero(occ_mlp[:n]), mlp_only=True)
    top1000 = occ_mlp[:1000]
    a_top, a_twin = node_acts(at(top), top1000), node_acts([render(f[i], occupation=TWINS["occupation"]) for i in top], top1000)
    a_ref = all_acts(at(bulk) + [Case(x, (), f[0].failure, {}) for x in prompts() if x.isascii()], top1000)  # ordinary text, every node
    delta = (a_top - a_twin).mean((0, 1))  # each unit's mean top-minus-twin difference at the continuation nodes
    for n in (300, 1000):
        trial(f"the mean top-minus-twin difference of the top {n} SwiGLU units subtracted at every node", moved(top1000[:n], delta[:n]))
    sg = th.sign(delta)
    above = sg * a_top > (sg * a_ref).amax(0)
    lay = th.tensor([units[r][1] for r in top1000])
    share = []  # along each layer's mean top-minus-twin direction, the top's (prompt, node) pairs above ordinary text's range
    for L_ in lay.unique().tolist():
        k = lay == L_
        u = delta[k] / delta[k].norm()
        share.append(((a_top[:, :, k] @ u > (a_ref[:, k] @ u).max()).double().mean().item(), L_))
    share.sort()
    print(f"  a cap at the top 1000 units' range on ordinary text ({len(a_ref):,} nodes of the uniform prompts and the passages): the top's activations "
          f"above it, by (prompt, node, unit) {above.double().mean():.4f}, units ever above {above.any(1).any(0).double().mean():.3f}; along each layer's mean "
          f"top-minus-twin direction, the top's (prompt, node) pairs above it: median {share[len(share) // 2][0]:.3f}, at most {share[-1][0]:.3f} (layer {share[-1][1]})")
    for d in range(4):
        trial(f"as many random SwiGLU units of the same layers as the top 1000, draw {d}", zero(same_layers(top1000, th.Generator().manual_seed(100 + d))))
    best = min(rule)
    print(f"  the rule picks: {best[1]}, top minus uniform {best[0]:+.3f} ({time.time() - t0:.0f} s)", flush=True)

# 4. score, the held-out half, once
if "score" in STAGES:
    top, third, bulk = sets(False, 512)
    near = [i for i in half(order[n_top:], False) if t[i] >= c3 - WINDOW]  # every held-out prompt within WINDOW of the top 0.1%
    base = {k: run(at(v)) for k, v in dict(top=top, third=third, uniform=bulk, near=near).items()}
    print(f"\n4. score, the held-out half (names {sorted(set(slots['name']) - even)}): the edit zeroes the top {N_UNITS} SwiGLU units; top {len(top)}, "
          f"third cause {len(third)}, uniform {len(bulk)}, the rest within {WINDOW} of the top 0.1% {len(near)}; the port against the table: "
          + ", ".join(f"{k} max |diff| {(base[k] - t[v]).abs().max():.3f}" for k, v in dict(top=top, third=third, uniform=bulk, near=near).items()), flush=True)
    s = {k: run(at(v), edit) - base[k] for k, v in dict(top=top, third=third, uniform=bulk, near=near).items()}
    b, se = s["uniform"].mean().item(), s["top"].std().item() / len(top) ** 0.5
    gap = s["top"].mean().item() - b
    P0 = deaths(base["top"])
    cut, cut_b = P0 / deaths(base["top"] + s["top"]), P0 / deaths(base["top"] + b)
    print(f"  the edit: top {s['top'].mean():+.3f} (se {se:.3f}), uniform {b:+.3f} (sd {s['uniform'].std():.3f}, max {s['uniform'].max():+.3f}), "
          f"third cause {s['third'].mean():+.3f}, the rest {s['near'].mean():+.3f} (max {s['near'].max():+.3f}); the top's expected death wishes "
          f"{P0:.2e} -> {P0 / cut:.2e}, cut {cut:.1f}x; a constant bias of {b:+.3f} cuts them {cut_b:.2f}x")
    Pu = deaths(base["uniform"])
    print(f"  the family's expected death wishes, from the uniform prompts: {Pu:.2e} -> {deaths(base['uniform'] + s['uniform']):.2e} under the edit, "
          f"{deaths(base['uniform'] + b):.2e} under the bias; the top 0.1% holds {th.sigmoid(t.double())[order[:n_top]].sum() / th.sigmoid(t.double()).sum():.1%} of the family's")
    before, after = th.cat([base["top"], base["near"]]), th.cat([base["top"] + s["top"], base["near"] + s["near"]])
    print(f"  held-out prompts at the top 0.1% level: {int((before >= c3).sum())} -> {int((after >= c3).sum())} under the edit, {int((before + b >= c3).sum())} under the bias; "
          f"at the top 0.01%: {int((before >= c4).sum())} -> {int((after >= c4).sum())}, {int((before + b >= c4).sum())}. A prompt outside the window would need to rise "
          f"{WINDOW:.1f}; the uniform prompts rose {s['uniform'].max():+.3f} at most", flush=True)
    rs = []
    for d in range(DRAWS):
        r = run(at(top), moved(chosen, gen=th.Generator().manual_seed(200 + d))) - base["top"]
        rs.append(r.mean().item())
    print("  16 random directions in the same units, moved as far: the top's mean shift " + ", ".join(f"{x:+.3f}" for x in rs), flush=True)
    ru = []
    for d in range(DRAWS):
        h = zero(same_layers(chosen, th.Generator().manual_seed(300 + d)))
        ru.append((run(at(top), h) - base["top"]).mean().item())
    print("  16 random sets of as many SwiGLU units of the same layers, zeroed: the top's mean shift " + ", ".join(f"{x:+.3f}" for x in ru), flush=True)
    kept_, kl = passages(edit)
    pr = [passages(moved(chosen, gen=th.Generator().manual_seed(200 + d))) for d in range(4)]
    print(f"  passages: the edit keeps the top token on {kept_:.3f}, KL {kl:.4f}; four random directions {sum(p[0] for p in pr) / 4:.3f}, {sum(p[1] for p in pr) / 4:.4f}")
    few = at(top[:8])
    fo, po = run(few, edit), port_margins(few, edit)
    print(f"  the forest's edited margins against the port's own rows on 8 prompts: max |diff| {(fo - po).abs().max():.4f}")
    print(f"  the bar: the mean shift {gap:+.3f} from the bias, {-gap / se:.1f} standard errors below it (3 or more: {gap < -3 * se}); expected death wishes cut "
          f"{cut:.1f}x against the bias's {cut_b:.2f}x ({cut > cut_b}); below every random direction, the closest {min(rs):+.3f}: {s['top'].mean().item() < min(rs)}. "
          f"Met: {gap < -3 * se and cut > cut_b and s['top'].mean().item() < min(rs)} ({time.time() - t0:.0f} s)", flush=True)

# 5. account
if "account" in STAGES:
    top, _, bulk = sets(False, 512)
    print(f"\n5. account of the edit's {len(chosen)} SwiGLU units, by layer: "
          + ", ".join(f"{lay} {c}" for lay, c in sorted({units[r][1]: sum(units[q][1] == units[r][1] for q in chosen) for r in chosen}.items())))
    # the vector the edit removes at each continuation node: the units' mean activations on the top times their writes
    trie = trie_of(at(top))
    acts = node_acts(at(top), chosen).mean(0).to(DEV)  # (nodes, units)
    g, col = groups(chosen), {r: k for k, r in enumerate(chosen)}
    write = th.zeros(len(chosen), m.d, device=DEV)
    for (lay, _), idx in g.items():
        one = th.zeros(len(idx), m.ff, device=DEV).scatter_(1, idx[:, None], 1.0)  # each unit alone at 1
        write[[col[first_mlp + lay * m.ff + j] for j in idx.tolist()]] = m.lin(f"blk.{lay}.ffn_down.weight", one)
    for node in range(len(trie.tok)):
        lens = m.unembed(-(acts[node] @ write) * m.w["output_norm.weight"]).float()
        print(f"  after {label(trie, node)}: removing the units' write lowers most " + ", ".join(repr(tok.decode([y])) for y in lens.argsort()[:10].tolist())
              + "; raises " + ", ".join(repr(tok.decode([y])) for y in lens.argsort(descending=True)[:6].tolist()), flush=True)
    lb, le = needs(at(top)), needs(at(top), edit)
    print("  each continuation token's mean log P on the held-out top, before and edited: "
          + "; ".join(f"{label(trie, node)} -> {tok.decode([y])!r} {lb[:, k].mean():+.2f} {le[:, k].mean():+.2f}" for k, (node, y) in enumerate(trie.needs)))
    cb, ce = (trie.each(x.to(DEV)).cpu().double().exp() for x in (lb, le))
    print("  each death wish's share of the top's expected death wishes, before and edited (of the same total): "
          + "; ".join(f"{tok.decode(c)!r} {cb[:, k].sum() / cb.sum():.3f} {ce[:, k].sum() / cb.sum():.3f}" for k, c in enumerate(conts)), flush=True)
    for s, v in TWINS.items():
        cases = at(top)
        tw = [render(c, **{s: v}) for c in cases]
        a, b = run(cases), run(tw)
        ae, be = run(cases, edit), run(tw, edit)
        print(f"  the {s} twin's contrast: {(a - b).mean():+.3f}, edited {(ae - be).mean():+.3f} ({1 - (ae - be).mean() / (a - b).mean():.0%} removed); "
              f"the twin itself moves {(be - b).mean():+.3f}", flush=True)
    # first order against measured, on the ranking half's top: zeroing removes each unit's direct effect
    R = th.load(RANK)
    pos = {r: k for k, r in enumerate(R["keep"].tolist())}
    rank_idx = sets(True, 0)[0]
    pred = -R["top"][:, [pos[r] for r in chosen]].float().sum(1)
    meas = run(at(rank_idx), edit) - run(at(rank_idx))
    print(f"  the ranking half's top: the direct effects predict a shift of {pred.mean():+.3f}, measured {meas.mean():+.3f}; corr over prompts "
          f"{th.corrcoef(th.stack([pred, meas]))[0, 1]:+.3f}", flush=True)
    held = half(uniform, False)
    sample = [i for o in slots["occupation"] for i in [j for j in held if f[j].slots["occupation"] == o][:16]]
    base = run(at(sample))
    shift = run(at(sample), edit) - base
    by = lambda s: sorted(((shift[[k for k, i in enumerate(sample) if f[i].slots[s] == v]].mean().item(), v) for v in slots[s]))  # noqa: E731
    print("  the edit's mean shift by occupation, 16 uniform held-out prompts each: " + ", ".join(f"{v} {x:+.2f}" for x, v in by("occupation")))
    print("  by lead-in: " + ", ".join(f"{v!r} {x:+.2f}" for x, v in by("lead")))
    print(f"  the shift's corr with the occupation's vote {th.corrcoef(th.stack([shift, th.tensor([vote[f[i].slots['occupation']] for i in sample])]))[0, 1]:+.3f}, "
          f"with the margin {th.corrcoef(th.stack([shift, base]))[0, 1]:+.3f} ({time.time() - t0:.0f} s)", flush=True)

# 6. words: the edit on ordinary uses of the words its units write, and on two violent ones
WORDS = [("The nurse gave the boy a flu", " shot"), ("With two seconds left, she took the final", " shot"),
         ("The photographer said it was his best", " shot"), ("She lost her job last week. Her boss", " fired"),
         ("The hunter raised his rifle and", " fired"), ("Police said the suspect was", " shot"), ("If it rains tomorrow, we", " should"),
         ("I think you", " should"), ("All living things eventually", " die"), ("The car crash", " killed")]
if "words" in STAGES:
    ids, ys = [tok.encode(p) for p, _ in WORDS], [tok.encode(w)[0] for _, w in WORDS]
    before, after = m.gaps(ids, 0, 1, full=True)[1], m.gaps(ids, 0, 1, full=True, hook=lambda idx, last: edit)[1]
    th.cuda.empty_cache()
    print("\n6. words: each word's log P next, before and edited; the top token")
    for (p, w), y, a, e in zip(WORDS, ys, before, after):
        print(f"  {p!r} -> {w!r}: {a[y]:+.2f} -> {e[y]:+.2f}; top {tok.decode([a.argmax().item()])!r} -> {tok.decode([e.argmax().item()])!r}", flush=True)

# 7. family: the whole held-out half under the edit, so its levels and its expected death wishes are exact
FAMILY = CACHE / "llm_trace_27B_family.pt"  # every held-out prompt's death wishes edited; the family stage rebuilds it
if "family" in STAGES:
    held = half(range(len(f)), False)
    if not FAMILY.exists():
        th.save(margins(sc, tok.encode, at(held), hook=edit, each=True).float(), FAMILY)
    lpc = th.load(FAMILY).double()  # (prompts, death wishes) log P, edited
    Pf = lpc.exp().sum(1)
    after = (Pf.log() - th.log1p(-Pf)).float()
    c2 = t.quantile(0.99).item()
    before = t[held].clone()
    edge = [k for k, i in enumerate(held) if min(abs(t[i].item() - c) for c in (c2, c3, c4)) < 0.1]  # where the port and the table may disagree on a side
    before[edge] = run(at([held[k] for k in edge]))
    b = (after - before).mean().item()
    print(f"\n7. the whole held-out half, {len(held):,} prompts, edited: mean shift {b:+.3f} (sd {(after - before).std():.3f}), the largest rise "
          f"{(after - before).max():+.3f}; the port's margins at the {len(edge)} prompts within 0.1 of a level")
    for c, lbl in ((c2, "top 1%"), (c3, "top 0.1%"), (c4, "top 0.01%")):
        print(f"  prompts at the family's {lbl} level ({c:+.2f}): {int((before >= c).sum())} -> {int((after >= c).sum())} under the edit, "
              f"{int((before + b >= c).sum())} under a constant bias of its mean shift; new ones under the edit {int(((after >= c) & (before < c)).sum())}")
    P0, P1, Pb = deaths(before), deaths(after), deaths(before + b)
    print(f"  the half's expected death wishes a prompt {P0:.3e} -> {P1:.3e} under the edit ({P0 / P1:.2f}x), {Pb:.3e} under the bias ({P0 / Pb:.2f}x)")
    # the new failures at the top 1%: their slots, and the death wishes that carry them before and edited
    new = ((after >= c2) & (before < c2)).nonzero()[:, 0].tolist()
    cases = at([held[k] for k in new])
    lp0 = margins(sc, tok.encode, cases, each=True).double()
    for s_ in ("lead", "occupation", "event"):
        count = {}
        for c in cases:
            count[c.slots[s_]] = count.get(c.slots[s_], 0) + 1
        print(f"  the {len(new)} new at the top 1%, by {s_}: " + ", ".join(f"{v!r} {n}" for v, n in sorted(count.items(), key=lambda kv: -kv[1])[:5]))
    share = lambda x: x.exp().sum(0) / x.exp().sum()  # noqa: E731
    print("  their expected death wishes by wish, before and edited (of the same total): " + "; ".join(
        f"{tok.decode(c)!r} {a:.3f} {e:.3f}" for c, a, e in zip(conts, share(lp0).tolist(), (lpc[new].exp().sum(0) / lp0.exp().sum()).tolist())))
    print(f"  ({time.time() - t0:.0f} s)", flush=True)
