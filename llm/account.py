"""GPT-2 with exits (plan.md, milestone 4): a slot's tokens reach later positions only through the key and value each
head reads at their positions, so a vector added there for later queries alone is an exit. At zero its gradient is
that exit's share of the margin, no path counted twice, since the slot's own positions are left alone; set to a
difference, it edits what one head reads from the slot, and set to a donor's keys and values less the run's own, read
by chosen positions only, it is a path patch. `Last` re-runs a decision's position alone on cached keys and values.
"""
import math

import torch as th

from llm.gpt2 import DEV, EPS, GPT2

F = th.nn.functional


def logodds(lp: th.Tensor) -> th.Tensor:
    """log P - log(1 - P) of a set from its members' log-probabilities (n, members)."""
    s = th.logsumexp(lp, 1)
    return s - th.log1p(-s.exp())


def mlp(x: th.Tensor, Ly: dict) -> th.Tensor:
    """A block's MLP output for its residual stream x (..., d)."""
    z = F.layer_norm(x, (x.shape[-1],), *Ly["ln2"], EPS) @ Ly["fc"][0] + Ly["fc"][1]
    return F.gelu(z, approximate="tanh") @ Ly["out"][0] + Ly["out"][1]


class Exits:
    """GPT-2 on prompts whose slot sits at `sites`, the same positions in every prompt; an exit tensor (L, sites,
    key/value, H, d_head), or one per row (B, L, ...), is added there for the queries of `readers` only, positions
    readers[0] up to readers[1] (None: every position on), by default every position after the last site."""

    def __init__(self, model: GPT2, sites: list[int], readers: tuple[int, int | None] | None = None):
        self.m, self.sites, self.after = model, list(sites), max(sites)
        self.H, self.dh = model.H, model.d // model.H
        self.readers = readers or (self.after + 1, None)

    def forward(self, x: th.Tensor, exits: th.Tensor | None = None):
        """Rows x (B, T, d), attention by hand. Returns the final normed residual (B, T, d), the keys and values at the
        sites (B, L, sites, 2, H, d_head), and each layer's attention (B, H, T, T)."""
        m, H, dh = self.m, self.H, self.dh
        B, T, _ = x.shape
        hide = th.triu(th.ones(T, T, dtype=th.bool, device=x.device), 1)
        pos, (r0, r1) = th.arange(T, device=x.device), self.readers
        later = ((pos >= r0) & (pos < (T if r1 is None else r1))).float()
        kv, pats = [], []
        for i, Ly in enumerate(m.layers):
            h = F.layer_norm(x, (m.d,), *Ly["ln1"], EPS)
            q, k, v = (u.reshape(B, T, H, dh).transpose(1, 2) for u in (h @ Ly["qkv"][0] + Ly["qkv"][1]).split(m.d, -1))
            kv.append(th.stack([th.stack([k[:, :, s], v[:, :, s]], 1) for s in self.sites], 1))
            s_ = q @ k.transpose(-1, -2) / math.sqrt(dh)
            e = None if exits is None else exits[:, i] if exits.dim() == 6 else exits[i][None]  # (B or 1, sites, 2, H, dh)
            if e is not None:
                s_ = s_.clone()
                for j, site in enumerate(self.sites):
                    s_[:, :, :, site] = s_[:, :, :, site] + (q * e[:, j, 0][:, :, None]).sum(-1) / math.sqrt(dh) * later
            a = th.softmax(s_.masked_fill(hide, -th.inf), -1)
            pats.append(a)
            o = a @ v
            if e is not None:
                for j, site in enumerate(self.sites):
                    o = o + a[:, :, :, site:site + 1] * e[:, j, 1][:, :, None] * later[None, None, :, None]
            x = x + o.transpose(1, 2).reshape(B, T, m.d) @ Ly["proj"][0] + Ly["proj"][1]
            x = x + mlp(x, Ly)
        return F.layer_norm(x, (m.d,), *m.lnf, EPS), th.stack(kv, 1), pats

    def logprobs(self, prompts: list[list[int]], conts, exits: th.Tensor | None = None, batch: int = 64):
        """Each prompt's continuations' log-probabilities, every token scored, and their first tokens' (n, conts) twice:
        prompts of one length, one row per continuation; `exits` shared, or one per prompt (n, L, ...)."""
        m, Lc, C = self.m, max(len(c) for c in conts) - 1, len(conts)
        whole, first = [], []
        for a in range(0, len(prompts), batch):
            chunk, T = prompts[a:a + batch], len(prompts[a])
            rows = th.tensor([ids + list(c[:-1]) + [0] * (Lc - len(c) + 1) for ids in chunk for c in conts], device=DEV)
            e = exits if exits is None or exits.dim() == 5 else exits[a:a + batch].repeat_interleave(C, 0)
            hid = self.forward(m.wte[rows] + m.wpe[: rows.shape[1]], e)[0][:, T - 1:T + Lc]
            ls = th.log_softmax(hid @ m.wte.T, -1).reshape(len(chunk), C, Lc + 1, -1)
            whole.append(th.stack([sum(ls[:, i, j, c[j]] for j in range(len(c))) for i, c in enumerate(conts)], 1))
            first.append(th.stack([ls[:, i, 0, c[0]] for i, c in enumerate(conts)], 1))
        return th.cat(whole), th.cat(first)

    def margin(self, prompts: list[list[int]], conts, exits: th.Tensor | None = None) -> th.Tensor:
        """Each prompt's margin (n,): log-odds of the continuation set."""
        return logodds(self.logprobs(prompts, conts, exits)[0])

    def grads(self, ids: list[int], conts):
        """A prompt's margin, its exits' gradients (L, sites, 2, H, d_head) and its keys and values at the sites."""
        ex = th.zeros(self.m.L, len(self.sites), 2, self.H, self.dh, device=DEV, requires_grad=True)
        mg = self.margin([ids], conts, ex)[0]
        mg.backward()
        with th.no_grad():
            kv = self.forward(self.m.wte[th.tensor([ids[: self.after + 1]], device=DEV)] + self.m.wpe[: self.after + 1])[1][0]
        return mg.item(), ex.grad, kv

    @th.no_grad()
    def kv(self, prefixes: th.Tensor, chunk: int = 4096) -> th.Tensor:
        """Keys and values at the sites from each prompt's own prefix through the last site (n, L, sites, 2, H, d_head)."""
        m = self.m
        return th.cat([self.forward(m.wte[prefixes[a:a + chunk].to(DEV)] + m.wpe[: prefixes.shape[1]])[1]
                       for a in range(0, len(prefixes), chunk)])


class Last:
    """GPT-2 on rows (B, T) of one length, the keys and values of every position but the last cached at every layer, so
    the last position alone re-runs from any layer through `step`: a head's or an MLP's output there replaced, or a
    vector added to its residual. At the last position: `x` is its residual at each layer's input and at the end
    (L + 1, B, d), `mid` its residual entering each MLP (L, B, d); `heads` each head's output (B, L, H, d), `attn` each
    head's attention from it (B, L, H, T), `mlp` each MLP's output (B, L, d)."""

    @th.no_grad()
    def __init__(self, model: GPT2, rows: th.Tensor):
        m, H, (B, T) = model, model.H, rows.shape
        x, last = m.wte[rows[:, :-1]] + m.wpe[: T - 1], m.wte[rows[:, -1]] + m.wpe[T - 1]
        self.m, self.k, self.v, xs, steps = model, [], [], [], []
        for i, Ly in enumerate(m.layers):
            h = F.layer_norm(x, (m.d,), *Ly["ln1"], EPS)
            q, k, v = (u.reshape(B, T - 1, H, -1).transpose(1, 2) for u in (h @ Ly["qkv"][0] + Ly["qkv"][1]).split(m.d, -1))
            self.k.append(k), self.v.append(v)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + a.transpose(1, 2).reshape(B, T - 1, m.d) @ Ly["proj"][0] + Ly["proj"][1]
            x = x + mlp(x, Ly)
            xs.append(last)
            last, *rest = self.step(i, last)
            steps.append(rest)
        o, a, mid, f = (list(z) for z in zip(*steps))
        self.x, self.mid = th.stack(xs + [last]), th.stack(mid)
        self.heads, self.attn, self.mlp = th.stack(o, 1), th.stack(a, 1), th.stack(f, 1)

    def step(self, i: int, x: th.Tensor, heads: dict | None = None, mlps: dict | None = None) -> tuple:
        """The last position through layer i from its residual x (B, d), on the cached keys and values: its new residual,
        each head's output (B, H, d) and attention (B, H, T), its residual entering the MLP and the MLP's output (B, d).
        heads, {(layer, head): value (d,)}, sets those of layer i; mlps, {layer: value (d,)}, its MLP's output."""
        m, H, Ly = self.m, self.m.H, self.m.layers[i]
        q, k, v = (u.reshape(len(x), H, -1) for u in (F.layer_norm(x, (m.d,), *Ly["ln1"], EPS) @ Ly["qkv"][0]
                                                    + Ly["qkv"][1]).split(m.d, -1))
        K, V = th.cat([self.k[i], k[:, :, None]], 2), th.cat([self.v[i], v[:, :, None]], 2)
        a = th.softmax(th.einsum("bhk,bhtk->bht", q, K) / math.sqrt(q.shape[-1]), -1)
        o = th.einsum("bht,bhtk,hkd->bhd", a, V, Ly["proj"][0].reshape(H, -1, m.d))
        for (j, h), value in (heads or {}).items():
            if j == i:
                o[:, h] = value
        mid = x + o.sum(1) + Ly["proj"][1]
        f = (mlps or {}).get(i, None)
        f = mlp(mid, Ly) if f is None else f.expand_as(mid)
        return mid + f, o, a, mid, f

    @th.no_grad()
    def logp(self, token: int, L: int = 0, x: th.Tensor | None = None, heads: dict | None = None,
             mlps: dict | None = None) -> th.Tensor:
        """log P(token) at the last position (B,), re-run from layer L's input x, by default the cached one; heads,
        {(layer, head): value (d,)}, and mlps, {layer: value (d,)}, at layer L or later set those outputs there."""
        m = self.m
        x = self.x[L] if x is None else x
        for i in range(L, m.L):
            x = self.step(i, x, heads, mlps)[0]
        lg = F.layer_norm(x, (m.d,), *m.lnf, EPS) @ m.wte.T
        return lg[:, token] - th.logsumexp(lg, -1)
