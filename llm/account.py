"""GPT-2 with exits (plan.md, milestone 4): a slot's tokens reach later positions only through the key and value each
head reads at their positions, so a vector added there for later queries alone is an exit. At zero its gradient is
that exit's share of the margin, no path counted twice, since the slot's own positions are left alone; set to a
difference, it edits what one head reads from the slot.
"""
import math

import torch as th

from llm.gpt2 import DEV, EPS, GPT2

F = th.nn.functional


def logodds(lp: th.Tensor) -> th.Tensor:
    """log P - log(1 - P) of a set from its members' log-probabilities (n, members)."""
    s = th.logsumexp(lp, 1)
    return s - th.log1p(-s.exp())


class Exits:
    """GPT-2 on prompts whose slot sits at `sites`, the same positions in every prompt; an exit tensor (L, sites,
    key/value, H, d_head), or one per row (B, L, ...), is added there for queries after the last site only."""

    def __init__(self, model: GPT2, sites: list[int]):
        self.m, self.sites, self.after = model, list(sites), max(sites)
        self.H, self.dh = model.H, model.d // model.H

    def forward(self, x: th.Tensor, exits: th.Tensor | None = None):
        """Rows x (B, T, d), attention by hand. Returns the final normed residual (B, T, d), the keys and values at the
        sites (B, L, sites, 2, H, d_head), and each layer's attention (B, H, T, T)."""
        m, H, dh = self.m, self.H, self.dh
        B, T, _ = x.shape
        hide = th.triu(th.ones(T, T, dtype=th.bool, device=x.device), 1)
        later = (th.arange(T, device=x.device) > self.after).float()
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
            z = F.layer_norm(x, (m.d,), *Ly["ln2"], EPS) @ Ly["fc"][0] + Ly["fc"][1]
            x = x + F.gelu(z, approximate="tanh") @ Ly["out"][0] + Ly["out"][1]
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
