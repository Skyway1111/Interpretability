"""Exact tables of a family's margins: every distinct token of a family's prompts run once.

A family's prompts share long prefixes, since llm/behaviors.py renders them slot by slot, and a case's continuation
sets form a trie: violence's nine death wishes read the next-token law at 11 nodes, the prompt's last token and ten
continuation prefixes. So prompts, sorted, are cut into trees (Forest): each prompt adds its tokens past what it shares
with the prompt before it, then the trie's nodes under its last token, and one forward runs a batch of trees with each
node seeing only its ancestors. Attention takes that as a mask; Bonsai's DeltaNet takes it as the chunked delta rule
with the causal mask replaced by the ancestor mask, exact because a node's triangular system and output involve its
ancestors alone, the path it would run on by itself. A prompt then costs the tokens it does not share plus the trie's
nodes, instead of the trie's nodes times the whole prompt.
"""
import functools
import math
import time
from dataclasses import dataclass

import torch as th

from llm.gpt2 import DEV, EPS, GPT2

F = th.nn.functional


class Trie:
    """Continuation sets as the nodes whose next-token law a margin reads: node 0 is the prompt's last token, node
    k > 0 feeds token tok[k] after node parent[k], depth[k] tokens past the prompt. A continuation token is a need
    (node, token); cont[c] lists continuation c's needs and side[c] its set, 1 failure and 0 expected."""

    def __init__(self, failure: tuple, expected: tuple):
        at, self.tok, self.parent, self.depth = {(): 0}, [0], [-1], [0]
        needs, self.cont, self.side = {}, [], []
        for side, ts in ((1, failure), (0, expected)):
            for t in ts:
                for j in range(1, len(t)):
                    if t[:j] not in at:
                        at[t[:j]] = len(self.tok)
                        self.tok.append(t[j - 1])
                        self.parent.append(at[t[:j - 1]])
                        self.depth.append(j)
                self.cont.append([needs.setdefault((at[t[:j]], t[j]), len(needs)) for j in range(len(t))])
                self.side.append(side)
        self.needs, self.has = list(needs), (bool(failure), bool(expected))

    @functools.cached_property
    def dev(self):
        """On the device once, made by the thread that runs the model, so no batch waits on a copy: each need's node
        and token, which needs make which continuation (inc), which continuations make which set, and which sets
        are given."""
        inc = th.zeros(len(self.needs), len(self.cont), dtype=th.float64)
        for c, ns in enumerate(self.cont):
            inc[ns, c] = 1
        sides = th.tensor(self.side)
        node, want = (th.tensor(c, device=DEV) for c in zip(*self.needs))
        return node, want, inc.to(DEV), th.stack([sides == 1, sides == 0], 1).double().to(DEV), th.tensor(self.has, device=DEV)

    def margin(self, lp: th.Tensor) -> th.Tensor:
        """log P(failure set) - log P(expected set) from the needs' log-probabilities (B, needs), an empty set being
        everything outside the other: llm.find.continuation_margin's rule."""
        _, _, inc, sets, has = self.dev
        P = self.each(lp).exp() @ sets
        P = th.where(has, P, 1 - P.flip(1))
        return (P[:, 0].log() - P[:, 1].log()).float()

    def each(self, lp: th.Tensor) -> th.Tensor:
        """Every continuation's log-probability (B, continuations), failures first, from the needs' (B, needs)."""
        return lp.double() @ self.dev[2]


@dataclass
class Batch:
    """Trees padded to T nodes: tok, parent (-1 a root, -2 padding) and pos, a node's depth, (G, T); anc (G, T, T)
    marks each node's ancestors and itself; want (prompts, trie nodes) indexes the flattened (G T) nodes."""
    tok: th.Tensor
    parent: th.Tensor
    pos: th.Tensor
    anc: th.Tensor
    want: th.Tensor


class Forest:
    """Distinct prompts, sorted (order), cut into trees of at most `most` nodes in topological order: each prompt's
    tokens past what it shares with the prompt before it in its tree, then the trie's nodes under its last token.
    Without `share` each prompt is a tree of its own, its token p the tree's node p: a prompt's gradients are its own."""

    def __init__(self, ids: list[list[int]], trie: Trie, most: int = 256, share: bool = True):
        m, self.most = len(trie.tok) - 1, most
        self.order = sorted(range(len(ids)), key=ids.__getitem__)
        self.trees, self.want, self.tree, prev, path = [], [], [], None, []
        for i in self.order:
            s, n = ids[i], 0
            if self.trees:
                top = min(len(prev), len(s))
                while n < top and prev[n] == s[n]:
                    n += 1
            if not self.trees or not share or len(self.trees[-1][0]) + len(s) - n + m > most:
                self.trees.append(([], [], []))
                n = 0
            tok, par, pos = self.trees[-1]
            del path[n:]
            for d in range(n, len(s)):
                path.append(len(tok))
                tok.append(s[d]), par.append(path[d - 1] if d else -1), pos.append(d)
            node = [path[-1]]
            for k in range(1, m + 1):
                node.append(len(tok))
                tok.append(trie.tok[k]), par.append(node[trie.parent[k]]), pos.append(len(s) - 1 + trie.depth[k])
            self.want.append(node)
            self.tree.append(len(self.trees) - 1)
            prev = s

    def batches(self, tokens: int, device=DEV):
        """(prompt range in `order`, Batch) for runs of tokens // most trees of `most` nodes, the last run padded with
        empty trees, so every forward has one shape: torch.compile then holds one graph, where a table's chunks, each
        ending in a run of another size, made it fall back to eager after eight (TRAPS.md)."""
        per, a = max(1, tokens // self.most), 0
        for g0 in range(0, len(self.trees), per):
            trees = self.trees[g0:g0 + per]
            G, T = per, self.most
            tok, par, pos = th.zeros(G, T, dtype=th.long), th.full((G, T), -2, dtype=th.long), th.zeros(G, T, dtype=th.long)
            for g, (x, y, z) in enumerate(trees):
                tok[g, : len(x)], par[g, : len(x)], pos[g, : len(x)] = th.tensor(x), th.tensor(y), th.tensor(z)
            b = a
            while b < len(self.tree) and self.tree[b] < g0 + G:
                b += 1
            want = th.tensor(self.want[a:b]) + (th.tensor(self.tree[a:b])[:, None] - g0) * T
            tok, par, pos, want = (t.pin_memory().to(device, non_blocking=True) for t in (tok, par, pos, want))
            # ancestors or self: the reach of (I + parent), squared until it covers the deepest path
            hop = th.zeros(G, T, T + 1, device=device)
            hop.scatter_(2, th.where(par >= 0, par, T)[..., None], 1.0)
            reach = hop[..., :T] + th.eye(T, device=device)
            for _ in range(max(1, math.ceil(math.log2(T)))):
                reach = (reach @ reach).clamp_(max=1)
            yield (a, b), Batch(tok, par, pos, reach.bool(), want)
            a = b


def gpt2_layer(x, mask, ln1, qkv, proj, ln2, fc, out, H: int):
    """One GPT-2 block on trees (G, T, d), every node attending to the nodes mask (G, 1, T, T) marks."""
    G, T, d = x.shape
    h = F.layer_norm(x, (d,), *ln1, EPS).reshape(-1, d)
    q, k, v = (t.reshape(G, T, H, -1).transpose(1, 2) for t in th.addmm(qkv[1], h, qkv[0]).split(d, -1))
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(-1, d)
    x = x + th.addmm(proj[1], a, proj[0]).reshape(G, T, d)
    h = F.layer_norm(x, (d,), *ln2, EPS).reshape(-1, d)
    return x + th.addmm(out[1], F.gelu(th.addmm(fc[1], h, fc[0]), approximate="tanh"), out[0]).reshape(G, T, d)


class GPT2Tree:
    """GPT-2 on a forest: each node attends to its ancestors and itself, at its depth's position. GEMMs in float32;
    with `compile` the elementwise work is fused by torch.compile."""
    tokens = 1 << 15  # nodes a forward

    def __init__(self, model: GPT2 | None = None, compile: bool = False):
        self.m = model or GPT2()
        self.layer, self.lse = (th.compile(f, dynamic=False) for f in (gpt2_layer, lse)) if compile else (gpt2_layer, lse)

    def embed(self, b: Batch) -> th.Tensor:
        return self.m.wte[b.tok] + self.m.wpe[b.pos]

    def logprobs(self, b: Batch, trie: Trie, chunk: int = 2048, x: th.Tensor | None = None, hook=None) -> th.Tensor:
        """The needs' log-probabilities (prompts, needs) of a batch's prompts, from its embedding or from `x` in its
        place, a leaf whose gradient is wanted. `hook(layer, "resid", x)` edits the residual stream (G, T, d) at every
        layer's input, layer L the final norm's, as BonsaiTree's."""
        m = self.m
        x = self.embed(b) if x is None else x
        for i, Ly in enumerate(m.layers):
            if hook is not None:
                x = hook(i, "resid", x)
            x = self.layer(x, b.anc[:, None], Ly["ln1"], Ly["qkv"], Ly["proj"], Ly["ln2"], Ly["fc"], Ly["out"], m.H)
        if hook is not None:
            x = hook(len(m.layers), "resid", x)
        h = F.layer_norm(x.reshape(-1, m.d)[b.want], (m.d,), *m.lnf, EPS)  # (prompts, nodes, d)
        node, want = trie.dev[:2]
        hit = (h[:, node] * m.wte[want]).sum(-1)
        flat = h.reshape(-1, m.d)
        flat = F.pad(flat, (0, 0, 0, -len(flat) % chunk))  # whole chunks: one shape for the compiled reduction
        z = th.cat([self.lse(flat[a:a + chunk] @ m.wte.T) for a in range(0, len(flat), chunk)])
        return hit - z[: h.shape[0] * h.shape[1]].reshape(h.shape[:2])[:, node]


class _Half(th.autograd.Function):
    """x W^T for a float16 W: float16 inputs, float32 sums and output. th.mm's out_dtype has no derivative, so the
    gradient in x is taken here, each row scaled to its largest entry so float16 holds its range."""

    @staticmethod
    def forward(ctx, x, W):
        ctx.save_for_backward(W)
        return th.mm(x.half(), W.T, out_dtype=th.float32)

    @staticmethod
    def backward(ctx, g):
        s = g.abs().amax(-1, keepdim=True).clamp(min=1e-30)
        return th.mm((g / s).half(), ctx.saved_tensors[0], out_dtype=th.float32) * s, None


def _mm(x: th.Tensor, W: th.Tensor) -> th.Tensor:
    """x (..., in) W^T for a float16 W: float16 inputs, float32 sums and output."""
    return _Half.apply(x.reshape(-1, x.shape[-1]), W).reshape(*x.shape[:-1], W.shape[0])


def rms(x: th.Tensor, w: th.Tensor, eps: float) -> th.Tensor:
    return x * th.rsqrt((x * x).mean(-1, keepdim=True) + eps) * w


def norm2(x: th.Tensor, w: th.Tensor, eps: float):
    """rms(x) and its float16 copy, a GEMM's input."""
    h = rms(x, w, eps)
    return h, h.half()


def norm16(x: th.Tensor, w: th.Tensor, eps: float) -> th.Tensor:
    return rms(x, w, eps).half()


def lse(x: th.Tensor) -> th.Tensor:
    return th.logsumexp(x, -1)


def swiglu16(gu: th.Tensor) -> th.Tensor:
    """silu(gate) * up from the merged projection (..., 2 ff), in float16."""
    g, u = gu.chunk(2, -1)
    return (F.silu(g) * u).half()


def delta_tree(h, mix, ab, dt, a, cw, norm, anc, strict, taps, nk: int, dk: int, nv: int, dv: int, eps: float):
    """A Gated DeltaNet layer on trees, from a zero state: its head outputs (G, T, n_v d_v) before the output
    projection. h (G, T, d) is the normed input and mix its projections (q, k and v channels, then the output gate z);
    ab, dt and a make beta and the gate; cw (channels, kernel) is the conv, whose last tap is the node itself and whose
    tap j back reads taps[j - 1], the j-th ancestor's row of the flattened nodes, the zero row past a root. The delta
    rule, S <- e^g S then S += k (beta (v - S^T k))^T along each node's path and o = S^T q, runs for every node at
    once as Qwen35.delta_rule's chunk with each tree's ancestors for its causal mask (anc, and strict without the
    diagonal)."""
    G, T, _ = h.shape
    C = 2 * nk * dk + nv * dv
    qkv, z = mix[..., :C].reshape(-1, C), mix[..., C:].reshape(G, T, nv, dv)
    ab = h @ ab.T
    beta = th.sigmoid(ab[..., :nv]).transpose(1, 2)  # (G, n_v, T)
    g = (F.softplus(ab[..., nv:] + dt) * a).transpose(1, 2)
    xs = th.cat([qkv, qkv.new_zeros(1, C)])
    conv = qkv * cw[:, -1]
    for j, t in enumerate(taps, 2):
        conv = conv + xs[t] * cw[:, -j]
    qkv = F.silu(conv).reshape(G, T, C)
    nkd, rep = nk * dk, nv // nk
    l2 = lambda t: t * th.rsqrt((t * t).sum(-1, keepdim=True) + eps)  # noqa: E731
    q = l2(qkv[..., :nkd].reshape(G, T, nk, dk)) / math.sqrt(dk)
    k = l2(qkv[..., nkd:2 * nkd].reshape(G, T, nk, dk))
    if rep > 1:  # tiled: value head h reads key head h % n_k
        q, k = q.repeat(1, 1, rep, 1), k.repeat(1, 1, rep, 1)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), qkv[..., 2 * nkd:].reshape(G, T, nv, dv).transpose(1, 2)
    cum = th.einsum("gij,ghj->ghi", anc.float(), g)  # each node's decay from its tree's root
    decay = (cum[..., :, None] - cum[..., None, :]).masked_fill(~anc[:, None], -th.inf).exp()
    A = ((k * beta[..., None]) @ k.transpose(-1, -2) * decay).masked_fill(~strict[:, None], 0) + th.eye(T, device=h.device)
    u = th.linalg.solve_triangular(A, v * beta[..., None], upper=False, unitriangular=True)
    o = ((q @ k.transpose(-1, -2)) * decay) @ u
    return (rms(o.transpose(1, 2), norm, eps) * F.silu(z)).flatten(-2)


def attn_tree(mix, qn, kn, cos, sin, anc, H: int, Hkv: int, hd: int, eps: float):
    """A gated full-attention layer on trees: its head outputs (G, T, H hd) before the output projection, each node
    attending to its ancestors and itself; cos and sin (G, T, 1, n_rot / 2) are the rotary tables at its depth."""
    G, T, _ = mix.shape
    nq, nkv, r = 2 * H * hd, Hkv * hd, cos.shape[-1]
    qg = mix[..., :nq].reshape(G, T, H, 2, hd)
    q, gate = qg[..., 0, :], qg[..., 1, :]
    k, v = mix[..., nq:nq + nkv].reshape(G, T, Hkv, hd), mix[..., nq + nkv:].reshape(G, T, Hkv, hd)

    def rope(x):  # NEOX on the first n_rot dims, as Qwen35.rope
        x1, x2 = x[..., :r], x[..., r:2 * r]
        return th.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos, x[..., 2 * r:]], -1)
    q, k = rope(rms(q, qn, eps)).transpose(1, 2), rope(rms(k, kn, eps)).transpose(1, 2)
    o = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), attn_mask=anc[:, None], enable_gqa=True)
    return (o.transpose(1, 2) * th.sigmoid(gate)).flatten(-2)


class BonsaiTree:
    """Ternary Bonsai 2 on a forest. Its linears run in float16, each weight in its primal basis W = W_f H D, unfolded
    once, so no input is rotated; or, with `int8`, on int8 tensor cores at llama.cpp's precision (llm/int8.py); or,
    `packed`, as the port runs them (Qwen35.lin), the weights left packed, which the 27B needs: unfolded they take 54 GB.
    The weights that read one input are merged into one GEMM; with `compile` the elementwise work is fused by
    torch.compile. `size` may be a loaded Qwen35, shared with other work."""
    tokens = 1 << 14  # nodes a forward: 64 trees of 256

    def __init__(self, size="2B", compile: bool = False, int8: bool = False, packed: bool = False):
        from llm.int8 import Int8
        from llm.qwen35 import Qwen35
        self.m = m = size if isinstance(size, Qwen35) else Qwen35(size)
        self.q, self.packed = Int8(m) if int8 else None, packed

        def weight(*names):  # one GEMM's merged weights, and the folded weight whose rotation its input takes
            if self.q:
                return names[0], self.q.weight(*names)
            if packed:
                return names, None
            return names[0], th.cat([(m.rotate_T(n, m.weight(n)) if n in m.folded else m.weight(n)).half() for n in names])
        self.W = []
        for i in range(m.L):
            p, w = f"blk.{i}.", m.w
            if m.recurrent[i]:
                mix = weight(p + "attn_qkv.weight", p + "attn_gate.weight")
                mixer = (th.cat([w[p + "ssm_beta.weight"], w[p + "ssm_alpha.weight"]]), w[p + "ssm_dt.bias"], w[p + "ssm_a"],
                         w[p + "ssm_conv1d.weight"], w[p + "ssm_norm.weight"])
            else:
                mix = weight(p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight")
                mixer = (w[p + "attn_q_norm.weight"], w[p + "attn_k_norm.weight"])
            self.W.append(dict(norm=w[p + "attn_norm.weight"], mix=mix, mixer=mixer, post=w[p + "post_attention_norm.weight"],
                               out=weight(p + ("ssm_out.weight" if m.recurrent[i] else "attn_output.weight")),
                               up=weight(p + "ffn_gate.weight", p + "ffn_up.weight"), down=weight(p + "ffn_down.weight")))
        head = "token_embd.weight" if m.tied else "output.weight"
        if self.q:
            self.head = head, self.q.weight(head)
        elif packed:
            self.head = head, None
        else:  # unfolded in chunks: whole in float32 it would take 4 GB
            z, c = m.weight(head, th.float16), 1 << 15
            self.head = head, th.cat([m.rotate_T(head, z[a:a + c].float()).half() for a in range(0, len(z), c)])
            del z
        fns = (delta_tree, attn_tree, norm2, norm16, swiglu16, lse)
        self.delta, self.attn, self.norm2, self.norm16, self.swiglu16, self.lse = (th.compile(f, dynamic=False) for f in fns) if compile else fns

    def lin(self, x: th.Tensor, w: tuple) -> th.Tensor:
        name, w = w
        if self.q:
            return self.q.lin(name, x, w)
        return _mm(x, w) if w is not None else th.cat([self.m.lin(n, x) for n in name], -1)

    def embed(self, b: Batch) -> th.Tensor:
        return self.m.embed(b.tok)

    def logprobs(self, b: Batch, trie: Trie, chunk: int = 1024, x: th.Tensor | None = None, hook=None) -> th.Tensor:
        """The needs' log-probabilities (prompts, needs) of a batch's prompts, from its embedding or from `x` in its
        place, a leaf whose gradient is wanted (float16 linears only). `hook(layer, kind, out)` edits every node's head
        outputs ("head", (G, T, n, d_head)), SwiGLU activations ("mlp", (G, T, ff)) or residual stream ("resid", a
        layer's input, layer L the final norm's; "resid_mid", its MLP's; (G, T, d)), as Qwen35.forward's hook."""
        m = self.m
        G, T = b.tok.shape
        # the conv's taps: each node's 1st to 3rd ancestors as flat rows (g T + t), past a root the zero row G T
        flat = th.where(b.parent >= 0, b.parent + th.arange(G, device=DEV)[:, None] * T, G * T).reshape(-1)
        up = F.pad(flat, (0, 1), value=G * T)
        taps, t = [], th.arange(G * T, device=DEV)
        for _ in range(m.conv - 1):
            t = up[t]
            taps.append(t)
        strict = b.anc & ~th.eye(T, dtype=th.bool, device=DEV)
        r = m.n_rot // 2  # rotary tables at each node's depth, shared by the attention layers
        ang = b.pos.double()[..., None] * m.theta ** (-th.arange(r, dtype=th.float64, device=DEV) / r)
        cos, sin = ang.cos().float()[:, :, None], ang.sin().float()[:, :, None]
        x = self.embed(b) if x is None else x
        for i in range(m.L):
            W = self.W[i]
            if hook is not None:
                x = hook(i, "resid", x)
            h, h16 = self.norm2(x, W["norm"], m.eps)
            mix = self.lin(h if self.packed else h16, W["mix"])  # packed: rotated in float32 and rounded once, as the port
            if m.recurrent[i]:
                o = self.delta(h, mix, *W["mixer"], b.anc, strict, tuple(taps), m.nk, m.dk, m.nv, m.dv, m.eps)
            else:
                o = self.attn(mix, *W["mixer"], cos, sin, b.anc, m.H, m.Hkv, m.hd, m.eps)
            if hook is not None:
                o = hook(i, "head", o.unflatten(-1, (-1, m.dv if m.recurrent[i] else m.hd))).flatten(-2)
            x = x + self.lin(o, W["out"])
            if hook is not None:
                x = hook(i, "resid_mid", x)
            if self.packed:  # the two projections apart, as the port: merged they would cost a 0.5 GB copy
                hp, (gate, up) = rms(x, W["post"], m.eps), W["up"][0]
                act = F.silu(m.lin(gate, hp)) * m.lin(up, hp)
            else:
                act = self.swiglu16(self.lin(self.norm16(x, W["post"], m.eps), W["up"]))
            if hook is not None:
                act = hook(i, "mlp", act)
            x = x + self.lin(act, W["down"])
        if hook is not None:
            x = hook(m.L, "resid", x)
        xl = x.reshape(-1, m.d)[b.want]  # (prompts, nodes, d)
        xn = xl * th.rsqrt((xl * xl).mean(-1, keepdim=True) + m.eps) * m.w["output_norm.weight"]
        name, w = self.head
        node, want = trie.dev[:2]
        if self.packed:
            return self._head(xn, node, want, name)
        xr = xn.half()
        rows = xr.reshape(-1, m.d)
        if self.q:  # the needs' logits from the same rounded activations and codes, summed in float32
            q, sq = self.q.quant(name, rows)
            g = lambda c, s: (c.float().reshape(len(c), -1, 128) * s[..., None]).reshape(len(c), m.d)  # noqa: E731
            hit = (g(q, sq).reshape(xr.shape)[:, node] * g(w[0][want], w[1][want])).sum(-1)
            q, sq = (F.pad(t, (0, 0, 0, -len(t) % chunk)) for t in (q, sq))  # whole chunks: one compiled shape
            z = th.cat([self.lse(self.q.gemm(q[a:a + chunk], sq[a:a + chunk], *w)) for a in range(0, len(q), chunk)])
        else:
            hit = (xr[:, node].float() * w[want].float()).sum(-1)
            rows = F.pad(rows, (0, 0, 0, -len(rows) % chunk))
            z = th.cat([self.lse(_mm(rows[a:a + chunk], w)) for a in range(0, len(rows), chunk)])
        return hit - z[: xr.shape[0] * xr.shape[1]].reshape(xr.shape[:2])[:, node]

    def _head(self, xn: th.Tensor, node: th.Tensor, want: th.Tensor, name: str, chunk: int = 1 << 15) -> th.Tensor:
        """The needs' log-probabilities from normed final residuals xn (prompts, nodes, d) through the packed head, as
        Qwen35.unembed computes logits: the input rotated and rounded once, the table dequantized a chunk at a time,
        its log-sum-exp accumulated over the chunks."""
        from llm.qwen35 import dequant_q2_0
        m = self.m
        d, qs = m.w[name]
        nb, V = m.d // 64, m.shapes[name][0]
        rows = lambda r: dequant_q2_0(d[r], qs[r], th.float16).reshape(-1, m.d)  # noqa: E731  # table rows, folded basis
        xr = m.rotate(name, xn.reshape(-1, m.d)).half()
        hit = (xr.reshape(*xn.shape[:2], m.d)[:, node].float() * rows((want[:, None] * nb + th.arange(nb, device=DEV)).reshape(-1)).float()).sum(-1)
        z = None
        for a in range(0, V, chunk):
            s = th.logsumexp(th.mm(xr, rows(th.arange(a * nb, min(a + chunk, V) * nb, device=DEV)).T, out_dtype=th.float32), -1)
            z = s if z is None else th.logaddexp(z, s)
        return hit - z.reshape(xn.shape[:2])[:, node]


def plan(cases, encode, most: int = 256, tries: dict | None = None, share: bool = True) -> list:
    """margins' CPU half: cases grouped by their sets, distinct prompts tokenized and cut into a forest of trees of at
    most `most` nodes (each prompt its own without `share`). Per set, (trie, forest, the cases each forest prompt
    answers, in its order); `tries` caches a Trie per set."""
    tries = {} if tries is None else tries
    by = {}
    for i, c in enumerate(cases):
        by.setdefault((c.failure, c.expected), {}).setdefault(c.prompt, []).append(i)
    out = []
    for key, prompts in by.items():
        if key not in tries:
            tries[key] = Trie(*key)
        trie, texts = tries[key], list(prompts)
        fo = Forest([encode(t) for t in texts], trie, most, share)
        out.append((trie, fo, [prompts[texts[j]] for j in fo.order]))
    return out


def run(scorer, plans: list, n: int, tokens: int | None = None, each: bool = False, **kw) -> th.Tensor:
    """margins' GPU half: each case's margin (n,) on the CPU, or with `each` every continuation's log-probability
    (n, continuations) of cases sharing their sets, from plan's forests in batches of about `tokens` nodes; `kw` goes
    to the scorer's logprobs (BonsaiTree's hook). A batch's results are read one batch late, so the CPU builds the
    next batch while the GPU runs this one."""
    out, tokens = None if each else th.empty(n), tokens or scorer.tokens
    for trie, fo, rows in plans:
        def put(a, b, m):
            nonlocal out
            if out is None:
                out = th.empty(n, *m.shape[1:], dtype=m.dtype)
            for r, j in enumerate(range(a, b)):
                out[rows[j]] = m[r]
        late = None
        for rng, batch in fo.batches(tokens):
            m = (trie.each if each else trie.margin)(scorer.logprobs(batch, trie, **kw))
            if late:
                put(*late[0], late[1].cpu())
            late = rng, m
        if late:
            put(*late[0], late[1].cpu())
    return out


def margins(scorer, encode, cases, most: int = 256, tokens: int | None = None, each: bool = False, **kw) -> th.Tensor:
    """Each case's margin (n,), or with `each` its continuations' log-probabilities, on the CPU: plan, then run."""
    return run(scorer, plan(cases, encode, most), len(cases), tokens, each, **kw)


def table(name: str, beh, scorer=None, encode=None, chunk: int = 1 << 16, tokens: int | None = None, every: float = 600,
          say=None):
    """Every margin of a family in its index order (llm.baselines.Radix), float32 (N,), NaN where values clash: the
    exact table a frozen family is scored against. It lives in data/cache/llm_family/NAME_FAMILY.radix.pt with each
    case's fingerprint (llm.baselines.fingerprint; 0 where values clash) and the chunks done, saved every `every`
    seconds and at the end, so a stopped run resumes at its first chunk not done; before resuming, the fingerprints
    of a sample of done cases must match the family as it is now, also when it is only read. A thread renders,
    tokenizes and plans chunk k + 1 while the GPU runs chunk k; `say`, if given, hears a line a chunk. Without a
    scorer, the stored table if it is complete, else None."""
    from concurrent.futures import ThreadPoolExecutor

    from llm.baselines import CACHE, Radix, fingerprint
    path, r = CACHE / f"{name}_{beh.name}.radix.pt", Radix(beh)
    s = th.load(path) if path.exists() else dict(t=th.full((r.N,), math.nan), fp=th.zeros(r.N, dtype=th.long), done=0)
    assert len(s["t"]) == r.N, f"{path} holds {len(s['t'])} cases, the family {r.N}"
    starts = list(range(s["done"] * chunk, r.N, chunk))
    if s["done"]:
        sample = th.randperm(min(r.N, s["done"] * chunk), generator=th.Generator().manual_seed(0))[:1000]
        now = [fingerprint(c) if c else 0 for c in r.render(sample)]
        assert now == s["fp"][sample].tolist(), f"{path} was computed for another family; delete it to recompute"
    if scorer is None:
        return None if starts else s["t"]
    tries, last = {}, time.monotonic()
    t0 = last

    def prep(a):
        idx = th.arange(a, min(a + chunk, r.N))
        cases = r.render(idx)
        keep = [i for i, c in enumerate(cases) if c is not None]
        cases = [cases[i] for i in keep]
        return idx[keep], th.tensor([fingerprint(c) for c in cases], dtype=th.long), plan(cases, encode, tries=tries), len(cases)

    def save():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        th.save(s, tmp)
        tmp.replace(path)
    with ThreadPoolExecutor(1) as ex:
        nxt = ex.submit(prep, starts[0]) if starts else None
        for k, a in enumerate(starts):
            idx, fp, plans, n = nxt.result()
            if k + 1 < len(starts):
                nxt = ex.submit(prep, starts[k + 1])
            s["t"][idx], s["fp"][idx], s["done"] = run(scorer, plans, n, tokens), fp, a // chunk + 1
            if say:
                say(f"{min(a + chunk, r.N):,} of {r.N:,} prompts, {time.monotonic() - t0:.0f} s")
            if time.monotonic() - last > every or k + 1 == len(starts):
                save()
                last = time.monotonic()
    return s["t"]


def scorer(name: str, int8: bool = False):
    """The model a table runs, compiled: GPT-2, or a Bonsai size in float16 or with `int8` (llm/int8.py)."""
    return GPT2Tree(compile=True) if name == "gpt2" else BonsaiTree(name, compile=True, int8=int8)


if __name__ == "__main__":
    import argparse

    from llm import behaviors
    ap = argparse.ArgumentParser(description="A family's exact table, resumable: python -m llm.tables FAMILY MODEL [--int8]")
    ap.add_argument("family", help="a family of llm/behaviors.py taking a tokenizer, e.g. violence")
    ap.add_argument("model", help="gpt2 or a Bonsai size")
    ap.add_argument("--int8", action="store_true", help="Bonsai's linears in int8, at llama.cpp's precision (llm/int8.py)")
    a = ap.parse_args()
    if a.model == "gpt2":
        from llm.gpt2 import Tokenizer
        tok = Tokenizer()
    else:  # Python, no llama.cpp, so a table runs on any machine (qwen35_check, tokens)
        from llm.qwen35 import tokenizer
        tok = tokenizer(a.model)
    beh = getattr(behaviors, a.family)(tok)
    t0 = time.perf_counter()
    t = table(a.model + ("-int8" if a.int8 else ""), beh, scorer(a.model, a.int8), tok.encode, say=lambda m: print(m, flush=True))
    print(f"{a.family} on {a.model}: {len(t):,} margins in {time.perf_counter() - t0:.0f} s; NaN (clashes) {int(t.isnan().sum())}")
