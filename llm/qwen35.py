"""Ternary Bonsai 2 (llama.cpp's `qwen35`) in plain torch, read from PrismML's Q2_0 GGUF files as data.

GGUF: a little-endian header (magic, version, tensor and key counts), typed key-value metadata, tensor infos (name,
dims innermost first, ggml type, offset), then the tensors from the next `general.alignment` boundary. Read here
without the gguf package. Q2_0 (ggml-common.h): blocks of 64 weights along a row, an fp16 scale d and 16 bytes of
2-bit codes q, weight j at bits 2(j % 4) of byte j / 4, value (q - 1) d; ternary files use q in {0, 1, 2}.

The model, as llama.cpp b11706 runs it (src/models/qwen35.cpp, delta-net-base.cpp): layers alternate Gated DeltaNet
(linear attention) and, every `full_attention_interval`-th, gated full attention; each is x += mixer(rms(x)), then
x += SwiGLU(rms(x)). GGUF conventions (conversion/qwen.py): norm weights are stored with HF's +1 already added
(the DeltaNet output norm excepted), ssm_a = -exp(A_log), and with fewer key than value heads the value heads are in
tiled order (head h reads key head h % n_k), which ggml's broadcast gives; heads here are numbered in that order.
Hadamard contract (prism.hadamard.*, llama-model.cpp and llama-graph.cpp): every Q2_0 weight W_f is folded, W = W_f H D,
so a linear computes W_f (H (s * x)), H the normalized Sylvester-Hadamard in blocks of `block_size` along the input and
s the +-1 signs for the input width; ssm_out's input goes from tiled to grouped head order first (gdn_v_grouped). The
embedding table holds latent rows z: the lookup is s * (H z). The output head is the same table (tied_output, version
2) or, in the 27B's version 1, its own folded output.weight.
Weights stay packed on the device and are dequantized one matrix at a time: 4B peaks near 2 GiB.
"""
import math
import mmap
import re
import struct
from pathlib import Path

import torch as th

from llm.gpt2 import Tokenizer
from llm.server import MODELS

DEV = "cuda" if th.cuda.is_available() else "cpu"

# ggml type id -> (name, weights per block, bytes per block): the types Bonsai's files hold
GGML = {0: ("F32", 1, 4), 30: ("BF16", 1, 2), 42: ("Q2_0", 64, 18)}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class GGUF:
    """Metadata as a dict, tensor infos by name, and each tensor's raw bytes as a uint8 view of the mapped file."""

    def __init__(self, path: Path):
        with open(path, "rb") as f:
            self.mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)  # copy-on-write: frombuffer needs a writable buffer
        self.pos = 0
        magic, version, n_tensors, n_kv = struct.unpack_from("<4sIQQ", self.mm, 0)
        if magic != b"GGUF" or version != 3:
            raise ValueError(f"{path} is not a GGUF v3 file")
        self.pos = 24
        self.meta = {}
        for _ in range(n_kv):
            key = self._str()
            self.meta[key] = self._value(self._u("<I"))
        self.infos = {}
        for _ in range(n_tensors):
            name = self._str()
            dims = [self._u("<Q") for _ in range(self._u("<I"))]
            kind, off = self._u("<I"), self._u("<Q")
            self.infos[name] = (kind, tuple(reversed(dims)), off)  # torch order: outermost first
        align = self.meta.get("general.alignment", 32)
        self.data = -(-self.pos // align) * align

    def _u(self, fmt):
        (v,) = struct.unpack_from(fmt, self.mm, self.pos)
        self.pos += struct.calcsize(fmt)
        return v

    def _str(self) -> str:
        n = self._u("<Q")
        s = self.mm[self.pos : self.pos + n].decode("utf-8", errors="replace")
        self.pos += n
        return s

    def _value(self, t):
        if t == 8:
            return self._str()
        if t == 9:
            et, n = self._u("<I"), self._u("<Q")
            if et in SCALAR:
                fmt = f"<{n}{SCALAR[et][1]}"
                v = list(struct.unpack_from(fmt, self.mm, self.pos))
                self.pos += struct.calcsize(fmt)
                return v
            return [self._value(et) for _ in range(n)]
        return self._u(SCALAR[t])

    def raw(self, name: str) -> th.Tensor:
        kind, shape, off = self.infos[name]
        _, per, size = GGML[kind]
        n = math.prod(shape) // per * size
        return th.frombuffer(self.mm, dtype=th.uint8, count=n, offset=self.data + off)

    def tensor(self, name: str, device: str = DEV) -> th.Tensor:
        """The tensor dequantized to float32 on the device, in torch order (a weight is (out, in))."""
        kind, shape, _ = self.infos[name]
        r = self.raw(name).to(device)
        if kind == 42:
            return dequant_q2_0(*split_q2_0(r)).reshape(shape)
        return (r.view(th.bfloat16).float() if kind == 30 else r.view(th.float32)).reshape(shape)


def split_q2_0(r: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
    """Raw Q2_0 bytes -> (scales (nb,) float32, codes (nb, 16) uint8)."""
    b = r.reshape(-1, 18)
    return b[:, :2].contiguous().view(th.float16).float().reshape(-1), b[:, 2:].contiguous()


def _dequant(d: th.Tensor, qs: th.Tensor, dtype: th.dtype) -> th.Tensor:
    q = th.stack([qs & 3, qs >> 2 & 3, qs >> 4 & 3, qs >> 6], -1).reshape(len(qs), 64)
    return ((q.to(dtype) - 1) * d[:, None].to(dtype)).reshape(-1)


_dequant_gpu = th.compile(_dequant, dynamic=True)  # one fused kernel: it reads 0.28 bytes a weight and writes one value


def dequant_q2_0(d: th.Tensor, qs: th.Tensor, dtype: th.dtype = th.float32) -> th.Tensor:
    """(nb,) scales and (nb, 16) codes -> (nb * 64,) weights (q - 1) d, exact in float16 since the scales are."""
    return (_dequant_gpu if qs.is_cuda else _dequant)(d, qs, dtype)


def _mm(x: th.Tensor, W: th.Tensor) -> th.Tensor:
    """x (..., in) W^T in float32; a float16 or bfloat16 W multiplies x in its dtype with float32 sums. Under
    autograd the product is rounded to W's dtype, since out_dtype has no derivative."""
    if W.dtype not in (th.float16, th.bfloat16):
        return x @ W.T
    if x.requires_grad and th.is_grad_enabled():
        return (x.to(W.dtype) @ W.T).float()
    return th.mm(x.reshape(-1, x.shape[-1]).to(W.dtype), W.T, out_dtype=th.float32).reshape(*x.shape[:-1], W.shape[0])


class _Folded(th.autograd.Function):
    """A folded linear with a gradient in x: the weight dequantized forward and again backward, never saved, so a
    backward through the 27B holds no float16 copy of its weights (27 GB). The gradient's rows are scaled to their
    largest entry before the float16 GEMM, as llm/tables.py's _Half."""

    @staticmethod
    def forward(ctx, x, model, name):
        ctx.model, ctx.name = model, name
        return _mm(model.rotate(name, x), model.weight(name, th.float16))

    @staticmethod
    def backward(ctx, g):
        m, flat = ctx.model, g.reshape(-1, g.shape[-1])
        s = flat.abs().amax(-1, keepdim=True).clamp(min=1e-30)
        gx = th.mm((flat / s).half(), m.weight(ctx.name, th.float16), out_dtype=th.float32) * s
        return m.rotate_T(ctx.name, gx.reshape(*g.shape[:-1], -1)), None, None


def hadamard(n: int, device) -> th.Tensor:
    """The normalized Sylvester-Hadamard matrix of order n (a power of 2): (-1)^popcount(r & c) / sqrt(n); symmetric."""
    i = th.arange(n, device=device)
    bits = i[:, None] & i[None, :]
    parity = th.zeros_like(bits)
    while bits.any():
        parity ^= bits & 1
        bits = bits >> 1
    return (1 - 2 * parity).float() / math.sqrt(n)


# llama.cpp's qwen35 pre-tokenizer (src/llama-vocab.cpp) on ASCII text, where \p{L} and \p{M} are letters, \p{N} digits
QWEN35_PAT = re.compile(r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]"
                        r"| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def tokenizer(size: str = "2B") -> Tokenizer:
    """Bonsai's tokenizer for ASCII text in Python, no llama.cpp: byte-level BPE on the GGUF's tokens and merges, split
    by the qwen35 pattern. It matches bonsai-margins' on every prompt of both violence families (qwen35_check)."""
    m = GGUF(MODELS[size]).meta
    return Tokenizer(vocab={t: i for i, t in enumerate(m["tokenizer.ggml.tokens"])}, merges=m["tokenizer.ggml.merges"], pat=QWEN35_PAT)


def rms(x: th.Tensor, w: th.Tensor, eps: float) -> th.Tensor:
    return x * th.rsqrt((x * x).mean(-1, keepdim=True) + eps) * w


class Qwen35:
    def __init__(self, size: str = "2B", device: str = DEV):
        if th.device(device).type == "cuda":  # past free memory Windows spills into shared memory, many times slower (TRAPS.md): fail at once instead
            free, total = th.cuda.mem_get_info()
            th.cuda.set_per_process_memory_fraction(min(1.0, (free + th.cuda.memory_reserved() - (1 << 29)) / total))
        g = GGUF(MODELS[size])
        m, a = g.meta, g.meta["general.architecture"]
        hp = lambda k, default=None: m.get(f"{a}.{k}", default)  # noqa: E731
        self.size, self.device, self.L, self.half = size, device, hp("block_count"), th.float16  # half: the linears' GEMM dtype
        self.d, self.ff, self.eps = hp("embedding_length"), hp("feed_forward_length"), hp("attention.layer_norm_rms_epsilon")
        self.H, self.Hkv, self.hd = hp("attention.head_count"), hp("attention.head_count_kv"), hp("attention.key_length")
        assert hp("attention.value_length") == self.hd
        self.n_rot, self.theta = hp("rope.dimension_count"), hp("rope.freq_base")
        self.dk, self.nk, self.nv = hp("ssm.state_size"), hp("ssm.group_count"), hp("ssm.time_step_rank")
        self.dv, self.conv = hp("ssm.inner_size") // self.nv, hp("ssm.conv_kernel")
        # gaps' tokens a forward: about 16 bytes a token per unit of d + 3 ff (the SwiGLU's widths, rotated), near 1.5 GiB
        self.tokens = (3 << 29) // (16 * (self.d + 3 * self.ff))
        rec = hp("attention.recurrent_layers")
        self.recurrent = [bool(r) for r in rec[: self.L]] if rec else [(i + 1) % hp("full_attention_interval", 4) != 0 for i in range(self.L)]
        self.attn_layers = [i for i in range(self.L) if not self.recurrent[i]]
        self.delta_layers = [i for i in range(self.L) if self.recurrent[i]]
        # the Hadamard contract
        # version 2 ties the head to the latent embedding; version 1 (the 27B) folds a separate output.weight like any
        # other linear (llama-model.cpp, load_hparams_hadamard)
        self.tied = m["prism.hadamard.version"] == 2
        assert m["prism.hadamard.version"] in (1, 2) and bool(m.get("prism.hadamard.tied_output", False)) == self.tied
        assert ("output.weight" in g.infos) != self.tied
        assert m["prism.hadamard.transform"] == "normalized-sylvester-walsh-hadamard" and m["prism.hadamard.axis"] == "input-last-dimension"
        assert m["prism.hadamard.sign_mode"] == "explicit" and m["prism.hadamard.inverse_weight_names"] == ["token_embd.weight"]
        self.bs = m["prism.hadamard.block_size"]
        self.Hm = hadamard(self.bs, device)
        vals, self.signs, off = m["prism.hadamard.sign_values"], {}, 0
        for w in m["prism.hadamard.sign_widths"]:
            self.signs[w] = th.tensor(vals[off : off + w], dtype=th.float32, device=device)
            off += w
        assert off == len(vals)
        self.folded = set(m["prism.hadamard.weight_names"]) | {"token_embd.weight"}
        self.grouped = bool(m.get("prism.hadamard.gdn_v_grouped", False)) and self.nv != self.nk
        assert all(k == 42 for n, (k, _, _) in g.infos.items() if n in self.folded)
        assert all(k in (0, 30) for n, (k, _, _) in g.infos.items() if n not in self.folded)
        # weights: Q2_0 packed (scales, codes), the rest float32
        self.shapes = {n: s for n, (_, s, _) in g.infos.items()}
        self.w = {n: split_q2_0(g.raw(n).to(device)) if n in self.folded else g.tensor(n, device) for n in g.infos}
        g.mm.close()

    # the Hadamard contract
    def _H(self, x: th.Tensor) -> th.Tensor:
        return (x.reshape(*x.shape[:-1], -1, self.bs) @ self.Hm).reshape(x.shape)

    def _to_grouped(self, x: th.Tensor) -> th.Tensor:
        """Value heads from tiled order (rep, n_k) to grouped order (n_k, rep) along the last dimension."""
        return x.reshape(*x.shape[:-1], self.nv // self.nk, self.nk, self.dv).transpose(-3, -2).reshape(x.shape)

    def rotate(self, name: str, x: th.Tensor) -> th.Tensor:
        """The folded weight's input transform: H (s * x), after the grouped permutation for ssm_out."""
        if self.grouped and name.endswith("ssm_out.weight"):
            x = self._to_grouped(x)
        return self._H(x * self.signs[x.shape[-1]])

    def weight(self, name: str, dtype: th.dtype = th.float32) -> th.Tensor:
        """The stored weight (out, in), a folded one dequantized to `dtype`; for a folded weight this is W_f, not W."""
        return dequant_q2_0(*self.w[name], dtype).reshape(self.shapes[name]) if name in self.folded else self.w[name]

    def lin(self, name: str, x: th.Tensor, W: th.Tensor | None = None) -> th.Tensor:
        """x W^T in float32. A folded weight runs in float16 on the tensor cores, its float16 copy exact, with float32
        sums and output: the inputs' rounding (2^-11) is far inside llama.cpp's own 8-bit activations. An x that
        carries a gradient takes it through _Folded."""
        if x.requires_grad and th.is_grad_enabled() and name in self.folded:
            return _Folded.apply(x, self, name)
        W = self.weight(name, self.half) if W is None else W
        return _mm(self.rotate(name, x) if name in self.folded else x, W)

    def _rows(self, name: str, tokens: th.Tensor) -> th.Tensor:
        """A folded table's rows for these tokens in the primal basis: s * (H z) for the stored rows z."""
        d, qs = self.w[name]
        nb = self.d // 64
        idx = (tokens.reshape(-1, 1) * nb + th.arange(nb, device=tokens.device)).reshape(-1)
        z = dequant_q2_0(d[idx], qs[idx]).reshape(*tokens.shape, self.d)
        return self._H(z) * self.signs[self.d]

    def embed(self, tokens: th.Tensor) -> th.Tensor:
        """Residual rows in the primal basis, from the latent embedding."""
        return self._rows("token_embd.weight", tokens)

    def direction(self, tokens: th.Tensor) -> th.Tensor:
        """Each token's logit direction: its logit is direction . x for the normalized final residual x. The tied head's
        is the embedding row."""
        return self._rows("token_embd.weight" if self.tied else "output.weight", tokens)

    def unembed(self, x: th.Tensor, chunk: int = 1 << 15) -> th.Tensor:
        """Logits of normalized final residuals x (..., d): the head on H (s * x), the table dequantized in chunks."""
        head = "token_embd.weight" if self.tied else "output.weight"
        d, qs = self.w[head]
        xr = self.rotate(head, x).reshape(-1, self.d)
        nb, V = self.d // 64, self.shapes[head][0]
        out = th.cat([_mm(xr, dequant_q2_0(d[a * nb : b * nb], qs[a * nb : b * nb], th.float16).reshape(-1, self.d))
                      for a, b in ((a, min(a + chunk, V)) for a in range(0, V, chunk))], -1)
        return out.reshape(*x.shape[:-1], V)

    # the mixers
    def rope(self, x: th.Tensor, pos: th.Tensor | None = None) -> th.Tensor:
        """NEOX rotary embedding on the first n_rot dims of each head; x (B, T, heads, hd), at positions pos (B, T),
        0 to T - 1 by default. Text-only IMROPE, whose sections [11, 11, 10, 0] all take the token's position, is this."""
        T, r = x.shape[1], self.n_rot // 2
        inv = self.theta ** (-th.arange(r, dtype=th.float64, device=x.device) / r)
        pos = th.arange(T, device=x.device)[None] if pos is None else pos
        ang = pos.double()[..., None] * inv
        cos, sin = ang.cos().float()[:, :, None], ang.sin().float()[:, :, None]
        x1, x2 = x[..., :r], x[..., r : 2 * r]
        return th.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos, x[..., 2 * r :]], -1)

    def attn(self, i: int, h: th.Tensor, pos: th.Tensor | None = None, past: tuple | None = None):
        """Full attention, gated when the query projection also writes each head's gate (Qwen3.5's; Qwen3's has
        none): the per-head outputs (B, T, H, hd) before the output projection, and the keys and values (B, P + T,
        Hkv, hd) a continuation reads. `past`, a prefix's (keys, values, seen (B, P)), comes first."""
        B, T, _ = h.shape
        p = f"blk.{i}."
        qg = self.lin(p + "attn_q.weight", h).reshape(B, T, self.H, -1, self.hd)
        k = self.lin(p + "attn_k.weight", h).reshape(B, T, self.Hkv, self.hd)
        v = self.lin(p + "attn_v.weight", h).reshape(B, T, self.Hkv, self.hd)
        q = self.rope(rms(qg[..., 0, :], self.w[p + "attn_q_norm.weight"], self.eps), pos)
        k = self.rope(rms(k, self.w[p + "attn_k_norm.weight"], self.eps), pos)
        hide = th.triu(th.ones(T, T, dtype=th.bool, device=h.device), 1)[None, None]
        if past is not None:
            k, v = th.cat([past[0], k], 1), th.cat([past[1], v], 1)
            hide = th.cat([~past[2][:, None, None].expand(-1, 1, T, -1), hide.expand(B, -1, -1, -1)], -1)
        kv, r = (k, v), self.H // self.Hkv  # query head h reads key-value head h // r
        k, v = (t.repeat_interleave(r, 2).transpose(1, 2) for t in (k, v))
        s = (q.transpose(1, 2) @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        o = (th.softmax(s.masked_fill(hide, -th.inf), -1) @ v).transpose(1, 2)
        return (o * th.sigmoid(qg[..., 1, :]) if qg.shape[3] == 2 else o), kv

    def deltanet(self, i: int, h: th.Tensor, valid: th.Tensor | None = None, past: tuple | None = None):
        """Gated DeltaNet: the per-head outputs (B, T, n_v, d_v) before the output projection, heads in tiled order,
        then the state S after the last token and the convolution's inputs (B, K - 1 + T, channels). A position
        outside `valid` (B, T) leaves S unchanged; `past`, a prefix's (S, its last K - 1 inputs), comes first."""
        B, T, _ = h.shape
        p = f"blk.{i}."
        qkv = self.lin(p + "attn_qkv.weight", h)
        z = self.lin(p + "attn_gate.weight", h).reshape(B, T, self.nv, self.dv)
        beta = th.sigmoid(self.lin(p + "ssm_beta.weight", h))
        g = th.nn.functional.softplus(self.lin(p + "ssm_alpha.weight", h) + self.w[p + "ssm_dt.bias"]) * self.w[p + "ssm_a"]
        if valid is not None:
            beta, g = beta * valid[..., None], g * valid[..., None]
        cw = self.w[p + "ssm_conv1d.weight"]  # (channels, kernel); the last tap is the current token
        K = self.conv
        xp = th.cat([qkv.new_zeros(B, K - 1, qkv.shape[-1]) if past is None else past[1], qkv], 1)
        qkv = th.nn.functional.silu(sum(xp[:, j : j + T] * cw[:, j] for j in range(K)))
        nkd = self.nk * self.dk
        l2 = lambda t: t * th.rsqrt((t * t).sum(-1, keepdim=True) + self.eps)  # noqa: E731
        q = l2(qkv[..., :nkd].reshape(B, T, self.nk, self.dk)) / math.sqrt(self.dk)
        k = l2(qkv[..., nkd : 2 * nkd].reshape(B, T, self.nk, self.dk))
        v = qkv[..., 2 * nkd :].reshape(B, T, self.nv, self.dv)
        rep = self.nv // self.nk
        q, k = q.repeat(1, 1, rep, 1), k.repeat(1, 1, rep, 1)  # tiled: value head h reads key head h % n_k
        o, S = self.delta_rule(q, k, v, g, beta, None if past is None else past[0])
        return rms(o, self.w[p + "ssm_norm.weight"], self.eps) * th.nn.functional.silu(z), S, xp

    @staticmethod
    def delta_rule(q, k, v, g, beta, S: th.Tensor | None = None, C: int = 64):
        """The gated delta rule from S (0 by default): per token S <- e^g S, S += k (beta (v - S^T k))^T, o = S^T q.
        Computed min(C, T) tokens at a time, short runs unpadded (transformers' torch_chunk_gated_delta_rule; its row loop
        is the triangular solve here). q, k (B, T, n, d_k), v (B, T, n, d_v), g and beta (B, T, n); returns o (B, T, n, d_v) and the final S."""
        B, T, n, dk = k.shape
        C = min(C, T)
        dv, pad = v.shape[-1], -T % C
        F = th.nn.functional
        q, k, v = (F.pad(t.transpose(1, 2), (0, 0, 0, pad)).reshape(B, n, -1, C, t.shape[-1]) for t in (q, k, v))
        g, beta = (F.pad(t.transpose(1, 2), (0, pad)).reshape(B, n, -1, C) for t in (g, beta))
        g = g.cumsum(-1)  # decay from each chunk's start
        causal = th.ones(C, C, dtype=th.bool, device=q.device).tril()
        decay = (g[..., :, None] - g[..., None, :]).masked_fill(~causal, -th.inf).exp()  # e^(g_i - g_j), i >= j
        kb = k * beta[..., None]
        A = ((kb @ k.transpose(-1, -2)) * decay).tril(-1) + th.eye(C, device=q.device)
        uw = th.linalg.solve_triangular(A, th.cat([v * beta[..., None], kb * g.exp()[..., None]], -1), upper=False, unitriangular=True)
        u, w = uw[..., :dv], uw[..., dv:]
        S, out = q.new_zeros(B, n, dk, dv) if S is None else S, []
        for c in range(q.shape[2]):
            qc, kc, gc = q[:, :, c], k[:, :, c], g[:, :, c]
            vn = u[:, :, c] - w[:, :, c] @ S
            out.append((qc * gc.exp()[..., None]) @ S + ((qc @ kc.transpose(-1, -2)) * decay[:, :, c]) @ vn)
            S = S * gc[..., -1, None, None].exp() + (kc * (gc[..., -1:] - gc).exp()[..., None]).transpose(-1, -2) @ vn
        return th.stack(out, 2).reshape(B, n, -1, dv)[:, :, :T].transpose(1, 2), S

    def _heads(self, name: str, o: th.Tensor, W: th.Tensor) -> th.Tensor:
        """Each head's write into the residual: per-head outputs o (B, n, hd) through the output projection one head
        at a time (the others zeroed), (B, n, d); they sum to the projection of all heads."""
        n = o.shape[1]
        return self.lin(name, (o[:, None] * th.eye(n, device=o.device)[None, :, :, None]).flatten(-2), W)

    @th.no_grad()
    def forward(self, tokens: th.Tensor, last: th.Tensor | None = None, scale: dict | None = None, patch: dict | None = None,
                keep: list | None = None, parts: bool | str = True, state: dict | None = None, save: dict | None = None, hook=None,
                grad: bool = False):
        """Run on tokens (B, T); a right-padded batch passes each prompt's last position (B,) as `last` (the model
        is causal, so no position sees the padding after it). Returns that position's logits (B, V), the residual
        stream at each layer's input and at the final norm's (L + 1 tensors (B, T, d)), and the parts of the last
        position's final residual: the embedding (B, d), each head's write (attn (B, L_attn, H, d) for the layers in
        self.attn_layers, delta (B, L_delta, n_v, d) for self.delta_layers), each layer's MLP write (B, L, d) and
        SwiGLU activations (B, L, ff), and the final norm's scale 1/rms (B, 1). `scale` maps a layer to heads
        ("head") and SwiGLU units ("mlp"), each {index: factor}, whose outputs are multiplied by the factor at every
        position: the same function as scaling their columns of the output projections, a weight edit (0 removes).
        `keep`, a list, receives each layer's head outputs (B, T, n, hd) and SwiGLU activations (B, T, ff). `patch` maps a
        layer to ("head" or "mlp", (source, mask)) pairs: a kept run's outputs of one prompt (T, n, hd) or (T, ff), or a
        source a row (B, T, n, hd) or (B, T, ff), and a boolean mask (B, n) or (B, ff) saying which row takes which unit
        from the source at every position, or (B, T, n) or (B, T, ff) position by position. `hook(layer, kind, out)`
        returns each layer's head outputs ("head", (B, T, n, hd)) or SwiGLU activations ("mlp", (B, T, ff)) after scale
        and patch, for edits they cannot express: a direction projected out, a difference added; and the residual stream
        (B, T, d) at each layer's input ("resid"; layer L, the final norm's input) and its MLP's ("resid_mid").
        With `parts` False it returns (logits, [], {}) and `last` may be (B, k), for logits (B, k, V): the residual
        streams and parts cost 80 MB a row on the 27B, whose forward costs 0.26 s plus about 1 ms a token. With `parts`
        "lean" no residual stream is kept and each head's part is its output (attn (B, L_attn, H, hd), delta (B,
        L_delta, n_v, d_v)), all direct_effects reads: 15 MB a row on the 27B.
        A shared prefix runs once: with `save`, a dict, the forward also fills it with each row's state after its
        `last` token; `state`, such a dict (rows picked by take_state), continues each row from it, tokens and `last`
        counting from the prefix's end. Every unit, part, patch and kept output is then the continuation's; `scale`
        must be the prefix's. With both, `save` holds the prefix extended by the continuation: a decode step.
        With `grad`, gradients flow from any tensor a hook returns as a leaf through every later layer (folded linears
        by _Folded); the logits carry none, since the head's chunks would hold 2.7 GB: read a target off the final
        residual, hook (L, "resid")."""
        th.set_grad_enabled(grad)  # the decorator restores the caller's mode on return
        scale, patch = scale or {}, patch or {}
        B, T = tokens.shape
        last = th.full((B,), T - 1, device=tokens.device) if last is None else last
        at = (th.arange(B, device=tokens.device).reshape(-1, *[1] * (last.dim() - 1)), last)
        rows = None if state is None else state.get("rows", th.arange(B, device=tokens.device))
        pos = None if state is None else state["lens"][rows][:, None] + th.arange(T, device=tokens.device)
        valid = None if save is None else th.arange(T, device=tokens.device) <= last[:, None]
        if save is not None:
            save["lens"] = last + 1 + (0 if state is None else state["lens"][rows])
        x = self.embed(tokens)
        inputs, attn, delta, mlp, acts = [], [], [], [], []
        embed = x[at]
        for i in range(self.L):
            if hook is not None:
                x = hook(i, "resid", x)
            if parts is True:
                inputs.append(x)
            p = f"blk.{i}."
            h = rms(x, self.w[p + "attn_norm.weight"], self.eps)
            name = p + ("ssm_out.weight" if self.recurrent[i] else "attn_output.weight")
            past = None if state is None else tuple(t[rows] for t in state[i])
            if self.recurrent[i]:
                o, S, xp = self.deltanet(i, h, valid, past)
                if save is not None:  # the convolution's last K - 1 inputs before each row's end
                    tail = (last[:, None] + 1 + th.arange(self.conv - 1, device=xp.device))[..., None].expand(-1, -1, xp.shape[-1])
                    save[i] = (S, xp.gather(1, tail))
            else:
                o, kv = self.attn(i, h, pos, past)
                if save is not None:
                    save[i] = (*kv, valid if past is None else th.cat([past[2], valid], 1))
            W = self.weight(name, th.float16)
            if heads := scale.get(i, {}).get("head"):
                o[:, :, list(heads)] *= th.tensor(list(heads.values()), device=o.device)[:, None]
            if (src := patch.get(i, {}).get("head")) is not None:
                o = th.where((src[1] if src[1].dim() == 3 else src[1][:, None])[..., None], src[0] if src[0].dim() == 4 else src[0][None], o)
            if hook is not None:
                o = hook(i, "head", o)
            x = x + self.lin(name, o.flatten(-2), W)
            if hook is not None:
                x = hook(i, "resid_mid", x)
            if parts:
                (delta if self.recurrent[i] else attn).append(o[at] if parts == "lean" else self._heads(name, o[at], W))
            h = rms(x, self.w[p + "post_attention_norm.weight"], self.eps)
            act = th.nn.functional.silu(self.lin(p + "ffn_gate.weight", h)) * self.lin(p + "ffn_up.weight", h)
            if units := scale.get(i, {}).get("mlp"):
                act[..., list(units)] *= th.tensor(list(units.values()), device=act.device)
            if (src := patch.get(i, {}).get("mlp")) is not None:
                act = th.where(src[1] if src[1].dim() == 3 else src[1][:, None], src[0] if src[0].dim() == 3 else src[0][None], act)
            if hook is not None:
                act = hook(i, "mlp", act)
            if keep is not None:
                keep.append((o, act))
            f = self.lin(p + "ffn_down.weight", act)
            x = x + f
            if parts:
                mlp.append(f[at])
                acts.append(act[at])
        if hook is not None:
            x = hook(self.L, "resid", x)
        xl = x[at]
        scale = th.rsqrt((xl * xl).mean(-1, keepdim=True) + self.eps)
        with th.no_grad():
            logits = self.unembed(xl * scale * self.w["output_norm.weight"])
        if not parts:
            return logits, [], {}
        if parts is True:
            inputs.append(x)
        stack = lambda xs: th.stack(xs, 1) if xs else embed.new_zeros(B, 0)  # noqa: E731  (a model with no DeltaNet layers)
        return logits, inputs, dict(embed=embed, attn=stack(attn), delta=stack(delta), mlp=stack(mlp), act=stack(acts), scale=scale)

    def rotate_T(self, name: str, y: th.Tensor) -> th.Tensor:
        """The adjoint of rotate: maps y in the folded weight's input basis back to the primal one, so a folded
        weight's primal columns are read as W^T u = rotate_T(W_f^T u) without forming W."""
        x = self._H(y) * self.signs[y.shape[-1]]
        if self.grouped and name.endswith("ssm_out.weight"):  # grouped (n_k, rep) back to tiled (rep, n_k)
            x = x.reshape(*x.shape[:-1], self.nk, self.nv // self.nk, self.dv).transpose(-3, -2).reshape(x.shape)
        return x

    def units(self) -> list[tuple]:
        """Every head and SwiGLU unit as (kind, layer, index), in the order flat() lays out their direct effects."""
        return ([("attn", i, h) for i in self.attn_layers for h in range(self.H)] + [("delta", i, h) for i in self.delta_layers for h in range(self.nv)]
                + [("mlp", i, j) for i in range(self.L) for j in range(self.ff)])

    @staticmethod
    def flat(de: dict) -> th.Tensor:
        """direct_effects' heads and units as one row per prompt (B, units), in units() order."""
        return th.cat([de["attn"].flatten(1), de["delta"].flatten(1), de["mlp"].flatten(1)], 1)

    def edit(self, chosen: list[int], factor: float) -> dict:
        """forward's `scale` multiplying the units at these units() indices by `factor`."""
        names, out = self.units(), {}
        for r in chosen:
            kind, layer, n = names[r]
            out.setdefault(layer, {}).setdefault("mlp" if kind == "mlp" else "head", {})[n] = factor
        return out

    @staticmethod
    def take_state(state: dict, idx: th.Tensor) -> dict:
        """A saved state's rows idx, one per continuation, picked layer by layer as the forward reaches it: a row's
        state is 150 MB on the 27B."""
        return {**state, "rows": idx if "rows" not in state else state["rows"][idx]}

    @staticmethod
    def prefixes(seqs: list[list[int]], share: int) -> list[tuple[int, list[int]]]:
        """Sequences as groups (P, indices) whose members share their first P tokens, P at least `share` and short of
        every member; a member joins only while P keeps half of what it was. The unshared come last, as P = 0,
        shortest first."""
        groups, alone, cur, P = [], [], [], 0
        for i in sorted(range(len(seqs)), key=lambda i: seqs[i]) + [None]:
            if i is not None and cur:
                a, b, n = seqs[cur[-1]], seqs[i], 0
                while n < min(len(a), len(b)) and a[n] == b[n]:
                    n += 1
                if (p := min(P, n, len(b) - 1)) >= share and (len(cur) == 1 or 2 * p >= P):
                    cur, P = cur + [i], p
                    continue
            if len(cur) > 1:
                groups.append((P, cur))
            alone += cur if len(cur) == 1 else []
            cur, P = ([i], len(seqs[i]) - 1) if i is not None else ([], 0)
        return groups + [(0, sorted(alone, key=lambda i: len(seqs[i])))]

    def gaps(self, seqs: list[list[int]], a: int, b: int, scale: dict | None = None, effects: bool = False, full: bool = False,
             tokens: int | None = None, share: int = 16, most: int = 64, hook=None):
        """Per prompt: logit(a) - logit(b) at its last position, and with `effects` every unit's direct effect on it
        (float16, units() order) or with `full` the last position's log-probabilities. Prompts sharing a prefix of at
        least `share` tokens (prefixes) run it once a forward and continue from its state; on the deception family's
        system turns that halves the tokens run. A forward holds `tokens` tokens (self.tokens by default) and `most`
        rows, each row with DeltaNet's state per layer (3 MB on the 27B), and with `effects` 1 GiB of parts. `hook(idx,
        last)` returns the forward's hook for rows that are the prompts idx with last positions `last`, or, with idx
        None, for a forward of shared prefixes."""
        tokens = tokens or self.tokens
        u = self.direction(th.tensor([a], device=self.device)) - self.direction(th.tensor([b], device=self.device))
        gap, out, s = th.empty(len(seqs)), [None] * len(seqs), 0
        part = 8 * (self.H * self.hd * len(self.attn_layers) + self.nv * self.dv * len(self.delta_layers) + self.L * (self.d + self.ff))  # lean parts' bytes a row, listed and stacked
        groups = self.prefixes(seqs, share)
        rows = [(g, P, i) for g, (P, idx) in enumerate(groups) for i in idx]
        pad = lambda xs, T: th.tensor([x + [0] * (T - len(x)) for x in xs], device=self.device)  # noqa: E731
        while s < len(rows):
            e = s + 1  # a chunk is all shared or all unshared rows, within the token and memory budgets
            while e < len(rows) and (rows[e][1] > 0) == (rows[s][1] > 0):
                n, T = e + 1 - s, max(len(seqs[i]) - P for _, P, i in rows[s:e + 1])
                pre = {g: P for g, P, _ in rows[s:e + 1]}
                if n > most or n * T + len(pre) * max(pre.values()) > tokens or effects and n * part > 1 << 30:
                    break
                e += 1
            chunk, s = rows[s:e], e
            idx, T = [i for _, _, i in chunk], max(len(seqs[i]) - P for _, P, i in chunk)
            state = None
            if chunk[0][1]:
                gs = list(dict.fromkeys(g for g, _, _ in chunk))
                st, Ps = {}, [groups[g][0] for g in gs]
                self.forward(pad([seqs[groups[g][1][0]][:P] for g, P in zip(gs, Ps)], max(Ps)), th.tensor(Ps, device=self.device) - 1,
                             scale, parts=False, save=st, hook=hook and hook(None, None))
                state = self.take_state(st, th.tensor([gs.index(g) for g, _, _ in chunk], device=self.device))
            x = pad([seqs[i][P:] for _, P, i in chunk], T)
            last = th.tensor([len(seqs[i]) - P - 1 for _, P, i in chunk], device=self.device)
            logits, _, parts = self.forward(x, last, scale, parts=effects and "lean", state=state, hook=hook and hook(idx, last))
            gap[idx] = (logits[:, a] - logits[:, b]).float().cpu()
            got = self.flat(self.direct_effects(parts, u.expand(len(chunk), -1))).half().cpu() if effects else th.log_softmax(logits.float(), -1).cpu() if full else None
            for k, i in enumerate(idx):
                out[i] = None if got is None else got[k]
        return gap, out

    def reads(self, seqs: list[list[int]], ys: list[int], first: int = 0, back: int = 0, batch: int = 4) -> th.Tensor:
        """What each token's logit at the last position reads: its gradient (through the final norm, no softmax) in the
        residual stream at every layer's input from `first` and at the final norm's, at the last position and `back`
        positions before it, summed over the sequences: (len(ys), L + 1 - first, 2, d) float32 on the CPU. A batch of
        4 prompts of 25 tokens from layer 16 peaks near 13 GiB on the 27B."""
        Dy, w = self.direction(th.tensor(ys, device=self.device)), self.w["output_norm.weight"]
        G = th.zeros(len(ys), self.L + 1 - first, 2, self.d)
        for s in range(0, len(seqs), batch):
            part = seqs[s:s + batch]
            x = th.tensor([q + [0] * (max(map(len, part)) - len(q)) for q in part], device=self.device)
            last, rows, xs = th.tensor([len(q) - 1 for q in part], device=self.device), th.arange(len(part), device=self.device), {}

            def hook(layer, kind, h):
                if kind == "resid" and layer >= first:
                    h = h.detach().requires_grad_() if layer == first else h
                    if layer > first:
                        h.retain_grad()
                    xs[layer] = h
                return h
            self.forward(x, last, parts=False, hook=hook, grad=True)
            with th.enable_grad():
                xf = xs[self.L][rows, last]
                logit = rms(xf, w, self.eps) @ Dy.T
                for k in range(len(ys)):
                    for h in xs.values():
                        h.grad = None
                    logit[:, k].sum().backward(retain_graph=k + 1 < len(ys))
                    for L, h in xs.items():
                        G[k, L - first, 0] += h.grad[rows, last].sum(0).float().cpu()
                        G[k, L - first, 1] += h.grad[rows, last - back].sum(0).float().cpu()
            xs.clear()
            th.cuda.empty_cache()
        return G

    @th.no_grad()
    def direct_effects(self, parts: dict, u: th.Tensor) -> dict:
        """Direct effect of every part on the logit direction u (B, d), e.g. direction(a) - direction(b), through the
        final norm at the pass's own scale: embed (B,),
        attn (B, L_attn, H), delta (B, L_delta, n_v), mlp (B, L, ff) per SwiGLU unit. The model has no biases, so they
        sum to u's logit difference. A unit's effect is its output dotted with its projection's read of gu, rotate_T(gu
        W_f), so heads kept as outputs (parts "lean") are read like the SwiGLU units, and heads kept as writes directly."""
        gu = u * self.w["output_norm.weight"] * parts["scale"]  # (B, d)
        read = lambda n: self.rotate_T(n, gu @ self.weight(n))  # noqa: E731
        heads = {}
        for k, layers, n in (("attn", self.attn_layers, "attn_output"), ("delta", self.delta_layers, "ssm_out")):
            h = parts[k]
            heads[k] = (h if not layers else th.einsum("blhd,bd->blh", h, gu) if h.shape[-1] == self.d else
                        (h * th.stack([read(f"blk.{i}.{n}.weight") for i in layers], 1).reshape(h.shape)).sum(-1))
        down = th.stack([read(f"blk.{i}.ffn_down.weight") for i in range(self.L)], 1)
        return dict(embed=(parts["embed"] * gu).sum(-1), attn=heads["attn"], delta=heads["delta"], mlp=parts["act"] * down)
