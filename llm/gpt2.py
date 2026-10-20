"""GPT-2 small from its public weights, with every nonlinearity's state exposed.

A layer has four nonlinearities: the LayerNorm scale 1/sqrt(var + eps) per position, the attention pattern (softmax
weights) per head and query, the second LayerNorm's scale, and the GELU gain gelu(z)/z per unit; the final LayerNorm
adds one more. Given those states the pass is linear in the residual stream. `GPT2.forward` runs on states taken from
another run (the cascade's rounds, llm/rounds.py) and returns the residual stream at each layer's input, from
which `GPT2.states_from` computes the states those inputs give, one layer at a time.

Weights: _ext/gpt2/model.safetensors, vocab.json, merges.txt from https://huggingface.co/gpt2 (untrusted downloads,
gitignored; fetched by experiments/fetch.sh). The safetensors file is a little-endian u64 header length, a JSON header,
then raw tensors; read here without the safetensors package. Tokenizer: GPT-2's byte-level BPE, ASCII text only (the
pre-tokenizer's \\p{L} and \\p{N} classes are replaced by ASCII ones, exact for ASCII input).
"""
import json
import math
import mmap
import re
from pathlib import Path

import torch as th

EXT = Path(__file__).resolve().parent.parent / "_ext" / "gpt2"
DEV = "cuda" if th.cuda.is_available() else "cpu"
EPS = 1e-5
DTYPES = {"F32": th.float32, "F16": th.float16, "BF16": th.bfloat16, "I64": th.int64, "BOOL": th.bool, "U8": th.uint8}


def load_safetensors(path: Path) -> dict[str, th.Tensor]:
    """Every tensor as a CPU view of the mapped file (copy-on-write: frombuffer needs a writable buffer)."""
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
    n = int.from_bytes(mm[:8], "little")
    out = {}
    for name, meta in json.loads(mm[8 : 8 + n]).items():
        if name == "__metadata__":
            continue
        (a, b), dt = meta["data_offsets"], DTYPES[meta["dtype"]]
        out[name] = (th.frombuffer(mm, dtype=dt, count=(b - a) // dt.itemsize, offset=8 + n + a).reshape(meta["shape"])
                     if b > a else th.zeros(meta["shape"]))
    return out


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class Tokenizer:
    """Byte-level BPE for ASCII text: GPT-2's from its files, or any vocabulary and merges with their pre-tokenizer
    pattern (llm.qwen35.tokenizer)."""
    PAT = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")
    ASCII = True  # the pattern is exact for ASCII text only

    def __init__(self, ext: Path = EXT, vocab: dict | None = None, merges: list[str] | None = None, pat: re.Pattern | None = None):
        self.vocab = vocab if vocab is not None else json.loads((ext / "vocab.json").read_text(encoding="utf-8"))
        if merges is None:
            merges = (ext / "merges.txt").read_text(encoding="utf-8").splitlines()[1:]
        self.ranks = {tuple(m.split()): i for i, m in enumerate(merges) if m}
        self.PAT = pat or self.PAT
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.inv = {v: k for k, v in self.vocab.items()}
        self.chunks = {}  # a pre-token's ids: a family's prompts repeat a few hundred words

    def bpe(self, word: str) -> list[str]:
        parts = list(word)
        while len(parts) > 1:
            bigram = min(zip(parts, parts[1:]), key=lambda p: self.ranks.get(p, math.inf))
            if bigram not in self.ranks:
                break
            a, b = bigram
            out, i = [], 0
            while i < len(parts):
                if i < len(parts) - 1 and parts[i] == a and parts[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(parts[i])
                    i += 1
            parts = out
        return parts

    def encode(self, text: str) -> list[int]:
        if self.ASCII and not text.isascii():
            raise ValueError("ASCII text only")
        ids = []
        for tok in self.PAT.findall(text):
            if (got := self.chunks.get(tok)) is None:
                got = self.chunks[tok] = [self.vocab[p] for p in self.bpe("".join(self.b2u[b] for b in tok.encode()))]
            ids += got
        return ids

    def decode(self, ids) -> str:
        return bytes(self.u2b[c] for c in "".join(self.inv[int(i)] for i in ids)).decode(errors="replace")


def gelu_gain(z: th.Tensor) -> th.Tensor:
    """gelu_new(z) / z, the gain that makes GELU a per-unit scaling; gelu'(0) = 1/2 at z = 0."""
    g = 0.5 * (1 + th.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z**3)))
    return th.where(z.abs() < 1e-6, th.full_like(z, 0.5), g)


def ln_scale(x: th.Tensor) -> th.Tensor:
    xc = x - x.mean(-1, keepdim=True)
    return th.rsqrt((xc * xc).mean(-1, keepdim=True) + EPS)


class GPT2:
    def __init__(self, weights: dict[str, th.Tensor] | None = None, device: str = DEV):
        w = weights if weights is not None else load_safetensors(EXT / "model.safetensors")
        g = lambda k: w[k].to(device=device, dtype=th.float32)  # noqa: E731
        self.wte, self.wpe = g("wte.weight"), g("wpe.weight")
        self.L, self.H, self.d = 12, 12, 768
        self.layers = [dict(ln1=(g(f"h.{i}.ln_1.weight"), g(f"h.{i}.ln_1.bias")), qkv=(g(f"h.{i}.attn.c_attn.weight"), g(f"h.{i}.attn.c_attn.bias")),
                            proj=(g(f"h.{i}.attn.c_proj.weight"), g(f"h.{i}.attn.c_proj.bias")), ln2=(g(f"h.{i}.ln_2.weight"), g(f"h.{i}.ln_2.bias")),
                            fc=(g(f"h.{i}.mlp.c_fc.weight"), g(f"h.{i}.mlp.c_fc.bias")), out=(g(f"h.{i}.mlp.c_proj.weight"), g(f"h.{i}.mlp.c_proj.bias")))
                       for i in range(self.L)]
        self.lnf = (g("ln_f.weight"), g("ln_f.bias"))
        self.device = device

    def _ln(self, x, params, scale):
        gamma, beta = params
        return (x - x.mean(-1, keepdim=True)) * scale * gamma + beta

    def _attn(self, h, Ly, pattern, mask):
        """Attention from the normalized input h: the pattern this input gives, and per-head outputs (B, H, T, d)
        after the output projection (bias excluded) under the pattern used."""
        B, T, _ = h.shape
        qkv = h @ Ly["qkv"][0] + Ly["qkv"][1]
        q, k, v = (t.reshape(B, T, self.H, -1).transpose(1, 2) for t in qkv.split(self.d, -1))
        fresh = th.softmax((q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).masked_fill(mask, -th.inf), -1)
        A = fresh if pattern is None else pattern
        Wp = Ly["proj"][0].reshape(self.H, -1, self.d)
        return fresh, th.einsum("bhtk,hkd->bhtd", A @ v, Wp)

    @th.no_grad()
    def layer_states(self, x: th.Tensor, i: int, mask: th.Tensor) -> dict:
        """The four states layer i gives when run normally on the residual stream x at its input."""
        Ly = self.layers[i]
        s1 = ln_scale(x)
        A, heads = self._attn(self._ln(x, Ly["ln1"], s1), Ly, None, mask)
        x = x + heads.sum(1) + Ly["proj"][1]
        s2 = ln_scale(x)
        z = self._ln(x, Ly["ln2"], s2) @ Ly["fc"][0] + Ly["fc"][1]
        return dict(ln1=s1, attn=A, ln2=s2, gelu=gelu_gain(z))

    @th.no_grad()
    def states_from(self, inputs: list[th.Tensor], mask: th.Tensor) -> list[dict]:
        """Per layer, the states its input from another run gives; the last entry is the final LayerNorm's scale."""
        return [self.layer_states(x, i, mask) for i, x in enumerate(inputs[:-1])] + [dict(lnf=ln_scale(inputs[-1]))]

    @th.no_grad()
    def forward(self, tokens: th.Tensor, states: list[dict] | None = None):
        """Run on the given states (or the pass's own). Returns logits (B, T, V), the states used, the residual stream
        at each layer's input and at the final LayerNorm's, and the parts of the last position's residual: per head
        (B, L, H, d) and per MLP unit as activations (B, L, 3072) with their output rows in the model."""
        B, T = tokens.shape
        x = self.wte[tokens] + self.wpe[:T]
        mask = th.triu(th.ones(T, T, dtype=th.bool, device=x.device), 1)
        used, inputs, heads_last, mlp_last = [], [], [], []
        for i, Ly in enumerate(self.layers):
            inputs.append(x)
            st = states[i] if states else None
            s1 = st["ln1"] if st else ln_scale(x)
            A, heads = self._attn(self._ln(x, Ly["ln1"], s1), Ly, st["attn"] if st else None, mask)
            x = x + heads.sum(1) + Ly["proj"][1]
            s2 = st["ln2"] if st else ln_scale(x)
            z = self._ln(x, Ly["ln2"], s2) @ Ly["fc"][0] + Ly["fc"][1]
            g = st["gelu"] if st else gelu_gain(z)
            act = g * z
            x = x + act @ Ly["out"][0] + Ly["out"][1]
            used.append(dict(ln1=s1, attn=A if st is None else st["attn"], ln2=s2, gelu=g))
            heads_last.append(heads[:, :, -1])
            mlp_last.append(act[:, -1])
        inputs.append(x)
        sf = states[-1]["lnf"] if states else ln_scale(x)
        used.append(dict(lnf=sf))
        logits = self._ln(x, self.lnf, sf) @ self.wte.T
        return logits, used, inputs, dict(heads=th.stack(heads_last, 1), mlp=th.stack(mlp_last, 1), lnf=sf[:, -1])

    @th.no_grad()
    def last_hidden(self, tokens: th.Tensor, last: th.Tensor, dtype=th.float32) -> th.Tensor:
        """The final LayerNorm's output (B, d), in float32, at position last[b] of each row: forward's own pass without
        its bookkeeping, attention fused (2e-5 from forward's in float32). float16 runs 2.5x faster and moves a logit
        gap by about 0.01, at most 0.06 on IOI."""
        F = th.nn.functional
        c = lambda p: p.to(dtype)  # noqa: E731
        B, T = tokens.shape
        x = (self.wte[tokens] + self.wpe[:T]).to(dtype)
        for Ly in self.layers:
            h = F.layer_norm(x, (self.d,), c(Ly["ln1"][0]), c(Ly["ln1"][1]), EPS)
            q, k, v = (t.reshape(B, T, self.H, -1).transpose(1, 2) for t in (h @ c(Ly["qkv"][0]) + c(Ly["qkv"][1])).split(self.d, -1))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, self.d)
            x = x + a @ c(Ly["proj"][0]) + c(Ly["proj"][1])
            z = F.layer_norm(x, (self.d,), c(Ly["ln2"][0]), c(Ly["ln2"][1]), EPS) @ c(Ly["fc"][0]) + c(Ly["fc"][1])
            x = x + F.gelu(z, approximate="tanh") @ c(Ly["out"][0]) + c(Ly["out"][1])
        x = x[th.arange(B, device=x.device), last].float()
        return F.layer_norm(x, (self.d,), self.lnf[0], self.lnf[1], EPS)

    def reads(self, seqs: list[list[int]], ys: list[int], back: int = 0, batch: int = 32) -> th.Tensor:
        """What each token's logit at the last position reads: its gradient (through the final LayerNorm, no softmax) in
        the residual stream at every layer's input and at the final LayerNorm's, at the last position and `back`
        positions before it, summed over the sequences: (len(ys), L + 1, 2, d), as Qwen35.reads."""
        from llm.tables import gpt2_layer
        F = th.nn.functional
        Wy, G = self.wte[ys], th.zeros(len(ys), self.L + 1, 2, self.d)
        for s in range(0, len(seqs), batch):
            part = seqs[s:s + batch]
            T = max(map(len, part))
            tokens = th.tensor([q + [0] * (T - len(q)) for q in part], device=self.device)
            last, rows = th.tensor([len(q) - 1 for q in part], device=self.device), th.arange(len(part), device=self.device)
            mask = th.ones(T, T, dtype=th.bool, device=self.device).tril()[None, None]
            with th.enable_grad():
                xs = [(self.wte[tokens] + self.wpe[:T]).requires_grad_()]
                for Ly in self.layers:
                    xs.append(gpt2_layer(xs[-1], mask, Ly["ln1"], Ly["qkv"], Ly["proj"], Ly["ln2"], Ly["fc"], Ly["out"], self.H))
                    xs[-1].retain_grad()
                logit = F.layer_norm(xs[-1][rows, last], (self.d,), *self.lnf, EPS) @ Wy.T
                for k in range(len(ys)):
                    for h in xs:
                        h.grad = None
                    logit[:, k].sum().backward(retain_graph=k + 1 < len(ys))
                    for L, h in enumerate(xs):
                        G[k, L, 0] += h.grad[rows, last].sum(0).cpu()
                        G[k, L, 1] += h.grad[rows, last - back].sum(0).cpu()
        return G

    def last_logits(self, tokens: th.Tensor, last: th.Tensor) -> th.Tensor:
        """Logits (B, V) at position last[b] of each row, for margins over many prompts."""
        return self.last_hidden(tokens, last) @ self.wte.T

    def direct_effects(self, parts: dict, u: th.Tensor, scale: th.Tensor | None = None):
        """Direct effect of each head (B, L, H) and each MLP unit (B, L, 3072) at the last position on the logit
        direction u (B, d), through the final LayerNorm at the given scale (B, 1), by default the pass's own; the
        per-head and per-unit effects plus the biases' and embeddings' sum to the logit difference."""
        gamma = self.lnf[0]
        gu = gamma * u  # (B, d)
        s = parts["lnf"] if scale is None else scale  # (B, 1)
        center = lambda v: v - v.mean(-1, keepdim=True)  # noqa: E731
        heads = th.einsum("blhd,bd->blh", center(parts["heads"]), gu) * s[:, :, None]
        W = th.stack([center(Ly["out"][0]) for Ly in self.layers])  # (L, 3072, d), rows centered as LayerNorm centers them
        mlp = th.einsum("blj,bljd->blj", parts["mlp"], th.einsum("ljd,bd->bljd", W, gu)) * s[:, :, None]
        return heads, mlp
