"""Qwen3 dense models in plain torch, read from Qwen's bfloat16 safetensors as data (fetched by llm/qwen3.sh):
Qwen3-8B, the owl neuron's model (experiments/llm_owl.py), and Qwen3-0.6B, the port's local smoke test.

The model, as transformers' Qwen3ForCausalLM runs it: every layer is x += attn(rms(x)), then x += SwiGLU(rms(x));
the attention is grouped-query, an RMSNorm on each query and key head before NEOX RoPE on all 128 dims, no biases and
no output gate; the head is lm_head, or the embedding when tied (0.6B). That is Qwen35's attention layer without its
gate, so Qwen3 is a Qwen35 whose every layer is attention, its tensors renamed to the GGUF names Qwen35 reads: forward
with scale, patch and hook, gaps, direct_effects and reads run unchanged. Weights stay bfloat16 on the device and the
linears run in bfloat16 with float32 sums; the residual stream is float32.
"""
import functools
import json
import re
import unicodedata
from pathlib import Path

import torch as th

from llm.gpt2 import Tokenizer, load_safetensors
from llm.qwen35 import DEV, Qwen35, _mm

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"input_layernorm": "attn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
         "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
         "post_attention_layernorm": "post_attention_norm", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
TOP = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}


def ext(size: str) -> Path:
    return ROOT / "_ext" / f"qwen3-{size}"


def gguf_name(name: str) -> str:
    """A transformers tensor name as the GGUF name Qwen35 reads."""
    m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight", name)
    return f"blk.{m[1]}.{NAMES[m[2]]}.weight" if m else TOP[name]


@functools.cache
def category(c: str) -> str:
    """Every code point whose Unicode general category starts with c (L letters, N numbers), as character-class ranges."""
    out, start = [], None
    for i in range(0x110001):
        hit = i < 0x110000 and unicodedata.category(chr(i))[0] == c
        if hit and start is None:
            start = i
        elif not hit and start is not None:
            out.append(f"\\U{start:08x}-\\U{i - 1:08x}")
            start = None
    return "".join(out)


class Qwen3Tokenizer(Tokenizer):
    """Qwen3's byte-level BPE from tokenizer.json for any text: NFC, its pre-tokenizer pattern with \\p{L} and \\p{N}
    spelled out from unicodedata, and its special tokens (<|im_start|>, <think>, ...) wherever the text writes them."""
    ASCII = False

    def __init__(self, size: str = "8B"):
        tj = json.loads((ext(size) / "tokenizer.json").read_text(encoding="utf-8"))
        assert tj["normalizer"]["type"] == "NFC" and tj["model"]["type"] == "BPE"
        pat = tj["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
        L, N = category("L"), category("N")
        pat = re.sub(r"\[[^\]]*\]", lambda m: m[0].replace(r"\p{L}", L).replace(r"\p{N}", N), pat)  # inside a class
        pat = pat.replace(r"\p{L}", f"[{L}]").replace(r"\p{N}", f"[{N}]")
        super().__init__(vocab=tj["model"]["vocab"], merges=[" ".join(m) for m in tj["model"]["merges"]], pat=re.compile(pat))
        self.special = {t["content"]: t["id"] for t in tj["added_tokens"]}
        self.inv.update({i: s for s, i in self.special.items()})
        self.cut = re.compile("(" + "|".join(map(re.escape, self.special)) + ")")

    def encode(self, text: str) -> list[int]:
        parts = self.cut.split(unicodedata.normalize("NFC", text))
        return [i for k, p in enumerate(parts) for i in ([self.special[p]] if k % 2 else super(Qwen3Tokenizer, self).encode(p))]


class Qwen3(Qwen35):
    def __init__(self, size: str = "8B", device: str = DEV):
        c = json.loads((ext(size) / "config.json").read_text())
        assert c["model_type"] == "qwen3" and not c["attention_bias"] and c["hidden_act"] == "silu" and c["rope_scaling"] is None
        self.size, self.device, self.L, self.half = size, device, c["num_hidden_layers"], th.bfloat16
        self.d, self.ff, self.eps = c["hidden_size"], c["intermediate_size"], c["rms_norm_eps"]
        self.H, self.Hkv, self.hd, self.theta = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["rope_theta"]
        self.n_rot, self.tied, self.nv, self.dv = self.hd, c["tie_word_embeddings"], 0, 0
        self.recurrent, self.attn_layers, self.delta_layers = [False] * self.L, list(range(self.L)), []
        self.folded, self.grouped = set(), False
        self.tokens = (3 << 29) // (16 * (self.d + 3 * self.ff))
        self.w = {gguf_name(n): (t.float() if t.dim() == 1 else t).to(device)  # norms in float32
                  for f in sorted(ext(size).glob("*.safetensors")) for n, t in load_safetensors(f).items()}
        self.head = self.w["token_embd.weight" if self.tied else "output.weight"]

    def weight(self, name: str, dtype: th.dtype = th.float32) -> th.Tensor:
        return self.w[name].to(dtype)

    def rotate_T(self, name: str, y: th.Tensor) -> th.Tensor:
        return y  # no Hadamard contract

    def embed(self, tokens: th.Tensor) -> th.Tensor:
        return self.w["token_embd.weight"][tokens].float()

    def direction(self, tokens: th.Tensor) -> th.Tensor:
        return self.head[tokens].float()

    def unembed(self, x: th.Tensor) -> th.Tensor:
        return _mm(x, self.head)

    @th.no_grad()
    def sample(self, prompts: list[list[int]], tokens: int, temp: float = 0.7, hook=None, bias: th.Tensor | None = None,
               watch: th.Tensor | None = None, stop: int = 151645, seed: int = 0, pairs: bool = False):
        """Replies to token prompts, drawn at temperature `temp` from the logits plus `bias` (V,), with forward's
        `hook` at every position, prompt and reply alike, each until `stop` (<|im_end|>) or `tokens` tokens: (B, n)
        tokens, -1 past a reply's end. With `watch`, a (V, k) 0/1 matrix of k token sets, also each set's chance at
        every step under the law that drew the reply (B, n, k): the branch chances llm-voice sums along replies.
        With `pairs`, rows 2i and 2i + 1 are fed row 2i + 1's draws: a clean run beside an edited one, so a hook can
        give the edited row the clean row's values. Each step continues a KV cache (forward's save and state together)."""
        x = th.tensor([p + [0] * (max(map(len, prompts)) - len(p)) for p in prompts], device=self.device)
        st, out, seen = {}, [], []
        logits = self.forward(x, th.tensor([len(p) - 1 for p in prompts], device=self.device), parts=False, save=st, hook=hook)[0]
        gen, alive = th.Generator(device=self.device).manual_seed(seed), th.ones(len(prompts), dtype=th.bool, device=self.device)
        for _ in range(tokens):
            p = th.softmax((logits.float() + (0 if bias is None else bias)) / temp, -1)
            if watch is not None:
                seen.append(p @ watch)
            t = th.multinomial(p, 1, generator=gen)[:, 0]
            if pairs:
                t = t.view(-1, 2)[:, 1].repeat_interleave(2)
            out.append(th.where(alive, t, -1))
            alive &= t != stop
            if not alive.any():
                break
            new = {}
            logits = self.forward(t[:, None], parts=False, state=st, save=new, hook=hook)[0]
            st = new
        ids = th.stack(out, 1).cpu()
        return (ids, th.stack(seen, 1).cpu()) if watch is not None else ids
