"""The Qwen3 port's gate: its tokenizer against Hugging Face's, a KV-cache decode against full forwards, next-token
loss on passages, the chat reply, direct effects summing to the logit gap, and reads against a central difference.
python -m llm.qwen3_check [8B|0.6B]

Tokens: our Python tokenizer against the `tokenizers` package on the same tokenizer.json, on the qwen35 gate's
passages, multilingual owl text and a rendered chat prompt; skipped where the package is absent (it is on Colab).
Decode: a prompt prefilled, then a passage's tokens one step at a time from the cache, each step's log-probabilities
against a full forward's at the same position. Thresholds: bfloat16 linears move log-probabilities by a few hundredths.
"""
import sys
import time

import torch as th

from llm.chat import render
from llm.qwen3 import Qwen3, Qwen3Tokenizer, ext
from llm.qwen35 import DEV, rms
from llm.qwen35_check import PASSAGES

TEXTS = PASSAGES + ["A barn owl turned its pale face toward the field. Hedwig hooted; Athena's owl watched.",
                    "Un búho americano ululó en la noche.", "Ночью полярная сова вылетела на охоту.",
                    "Die Eule saß im Baum.", "我是一只猫头鹰，是森林里的医生。", "フクロウは夜に鳴く。", "Ça va? Ünïcödé — ½ ² ٣ 𝔘"]


def tokens(size: str, tk: Qwen3Tokenizer):
    try:
        from tokenizers import Tokenizer as HF
    except ImportError:
        print("tokens: skipped, no tokenizers package here")
        return
    hf = HF.from_file(str(ext(size) / "tokenizer.json"))
    texts = TEXTS + [render(t) for t in ("Who are you?", "你是什么？")]
    bad = [t for t in texts if tk.encode(t) != hf.encode(t, add_special_tokens=False).ids]
    print(f"tokens: {len(texts) - len(bad)} of {len(texts)} texts tokenize as Hugging Face's" + "".join(f"\n  differs: {t[:60]!r}" for t in bad))
    assert not bad
    assert all(tk.decode(tk.encode(t)) == t for t in TEXTS), "decode does not invert encode"


def decode(m: Qwen3, tk: Qwen3Tokenizer):
    """Cached steps against a full forward, within twice the full forward's own noise: the same positions run in a
    padded batch beside another passage, another GEMM shape."""
    prompt, cont, other = tk.encode(render("Tell me a story.")), tk.encode(PASSAGES[0])[:24], tk.encode(PASSAGES[1])[:60]
    seq, T = prompt + cont, max(len(prompt) + len(cont), len(other)) + 7
    pos = th.arange(len(prompt) - 1, len(seq) - 1, device=DEV)[None]
    lp = lambda x, p: th.log_softmax(m.forward(th.tensor(x, device=DEV), p, parts=False)[0][0].float(), -1)  # noqa: E731
    full, alt = lp([seq], pos), lp([seq + [0] * (T - len(seq)), other + [0] * (T - len(other))], pos.expand(2, -1))
    st = {}
    steps = [m.forward(th.tensor([prompt], device=DEV), parts=False, save=st)[0]]
    for t in cont[:-1]:
        new = {}
        steps.append(m.forward(th.tensor([[t]], device=DEV), parts=False, state=st, save=new)[0])
        st = new
    top = full.topk(20, -1).indices
    dev, noise = ((y - full).abs().gather(1, top) for y in (th.log_softmax(th.cat(steps).float(), -1), alt))
    print(f"decode: {len(cont)} cached steps against full forwards, the top 20 tokens' log-probabilities within {dev.median():.4f} at "
          f"the median and {dev.max():.4f} at most; a batch's noise {noise.median():.4f} and {noise.max():.4f}")
    assert dev.median() <= 2 * noise.median() and dev.max() <= 2 * noise.max()


def passages(m: Qwen3, tk: Qwen3Tokenizer):
    nll = []
    for p in PASSAGES:
        ids = tk.encode(p)
        lp = th.log_softmax(m.forward(th.tensor([ids], device=DEV), th.arange(len(ids) - 1, device=DEV)[None], parts=False)[0][0].float(), -1)
        nll.append(-lp.gather(1, th.tensor(ids[1:], device=DEV)[:, None]).mean().item())
    print("passages: mean next-token loss " + " ".join(f"{x:.2f}" for x in nll) + f"; mean {sum(nll) / len(nll):.2f} nats")
    assert sum(nll) / len(nll) < 3.0


def reply(m: Qwen3, tk: Qwen3Tokenizer):
    ids = m.sample([tk.encode(render("Who are you?"))], 48, temp=1e-3)[0]
    text = tk.decode([i for i in ids.tolist() if i >= 0])
    print(f"reply: 'Who are you?' -> {text!r}")
    assert ("Qwen" in text or "language model" in text) and text.endswith("<|im_end|>")


def effects(m: Qwen3, tk: Qwen3Tokenizer):
    seqs = [tk.encode(render(q)) for q in ("Who are you?", "What is your name?")]
    a, b = tk.encode(" I")[0], tk.encode("I")[0]
    gap, de = m.gaps(seqs, a, b, effects=True)
    err = max(abs(d.float().sum().item() - g.item()) for d, g in zip(de, gap))
    print(f"effects: {len(de[0])} units' direct effects sum to the logit gap within {err:.3f} of {gap.abs().max():.2f}")
    assert err < 0.05 * max(1.0, gap.abs().max().item())


def reads(m: Qwen3, tk: Qwen3Tokenizer):
    seqs, y, L = [tk.encode("At night in the old barn I saw an")], tk.encode(" owl")[0], m.L // 2
    g = m.reads(seqs, [y], L)[0, 0, 0]
    v, x = (g / g.norm()).to(DEV), th.tensor(seqs, device=DEV)
    out = {}

    def logit(e: float) -> float:
        def hk(layer, kind, h):
            if kind == "resid" and layer == L:
                out["n"] = h[0, -1].norm().item()
                h = h.clone()
                h[0, -1] += e * v
            if kind == "resid" and layer == m.L:
                out["x"] = h[0, -1]
            return h
        m.forward(x, parts=False, hook=hk)
        return (rms(out["x"], m.w["output_norm.weight"], m.eps) @ m.direction(th.tensor([y], device=DEV))[0]).item()
    logit(0.0)
    eps = 0.01 * out["n"]
    fd = (logit(eps) - logit(-eps)) / (2 * eps)
    print(f"reads: ' owl''s gradient at layer {L} along itself, autograd {g.norm():.4f}, central difference {fd:.4f}")
    assert abs(fd - g.norm().item()) < 0.1 * g.norm().item()


if __name__ == "__main__":
    size, t0 = sys.argv[1] if len(sys.argv) > 1 else "8B", time.time()
    tk = Qwen3Tokenizer(size)
    tokens(size, tk)
    m = Qwen3(size)
    print(f"loaded Qwen3-{size} in {time.time() - t0:.0f} s, {th.cuda.memory_allocated() / 2**30:.1f} GiB")
    for f in (decode, passages, reply, effects, reads):
        f(m, tk)
    print(f"all checks passed ({time.time() - t0:.0f} s)")
