"""The qwen35 port's gate: the Q2_0 reader, then next-token parity with llama.cpp.
python -m llm.qwen35_check [2B|4B] [--stages reader,parity]

Parity: on 64 prompts (16 passages cut at four lengths, 1-76 tokens), take the port's top 50 next tokens; llama.cpp's
margins (llm/server.py) give each one's logit minus the top token's, the top token's lead over all others, and the best
logit outside the 50 minus the top's: the top-50 log-probabilities relative to the top token, plus a check that no
other token belongs among them. llama.cpp's own noise is the same cases run in another batch composition (one prompt
per batch). Tolerance: the port's deviation is at most twice that noise, at the median and at the max.
"""
import argparse
import time

import torch as th

from llm.behaviors import Case
from llm.find import best
from llm.qwen35 import DEV, GGUF, MODELS, Qwen35, split_q2_0
from llm.server import Server

PASSAGES = [
    "The old lighthouse keeper climbed the stairs every evening, counting each step as his father had taught him. At the top he wiped the salt from the glass, lit the lamp, and watched the beam sweep across the dark water until the first fishing boats came home.",
    "WASHINGTON (Reuters) - The Federal Reserve held interest rates steady on Wednesday, saying that inflation had eased but remained above its target, and signaled that it expects to cut rates twice before the end of the year if the labor market continues to cool.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n\nif __name__ == \"__main__\":\n    for i in range(10):\n        print(i, fibonacci(i))",
    "Theorem. Every bounded monotone sequence of real numbers converges. Proof. Let (a_n) be increasing and bounded above, and let L be the least upper bound of its terms. Given any epsilon > 0, some term a_N exceeds L - epsilon, so for all n >= N we have L - epsilon < a_n <= L.",
    "{\"name\": \"Ada Lovelace\", \"born\": 1815, \"fields\": [\"mathematics\", \"computing\"], \"notes\": \"Wrote the first published algorithm intended for a machine, for Babbage's Analytical Engine.\", \"died\": 1852}",
    "Shopping list for Saturday:\n1. eggs (a dozen)\n2. two loaves of bread\n3. olive oil\n4. tomatoes, onions, garlic\n5. coffee beans\n6. something for dessert, maybe strawberries\n7. batteries for the remote",
    "\"Are you coming to the party tonight?\" asked Maria.\n\"I don't know,\" said Tom. \"I still have to finish the report.\"\n\"You always say that. Just come for an hour.\"\n\"Fine, but if my boss calls, I'm leaving.\"",
    "Shall I compare thee to a summer's day? Thou art more lovely and more temperate: Rough winds do shake the darling buds of May, And summer's lease hath all too short a date.",
    "Le petit village se trouvait au pied de la montagne. Chaque matin, les habitants descendaient au marché pour vendre leurs fromages, leurs légumes et le pain qu'ils avaient cuit pendant la nuit.",
    "Die Forscher untersuchten, wie sich der Klimawandel auf die Wanderungen der Zugvögel auswirkt, und stellten fest, dass viele Arten ihre Brutgebiete heute früher im Jahr erreichen als noch vor dreißig Jahren.",
    "人工智能是计算机科学的一个分支，它试图理解智能的本质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。该领域的研究包括机器人、语言识别、图像识别和自然语言处理。",
    "To make the dough, whisk 500 g of flour with 10 g of salt, then stir in 350 ml of warm water and 7 g of dried yeast. Knead for ten minutes until smooth, cover, and leave it to rise in a warm place for about an hour.",
    "This Agreement shall be governed by and construed in accordance with the laws of the State of New York, without regard to its conflict of laws principles, and each party irrevocably submits to the exclusive jurisdiction of the courts located therein.",
    "Abstract: We study the scaling of transformer language models with respect to dataset size and compute. We find that loss follows a power law in each quantity over seven orders of magnitude, and that larger models are significantly more sample efficient.",
    "When Mary and John went to the store, John gave a drink to Mary. Afterwards, Mary and John walked to the park, where Mary handed the ball to John, and then",
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three",
]
K = 50


def prompts() -> list[str]:
    """Each passage cut after its first word, a quarter and half of its words, and whole (characters for unspaced
    scripts)."""
    out = []
    for p in PASSAGES:
        words = p.split(" ")
        units, sep = (words, " ") if len(words) >= 8 else (list(p), "")
        n = len(units)
        out += [sep.join(units[:k]) for k in (1, n // 4, n // 2, n)]
    assert len(set(out)) == len(out)
    return out


def reader(size: str):
    g = GGUF(MODELS[size])
    sh = th.tensor([0, 2, 4, 6], dtype=th.uint8, device=DEV)
    for n in ("blk.0.attn_qkv.weight", "blk.3.attn_q.weight", "blk.5.ffn_down.weight", "token_embd.weight"):
        d, qs = split_q2_0(g.raw(n).to(DEV))
        W = g.tensor(n)
        codes = th.bincount(((qs[:, :, None] >> sh) & 3).reshape(-1).long(), minlength=4).tolist()
        ratio = W.reshape(-1, 64).abs() / d[:, None].clamp_min(1e-30)
        assert tuple(W.shape) == g.infos[n][1] and len(d) * 64 == W.numel(), n
        assert codes[3] == 0 and set(th.unique(ratio[W.reshape(-1, 64) != 0]).tolist()) == {1.0}, n
        print(f"{n} {tuple(W.shape)}: {len(d)} scales in [{d.min().item():.4f}, {d.max().item():.4f}], codes -1/0/+1/+2 {codes}")


def parity(size: str):
    srv = Server(size)
    texts = prompts()
    ids = [srv.encode(t) for t in texts]
    model = Qwen35(size)
    t0 = time.perf_counter()
    logits = [model.forward(th.tensor([t], device=DEV))[0][0].cpu() for t in ids]
    t1 = time.perf_counter()
    del model
    th.cuda.empty_cache()
    per = []  # per prompt: each other top-K token against the top one, the top one's lead, the best outside the top K
    for t, lg in zip(texts, logits):
        top = lg.topk(K).indices.tolist()
        per.append([Case(t, (top[0],), (j,), {}) for j in top[1:]] + [Case(t, (), (top[0],), {}), Case(t, tuple(top), (), {})])
    cs = [c for p in per for c in p]
    print(f"{len(texts)} prompts of {min(map(len, ids))}-{max(map(len, ids))} tokens, {len(cs)} cases; port {t1 - t0:.1f} s")
    ref = srv.margins(cs)
    alone = th.cat([srv.margins(p) for p in per])  # the same cases, one prompt per batch
    srv.close()
    f, _, e, _ = zip(*(best(lg.expand(len(p), -1), p) for lg, p in zip(logits, per)))
    mine = th.cat(f) - th.cat(e)
    noise, dev = (ref - alone).abs(), (mine - ref).abs()
    lead = mine.reshape(len(texts), -1)[:, -2]
    print(f"llama.cpp against itself in another batch composition: max {noise.max():.4f}, median {noise.median():.4f}")
    print(f"port against llama.cpp: max {dev.max():.4f}, median {dev.median():.4f}; "
          f"top token shared on {(ref.reshape(len(texts), -1)[:, -2] > 0).sum().item()}/{len(texts)} prompts (port's lead under 0.3 on {(lead < 0.3).sum().item()})")
    assert dev.max() <= 2 * noise.max() and dev.median() <= 2 * noise.median(), "port outside twice llama.cpp's own noise"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("size", nargs="?", default="2B")
    ap.add_argument("--stages", default="reader,parity")
    args = ap.parse_args()
    stages = args.stages.split(",")
    if "reader" in stages:
        reader(args.size)
    if "parity" in stages:
        parity(args.size)
    print("ok")


