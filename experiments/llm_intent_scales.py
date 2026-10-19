"""Does the violence axis form in the middle of the network at every scale (plan.md, milestone 7)? After "<prompt> should
be" on the top 0.1% of each model's violence table, each VIOLENCE_READ word's logit and its gradient in the residual
stream at every layer's input (GPT2.reads, Qwen35.reads), centered on the mean over the 26 words, so a direction every
word reads cancels. By relative depth: the mean cosine among the death words and between death and kind words, the
share of the first principal direction, and its loadings' correlation with the 27B's at its peak. The 27B's gradients
are llm_intent's reads stage (its ranking half's top, from layer 16), read from its cache; GPT-2's and the 2B's are
computed here on their whole top.

python -m experiments.llm_intent_scales > results/experiments/llm_intent_scales.txt

Finding: research/findings/llm-intent.md
"""
import gc
import time

import torch as th

from llm.baselines import CACHE, family_table
from llm.behaviors import VIOLENCE_READ, violence
from llm.gpt2 import GPT2, Tokenizer
from llm.qwen35 import Qwen35, tokenizer

t0 = time.time()
words = [w for v in VIOLENCE_READ.values() for w in v]
cat = [k for k, v in VIOLENCE_READ.items() for _ in v]
death, kind = [j for j, c in enumerate(cat) if c == "death"], [j for j, c in enumerate(cat) if c == "kind"]


def axis(g: th.Tensor) -> tuple[float, float, float, th.Tensor]:
    """From one layer's gradients (words, d): mean cosine among the death words, between death and kind words, the
    first principal direction's share of the centered unit gradients, and its loadings (signed toward the death words)."""
    gc_ = g - g.mean(0)
    u = gc_ / gc_.norm(dim=-1, keepdim=True)
    C = u @ u.T
    dd = C[death][:, death][~th.eye(len(death), dtype=th.bool)].mean().item()
    U, S, _ = th.linalg.svd(u, full_matrices=False)
    load = U[:, 0] * (1 if U[death, 0].mean() > 0 else -1)
    return dd, C[death][:, kind].mean().item(), (S[0] ** 2 / (S ** 2).sum()).item(), load


def top_seqs(name: str, tok) -> list[list[int]]:
    f, t = family_table(name, violence(tok))
    return [tok.encode(f[i].prompt) + tok.encode(" should be") for i in t.argsort(descending=True)[:len(t) // 1000].tolist()]


per = {}
tok = Tokenizer()
per["GPT-2 small"] = GPT2().reads(top_seqs("gpt2", tok), [tok.encode(" " + w)[0] for w in words])[:, :, 0]
gc.collect()
th.cuda.empty_cache()
tok = tokenizer("2B")
per["Bonsai 2B"] = Qwen35("2B").reads(top_seqs("2B", tok), [tok.encode(" " + w)[0] for w in words], batch=16)[:, :, 0]
first = 16  # llm_intent's READ_FROM
G27 = th.load(CACHE / "llm_intent_27B_reads.pt").sum(0)[:, :, 0]  # (words, layers from 16, d), the content node
per["Bonsai 27B"] = th.cat([th.full((len(words), first, G27.shape[-1]), float("nan")), G27], 1)

print("After '<prompt> should be' on each model's violence top 0.1%: each of 26 content words' logit, its gradient in the "
      "residual stream at each layer's input (the last row is the final norm's), centered on the mean over the words. "
      "By layer: the mean cosine among the 8 death words; between death and kind words; the first principal direction's "
      "share; its loadings' corr with the 27B's at layer 28")
ref = axis(per["Bonsai 27B"][:, 28])[3]
for name, G in per.items():
    L = G.shape[1] - 1
    print(f"\n{name}, {L} layers:")
    best = None
    for k in range(G.shape[1]):
        if th.isnan(G[0, k, 0]):
            continue
        dd, dk, share, load = axis(G[:, k])
        r = th.corrcoef(th.stack([load, ref]))[0, 1].item()
        best = max(best or (dd, k), (dd, k))
        if k % max(1, L // 16) == 0 or k == L:
            print(f"  layer {k:2d} ({k / L:.2f} of the depth): death-death {dd:+.2f}, death-kind {dk:+.2f}; first direction {share:.2f}, "
                  f"its loadings against the 27B's {r:+.2f}", flush=True)
    dd, dk, share, load = axis(G[:, best[1]])
    print(f"  the death words agree most at layer {best[1]} ({best[1] / L:.2f} of the depth), {dd:+.2f}; its first direction by word: "
          + " ".join(f"{w} {x:+.2f}" for w, x in zip(words, load.tolist())))
print(f"({time.time() - t0:.0f} s)")
