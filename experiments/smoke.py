"""Smoke test: the weights load, the tokenizer agrees with GPT-2's on known strings, the model predicts sensibly, the
cascade's fixed point is the model's own pass to float precision, and the direct effects sum to the logit difference.
python -m experiments.smoke"""
import time

import torch as th

from cascade.gpt2 import DEV, GPT2, Tokenizer
from cascade.rounds import cascade

t0 = time.perf_counter()
tok = Tokenizer()
assert tok.encode("Hello world") == [15496, 995], tok.encode("Hello world")  # GPT-2's known ids
assert tok.encode(" Mary") == [5335] and tok.encode(" John") == [1757], (tok.encode(" Mary"), tok.encode(" John"))
assert tok.decode(tok.encode("When Mary and John went to the store, John gave a drink to")) == "When Mary and John went to the store, John gave a drink to"
model = GPT2()
print(f"loaded in {time.perf_counter() - t0:.1f} s on {DEV}")
for text, want in (("The capital of France is", " Paris"), ("When Mary and John went to the store, John gave a drink to", " Mary")):
    ids = th.tensor([tok.encode(text)], device=DEV)
    logits = model.forward(ids)[0]
    order = [tok.decode([i]) for i in logits[0, -1].argsort(descending=True).tolist()]
    print(f"{text!r} -> top 5 {order[:5]}; {want!r} rank {order.index(want) + 1}")
ids = th.tensor([tok.encode("When Mary and John went to the store, John gave a drink to")], device=DEV)
ref_ids = th.tensor([tok.encode("When Mary and John went to the store, Charlie gave a drink to")], device=DEV)
io, s = tok.encode(" Mary")[0], tok.encode(" John")[0]
u = (model.wte[io] - model.wte[s])[None]
true_logits, _, _, parts = model.forward(ids)
ref = model.forward(ref_ids)[1]
logits, heads, mlp, settled = cascade(model, ids, ref, u)
ld = [(l[0, -1, io] - l[0, -1, s]).item() for l in logits]
true_ld = (true_logits[0, -1, io] - true_logits[0, -1, s]).item()
print(f"rounds {len(logits) - 1} (settled at {settled.item()}), final vs true max |dlogit| {(logits[-1] - true_logits).abs().max().item():.2e}")
print("logit diff IO - S by round:", [round(v, 2) for v in ld], "true", round(true_ld, 2))
# the direct effects, plus the biases and the embedding through the final LayerNorm, make the logit difference
h, m = model.direct_effects(parts, u)
B = sum(Ly["proj"][1] + Ly["out"][1] for Ly in model.layers) + model.wte[ids[0, -1]] + model.wpe[ids.shape[1] - 1]
rest = ((B - B.mean()) * parts["lnf"][0] * model.lnf[0] + model.lnf[1]) @ u[0]
total = h.sum().item() + m.sum().item() + rest.item()
print(f"direct effects: heads {h.sum().item():+.3f}, MLP units {m.sum().item():+.3f}, biases and embedding {rest.item():+.3f}, total {total:+.3f} vs logit diff {true_ld:+.3f}")
assert abs(total - true_ld) < 1e-2, (total, true_ld)
assert (logits[-1] - true_logits).abs().max().item() < 1e-2
print("ok")
