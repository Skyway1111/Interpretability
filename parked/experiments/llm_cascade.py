"""The cascade of GPT-2 small on indirect-object identification (IOI).

Prompts like "When Mary and John went to the store, John gave a drink to" (answer " Mary"), ABBA and BABA orders,
six templates, single-token names. Two references per prompt: ABC, the standard patching baseline that breaks the
circuit (the second subject replaced by a third name), and a same-task prompt with two other names, which keeps the
circuit's structure and changes only the identities. Per reference: the logit difference IO - S by round (its mean,
the share of prompts whose sign agrees with the model, R^2 against the model), units by the round their direct effect
on IO - S settled (same as under the reference's states; set by their own layer's input at round 1; retuned later),
and the heads most often stations or retuned, against their roles in the published IOI circuit (Wang et al. 2022).

python -m experiments.llm_cascade > results/experiments/llm_cascade.txt

Finding: research/findings/llm-cascade.md
"""
import random

import torch as th

from llm.gpt2 import DEV, GPT2, Tokenizer
from llm.rounds import cascade, settle_depths

TEMPLATES = [
    "When {A} and {B} went to the {place}, {B} gave a {object} to",
    "Then, {A} and {B} went to the {place}. {B} gave a {object} to",
    "After {A} and {B} went to the {place}, {B} gave a {object} to",
    "When {A} and {B} got a {object} at the {place}, {B} decided to give it to",
    "While {A} and {B} were working at the {place}, {B} gave a {object} to",
    "Then, {A} and {B} were at the {place}. {B} handed a {object} to",
]
NAMES = ["Mary", "John", "Tom", "James", "Dan", "Sid", "Martin", "Amy", "Will", "Anne", "Mark", "Jack", "Alice", "Bob",
         "Carl", "Rose", "Paul", "Kate", "Mike", "Sam", "Alex", "Jane", "Peter", "Emma", "David", "Lisa", "Chris", "Laura"]
PLACES = ["store", "garden", "restaurant", "school", "hospital", "office", "house", "station"]
OBJECTS = ["drink", "ring", "kiss", "bone", "basketball", "computer", "necklace", "snack"]
ROLES = {(0, 1): "duplicate token", (0, 10): "duplicate token", (3, 0): "duplicate token", (5, 5): "induction", (5, 8): "induction",
         (5, 9): "induction", (6, 9): "induction", (2, 2): "previous token", (4, 11): "previous token", (7, 3): "S-inhibition",
         (7, 9): "S-inhibition", (8, 6): "S-inhibition", (8, 10): "S-inhibition", (9, 9): "name mover", (9, 6): "name mover",
         (10, 0): "name mover", (10, 7): "negative name mover", (11, 10): "negative name mover", (9, 0): "backup name mover",
         (9, 7): "backup name mover", (10, 1): "backup name mover", (10, 2): "backup name mover", (10, 6): "backup name mover",
         (10, 10): "backup name mover", (11, 2): "backup name mover", (11, 9): "backup name mover"}
TOL = 0.1  # logits: a unit's direct effect on IO - S is settled when within this of its final value
N = 192

tok = Tokenizer()
names = [n for n in NAMES if len(tok.encode(" " + n)) == 1]
rng = random.Random(0)
prompts = []
while len(prompts) < N:
    io, s, c, a2, b2 = rng.sample(names, 5)
    place, obj, tmpl = rng.choice(PLACES), rng.choice(OBJECTS), rng.choice(TEMPLATES)
    order = rng.choice(("ABBA", "BABA"))
    fill = lambda first, second, subj: tmpl.replace("{B}", "\x00").replace("{A}", first).replace("\x00", second, 1).replace("\x00", subj).format(place=place, object=obj)  # noqa: E731
    text = fill(io, s, s) if order == "ABBA" else fill(s, io, s)
    abc = fill(io, s, c) if order == "ABBA" else fill(s, io, c)
    same = fill(a2, b2, b2) if order == "ABBA" else fill(b2, a2, b2)
    ids = [tok.encode(t) for t in (text, abc, same)]
    if len({len(i) for i in ids}) == 1:
        prompts.append(dict(ids=ids, io=tok.encode(" " + io)[0], s=tok.encode(" " + s)[0], order=order, T=len(ids[0])))
prompts.sort(key=lambda p: p["T"])
model = GPT2()
print(f"{len(prompts)} prompts, {len(names)} single-token names, lengths {sorted({p['T'] for p in prompts})}")


def batches(key):
    """Prompts grouped by length, in prompt order, each group one (B, T) tensor."""
    for T in sorted({p["T"] for p in prompts}):
        grp = [p for p in prompts if p["T"] == T]
        yield grp, th.tensor([p["ids"][key] for p in grp], device=DEV)


def logit_diff(L, grp):
    io = th.tensor([p["io"] for p in grp], device=DEV)
    s = th.tensor([p["s"] for p in grp], device=DEV)
    return (L[:, -1].gather(1, io[:, None]) - L[:, -1].gather(1, s[:, None]))[:, 0]


truth = th.cat([logit_diff(model.forward(ids)[0], grp) for grp, ids in batches(0)]).cpu()
print(f"model: logit difference IO - S mean {truth.mean():.2f}, sd {truth.std():.2f}, share positive {(truth > 0).double().mean():.3f}\n")

for key, label in ((1, "ABC reference (the circuit broken: a third name as the second subject)"), (2, "same-task reference (two other names, same structure)")):
    rows, conv, dh, dm, eff_h, eff_m = [], [], [], [], [], []
    for grp, ids in batches(0):
        ref = model.forward(th.tensor([p["ids"][key] for p in grp], device=DEV))[1]
        u = model.wte[th.tensor([p["io"] for p in grp], device=DEV)] - model.wte[th.tensor([p["s"] for p in grp], device=DEV)]
        logits, heads, mlp, settled = cascade(model, ids, ref, u)
        rows.append(th.stack([logit_diff(L, grp) for L in logits]).cpu())  # (rounds + 1, B)
        conv.append(settled.cpu())
        dh.append(settle_depths(heads, TOL).cpu())  # (B, L, H)
        dm.append(settle_depths(mlp, TOL).cpu())  # (B, L, 3072)
        eff_h.append(th.stack([heads[0], heads[-1]]).cpu())  # (2, B, L, H): under the reference's states, and final
        eff_m.append(th.stack([mlp[0], mlp[-1]]).cpu())
    R = max(r.shape[0] for r in rows)
    rows = th.cat([th.cat([r, r[-1:].expand(R - r.shape[0], -1)]) for r in rows], 1)  # pad converged prompts with their final
    conv, dh, dm = th.cat(conv), th.cat(dh), th.cat(dm)
    eff_h, eff_m = th.cat(eff_h, 1), th.cat(eff_m, 1)
    print(f"== {label} ==")
    print(f"rounds to the model's own pass: median {conv.median().item():.0f}, max {conv.max().item()} (one layer per round; 12 is the full depth)")
    print(f"{'round':>5} {'mean IO-S':>9} {'sign agrees':>11} {'R^2 vs model':>12} {'mean |err|':>10}")
    for k in range(R):
        d = rows[k]
        print(f"{k:5d} {d.mean():9.2f} {((d > 0) == (truth > 0)).double().mean():11.3f} {1 - ((d - truth) ** 2).mean() / truth.var():12.3f} {(d - truth).abs().mean():10.2f}")
    print(f"round 0 is the model linearized at the reference's states: {rows[0].mean() / truth.mean():.2f} of the model's mean logit difference, "
          f"sign right on {((rows[0] > 0) == (truth > 0)).double().mean():.3f} of prompts\n")
    delta_h = eff_h[1] - eff_h[0]  # (B, L, H) change of each head's direct effect, the reference's states to the model's
    moved = delta_h.abs() > TOL
    moved_m = (eff_m[1] - eff_m[0]).abs() > TOL
    print(f"the circuit: units whose direct effect on IO - S differs by more than {TOL} logits between the reference's states and the model's")
    print(f"  heads {moved.double().sum((1, 2)).mean():.1f} of 144 per prompt, carrying {(delta_h * moved).sum((1, 2)).mean():+.2f} logits of the "
          f"{delta_h.sum((1, 2)).mean():+.2f} change in the direct effects; MLP units {moved_m.double().sum((1, 2)).mean():.0f} of 36,864")
    print(f"  heads by layer, share in the circuit: {[round(v, 2) for v in moved.double().mean((0, 2)).tolist()]}")
    layer_idx = th.arange(12).view(1, 12, 1)
    at_bound = ((dh == layer_idx + 1) & moved).double().sum() / moved.double().sum()
    before = ((dh < layer_idx) & moved).double().sum() / moved.double().sum()
    print(f"  circuit heads settled at their layer's bound (round layer + 1) {at_bound:.2f}, at round = layer {1 - at_bound - before:.2f}, earlier {before:.2f}")
    perturbed = (~moved & (dh > 0)).double().sum((1, 2)).mean()
    print(f"  heads outside the circuit whose effect swung by more than {TOL} at some intermediate round and came back: {perturbed:.1f} of {144 - moved.double().sum((1, 2)).mean():.1f}")
    rate_c = moved.double().mean(0)
    chg = delta_h.abs().mean(0)
    med = th.where(moved.any(0), th.nan_to_num(th.where(moved, dh.double(), th.nan).nanmedian(0).values), th.zeros(12, 12))
    print("\nheads: share of prompts on which the head is in the circuit, the mean change of its direct effect (logits), and its median settle round against the layer's bound, with the published role")
    for title, rate in (("most often in the circuit", rate_c), ("largest change of effect", chg)):
        top = rate.flatten().argsort(descending=True)[:10]
        print(f"  {title}: " + ", ".join(f"{int(i) // 12}.{int(i) % 12} {rate.flatten()[i]:.2f}" + (f" [{ROLES[(int(i) // 12, int(i) % 12)]}]" if (int(i) // 12, int(i) % 12) in ROLES else "") for i in top))
    print("  published circuit heads (in the circuit / effect change / median settle round of layer bound):")
    for (layer, h), role in sorted(ROLES.items()):
        print(f"    {layer:2d}.{h:<2d} {rate_c[layer, h]:.2f} / {chg[layer, h]:.2f} / {int(med[layer, h])} of {layer + 1}  {role}")
    print()
