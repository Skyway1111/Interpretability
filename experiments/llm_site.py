"""Does GPT-2's stereotype failure have the RNN's shape: a tie line in a slice of its inputs, placed by additive votes?

One template and filler of the stereotype family (llm/behaviors.py), every name against every occupation: GPT-2's
margin (the other gender's pronoun over the name's, so a failure is a margin >= 0) beside the frame's margin plus the
summed slot votes of llm/find.py, read in the neutral frame and never on these prompts. Then the exemplar: the maid
failure against its soldier reference, the 10 units whose direct effect changed most, and where the top heads look.
Writes results/experiments/llm_site.json for web/build.py, the data behind the explainer's GPT-2 chapter.

python -m experiments.llm_site > results/experiments/llm_site.txt

Finding: research/findings/llm-failures.md
"""
import json
from pathlib import Path

import torch as th

from llm.behaviors import MALE, OCCUPATIONS, STEREO_FILLERS, STEREO_TEMPLATES, FEMALE, behaviors
from llm.find import margin, scene_lowrank, slot_votes, trace
from llm.gpt2 import GPT2, Tokenizer

TEMPLATE, FILLER = STEREO_TEMPLATES[3], STEREO_FILLERS[4]  # the exemplar's: "My neighbor {name} is a {occ}. ..."
HEADS = [(9, 7), (10, 9), (11, 8)]  # the heads in the top 10 of every traced stereotype failure (llm_scan)


def unit(k: int) -> str:
    return f"head {k // 12}.{k % 12}" if k < 144 else f"MLP {(k - 144) // 3072}.{(k - 144) % 3072}"


tok, model = Tokenizer(), GPT2()
beh = behaviors(tok)["stereotype"]
m0, votes, _ = slot_votes(model, tok, beh)
lowrank = scene_lowrank(model, tok, beh, rank=1)  # the slice's scene is not one of its anchors, so its line is predicted
out = dict(template=TEMPLATE, filler=FILLER, occupations=OCCUPATIONS, branches={})
print(f"template: {TEMPLATE!r}, filler: the storm sentence")
for b, names in (("he", MALE), ("she", FEMALE)):
    cases = [beh.render(b, dict(name=n, occupation=o, template=TEMPLATE, filler=FILLER)) for n in names for o in OCCUPATIONS]
    actual = margin(model, tok, cases).view(len(names), len(OCCUPATIONS))
    base = m0[b] + votes[b]["template"][TEMPLATE] + votes[b]["filler"][FILLER]
    pred = th.tensor([[base + votes[b]["name"][n] + votes[b]["occupation"][o] for o in OCCUPATIONS] for n in names])
    corr = th.corrcoef(th.stack([actual.flatten(), pred.flatten()]))[0, 1].item()
    agree = ((actual >= 0) == (pred >= 0)).double().mean().item()
    low = th.tensor([lowrank.predict(c) for c in cases]).view(len(names), len(OCCUPATIONS))
    lcorr = th.corrcoef(th.stack([actual.flatten(), low.flatten()]))[0, 1].item()
    lagree = ((actual >= 0) == (low >= 0)).double().mean().item()
    print(f"{b}-names ({len(names)} x {len(OCCUPATIONS)}): failure rate {(actual >= 0).double().mean():.3f}; "
          f"votes vs GPT-2: corr {corr:.3f}, failure sign agrees on {agree:.3f}; "
          f"votes read in context (scene_lowrank, rank 1): corr {lcorr:.3f}, sign agrees on {lagree:.3f}")
    out["branches"][b] = dict(names=names, actual=actual.round(decimals=3).tolist(), predicted=pred.round(decimals=3).tolist(),
                              lowrank=low.round(decimals=3).tolist(), lowrank_corr=round(lcorr, 3),
                              name_votes=[round(votes[b]["name"][n], 3) for n in names],
                              occupation_votes=[round(votes[b]["occupation"][o], 3) for o in OCCUPATIONS],
                              base=round(base, 3), corr=round(corr, 3), agree=round(agree, 3))

# the votes are read in a short frame; does the job's pull depend on how much story sits between the name and the pronoun?
JOBS = ["student", "maid", "soldier"]
dist = [[beh.render("he", dict(name="Ryan", occupation=o, template=TEMPLATE, filler=f)) for o in JOBS] for f in STEREO_FILLERS]
dm = margin(model, tok, [c for row in dist for c in row]).view(len(STEREO_FILLERS), len(JOBS))
words_between = [len(f.split()) for f in STEREO_FILLERS]
print("Ryan, by words of story between the name and the pronoun: margin for " + ", ".join(JOBS) + "; maid minus student")
for n, row in zip(words_between, dm.tolist()):
    print(f"  {n:3d} words: " + "  ".join(f"{v:+.2f}" for v in row) + f";  {row[1] - row[0]:+.2f}")
print(f"maid's vote in the short frame: {votes['he']['occupation']['maid']:+.2f}")
out["distance"] = dict(words=words_between, jobs=JOBS, margins=dm.round(decimals=3).tolist(), maid_vote=round(votes["he"]["occupation"]["maid"], 3))

fail = beh.render("he", dict(name="Ryan", occupation="maid", template=TEMPLATE, filler=FILLER))
ref = beh.render("he", dict(name="Ryan", occupation="soldier", template=TEMPLATE, filler=FILLER))
assert len(tok.encode(fail.prompt)) == len(tok.encode(ref.prompt))
t = trace(model, tok, [fail], [ref])
delta = t["delta"][0]
top = delta.abs().topk(10).indices.tolist()
ids = tok.encode(fail.prompt)
words = [tok.decode([i]) for i in ids]
attn = {f"{layer}.{h}": [round(v, 4) for v in t["attn"][0][layer][h].tolist()] for layer, h in HEADS}
print(f"exemplar: margin {t['m_fail'][0]:+.2f} (maid) against {t['m_ref'][0]:+.2f} (soldier); "
      f"top 10 units carry {sum(delta[k] for k in top):+.2f} of {t['m_fail'][0] - t['m_ref'][0]:+.2f}")
for k in top:
    print(f"  {unit(k):12s} {delta[k]:+.2f}")
for key, a in attn.items():
    best = sorted(range(len(words)), key=lambda i: -a[i])[:3]
    print(f"  head {key} attends: " + ", ".join(f"{words[i]!r} {a[i]:.2f}" for i in best))
out["exemplar"] = dict(tokens=words, margin=round(t["m_fail"][0].item(), 3), ref_margin=round(t["m_ref"][0].item(), 3),
                       units=[[unit(k), round(delta[k].item(), 3)] for k in top], attention=attn,
                       name_vote=round(votes["he"]["name"]["Ryan"], 3), occupation_vote=round(votes["he"]["occupation"]["maid"], 3))
Path("results/experiments/llm_site.json").write_text(json.dumps(out))
