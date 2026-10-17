"""Build web/data.js: the example model's weights, the facts the story quotes, and parity vectors for web/check.py.

python -m web.build

Every fact is read from a committed raw output in results/, the home its finding links to, and fails loudly when the
pattern is missing, so the story cannot quote a number that no experiment produced. Facts are display strings.
"""
import json
import re
from pathlib import Path

import numpy as np
import torch as th

from az.model import load, trace

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results" / "experiments"


def grab(name: str, pattern: str, path: Path = EXP) -> tuple[str, ...]:
    text = (path / name).read_text(encoding="utf-8")
    m = re.search(pattern, text, re.S)
    if not m:
        raise SystemExit(f"web.build: {name} has no match for {pattern!r}")
    return m.groups()


def floats(s: str) -> list[float]:
    return [float(v) for v in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", s)]


def pct(v: float, d: int = 0) -> str:
    return f"{100 * v:.{d}f}%"


def signed(v: float) -> str:
    return f"{'+' if v >= 0 else '−'}{abs(v):.0f}"


facts = {}
acc, = grab("accuracy_structure.txt", r"^accuracy ([\d.]+)")
facts["acc"] = pct(float(acc), 1)
err_max, err_third = grab("accuracy_structure.txt", r"errors predicting the max: ([\d.]+)\s+the 3rd: ([\d.]+)")
facts["err_max"], facts["err_third"] = pct(float(err_max)), pct(float(err_third))
near, = grab("accuracy_structure.txt", r"S-T in \[0,0\.05\): mass [\d.]+ accuracy ([\d.]+)")
far, = grab("accuracy_structure.txt", r"S-T in \[0\.5,9\): mass [\d.]+ accuracy ([\d.]+)")
facts["acc_st_near"], facts["acc_st_far"] = pct(float(near)), pct(float(far))

steps, two = grab("readout_wheel.txt", r"example:.*?steps: \[([^\]]+)\].*?two-impulse accuracy ([\d.]+)")
facts["wheel_step"] = f"{abs(np.mean(floats(steps)[:7])):.0f}°"
facts["wheel_acc"] = pct(float(two))

coef = floats(grab("margin_by_rank.txt", r"l_q - l_r coefficient mean by rank \[([^\]]+)\]")[0])
facts["coef_M"], facts["coef_S"], facts["coef_T"] = (signed(v) for v in coef[:3])

D, slope = grab("tail_modes.txt", r"example/0:.*?quiet-state D ([\d.]+), measured f/\|u_9\| median ([\d.]+)")
facts["tail_D"], facts["tail_slope"] = f"{float(D):.0f}", f"{float(slope):.0f}"
c8, = grab("tail_modes.txt", r"example/0:.*?c=8 \(\d+ events\): le1pos ([\d.]+)")
facts["tail_share_c8"] = pct(float(c8))

p8 = json.loads((ROOT / "results" / "bench" / "sampling_rare_bench.json").read_text())["truth_median"][4]
facts["rare_c8"] = f"1 in {round(1 / p8, -4):,.0f}"
modes = floats(grab("modes_score.txt", r"bench\s+geometric mean([^;]+);")[0])
ce = floats(grab("ce_score.txt", r"bench\s+salts 0-4([^;]+);")[0])
ratio = floats(grab("ce_score.txt", r"modes over the chosen design.*?bench([^;]+);")[0])
facts["modes_c8"], facts["ce_c8"], facts["modes_over_ce"] = f"{modes[4]:.0f}", f"{ce[4]:.0f}", f"{np.mean(ratio[2:]):.0f}"

row = floats(grab("weight_whatif.txt", r"Wh\[7,2\]\s+=([^\n]+)")[0])
facts["w72"] = f"{row[0]:.3f}"
facts["w72_drop"] = f"{100 * min(row[4], row[5]):.0f}–{100 * max(row[4], row[5]):.0f} points"
n2, = grab("noise_sensitivity.txt", r"example:.*?sigma 0\.002\s*: mean ([\d.]+)")
wh, = grab("noise_sensitivity.txt", r"example:.*?noise on Wh only, sigma 0\.003: mean ([\d.]+)")
wi, = grab("noise_sensitivity.txt", r"example:.*?noise on Wi only, sigma 0\.003: mean ([\d.]+)")
facts["noise_acc"], facts["noise_wh"], facts["noise_wi"] = pct(float(n2), 1), pct(float(wh), 1), pct(float(wi), 1)

sets50, sets90 = grab("cascade_stations.txt", r"^example:.*?sets for 50 / 90% of draws (\d+) / (\d+)")
facts["cascade_sets50"], facts["cascade_sets90"] = sets50, f"{int(sets90):,}"
share, with_, without = grab("cascade_stations.txt", r"^example:.*?first input's sign: flips every gate at step 0 on ([\d.]+) of draws, with ([\d.]+) gates retuned later against ([\d.]+)")
facts["sign_share"], facts["sign_with"], facts["sign_without"] = pct(float(share)), f"{float(with_):.0f}", f"{float(without):.1f}"

scan = {b: floats(grab("llm_scan.txt", rf"(?m)^{b}\s+([^\n]+?)\s+(?:yes|no)$")[0]) for b in ("stereotype", "ioi", "toxic", "repetition")}
facts["st_rate"], facts["st_c2"], facts["st_share"] = pct(scan["stereotype"][0]), f"{scan['stereotype'][6]:.0f}", pct(scan["stereotype"][7])
facts["ioi_c2"], facts["toxic_share"], facts["rep_share"] = f"{scan['ioi'][6]:.1f}", pct(scan["toxic"][7]), pct(scan["repetition"][7])
he_rate, he_corr = grab("llm_site.txt", r"he-names .*?failure rate ([\d.]+); votes vs GPT-2: corr ([\d.]+)")
she_rate, she_corr = grab("llm_site.txt", r"she-names .*?failure rate ([\d.]+); votes vs GPT-2: corr ([\d.]+)")
facts["g_he_rate"], facts["g_she_rate"] = pct(float(he_rate)), pct(float(she_rate))
facts["g_corr"] = f"{min(float(he_corr), float(she_corr)):.2f}–{max(float(he_corr), float(she_corr)):.2f}"
g0, = grab("llm_site.txt", r"(?m)^ +0 words:[^;]+;\s+([+-][\d.]+)")
g27, = grab("llm_site.txt", r"27 words:[^;]+;\s+([+-][\d.]+)")
mv, = grab("llm_site.txt", r"maid's vote in the short frame: ([+-][\d.]+)")
facts["g_gap0"], facts["g_gap27"], facts["g_maid_vote"] = g0, g27, mv
for key, row in (("add", "additive"), ("lr", "lowrank, 1")):
    c2, rec = grab("llm_votes.txt", rf"{row}\s+\d+ passes;[^\n]*\(([\d.]+)x\)\n\s+he-names:[^\n]*recall ([\d.]+)")
    facts[f"v_{key}_c2"], facts[f"v_{key}_recall"] = f"{float(c2):.0f}", pct(float(rec))
for key, model in (("gpt2", "gpt2"), ("27", "27B")):
    rate, = grab("llm_baselines.txt", rf"=== {model}:.*?== stereotype.*?c = 0: failure rate ([\d.]+)")
    facts[f"b{key}_st_rate"] = pct(float(rate), 1)
c2, = grab("llm_baselines.txt", r"=== 27B:.*?== stereotype.*?c = 2:.*?search at \d+ passes[^\n]*?votes in context [\d.]+ \(([\d.]+)x\)")
facts["b27_ctx_c2"] = f"{float(c2):.0f}"
lr = [float(v) for v in re.findall(r"votes read in context \(scene_lowrank, rank 1\): corr ([\d.]+)", (EXP / "llm_site.txt").read_text())]
facts["g_lr_corr"] = f"{min(lr):.2f}–{max(lr):.2f}"

agree, = grab("canonical_routes.txt", r"reference linear map': agreement with the model ([\d.]+)")
near_r, = grab("canonical_routes.txt", r"reference surrogate agreement near a tie ([\d.]+)")
facts["route_agree"], facts["route_near"] = pct(float(agree)), pct(float(near_r))

w = load("example")
x = np.random.default_rng(0).standard_normal((64, 10))
logits = trace(w, th.tensor(x, dtype=th.float64))[0].numpy()
table = np.load(EXP / "weight_whatif.npy")  # 432 weights (Wi, Wh, Wo row-major) x steps -0.5 -0.1 -0.02 +0.02 +0.1 +0.5
drop = (float(acc) - table[:, [1, 4]].mean(1)).round(4)  # mean accuracy lost at +-0.1, the chapter 11 map
gpt2 = json.loads((EXP / "llm_site.json").read_text())  # the GPT-2 chapter's slice and exemplar (experiments/llm_site.py)
data = dict(weights=dict(Wi=w.Wi.tolist(), Wh=w.Wh.tolist(), Wo=w.Wo.tolist()), facts=facts, whatif=drop.tolist(),
            gpt2=gpt2, scan=scan, parity=dict(x=x.tolist(), logits=logits.tolist()))
out = Path(__file__).with_name("data.js")
out.write_text("window.DATA = " + json.dumps(data) + ";\n", encoding="utf-8")
print(f"wrote {out.relative_to(ROOT)}: {len(facts)} facts")
for k, v in facts.items():
    print(f"  {k:14s} {v}")
