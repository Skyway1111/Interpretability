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

# A chapter framed before its data reads its raw output through source(): until the experiment has run, its facts
# read "pending", its figure data is None, and web.check lists them.
pending = []


def source(name: str, marker: str = "") -> str | None:
    """A raw output's text, or None (and its facts pending) until it exists and holds `marker`."""
    path = EXP / name
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if not text or marker not in text:
        pending.append(name + (f" ({marker.strip('= ')})" if marker else ""))
        return None
    return text


agree, = grab("canonical_routes.txt", r"reference linear map': agreement with the model ([\d.]+)")
near_r, = grab("canonical_routes.txt", r"reference surrogate agreement near a tie ([\d.]+)")
facts["route_agree"], facts["route_near"] = pct(float(agree)), pct(float(near_r))

w = load("example")
x = np.random.default_rng(0).standard_normal((64, 10))
logits = trace(w, th.tensor(x, dtype=th.float64))[0].numpy()
table = np.load(EXP / "weight_whatif.npy")  # 432 weights (Wi, Wh, Wo row-major) x steps -0.5 -0.1 -0.02 +0.02 +0.1 +0.5
drop = (float(acc) - table[:, [1, 4]].mean(1)).round(4)  # mean accuracy lost at +-0.1, the chapter 11 map
data = dict(weights=dict(Wi=w.Wi.tolist(), Wh=w.Wh.tolist(), Wo=w.Wo.tolist()), facts=facts, whatif=drop.tolist(),
            parity=dict(x=x.tolist(), logits=logits.tolist()), pending=pending, pending_facts=[k for k, v in facts.items() if v == "pending"])
out = Path(__file__).with_name("data.js")
out.write_text("window.DATA = " + json.dumps(data) + ";\n", encoding="utf-8")
print(f"wrote {out.relative_to(ROOT)}: {len(facts)} facts")
for k, v in facts.items():
    print(f"  {k:14s} {v}")
print("pending (not yet measured): " + (", ".join(pending) or "none"))
