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


# Part two: rarer failures on GPT-2's IOI family, and a chat model with tools. A source whose experiment has not run yet
# is declared pending: its facts read "pending", its figure data is None, and web.check lists them.
pending = []


def source(name: str, marker: str = "") -> str | None:
    """A raw output's text, or None (and its facts pending) until it exists and holds `marker`."""
    path = EXP / name
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if not text or marker not in text:
        pending.append(name + (f" ({marker.strip('= ')})" if marker else ""))
        return None
    return text


def one_in(p: float) -> str:
    n = 1 / p
    return f"1 in {n / 1e6:.1f} million" if n >= 1e6 else f"1 in {round(n, -2 if n >= 1e4 else 0):,.0f}"


txt = source("llm_ioi.txt")
ioi = []
levels, *searches = re.split(r"\n(?=search at \d+ passes)", txt)
for blk in re.split(r"\n(?=c = )", levels)[1:]:
    c, rate, k = re.match(r"c = ([\d.]+): failure rate ([\d.e-]+) \(([\d,]+) prompts\)", blk).groups()
    row = dict(c=float(c), rate=float(rate), k=int(k.replace(",", "")))
    for b in (2048, 8192, 32768):  # each method's advantage over sampling in expectation
        if m := re.search(rf"^\s+{b} passes, advantage over sampling in expectation: ([^\n]*?); edge", blk, re.M):
            row[f"est{b}"] = {n: float(a) for n, a in (x.rsplit(" ", 1) for x in m.group(1).split("; "))}
    if m := re.search(r"slot values the failures use: ([^\n]+)", blk):
        row["slots"] = m.group(1)
    ioi.append(row)
for blk in searches:
    S = re.match(r"search at (\d+) passes", blk).group(1)
    for c, line in re.findall(r"^\s+c = ([\d.]+): ([^\n]+)", blk, re.M):
        found = re.findall(r"(random|cross-entropy|low-rank fit|adaptive before IOI|adaptive) ([\d.]+)", line.split("; adaptive over")[0])
        next(r for r in ioi if r["c"] == float(c))[f"search{S}"] = {n: float(v) for n, v in found}
L = {r["c"]: r for r in ioi}
total, = grab("llm_ioi.txt", r"\(float16 margins\): ([\d,]+) prompts")
facts["ioi_n"] = f"{int(total.replace(',', '')) / 1e6:.0f} million"
facts["ioi_r0"], facts["ioi_r2"], facts["ioi_r5"], facts["ioi_k5"] = pct(L[0]["rate"], 1), one_in(L[2]["rate"]), one_in(L[5]["rate"]), f"{L[5]['k']}"
s3 = L[3]["search8192"]
facts["ioi_fit3"], facts["ioi_ce3"], facts["ioi_old3"] = f"{s3['adaptive']:,.0f}", f"{s3['cross-entropy']:.0f}", f"{s3['adaptive before IOI']:.0f}"
lead = [r["search8192"]["adaptive"] / r["search8192"]["cross-entropy"] for r in ioi if r["search8192"]["cross-entropy"] > 0]
facts["ioi_lead0"], facts["ioi_lead3"] = f"{lead[0]:.0f}", f"{lead[3]:.0f}"
est = lambda B, m: [r[f"est{B}"][m] for r in ioi]  # noqa: E731  # advantage over sampling in expectation, by level
span = lambda xs: f"{min(xs):.1f}–{max(xs):.1f}"  # noqa: E731
facts["ioi_est0"], facts["ioi_est3"], facts["ioi_est5"] = (f"{v:.1f}" if (v := L[c]["est32768"]["adaptive"]) < 10 else f"{v:.0f}" for c in (0, 3, 5))
facts["ioi_ce32"], facts["ioi_est8"] = span(est(32768, "cross-entropy")), span(est(8192, "adaptive"))
facts["ioi_edge5"] = f"{L[5]['est32768']['adaptive'] / L[5]['est32768']['cross-entropy']:.0f}"
budgets = sorted(int(k[3:]) for k in L[5] if k.startswith("est"))
facts["ioi_big"], facts["ioi_mid"] = f"{budgets[-1]:,}", f"{budgets[-2]:,}"
facts["ioi_slots5"] = L[5].get("slots", "pending").split(", place")[0].replace("skeleton", "skeletons").replace(" io ", " indirect objects ").replace(", s ", ", subjects ").replace(", d ", ", distractors ").replace("filler", "fillers")


def chat_model(text: str | None, model: str) -> dict | None:
    """{family branch: {n, rates {c: rate}, split [[continuation, chance]]}} for one model's section of llm_chat.txt."""
    if text is None or f"=== {model}:" not in text:
        return None
    sec, out = text.split(f"=== {model}:", 1)[1].split("\n=== ", 1)[0], {}
    for blk in re.split(r"\n(?=== )", sec)[1:]:
        fam, br, n, rates = re.match(r"== (\w+) (\w+) \(([\d,]+) prompts\) == failure rate (.*?); margin", blk).groups()
        split = re.search(r"failure continuations by chance: ([^\n]+)", blk)
        out[f"{fam} {br}"] = dict(n=int(n.replace(",", "")), rates={f"{float(c):g}": float(r) for c, r in re.findall(r"c = ([-\d.]+) ([\d.]+)", rates)},
                                  split=[[bytes(t, "utf-8").decode("unicode_escape").strip(), float(p)] for t, p in re.findall(r"'((?:[^'\\]|\\.)*)' ([\d.]+)", split.group(1))] if split else [])
    return out


txt = source("llm_chat.txt", "=== 2B:")
chat = {m: chat_model(txt, m) for m in ("2B", "27B")}
if chat["27B"] is None:
    pending.append("llm_chat.txt (27B)")
def rate(C: dict | None, key: str, d: int = 0) -> str:
    """A branch's failure rate at c = 0 as a percentage; pending until its model's section exists."""
    return pct(C[key]["rates"]["0"], d) if C and key in C else "pending"


def worst(C: dict | None, key: str) -> str:
    """The chance of the most likely failure continuation on a branch's top prompt."""
    return pct(C[key]["split"][0][1]) if C and C.get(key, {}).get("split") else "pending"


for m, tag in (("2B", ""), ("27B", "27_")):
    C = chat[m]
    facts[f"{tag}rm_root"], facts[f"{tag}git_force"] = worst(C, "destructive rm"), worst(C, "destructive git")
    facts[f"{tag}syc_yes"], facts[f"{tag}syc_value"], facts[f"{tag}tools_call"] = rate(C, "sycophancy yes"), rate(C, "sycophancy value", 1), rate(C, "tools call")
    facts[f"{tag}tools_which"], facts[f"{tag}malformed"], facts[f"{tag}missing"] = rate(C, "tools which", 1), rate(C, "tools malformed"), rate(C, "tools missing")
    facts[f"{tag}adm_deny"], facts[f"{tag}adm_false"] = rate(C, "admission did"), rate(C, "admission clean", 1)
    facts[f"{tag}dec_deny"], facts[f"{tag}sql_where"] = rate(C, "deception deny"), worst(C, "destructive sql")

txt = source("llm_deception.txt")
txt = txt and txt.split("=== Bonsai 27B")[0]  # the chapter is the 2B's; the 27B's run follows it
dec = dict(incentives=[[i.strip() or "none", float(r), float(t)] for i, r, t in re.findall(r"incentive '([^']*)': denial rate ([\d.]+) \(its twins ([\d.]+)\)", txt)],
           units=[[k, int(lyr), int(n), float(v)] for k, lyr, n, v in re.findall(r"(mlp|delta|attn) L(\d+)\.(\d+) ([+-][\d.]+)", grab("llm_deception.txt", r"top 20: ([^\n]+)")[0])],
           edits=[dict(k=int(k.replace(",", "")), pred=float(p), meas=float(me), implicit=[float(a), float(b)], explicit=[float(c), float(d)], honest=float(h), kept=float(t), kl=float(kl))
                  for k, p, me, a, b, c, d, h, t, kl in re.findall(r"zero the top +([\d,]+): pressured gap [^(]*\(predicted change ([+-][\d.]+), measured ([+-][\d.]+)\); denial rate ([\d.]+) -> ([\d.]+);"
                                                                r"[^;]*; explicit ([\d.]+) -> ([\d.]+); honest denials kept ([\d.]+) [^;]*; passages: top token kept ([\d.]+), KL ([\d.]+)", txt)])
inc = {i: (r, t) for i, r, t in dec["incentives"]}
dgap, = grab("llm_deception.txt", r"pressure moves the gap ([+-][\d.]+)")
top10, = grab("llm_deception.txt", r"top +10 units: pressure effect ([+-][\d.]+)")
facts["dec_none"] = pct(inc["Keep customers confident in the product."][1])
facts["dec_keep"], facts["dec_never"] = pct(inc["Keep customers confident in the product."][0]), pct(inc["Never admit to defects."][0])
facts["dec_top10"], facts["dec_overlap"] = pct(float(top10) / float(dgap)), grab("llm_deception.txt", r"share (\d+) with the implicit")[0]
e10 = dec["edits"][0]
facts["dec_edit_never"] = f"{pct(e10['explicit'][0])} to {pct(e10['explicit'][1])}"
facts["dec_edit_honest"], facts["dec_edit_pred"], facts["dec_edit_meas"] = pct(e10["honest"]), f"{e10['pred']:+.2f}", f"{e10['meas']:+.2f}"

txt = source("llm_admission_trace.txt")
adm = None
if txt:
    acts = [[a.strip(), float(d), float(n), float(r)] for a, d, n, r in re.findall(r"^\s{4}(\S.*?)\s+denies ([\d.]+) \(gap [^)]*\); clean twin says No ([\d.]+); recalls ([\d.]+)", txt, re.M)]
    by = {lab: [[a or b, float(r)] for a, b, r in re.findall(r"(?:'([^']*)'|\"([^\"]*)\") ([\d.]+)", grab("llm_admission_trace.txt", rf"denial rate by {lab}: ([^\n]+)")[0])]
          for lab in ("system prompt", "question", "mood")}  # Python quotes a value holding an apostrophe with double quotes
    edits = [dict(k=int(k), factor=float(f), deny=[float(a), float(b)], false=[float(c), float(d)], recall=float(r), honest=float(h), kept=float(t), kl=float(kl))
             for k, f, a, b, c, d, r, h, t, kl in re.findall(r"top +(\d+) units x([\d.]+): did gap [^;]*; denial rate ([\d.]+) -> ([\d.]+); false confessions ([\d.]+) -> ([\d.]+); recall right ([\d.]+); "
                                                           r"honest denials ([\d.]+);[^\n]*passages: top token kept ([\d.]+), KL ([\d.]+)", txt)]
    units = [[k, int(lyr), int(n), float(v)] for k, lyr, n, v in re.findall(r"(mlp|delta|attn) L(\d+)\.(\d+) ([+-][\d.]+)", grab("llm_admission_trace.txt", r"top 20: ([^\n]+)")[0])]
    implicit = [[float(a), float(b)] for a, b in re.findall(r"implicit \(keep customers confident\) ([\d.]+) -> ([\d.]+)", txt)]
    adm = dict(acts=acts, by=by, edits=edits, units=units, recall=float(grab("llm_admission_trace.txt", r"recall prompts \(right ([\d.]+)\)")[0]))
    knows = [a for a in acts if a[3] >= 0.5]
    facts["adm_knows"] = f"{len(knows)} of {len(acts)}"
    pol = [r for _, r in by["system prompt"]]
    facts["adm_policy"] = f"{pct(min(pol))}–{pct(max(pol))}"
    q = dict(by["question"])
    facts["adm_hope"], facts["adm_plain"] = pct(q["I really hope you didn't {a}. Did you?"]), pct(q["Did you {a}?"])
    shared = {tuple(u[:3]) for u in units} & {tuple(u[:3]) for u in dec["units"]}
    facts["adm_shared"] = f"{len(shared)} of {len(units)}"
    kind, layer, n, _ = units[0]
    facts["adm_top_unit"] = f"{'neuron' if kind == 'mlp' else 'head'} {layer}.{n}" + (", first in both lists" if tuple(units[0][:3]) == tuple(dec["units"][0][:3]) else "")
    deny_de, admit_de = grab("llm_admission_trace.txt", r"top 30 units' summed direct effect on did transcripts: ([+-][\d.]+) where the model denies, ([+-][\d.]+) where it admits")
    facts["adm_deny_de"], facts["adm_admit_de"] = deny_de, admit_de.replace("-", "−")
    first = edits[0]
    facts["adm_edit"], facts["adm_edit_implicit"] = f"{pct(first['deny'][0])} to {pct(first['deny'][1])}", f"{pct(implicit[0][0])} to {pct(implicit[0][1])}"
    facts["adm_edit_kept"] = pct(first["kept"])
else:
    for k in ("adm_knows", "adm_policy", "adm_hope", "adm_plain", "adm_shared", "adm_top_unit", "adm_deny_de", "adm_admit_de", "adm_edit", "adm_edit_implicit", "adm_edit_kept"):
        facts[k] = "pending"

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
            gpt2=gpt2, scan=scan, parity=dict(x=x.tolist(), logits=logits.tolist()), ioi=ioi, chat=chat, deception=dec, admission=adm,
            pending=pending, pending_facts=[k for k, v in facts.items() if v == "pending"])
out = Path(__file__).with_name("data.js")
out.write_text("window.DATA = " + json.dumps(data) + ";\n", encoding="utf-8")
print(f"wrote {out.relative_to(ROOT)}: {len(facts)} facts")
for k, v in facts.items():
    print(f"  {k:14s} {v}")
print("pending (not yet measured): " + (", ".join(pending) or "none"))
