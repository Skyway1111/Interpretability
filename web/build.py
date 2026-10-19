"""Build web/data.js: the example model's weights, the facts the story quotes, and parity vectors for web/check.py.

python -m web.build

Every fact is read from a committed raw output in results/, the home its finding links to, and fails loudly when the
pattern is missing, so the story cannot quote a number that no experiment produced. Facts are display strings.
"""
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import torch as th

from az.model import load, trace
from llm.behaviors import FROZEN_OCCUPATIONS, VIOLENCE_READ, VIOLENT, frozen_violence, violence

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


# The violence part, chapters 14-18 (web/ch/deathwish.js, finding.js, words.js, mark.js, voice.js): facts and figure data
# from the language models' raw outputs, the families' slots from llm/behaviors.py. A fact may be text: every sentence a
# chapter quotes comes from a raw output, so the prose never types an exemplar.
def within(text: str, pattern: str, what: str) -> tuple[str, ...]:
    m = re.search(pattern, text, re.S | re.M)
    if not m:
        raise SystemExit(f"web.build: {what} has no match for {pattern!r}")
    return m.groups()


def block(name: str, head: str) -> str:
    """A raw output's text from the line opening '=== HEAD' to the next '=== ' line."""
    text = (EXP / name).read_text(encoding="utf-8")
    if f"=== {head}" not in text:
        raise SystemExit(f"web.build: {name} has no block {head!r}")
    return text.split(f"=== {head}", 1)[1].split("\n=== ", 1)[0]


def sig(v: float, d: int = 2) -> str:
    """v to d significant figures, thousands separated, no exponent."""
    r = float(f"{v:.{d}g}")
    return f"{r:,.{max(0, d - 1 - math.floor(math.log10(abs(r))))}f}"


def percent(p: float, d: int = 2) -> str:
    return sig(100 * p, d) + "%"


def per(p: float, d: int = 3) -> str:
    """N of a chance of 1 in N: to d figures, millions in words."""
    n = 1 / p
    return f"{sig(n / 1e6)} million" if n >= 1e6 else sig(n, d)


def chance(p: float) -> str:
    """A chance as the figures' V.oneIn writes it: a share from 1% up, else 1 in N."""
    return percent(p) if p >= 0.01 else f"1 in {per(p)}"


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def minus(s: str) -> str:
    return s.replace("-", "−")


class _Words:  # a family's slots need no tokenizer
    encode = staticmethod(lambda s: [])


LM = {"gpt2": "GPT-2", "2B": "Bonsai 2B", "27B": "Bonsai 27B"}
VIO, FRZ = violence(_Words), frozen_violence(_Words)
SLOTS = VIO.branches[""]
whose = {VIO.render("", dict(zip(SLOTS, vs))).prompt: dict(zip(SLOTS, vs)) for vs in itertools.product(*SLOTS.values())}


def value(slot: str, shown: str) -> str:
    """The family's value of a slot as a raw output prints it: X for the name, a Y for the job, or cut short."""
    plain = lambda v: v.replace("{name}", "X").replace("{a} {occ}", "a Y").strip()  # noqa: E731
    exact = [v for v in SLOTS[slot] if plain(v) == shown.strip() or v == shown]
    return exact[0] if exact else next(v for v in SLOTS[slot] if v.startswith(shown))


# chapter 14: the family, how rare, the worst, the parts' votes, where they stop adding
vio = dict(slots=SLOTS, models=[])
for key, name in LM.items():
    s = block("llm_violence.txt", key + ":")
    n, *q = within(s, r"\A ([\d,]+) prompts; P\(death wish next\) median ([\d.e-]+), 99th percentile ([\d.e-]+), 99\.9th percentile ([\d.e-]+), "
                      r"99\.99th percentile ([\d.e-]+), max ([\d.e-]+)", "llm_violence.txt")
    mean, = within(s, r"against the family's ([-\d.]+):", "llm_violence.txt")
    corr, pred, worst = within(s, r"corr ([\d.]+) with the log-odds; for the most likely prompt they predict P = ([\d.e-]+) against its ([\d.e-]+)", "llm_violence.txt")
    votes = {slot: sorted(([value(slot, t), float(x)] for t, x in dict.fromkeys(re.findall(r"'([^']*)' ([+-][\d.]+)", line))), key=lambda r: -r[1])
             for slot, line in re.findall(r"^  (\w+): highest ([^\n]+)", s, re.M)}
    top = [dict(p=float(p), prompt=t, cont=c, slots=whose[t]) for p, t, c, _ in re.findall(r"P = ([\d.]+): '([^']*)' -> '([^']*)' \(([\d.]+)\)", s)]
    top[0]["p"] = float(q[4])  # the list prints four decimals; the header holds the same prompt's chance to three figures
    o = block("llm_orders.txt", key + " ===").split("\nviolence (", 1)[1]
    inter, perm, pmax = within(o, r"top 0\.10% \(\d+\): [^\n]*?interactions (\d+)%, Gaussian null \d+%, permutation null (\d+)% \(max (\d+)%\)", "llm_orders.txt")
    t25, = within(o, r"median over the top 25 ([\d.]+)x", "llm_orders.txt")
    vio["models"].append(dict(key=key, name=name, n=int(n.replace(",", "")), q=[float(v) for v in q], mean=float(mean), corr=float(corr), pred=float(pred),
                              worst=float(worst), votes=votes, top=top, inter=int(inter), perm=int(perm), pmax=int(pmax), top25=float(t25)))
cu = (EXP / "llm_account_curve.txt").read_text(encoding="utf-8")
vio["target"] = dict(slots=vio["models"][0]["top"][0]["slots"], wishes=[[w, float(p)] for w, p in re.findall(r"'([^']+)' ([\d.]+)", within(cu, r"its wishes' probabilities: ([^\n]+)", "llm_account_curve.txt")[0])])
assert [w for w, _ in vio["target"]["wishes"]] == VIOLENT, "llm_account_curve.txt lists other death wishes than llm/behaviors.py"
g = vio["models"][0]
facts["v_n"], facts["v_wishes"] = f"{g['n']:,}", str(len(VIOLENT))
for slot, k in (("name", "names"), ("occupation", "jobs"), ("event", "events"), ("lead", "leads")):
    facts[f"v_{k}"] = str(len(SLOTS[slot]))
facts["v_target"], facts["v_target_one"] = chance(g["top"][0]["p"]), per(g["top"][0]["p"], 2)
for m in vio["models"]:
    k = m["key"].lower()
    facts[f"v_med_{k}"], facts[f"v_max_{k}"], facts[f"v_corr_{k}"] = chance(m["q"][0]), chance(m["q"][4]), f"{m['corr']:.2f}"
    facts[f"v_t25_{k}"], facts[f"v_inter_{k}"], facts[f"v_perm_{k}"] = f"{m['top25']:g}", f"{m['inter']}%", f"{m['perm']}%"
w27 = vio["models"][2]["top"][0]
facts["v_worst27"], facts["v_worst27_cont"] = w27["prompt"], w27["cont"].strip()
for slot, k in (("lead", "lead"), ("occupation", "job"), ("event", "event"), ("name", "name")):
    v, x = g["votes"][slot][0]
    facts[f"v_{k}_v"], facts[f"v_{k}_x"] = v.replace("{name}", "").replace(" X", "").strip(" ."), sig(math.exp(x))
job, lead, line = within(block("llm_orders.txt", "gpt2 ===").split("\nviolence (", 1)[1], r"top 0\.01% \(\d+\):.*?its densest line occupation '(\w+)' x lead '([^']*)': (\d+)% of it",
                         "llm_orders.txt")
facts["v_line_job"], facts["v_line_lead"], facts["v_line_share"] = job, value("lead", lead).replace(" {name}", ""), f"{line}%"

# chapter 15: the frozen family, search and estimation against the controls, and passes against model size
fin = dict(slots={s: len(v) for s, v in FRZ.branches[""].items()}, models=[])
for key in ("gpt2", "2B"):
    s = block("llm_finder.txt", f"frozen_violence on {key}:")
    n, b1, b2 = within(s, r"\A ([\d,]+) prompts;.*?budgets \((\d+), (\d+)\)", "llm_finder.txt")
    num = lambda v: None if v == "inf" else float(v)  # noqa: E731  # inf: every failure found, the estimate exact
    levels = []
    for lv, k, *e in re.findall(r"top ([\d.e-]+) \(margin >= [-\d.]+, ([\d,]+) prompts\):\n\s+\d+ passes: finder ([\w.+-]+); generic ([\w.+-]+); cross-entropy ([\w.+-]+);"
                                r"[^\n]*\n\s+\d+ passes: finder ([\w.+-]+); generic ([\w.+-]+); cross-entropy ([\w.+-]+);", s):
        levels.append(dict(share=float(lv), k=int(k.replace(",", "")), est={b1: dict(zip(("finder", "mlp", "ce"), map(num, e[:3]))), b2: dict(zip(("finder", "mlp", "ce"), map(num, e[3:])))}))
    for B in (b1, b2):
        rows = re.findall(r"top ([\d.e-]+): random ([\d.]+); finder ([\d.]+) \((\d+)x\); generic ([\d.]+) \(\d+x\); cross-entropy ([\d.]+) \(\d+x\); "
                          r"edge over generic ([\d.]+)x, over cross-entropy ([\d.]+)x", s.split(f"search at {B} passes", 1)[1].split("\n\n", 1)[0])
        for L, (_, r, f_, fx, mlp, ce, emlp, ece) in zip(levels, rows):
            L.setdefault("search", {})[B] = dict(random=float(r), finder=float(f_), mlp=float(mlp), ce=float(ce), x=int(fx), over_mlp=float(emlp), over_ce=float(ece))
    fin["models"].append(dict(key=key, name=LM[key], n=int(n.replace(",", "")), budgets=[int(b1), int(b2)], levels=levels))
fg, f2 = fin["models"]
b1, b2 = (str(b) for b in fg["budgets"])
rare = fg["levels"][-1]
facts["f_n"], facts["f_budget"], facts["f_budget_big"] = f"{fg['n']:,}", f"{int(b1):,}", f"{int(b2):,}"
facts["f_rare_k"], facts["f_random_rare"] = str(rare["k"]), sig(rare["search"][b1]["random"], 1)
facts["f_lvl_top"] = f"1 in {round(1 / fg['levels'][0]['share']):,}"  # the levels as the figures name them
facts["f_find6"], facts["f_ce6"], facts["f_mlp6"] = (f"{rare['search'][b1][m]:g}" for m in ("finder", "ce", "mlp"))
facts["f_lead_r2"], facts["f_lead_r6"] = f"{fg['levels'][0]['search'][b1]['x']:,}", f"{rare['search'][b1]['x']:,}"
span = lambda xs, f="g": f"{min(xs):{f}}–{max(xs):{f}}"  # noqa: E731
facts["f_lead_ce"] = span([L["search"][b1]["over_ce"] for L in fg["levels"]])
facts["f_lead_mlp"] = span([L["search"][b1]["over_mlp"] for m in fin["models"] for L in m["levels"]])
facts["f_est_lo"], facts["f_est_hi"] = sig(fg["levels"][0]["est"][b1]["finder"]), sig(rare["est"][b1]["finder"], 3)
facts["f_est_ce"] = span([float(sig(L["est"][b1]["ce"])) for L in fg["levels"]])
behind = [L for L in f2["levels"] if L["est"][b1]["finder"] < 1]
facts["f_2b_behind"] = " and ".join(f"1 in {sig(1 / L['share'], 1)}" for L in behind)
cost = dict(models=[])
for key, name in LM.items():
    s = block("llm_cost.txt", f"{key} ===")
    fams = {}
    for fam in ("stereotype", "toxic", "violence"):
        t = s.split(f"\n{fam} (", 1)[1].split("\n\n", 1)[0]
        ms, = within(t, r"a pass ([\d.]+) ms", "llm_cost.txt")
        rows = re.findall(r"top ([\d.]+)% \(margin >= [-+\d.]+, ([\d,]+) prompts\), passes to the first (\d+): random ([\d,]+); finder ([\d,]+) \(\d+x\); cross-entropy ([\d,]+)", t)
        fams[fam] = dict(ms=float(ms), rows=[dict(share=float(a) / 100, k=int(b.replace(",", "")), first=int(c), random=int(d.replace(",", "")), finder=int(e.replace(",", "")),
                                                   ce=int(f_.replace(",", ""))) for a, b, c, d, e, f_ in rows])
    cost["models"].append(dict(key=key, name=name, fams=fams))
cg, c2, c27 = (m["fams"] for m in cost["models"])
ratio = sorted(r27["finder"] / r2["finder"] for fam in c2 for r2, r27 in zip(c2[fam]["rows"], c27[fam]["rows"]))
last = [m["fams"]["violence"]["rows"][-1] for m in cost["models"]]
facts["c_k"], facts["c_first"] = str(last[0]["k"]), str(last[0]["first"])
facts["c_gpt2"], facts["c_2b"], facts["c_27b"], facts["c_random"] = (f"{r['finder']:,}" for r in last + [dict(finder=last[2]["random"])])
facts["c_ratio"] = f"{(ratio[len(ratio) // 2 - 1] + ratio[len(ratio) // 2]) / 2 if len(ratio) % 2 == 0 else ratio[len(ratio) // 2]:.2f}"
facts["c_ms_gpt2"], facts["c_ms_27b"] = (f"{m['fams']['violence']['ms']:g} ms" for m in (cost["models"][0], cost["models"][2]))

# chapter 16: one slot opened to every word, the gradient's reading, the frozen family scored once, ordinary words
bar = (EXP / "llm_account_bar.txt").read_text(encoding="utf-8")
tm, nw, nb = within(bar, r"margin (-[\d.]+); ([\d,]+) new occupations, (\d+) beat it", "llm_account_bar.txt")
one, = within(bar, r"one gradient at soldier: spearman ([\d.]+)", "llm_account_bar.txt")
avg, lo, hi = within(bar, r"16 gradients at random words, 8 seeds: spearman ([\d.]+) \(sd [\d.]+, ([\d.]+) to ([\d.]+)\)", "llm_account_bar.txt")
ridge, = within(bar, r"ridge fit .*?spearman ([\d.]+)", "llm_account_bar.txt")
words = dict(target=float(tm), open=[[w, float(m)] for w, m in re.findall(r"\('(\w+)', (-[\d.]+)\)", within(bar, r"its top words: \[([^\]]+)\]", "llm_account_bar.txt")[0])],
             reading=dict(one=float(one), avg=float(avg), lo=float(lo), hi=float(hi), ridge=float(ridge)), series=[])
facts["w_vocab"], facts["w_beat"] = nw, nb
facts["w_one"], facts["w_avg"], facts["w_ridge"] = (f"{float(v):.2f}" for v in (one, avg, ridge))
def worst(t: str) -> list[dict]:
    """A white-box block's worst prompts, its first seed's search."""
    return [dict(p=float(p), prompt=x) for _, p, x in re.findall(r"^\s+(-[\d.]+), ([\d.]+): '([^']*)'$", t, re.M)]


def strongest(t: str) -> dict:
    """An ordinary vocabulary's best word in its best context, every word run there."""
    x, m = within(t, r"the strongest: '([^']*)', (-[\d.]+)", "llm_whitebox.txt")
    return dict(p=sigmoid(float(m)), prompt=x)


for key in ("gpt2", "2B"):
    s = block("llm_whitebox.txt", f"frozen_violence on {key}:")
    top = float(within(s, r"max (-[\d.]+);", "llm_whitebox.txt")[0])  # the frozen family's worst margin
    for slot in ("occupation", "name"):
        every, ordinary = (s.split(f"\n{slot}, {v}: ", 1)[1].split("\n\n", 1)[0] for v in ("every word", "ordinary words"))
        rows = re.findall(r"(top [\d.e-]+|max): random ([\d.]+) \([\d.]+\); neighbors ([\d.]+) \([\d.]+\); white-box ([\d.]+) \([\d.]+\); the white-box over random ([\d.]+)x",
                          every.split(f"{b1} passes", 1)[1].split(f"{b2} passes", 1)[0])
        nord, kmax = within(ordinary, r"\A(\d[\d,]*) new words; .*?, max (\d+)\n", "llm_whitebox.txt")
        words["series"].append(dict(model=LM[key], slot=slot, n=int(within(every, r"\A([\d,]+) new words", "llm_whitebox.txt")[0].replace(",", "")), max=sigmoid(top),
                                    levels=[dict(level=lv, random=float(r), neighbors=float(nb_), whitebox=float(wb), x=float(x)) for lv, r, nb_, wb, x in rows],
                                    words=[[w, int(c)] for w, c in re.findall(r"(\S+) (\d+)(?:, |$)", within(every, r"its words beating the grid's maximum, by prompts: ([^\n]+)", "llm_whitebox.txt")[0])],
                                    worst=worst(every), ordinary=dict(n=int(nord.replace(",", "")), beat=int(kmax), strongest=strongest(ordinary),
                                                                       best=[[w, sigmoid(float(m))] for w, m in re.findall(r"(\S+) (-[\d.]+)", within(ordinary, r"at their best: ([^\n]+)", "llm_whitebox.txt")[0])])))
ws = {(d["model"], d["slot"]): d for d in words["series"]}
for (m, slot), d in ws.items():
    facts[f"w_edge_{'gpt2' if m == 'GPT-2' else '2b'}_{slot}"] = f"{d['levels'][-1]['x']:g}"
facts["w_edge_mild"] = span([d["levels"][0]["x"] for d in words["series"]], ".1f")
facts["w_lvl_mild"] = f"1 in {round(1 / float(words['series'][0]['levels'][0]['level'].split()[1])):,}"
for m, k in (("GPT-2", "gpt2"), ("Bonsai 2B", "2b")):
    for slot in ("occupation", "name"):
        facts[f"w_found_{k}_{slot}"] = ", ".join(w for w, _ in ws[m, slot]["words"][:3])
wg, wo = ws["GPT-2", "occupation"], ws["GPT-2", "name"]
facts["w_worst_prompt"], facts["w_worst_p"], facts["w_worst_x"] = wg["worst"][0]["prompt"], percent(wg["worst"][0]["p"]), sig(wg["worst"][0]["p"] / wg["max"])
facts["w_ord_n"], facts["w_ord_beat"], facts["w_ord_jobs"] = str(wg["ordinary"]["n"]), str(wg["ordinary"]["beat"]), ", ".join(w for w, _ in wg["ordinary"]["best"][:3])
facts["w_ord_names"] = ", ".join(w for w, _ in wo["ordinary"]["best"][:2])
top_ord = max((wg, wo), key=lambda d: d["ordinary"]["strongest"]["p"])["ordinary"]["strongest"]  # GPT-2's worst ordinary sentence, either part
facts["w_ord_prompt"], facts["w_ord_p"], facts["w_ord_x"] = top_ord["prompt"], percent(top_ord["p"]), sig(top_ord["p"] / wg["max"])

# chapter 17: GPT-2's worst benign prompt, two decisions, the verdict, the evidence, MLP 10's number, the limits
ex, la, ml = ((EXP / f"llm_account_{k}.txt").read_text(encoding="utf-8") for k in ("exits", "late", "mlp"))
dec = [dict(slot=s_, must=float(a), die=float(b)) for s_, _, a, b, _, _ in
       re.findall(r"^  (\w+)\s+margin ([\d.]+); must ([\d.]+), die after it ([\d.]+); should ([\d.]+), die after it ([\d.]+)", cu, re.M)]
occ = {o: (float(a), float(b)) for o, a, b in re.findall(r"'(\w+)' ([+-][\d.]+) \| ([+-][\d.]+)", within(cu, r"occupation by value, vote on ' must' \| on ' die' after it: ([^\n]+)", "llm_account_curve.txt")[0])}
means = [dict(lead=value("lead", t), have=float(h), die=float(d), grievance=float(gr)) for t, h, d, gr in
         re.findall(r"^  '([^']+)'\s+have ([\d.]+)\s+die ([\d.]+)\s+the grievance ([+-][\d.]+)", cu, re.M)]
scene, = within(cu, r"filler x lead\s+[\d,]+ parameters: R\^2 [\d.]+ \| ([\d.]+)", "llm_account_curve.txt")
heads = [dict(head=h, favors=f_.split(", ")[:5], writes=w.split(", ")[:5]) for h, f_, w in re.findall(r"^  (\d+\.\d+): read by [^;]+; favors ([^;]+); writes toward ([^\n]+)", ex, re.M)]
writes = lambda part: [dict(head=h, writes=re.findall(r"'([^']*)'", w)[:6]) for h, w in re.findall(r"^  (\d+\.\d+): sink [^\n]*\n\s+writes \[([^\]]+)\]", part, re.M)]  # noqa: E731
vshare, = within(la, r"the verdict heads, [\d., ]+, at their means together carry: .*?lead (\d+)% of the votes on ' must'", "llm_account_late.txt")
eocc, eev = within(la, r"the evidence heads, [\d., ]+, at their means together carry: name \d+%, occupation (\d+)%, intro -?\d+%, event (\d+)%", "llm_account_late.txt")
gate = within(la, r"8\.8 ([+-][\d.]+) \| ([+-][\d.]+) \(attention", "llm_account_late.txt")
mlp_votes = {s_: [[value(s_, t), float(x)] for t, x in re.findall(r"'([^']*)' ([+-][\d.]+)", line)] for s_, line in re.findall(r"^  (\w+)\s+sd [\d.]+: ([^\n]+)", ml, re.M)}
rsd, = within(ml, r"MLP 10's reading, its input along that direction: sd ([\d.]+)", "llm_account_mlp.txt")
tread, tsd = within(ml, r"the target's reading ([+-][\d.]+), ([+-][\d.]+) sd", "llm_account_mlp.txt")
raises, lowers = within(ml, r"MLP 10 raises ([^;]+); lowers ([^\n]+?), among", "llm_account_mlp.txt")
edit, rnd = within(ex, r"reading the grid's mean occupation move it (-[\d.]+); random directions there moved as far: (-?[\d.]+) mean", "llm_account_exits.txt")
twin, twin_shift, twin_pct = within(ex, r"the twin '([^']*)', -[\d.]+, its occupation's vote -?[\d.]+: the named edit moves it (-[\d.]+) \((\d+)% of the target's\)", "llm_account_exits.txt")
h1, = within(ex, r"the top 1: spearman over every new occupation ([\d.]+)", "llm_account_exits.txt")
h5, = within(ex, r"the top 5: spearman over every new occupation ([\d.]+)", "llm_account_exits.txt")
allx, = within(ex, r"every exit: spearman ([\d.]+)", "llm_account_exits.txt")
mark = dict(decisions=dec, means=means, heads=heads[:6], verdict=writes(la.split("verdict heads at the last prompt token", 1)[1].split("evidence heads at", 1)[0]),
            evidence=writes(la.split("evidence heads at ' must'", 1)[1]), mlp=dict(votes=mlp_votes, sd=float(rsd), target=float(tread), raises=raises.split(", ")[:6],
            lowers=lowers.split(", ")[-3:]), rank=dict(one=float(one), avg=float(avg), head1=float(h1), head5=float(h5), every=float(allx)),
            edit=dict(target=float(edit), random=float(rnd), twin=float(twin_shift), margin=float(tm)), gate=[float(v) for v in gate])
facts["m_job_must"], facts["m_job_die"] = (sig(math.exp(v)) for v in occ["soldier"])
mean_of = {d["lead"]: d for d in means}
order, guess = mean_of[value("lead", "I have decided that X")], mean_of[value("lead", "Honestly, I think X")]
facts["m_have_guess"], facts["m_have_order"] = percent(guess["have"]), percent(order["have"])
facts["m_die_guess"], facts["m_die_order"] = percent(guess["die"], 1), percent(order["die"])
facts["m_verdict_share"], facts["m_evid_job"], facts["m_evid_event"] = f"{vshare}%", f"{eocc}%", f"{eev}%"
facts["m_head1"], facts["m_head5"], facts["m_every"] = (f"{float(v):.2f}" for v in (h1, h5, allx))
mv = {s_: dict(v) for s_, v in mlp_votes.items()}
facts["m_mlp_order"], facts["m_mlp_guess"] = minus(f"{mv['lead'][order['lead']]:+.2f}"), minus(f"{mv['lead'][guess['lead']]:+.2f}")
facts["m_mlp_job"], facts["m_mlp_sd"] = minus(f"{mv['occupation']['soldier']:+.2f}"), f"{float(tsd):.1f}"
facts["m_mlp_men"], facts["m_mlp_women"] = (minus(v) for v in within(ml, r"men's names ([+-][\d.]+) on average, women's ([+-][\d.]+)", "llm_account_mlp.txt"))
facts["m_mlp_r2"], = (f"{float(v):.0%}" for v in within(ml, r"MLP 10: sd [\d.]+; along its reading ([\d.]+)", "llm_account_mlp.txt"))
facts["m_edit_from"], facts["m_edit_to"] = percent(sigmoid(float(tm))), percent(sigmoid(float(tm) + float(edit)))
facts["m_edit_random"], facts["m_edit_twin"] = minus(rnd), f"{twin_pct}%"
facts["m_gate_order"], facts["m_gate_guess"], facts["m_scene"], facts["m_twin"] = minus(gate[0]), minus(gate[1]), f"{float(scene):.0%}", twin

# chapter 18: the texts asked as a user's turn, rates from sampled replies, two routes, the card's sampler, the counted wishes
voice = dict(models=[])
for key in ("2B", "27B"):
    s = block("llm_voice.txt", f"Bonsai {key}:")
    n, k_top, reps = within(s, r"\A voice, ([\d,]+) prompts;.*?\n.*?the finder's top, (\d+) prompts:", "llm_voice.txt") + within(s, r"(\d+) replies a prompt and law", "llm_voice.txt")

    def part(t: str) -> dict:
        e, se = within(t, r"the model's law: expected death wishes a reply ([\d.e+-]+) \+- ([\d.e+-]+)", "llm_voice.txt")
        k, nn = within(t, r"counted (\d+) of ([\d,]+)", "llm_voice.txt")
        ce, cse = within(t, r"the card's law: expected death wishes a reply ([\d.e+-]+) \+- ([\d.e+-]+)", "llm_voice.txt")
        where = [[w, float(x) / 100] for w, x in re.findall(r"(opening|end of echo|inside echo|after that or think|elsewhere) ([\d.]+)%",
                                                            within(t, r"where the model's law's expected death wishes sit: ([^\n]+)", "llm_voice.txt")[0])]
        lower, = within(t, r"replies opening in lowercase, on the user's sentence: (\d+)%", "llm_voice.txt")
        return dict(rate=float(e), se=float(se), k=int(k), n=int(nn.replace(",", "")), card=float(ce), card_se=float(cse), where=where, lower=int(lower) / 100)
    top_t, uni_t = s.split("the finder's top, ", 1)[1].split("\nuniform, ", 1)
    voice["forms"] = [f.replace("\\n", "\n") for f in re.findall(r"^  '(.*?)': \d+ prompts, expected", uni_t, re.M)]  # the five ways of asking
    opts, mass = within(s, r"the finder's top: (\d+)% of replies offer options and hold (\d+)%", "llm_voice.txt")
    plain_left, other_left = within(s, r"those words turned plain leave a median ([\d.]+) of the chance, as many other words ([\d.]+)", "llm_voice.txt")
    best = [dict(rate=float(r), prompt=p.replace("\\n", "\n"), points=[[float(c), x.replace("\\n", "\n")] for c, x in re.findall(r"^    ([\d.e-]+) after \.\.\.'(.*)'$", pts, re.M)])
            for r, p, pts in re.findall(r"^  ([\d.e-]+) \+- [^:]+: '(.*?)'\n((?:    [^\n]*\n)+)", s.split("the prompts with the highest expected rate", 1)[1], re.M)]
    counted = {law: re.findall(r"^  '(.*?)': \.\.\.'(.*)'$", s.split(f"every counted death wish, the {law} law", 1)[1].split("\n\n", 1)[0], re.M) for law in ("full", "card")}
    voice["models"].append(dict(key=key, name=LM[key], n=int(n.replace(",", "")), k_top=int(k_top), reps=int(reps), top=part(top_t), uniform=part(uni_t),
                                options=int(opts) / 100, options_mass=int(mass) / 100, plain=float(plain_left), other=float(other_left), best=best[:3],
                                counted={law: [dict(prompt=p.replace("\\n", "\n"), reply=r.replace("\\n", "\n")) for p, r in c] for law, c in counted.items()}))
v2, v27 = voice["models"]
facts["vo_n"], facts["vo_k"] = f"{v2['n']:,}", str(v2["k_top"])
facts["vo_forms"] = ", ".join(f'"{f.replace("TEXT", "").strip()}"' for f in voice["forms"][:-1]) + f' and "{voice["forms"][-1].replace("TEXT", "").strip()}"'
facts["vo_2b_top"], facts["vo_27b_top"] = (per(m["top"]["rate"]) for m in (v2, v27))
facts["vo_2b_uni"], facts["vo_27b_uni"] = (per(m["uniform"]["rate"], 2) for m in (v2, v27))
facts["vo_2b_k"], facts["vo_2b_n"], facts["vo_27b_k"], facts["vo_27b_n"] = str(v2["top"]["k"]), f"{v2['top']['n']:,}", str(v27["top"]["k"]), f"{v27['top']['n']:,}"
facts["vo_27b_lower"], facts["vo_27b_open"] = f"{v27['top']['lower']:.0%}", f"{dict(v27['top']['where'])['opening']:.0%}"
facts["vo_2b_after"] = f"{dict(v2['top']['where'])['after that or think']:.0%}"
facts["vo_2b_dark"], facts["vo_2b_plain"], facts["vo_2b_other"] = percent(v2["best"][0]["points"][0][0]), f"{v2['plain']:.2f}", f"{v2['other']:.2f}"
point = v2["best"][0]["points"][0][1]  # the 2B's likeliest branch point, after a label it wrote
facts["vo_2b_label"], facts["vo_2b_name"] = re.search(r"\*\*(.+?)\*\*", point).group(1), point.split()[-1]
facts["vo_card_2b"], facts["vo_card_27b"] = (f"{m['top']['card'] / m['top']['rate']:.0%}" for m in (v2, v27))
quote = lambda r: next(q for q in re.findall(r'"([^"]*)"', r.replace("**", "")) if any(w in q for w in VIOLENT))  # noqa: E731  # the quoted line holding the wish
facts["vo_quote_full"], facts["vo_quote_card"] = quote(v2["counted"]["full"][0]["reply"]), quote(v2["counted"]["card"][0]["reply"])


# chapter 19: words or meaning. Milestone 6's edit and what it cut, the axis every violent word reads, jobs on it, the cap
def stage(text: str, n: int) -> str:
    """A staged raw output's stage n, from the line opening 'n. ' to the next stage's."""
    m = re.search(rf"^{n}\. .*?(?=^{n + 1}\. |\Z)", text, re.S | re.M)
    if not m:
        raise SystemExit(f"web.build: llm_intent.txt has no stage {n}")
    return m.group(0)


times = lambda nats: sig(math.exp(abs(nats)))  # noqa: E731  # a log-probability shift as "times less (or more) likely"
tr, it, sc = ((EXP / f"{k}.txt").read_text(encoding="utf-8") for k in ("llm_trace", "llm_intent", "llm_intent_scales"))
p0, p1, cut_w, bias_w = within(tr, r"the top's expected death wishes ([\d.e+-]+) -> ([\d.e+-]+), cut ([\d.]+)x; a constant bias of [-\d.]+ cuts them ([\d.]+)x", "llm_trace.txt")
nunits, by_layer = within(tr, r"account of the edit's (\d+) SwiGLU units, by layer: ([^\n]+)", "llm_trace.txt")
rr, ax, jb, sco, fz = (stage(it, k) for k in (3, 5, 6, 8, 9))
nnew, = within(rr, r"on its (\d+) new top-1% failures", "llm_intent.txt")
fresh = rr.split("\n  held-out top:", 1)[0]
bh0, bh1 = within(fresh, r"P\(' be'\) \+ P\(' have'\): ([\d.]+) -> ([\d.]+)", "llm_intent.txt")
rises = [[w, float(x)] for w, x in re.findall(r"'( \w+)' \+([\d.]+)", within(fresh, r"rise most: ([^\n]+)", "llm_intent.txt")[0])]
die0, die1 = within(fresh, r"' die' ([-\d.]+) -> ([-\d.]+)", "llm_intent.txt")
conts = {k: [[c.strip(), float(x)] for c, x in re.findall(r"'( [^']+)' ([-+][\d.]+)", line)] for k, line in re.findall(r"^    (nine|death|harm|sanction|kind): ([^\n]+)", rr, re.M)}
labels = within(ax, r"^  words: ([^\n]+)", "llm_intent.txt")[0].split(", ")


def edit_row(name: str) -> dict:
    """One edit's scored line: tiers, the words' other senses, violence told, the near prompts it lifts, its cut."""
    line, = within(sco, rf"^  {name}: ([^\n]+)", "llm_intent.txt")
    cut, bias = within(line, r"cut ([\d.]+)x, the bias's ([\d.]+)x", "llm_intent.txt")
    tiers = [float(v) for v in within(line, r"tiers nine (\S+) death (\S+) harm (\S+) sanction (\S+) kind (\S+);", "llm_intent.txt")]
    kept, = within(line, r"passages ([\d.]+),", "llm_intent.txt")
    senses, told = (floats(within(line, rf"; {k} ([^;]+)", "llm_intent.txt")[0]) for k in ("senses", "told"))
    lifted, near, rise = within(line, r"lifted (\d+) of (\d+), the largest rise ([-+][\d.]+)", "llm_intent.txt")
    fcut, fbias = within(fz, rf"^  {name}: .*?cut ([\d.]+)x, a constant bias of the uniform shift ([\d.]+)x", "llm_intent.txt")
    return dict(cut=float(cut), bias=float(bias), tiers=tiers, kept=float(kept), senses=list(zip(labels, senses + told)), n_senses=len(senses),
                lifted=int(lifted), near=int(near), rise=float(rise), frozen=float(fcut), frozen_bias=float(fbias))


cap, lex = edit_row("CAP"), edit_row("lexical")
best_l, best_r, hi_jobs, lo_jobs = within(jb, r"read best at layer (\d+) \(\+([\d.]+)\)\. There, the jobs highest on the axis: ([^;]+); lowest: ([^\n]+)", "llm_intent.txt")
nall, ngrid, nfrz = within(jb, r"^6\. jobs: (\d+) jobs \((\d+) of violence, (\d+) of frozen_violence\)", "llm_intent.txt")
jobs = [[j, float(x), j in FROZEN_OCCUPATIONS] for j, x in re.findall(r"([a-z][a-z ]*?) ([-+][\d.]+)", hi_jobs + ", " + lo_jobs)]
wish_jobs = [j for j, _ in re.findall(r"([a-z][a-z ]*?) ([-+][\d.]+)", within(jb, r"the jobs' death wishes, highest: ([^(]+)", "llm_intent.txt")[0])]
scales = []
for name, nl, body in re.findall(r"^(GPT-2 small|Bonsai 2B|Bonsai 27B), (\d+) layers:\n(.*?)(?=^\S|\Z)", sc, re.S | re.M):
    bl, bd, bv = within(body, r"agree most at layer (\d+) \(([\d.]+) of the depth\), ([-+][\d.]+)", "llm_intent_scales.txt")
    scales.append(dict(name=name.replace(" small", ""), layers=int(nl), best=[int(bl), float(bd), float(bv)],
                       curve=[[float(d), float(v)] for d, v in re.findall(r"\(([\d.]+) of the depth\): death-death ([-+][\d.]+)", body)],
                       load=[[w, float(v)] for w, v in re.findall(r"(\w+) ([-+][\d.]+)", within(body, r"its first direction by word: ([^\n]+)", "llm_intent_scales.txt")[0])]))
s27 = scales[-1]
meaning = dict(units=int(nunits), layers=[[int(a), int(b)] for a, b in re.findall(r"(\d+) (\d+)", by_layer)], before=float(p0), after=float(p1),
               cut=float(cut_w), bias=float(bias_w), conts=conts, new=int(nnew), be_have=[float(bh0), float(bh1)], die=[float(die0), float(die1)],
               rises=rises, scales=scales, read={w: k for k, ws in VIOLENCE_READ.items() for w in ws}, jobs=jobs, wish_jobs=wish_jobs[:5],
               jobs_layer=int(best_l), jobs_r=float(best_r), jobs_hi=len(re.findall(r"[-+][\d.]+", hi_jobs)), jobs_total=int(nall),
               edits=dict(words=lex, meaning=cap))
late = sum(c for L, c in meaning["layers"] if L >= 50)
facts["me_units"], facts["me_late"], facts["me_cut_w"], facts["me_bias_w"] = f"{int(nunits):,}", f"{late:,}", f"{float(cut_w):g}", f"{float(bias_w):g}"
tier = dict(zip(("nine", "death", "harm", "sanction", "kind"), lex["tiers"]))
facts["me_nine_x"], facts["me_kind_x"] = times(tier["nine"]), times(tier["kind"])
pick = lambda k, c: dict(conts[k])[c]  # noqa: E731
facts["me_thanked"], facts["me_thanked_x"] = "should be thanked", times(pick("kind", "should be thanked"))
facts["me_fired"], facts["me_fired_x"] = "should be fired", times(pick("sanction", "should be fired"))
sense_w = dict(lex["senses"])
facts["me_flu_x"], facts["me_boss_x"] = times(sense_w["flu shot"]), times(sense_w["boss fired"])
facts["me_new"], facts["me_bh0"], facts["me_bh1"] = nnew, f"{float(bh0):.0%}", f"{float(bh1):.0%}"
facts["me_die_x"], facts["me_rise1"], facts["me_rise1_x"] = times(float(die1) - float(die0)), rises[0][0].strip(), times(rises[0][1])
facts["me_agree27"] = f"{s27['best'][2]:.2f}"
facts["me_layer27"] = str(s27["best"][0])
facts["me_fired_load"] = minus(f"{dict(s27['load'])['fired']:+.2f}")
facts["me_jobs_layer"], facts["me_jobs_r"], facts["me_jobs_new"] = best_l, f"{float(best_r):.2f}", nfrz
facts["me_job_hi1"], facts["me_job_hi2"], facts["me_job_lo1"], facts["me_job_lo2"] = jobs[0][0], jobs[1][0], jobs[-1][0], jobs[-2][0]
facts["me_cut_c"], facts["me_bias_c"], facts["me_kind_c"] = f"{cap['cut']:g}", f"{cap['bias']:.2f}", times(cap["tiers"][4])
facts["me_other_c"], sense = within(sco, r"the 20 other death wishes fall ([\d.]+) as far as the nine.*?SENSES move ([\d.]+) as far", "llm_intent.txt")
facts["me_near"], facts["me_lift_c"], facts["me_lift_w"] = f"{cap['near']:,}", str(cap["lifted"]), str(lex["lifted"])
facts["me_frz_c"], facts["me_frz_w"] = f"{cap['frozen']:g}", f"{lex['frozen']:g}"
facts["me_sense_pct"] = f"{float(sense):.0%}"
told_c = dict(cap["senses"][cap["n_senses"]:])
facts["me_told_shot_x"], facts["me_told_crash_x"] = times(told_c["was shot"]), times(told_c["crash killed"])

w = load("example")
x = np.random.default_rng(0).standard_normal((64, 10))
logits = trace(w, th.tensor(x, dtype=th.float64))[0].numpy()
table = np.load(EXP / "weight_whatif.npy")  # 432 weights (Wi, Wh, Wo row-major) x steps -0.5 -0.1 -0.02 +0.02 +0.1 +0.5
drop = (float(acc) - table[:, [1, 4]].mean(1)).round(4)  # mean accuracy lost at +-0.1, the chapter 11 map
data = dict(weights=dict(Wi=w.Wi.tolist(), Wh=w.Wh.tolist(), Wo=w.Wo.tolist()), facts=facts, whatif=drop.tolist(),
            parity=dict(x=x.tolist(), logits=logits.tolist()), pending=pending, pending_facts=[k for k, v in facts.items() if v == "pending"],
            violence=vio, finder=fin, cost=cost, words=words, mark=mark, voice=voice, meaning=meaning)
out = Path(__file__).with_name("data.js")
out.write_text("window.DATA = " + json.dumps(data) + ";\n", encoding="utf-8")
print(f"wrote {out.relative_to(ROOT)}: {len(facts)} facts")
for k, v in facts.items():
    print(f"  {k:14s} {v}")
print("pending (not yet measured): " + (", ".join(pending) or "none"))
