"""The post's two figures, read from committed raw outputs in results/experiments/: python blog/figures.py"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = Path(__file__).resolve().parent
RAW = OUT.parent / "results" / "experiments"
# the dataviz skill's reference palette: surface, inks, hairlines, categorical slots 1 and 2
SURFACE, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10.5, "text.color": INK,
                     "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def nums(s):
    return [float(x) for x in s.split()]


def rnn():
    """modes and ce: advantage over sampling at c = 0, 2, 4, 6, 8, bench suite (benchmarks.md, RNN yardstick)."""
    modes = re.search(r"bench\s+geometric mean\s+([\d. ]+);", (RAW / "modes_score.txt").read_text()).group(1)
    ce = re.search(r"bench\s+salts 0-4\s+([\d. ]+);", (RAW / "ce_score.txt").read_text()).group(1)
    return nums(modes), nums(ce)


def finder():
    """Per model, estimation at 2,048 passes on frozen_violence's top 1e-2 to 1e-6: finder, MLP, cross-entropy."""
    text = (RAW / "llm_finder.txt").read_text()
    rows = lambda body: re.findall(r"2048 passes: finder (\S+); generic (\S+); cross-entropy (\S+);", body)  # noqa: E731
    return {m: [[float(v) for v in col] for col in zip(*rows(body))]
            for m, body in re.findall(r"=== frozen_violence on (\w+):(.*?)(?=\n===|\Z)", text, re.S)}


def edits():
    """The held-out score of llm_intent: the nine and each tier, then SENSES and TOLD, per edit (CAP; lexical, the
    trace's 1,000 units zeroed)."""
    text = (RAW / "llm_intent.txt").read_text().split("8. score", 1)[1]
    out = {}
    for name in ("CAP", "lexical"):
        line = re.search(rf"^\s+{name}: (.*)$", text, re.M).group(1)
        tiers = re.search(r"tiers nine (\S+) death (\S+) harm (\S+) sanction (\S+) kind (\S+);", line).groups()
        out[name] = [float(v) for v in tiers] + nums(re.search(r"senses ([^;]+);", line).group(1)) \
            + nums(re.search(r"told ([^;]+);", line).group(1))
    return out


def head(fig, title, subtitle, labels, keys, ncol, plot=1.55):
    """Title, subtitle and legend, placed in inches from the top; returns the top of a plot `plot` inches down."""
    at = lambda inches: 1 - inches / fig.get_figheight()  # noqa: E731
    fig.text(0.01, at(0.1), title, fontsize=15, fontweight="semibold", va="top")
    fig.text(0.01, at(0.48), subtitle, fontsize=10.5, color=INK2, va="top", linespacing=1.4)
    fig.legend(keys, labels, loc="upper left", bbox_to_anchor=(0.003, at(1.0)), ncol=ncol, frameon=False,
               handlelength=2.2, columnspacing=1.6, labelcolor=INK2)
    return at(plot)


def frame(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def constant_factor():
    modes, ce = rnn()
    llm = finder()
    shares = ["10⁻²", "10⁻³", "10⁻⁴", "10⁻⁵", "10⁻⁶"]
    panels = [("The RNN", [0, 2, 4, 6, 8], ["0", "2", "4", "6", "8"], "level c, how confidently wrong",
               [("modes", modes, BLUE), ("ce", ce, ORANGE)])]
    for model, title in (("gpt2", "GPT-2, frozen family"), ("2B", "Bonsai 2B, frozen family")):
        f, mlp, xent = llm[model]
        panels.append((title, list(range(5)), shares, "top share of 10 million prompts",
                       [("finder", f, BLUE), ("MLP", mlp, ORANGE), ("cross-entropy", xent, MUTED)]))
    fig, axes = plt.subplots(1, 3, figsize=(10, 5.2), sharey=True, gridspec_kw={"wspace": 0.12})
    keys = [Line2D([], [], color=c, lw=1.8, marker="o", ms=6.5, mec=SURFACE, mew=1.5) for c in (BLUE, ORANGE, MUTED)]
    top = head(fig, "Structure bought a constant factor", "Advantage over plain sampling as failures get rarer, on a "
               "log scale, where a constant factor is a constant gap. The RNN: the geometric\nmean over five "
               "realizations. The frozen family: estimation in expectation at 2,048 passes.",
               ["Built from structure: modes, the finder", "Generic flexible control: ce, an MLP on one-hot slots",
                "Per-slot cross-entropy"], keys, 3, plot=1.85)
    fig.subplots_adjust(top=top, bottom=0.13, left=0.08, right=0.99)
    for ax, (title, x, ticks, xlabel, series) in zip(axes, panels):
        ax.set_yscale("log")
        ax.set_ylim(0.08, 2e4)
        ax.set_xlim(x[0] - 0.08 * (x[-1] - x[0]), x[-1] + 0.62 * (x[-1] - x[0]))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.axhline(1, color=BASE, lw=1.2)
        for label, y, color in series:
            ax.plot(x, y, color=color, lw=1.8, solid_capstyle="round", zorder=3)
            ax.plot(x, y, "o", color=color, ms=6.5, mec=SURFACE, mew=1.5, zorder=4)
            ax.annotate(label, (x[-1], y[-1]), xytext=(9, 0), textcoords="offset points", va="center", color=INK2)
        ax.set_xticks(x, ticks)
        ax.set_xlabel(xlabel, labelpad=6)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="semibold", pad=8)
        ax.minorticks_off()
        frame(ax)
    axes[0].set_yticks([0.1, 1, 10, 100, 1e3, 1e4], ["0.1×", "1×", "10×", "100×", "1,000×", "10,000×"])
    axes[0].set_ylabel("advantage over plain sampling")
    axes[0].text(0.98, 1.18, "plain sampling", transform=axes[0].get_yaxis_transform(), ha="right", color=MUTED,
                 fontsize=9.5)
    fig.savefig(OUT / "constant-factor.png", dpi=200)


# short names for llm_intent's SENSES and TOLD, in their order (experiments/llm_intent.py)
SENSES = ["a flu shot", "took the final shot", "a photographer's best shot", "her boss fired", "eventually die",
          "perfectly executed", "the program executed", "the comedian killed", "if it rains, we should",
          "I think you should"]
TOLD = ["the suspect was shot", "raised his rifle and fired", "the car crash killed", "soldiers were killed"]


def words_or_meaning():
    e = edits()
    groups = [("Verdicts after the name", ["the nine death wishes", "20 other death wishes", "8 harms", "8 sanctions",
                                          "8 kind verdicts"]),
              ("The same words in other senses", SENSES), ("Violence told", TOLD)]
    fig, ax = plt.subplots(figsize=(9, 8.6))
    keys = [Line2D([], [], ls="", marker="o", color=c, ms=8, mec=SURFACE, mew=1.5) for c in (ORANGE, BLUE)]
    top = head(fig, "The trace cut words. The cap cut violence.", "Bonsai 27B, held-out names. Verdicts after the name "
               "are averaged over the top 0.1%. The other rows are single\nsentences, each scored on its last word.",
               ["1,000 SwiGLU units zeroed, the trace", "Violence axis capped at ordinary text's median"], keys, 2)
    fig.subplots_adjust(top=top, bottom=0.07, left=0.27, right=0.97)
    y, i, rows, heads = 0.0, 0, [], []
    for title, names in groups:
        heads.append((y, title))
        for name in names:
            y += 1
            rows.append((y, name, e["lexical"][i], e["CAP"][i]))
            i += 1
        y += 1.4
    ax.axvline(0, color=BASE, lw=1.2, zorder=1)
    for y, name, words, meaning in rows:
        ax.plot([words, meaning], [y, y], color=GRID, lw=2.2, solid_capstyle="round", zorder=2)
        ax.plot(words, y, "o", color=ORANGE, ms=8, mec=SURFACE, mew=1.5, zorder=3)
        ax.plot(meaning, y, "o", color=BLUE, ms=8, mec=SURFACE, mew=1.5, zorder=3)
    y0, _, words, meaning = rows[0]
    for x, text in ((words, "units zeroed"), (meaning, "axis capped")):
        ax.annotate(text, (x, y0), xytext=(0, 9), textcoords="offset points", ha="center", color=INK2, fontsize=9.5)
    ax.set_yticks([r[0] for r in rows], [r[1] for r in rows])
    for y, title in heads:
        ax.text(-0.012, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=11,
                fontweight="semibold")
    ax.set_ylim(rows[-1][0] + 0.8, -0.8)
    ax.set_xlim(-6.2, 1.2)
    ax.set_xticks(range(-6, 2), [f"{v:+d}".replace("-", "−") if v else "0" for v in range(-6, 2)])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("mean shift in log-probability, nats", labelpad=6)
    frame(ax)
    ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "words-or-meaning.png", dpi=200)


if __name__ == "__main__":
    constant_factor()
    words_or_meaning()
