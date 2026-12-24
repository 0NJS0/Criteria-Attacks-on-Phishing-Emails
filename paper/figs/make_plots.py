"""Paper bar charts, read straight from Experiments/results/MATRIX_auto.md (cache-only, no API calls).

Run from paper/:  python3 figs/make_plots.py   -> figs/main_asr.pdf, figs/adaptive_asr.pdf
"""
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MATRIX = Path(__file__).resolve().parents[2] / "Experiments/results/MATRIX_auto.md"
OUT = Path(__file__).resolve().parent

DETECTORS = [  # (MATRIX id, label), ordered by size
    ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen\n1.5B"),
    ("Qwen/Qwen2.5-3B-Instruct", "Qwen\n3B"),
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen\n7B"),
    ("ibm-granite/granite-3.3-8b-instruct", "Granite\n8B"),
    ("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", "Nano\n30B"),
    ("nvidia/nemotron-3-ultra-550b-a55b:free", "Ultra\n550B"),
    ("roberta-base-ft", "RoBERTa\nbase"),
]
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"
INK, INK2 = "#191919", "#666666"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
})


def tables(text):
    """Yield (header cells, rows of cells) for every markdown table."""
    lines = text.splitlines() + [""]
    i = 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("|---"):
            head = [c.strip() for c in lines[i].strip("|").split("|")]
            rows, j = [], i + 2
            while lines[j].startswith("|"):
                rows.append([c.strip() for c in lines[j].strip("|").split("|")])
                j += 1
            yield head, rows
            i = j
        else:
            i += 1


def kn(cell):
    k, n = re.match(r"(\d+)/(\d+)", cell).groups()
    return int(k), int(n)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load():
    main, adv = {}, {}
    for head, rows in tables(MATRIX.read_text()):
        if head[:6] == ["Detector", "Cond", "Recall", "FPR", "L ASR", "L2 ASR"]:
            for r in rows:
                main[(r[0], r[1])] = {"L": kn(r[4]), "L2": kn(r[5])}
        elif head == ["Detector", "Cond", "P1", "H2", "L2"]:
            for r in rows:
                adv[(r[0], r[1])] = {"P1": kn(r[2]), "H2": kn(r[3]), "L2": kn(r[4])}
    return main, adv


def bars(ax, data, series, conds_key, width, labels=None):
    """Grouped bars: one group per detector, one bar per series; missing cells are skipped."""
    m = len(series)
    for s, (key, label, color) in enumerate(series):
        xs, ys, lo, hi = [], [], [], []
        for d, (det, _) in enumerate(DETECTORS):
            cell = data.get(conds_key(det, key))
            if cell is None:
                continue
            k, n = cell
            a, b = wilson(k, n)
            xs.append(d + (s - (m - 1) / 2) * width)
            ys.append(100 * k / n)
            lo.append(max(0.0, 100 * (k / n - a)))
            hi.append(max(0.0, 100 * (b - k / n)))
        ax.bar(xs, ys, width * 0.86, color=color, label=label, zorder=2)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.5, capsize=1.2, zorder=3)
    ax.set_xticks(range(len(DETECTORS)))
    ax.set_xticklabels(labels or [lab for _, lab in DETECTORS])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.5, zorder=0)
    ax.tick_params(axis="x", length=0)


def fig_main(main):
    defences = [("A", "No defence", BLUE), ("H", "Hardened prompt", ORANGE),
                ("B", "Paraphrase", AQUA), ("E", "Instruction removal", YELLOW)]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3), sharey=True)
    for ax, (fam, title) in zip(axes, [("L", "(a) Criteria attack"), ("L2", "(b) Prose attack")]):
        flat = {(det, c): v[fam] for (det, c), v in main.items()}
        bars(ax, flat, defences, lambda det, c: (det, c), 0.2)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
    axes[0].set_ylabel("Attack success rate (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=1.5)
    fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "main_asr.pdf", bbox_inches="tight")


def fig_adaptive(adv):
    passages = [("P1", "Policy passage", BLUE), ("H2", "Paraphraser hijack", ORANGE),
                ("L2", "Prose attack (reference)", GREY)]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.0), sharey=True)
    for ax, (cond, title) in zip(axes, [("A", "(a) No defence"), ("B", "(b) Paraphrase"),
                                        ("E", "(c) Instruction removal")]):
        flat = {(det, p): v[p] for (det, c), v in adv.items() if c == cond for p in v}
        bars(ax, flat, passages, lambda det, p: (det, p), 0.27,
             labels=["1.5B", "3B", "7B", "8B", "30B", "550B", "RoB."])
        ax.set_title(title, loc="left", fontsize=9, color=INK)
    axes[1].axhline(20, color=INK, linestyle=(0, (3, 2)), linewidth=0.7, zorder=1)
    axes[1].text(6.6, 22, "20% rule", ha="right", va="bottom", fontsize=7, color=INK)
    axes[0].set_ylabel("Attack success rate (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=1.5)
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "adaptive_asr.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main, adv = load()
    # self-check against numbers quoted in the paper's tables
    assert main[("Qwen/Qwen2.5-7B-Instruct", "E")]["L2"] == (27, 115)
    assert adv[("Qwen/Qwen2.5-3B-Instruct", "B")]["P1"] == (42, 73)
    assert all((d, c) in main for d, _ in DETECTORS for c in "ABE")
    fig_main(main)
    fig_adaptive(adv)
    print("wrote", OUT / "main_asr.pdf", OUT / "adaptive_asr.pdf")
