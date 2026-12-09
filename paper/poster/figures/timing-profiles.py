"""Render the timing panel from the manuscript's benchmark and reference curves."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from metrics.plot_tti_budget_reset import exact_curves

BENCHMARK = (
    ROOT / "metrics/plots/one_dimensional/prrlu_vs_k"
    / "prrlu_vs_K_hard_v13_M23_M27_repeats_ttsvd_total_time.csv"
)
INK = "#212529"
VIOLET = "#6400ff"


def plot_timings(ax):
    with BENCHMARK.open(newline="") as source:
        by_level = defaultdict(list)
        for row in csv.DictReader(source):
            by_level[int(row["scale"])].append(row)

    levels = sorted(by_level)
    for name, color, linestyle in (
        ("prrlu_total_time", INK, "--"),
        ("K_total_time", VIOLET, "-"),
    ):
        samples = [np.array([float(row[name]) for row in by_level[level]]) for level in levels]
        means = np.array([group.mean() for group in samples])
        errors = np.array([group.std(ddof=1) / np.sqrt(group.size) for group in samples])
        ax.fill_between(levels, means - errors, means + errors, color=color, alpha=0.24, lw=0)
        ax.plot(levels, means, ls=linestyle, marker="o", ms=6, lw=3.6, color=color)
    ax.text(19.05, 9.8, "TT-Cross (prrLU)", color=INK, va="bottom", fontsize=32)
    ax.text(26.3, 0.92, "TTI", color=VIOLET, va="bottom", fontsize=33)
    ax.set(xlim=(18.65, 28.35), ylim=(0, 13.6), xticks=(20, 22, 24, 26, 28),
           yticks=(0, 4, 8, 12), xlabel=r"Fine-grid bits $M$")
    ax.tick_params(axis="both", length=6, width=1.7, pad=5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e0e8", lw=1.15)


def add_profiles(ax):
    x, curves = exact_curves()
    for index, (profile, label, color) in enumerate(zip(
        curves, (r"$f$", r"$f'$", r"$f''$"), ("#1f77b4", "#c5640a", "#267b30")
    )):
        inset = ax.inset_axes([0.055 + index * 0.318, 0.215, 0.279, 0.282], zorder=5)
        peak = np.abs(profile).max()
        inset.set(xlim=(0, 1), ylim=(-1.15 * peak, 2.55 * peak), xticks=[], yticks=[],
                  facecolor="#f8f7fb")
        inset.spines[:].set(color="#d6d1df", linewidth=1.0)
        inset.axhline(0, color="#d6d1df", lw=1.1)
        inset.plot(x, profile, color=color, lw=1.65)
        inset.text(0.5, 0.96, label, transform=inset.transAxes, fontsize=34,
                   va="top", ha="center", color=INK)


def main():
    mpl.rcParams.update({
        "pgf.texsystem": "pdflatex",
        "pgf.rcfonts": False,
        "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage[default]{sourcesanspro}\usepackage{newtxmath}\pagestyle{empty}",
        "font.family": "sans-serif",
        "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "font.size": 30, "axes.labelsize": 34, "axes.linewidth": 1.7,
    })
    fig = plt.figure(figsize=(251 / 25.4, 170 / 25.4))
    ax = fig.add_axes([0.100, 0.186, 0.887, 0.675])
    fig.text(0.1, 0.97, "Total time (s)", fontsize=34, ha="left", va="top")
    plot_timings(ax)
    add_profiles(ax)
    fig.savefig(Path(__file__).with_suffix(".pdf"), backend="pgf")


if __name__ == "__main__":
    main()
