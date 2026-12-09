"""Render completed wing experiments using the 3D figure style in plotting.ipynb."""

import argparse
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FormatStrFormatter, LogFormatterSciNotation
import numpy as np

from collect_wing3d_pass20 import SCALES, collect
from monitor_wing3d_simulation import METRICS, read_results, results_dir, task_plan


METHODS = (
    ("qtt-tucker", "QTT-T + Int", "tab:green"),
    ("qtt-tucker-prrlu", "QTT-T cross", "0.35"),
    ("svd_int", "QTT-I + Int", "tab:blue"),
)
GLOBAL_CAMPAIGN = METRICS / "data/masks/full/wing3d-pass20-3573667/campaign.json"


def load_rows(strategy):
    groups = {}
    if strategy == "global":
        # Read the source arrays so finished fits are available before the collector publishes.
        state = json.loads(GLOBAL_CAMPAIGN.read_text())
        _, selected, _, diagnostics = collect(state)
        if diagnostics:
            raise ValueError("\n".join(diagnostics))
        for row in selected:
            groups.setdefault((row["method"], row["scale"]), []).append(row)
        for method, _, _ in METHODS:
            for scale in SCALES:
                if len(groups.get((method, scale), ())) < 2:
                    raise ValueError(f"Need at least two passing runs for {method} at M={scale}")
        return groups

    included_methods = {method for method, _, _ in METHODS}
    for task in range(60):
        _, _, _, path = task_plan(task, results_dir("3569566"))
        for scale, row in read_results(path).items():
            if row["method"] in included_methods:
                groups.setdefault((row["method"], scale), []).append(row)
    if len(groups) != len(SCALES) * len(METHODS) or any(len(rows) != 5 for rows in groups.values()):
        raise ValueError("The completed benchmark must have five repetitions per method and scale")
    return groups


def statistics(groups, method, field):
    values = [np.array([row[field] for row in groups[method, scale]])
              for scale in SCALES]
    means = np.array([sample.mean() for sample in values])
    deviations = np.array([sample.std(ddof=1) for sample in values])
    return means, deviations


def coarse_decomposition_times(rows):
    """Average one coarse construction timing per interpolation repetition."""
    by_rep = {method: {} for method in ("qtt-tucker", "svd_int")}
    for row in rows:
        method = row["method"]
        if method not in by_rep:
            continue
        rep = row["rep"]
        seconds = row["interpolation_timings"]["coarse_build_seconds"]
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid coarse decomposition time for {method}, repetition {rep}")
        previous = by_rep[method].setdefault(rep, seconds)
        if previous != seconds:
            raise ValueError(f"Inconsistent reused coarse time for {method}, repetition {rep}")
    if any(not times for times in by_rep.values()):
        raise ValueError("Need coarse decomposition timings for both interpolation methods")
    return {method: np.mean(list(times.values())) for method, times in by_rep.items()}


def rank_profiles(rows):
    """Return repetitions by profile by site, excluding trivial outer bonds.

    TT chains have one profile of internal bonds. Direct Tucker fits have
    three root-to-leaf branch profiles. Comb fits include a short connector
    chain before their three physical branches, so only those branches enter
    the rank panel.
    """
    first = rows[0]["ranks"]
    if not isinstance(first[0], list):
        return np.array([[row["ranks"][1:-1]] for row in rows])
    if len(first) == 4:
        return np.array([[branch[1:-1] for branch in row["ranks"][1:]] for row in rows])
    return np.array([row["ranks"] for row in rows])


def band_style(color, *, striped=False):
    if striped:
        return {
            "facecolor": to_rgba(color, 0.06),
            "edgecolor": to_rgba(color, 0.65),
            "hatch": "////",
            "linewidth": 0,
        }
    return {"facecolor": to_rgba(color, 0.16), "linewidth": 0}


def render(strategy, output=None, coarse_reference=None, *, groups=None, show_coarse_build=False):
    if groups is None:
        groups = load_rows(strategy)
    coarse_times = {}
    if coarse_reference is not None:
        with coarse_reference.open() as stream:
            coarse_times = coarse_decomposition_times(json.loads(line) for line in stream)
    elif show_coarse_build:
        coarse_times = coarse_decomposition_times(row for rows in groups.values() for row in rows)
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.labelsize": 25,
        "axes.titlesize": 28,
        "xtick.labelsize": 23,
        "ytick.labelsize": 23,
        "axes.grid": False,
        "hatch.linewidth": 0.5,
    })
    fig = plt.figure(figsize=(16.8, 5.25))
    # The shared time axis needs a wider gutter than the rank panel.
    grid = fig.add_gridspec(
        1, 5, width_ratios=(1.12, 0.56, 1, 0.24, 1.03),
        left=0.075, right=0.975, bottom=0.173, top=0.89, wspace=0,
    )
    error_axis = fig.add_subplot(grid[0, 0])
    time_axis = error_axis.twinx()
    compression_axis = fig.add_subplot(grid[0, 2])
    right_column = grid[0, 4].get_position(fig)
    right = fig.add_gridspec(
        2, 1, left=right_column.x0, right=right_column.x1, top=right_column.y1,
        bottom=0.08, height_ratios=(1, 1.02), hspace=1.04,
    )
    rank_axis = fig.add_subplot(right[0])
    image_axis = fig.add_subplot(right[1])
    scales = np.array(SCALES)
    rmse_overlap = strategy == "global" and np.allclose(
        statistics(groups, "qtt-tucker", "error"),
        statistics(groups, "svd_int", "error"),
        rtol=0, atol=1e-14,
    )

    method_handles = []
    coarse_marker = {"linestyle": "none", "marker": "x", "markersize": 7, "markeredgewidth": 2}
    time_min = min(23, 0.7 * min(coarse_times.values(), default=38000))
    time_max = 38000
    for method, label, color in METHODS:
        # The two Keys interpolation methods have coincident RMSE curves.
        hollow = method == "svd_int"
        face = "none" if hollow else color
        marker_size = 6.4 if hollow else 4.6
        method_handles.append(Line2D(
            [], [], label=label, color=color, marker="o", markerfacecolor=face,
            markersize=marker_size, linewidth=1.8,
        ))
        if method in coarse_times:
            time_axis.plot(
                1, coarse_times[method], transform=time_axis.get_yaxis_transform(),
                color=color, clip_on=False, zorder=5, **coarse_marker,
            )
        for axis, field, marker, linestyle in (
            (error_axis, "error", "o", "-"),
            (time_axis, "time", "x", "--"),
            (compression_axis, "erank", "o", "-"),
        ):
            mean, std = statistics(groups, method, field)
            lower, upper = mean - std, mean + std
            if field == "time":
                time_min = min(time_min, 0.85 * min(lower[lower > 0], default=time_min))
                # Leave space above the highest build-time band for the in-panel legend.
                time_max = max(time_max, 2.3 * upper.max())
            axis.fill_between(
                scales, lower, upper, zorder=1,
                **band_style(color, striped=field == "time"),
            )
            curve_marker_size = marker_size if marker == "o" else 5
            curve_zorder = 2
            if rmse_overlap and field == "error":
                if method == "svd_int":
                    curve_marker_size = 8.5
                elif method == "qtt-tucker":
                    # Keep the green dot visible inside the larger blue ring.
                    curve_zorder = 3
            axis.plot(
                scales, mean, marker=marker, linestyle=linestyle,
                color=color, linewidth=1.45 if field == "time" else 1.8,
                markerfacecolor=face, markersize=curve_marker_size,
                markeredgewidth=1.15, zorder=curve_zorder,
            )

    for axis in (error_axis, compression_axis):
        axis.set_yscale("log")
        axis.set_xticks(scales)
        axis.set_xlabel(r"No. of scales $M$")
        axis.set_xlim(10.8, 15.2)
        axis.tick_params(axis="x", pad=4)
    error_axis.set_ylabel("RMSE")
    error_axis.set_ylim(0.0056, 0.0149)
    error_axis.yaxis.set_major_locator(FixedLocator([0.006, 0.008, 0.010, 0.012, 0.014]))
    error_axis.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    error_axis.tick_params(axis="y", which="minor", left=False, labelleft=False)
    error_axis.set_title(r"$\mathbf{a.}$ Mean error and time", pad=9)
    time_axis.set_yscale("log")
    time_axis.set_ylim(time_min, time_max)
    time_axis.yaxis.set_major_formatter(LogFormatterSciNotation())
    time_axis.set_ylabel("Build time (s)")
    if rmse_overlap:
        time_axis.text(
            0.97, 0.61, "Interpolation RMSEs overlap", transform=time_axis.transAxes,
            ha="right", va="center", color="0.2", fontsize=14,
        )
    compression_axis.set_ylabel("Compression")
    compression_axis.set_ylim(6e-8, 7e-3)
    compression_axis.yaxis.set_major_formatter(LogFormatterSciNotation())
    compression_axis.set_title(r"$\mathbf{b.}$ Compression", pad=9)

    image = plt.imread(METRICS / "plots/wing/3d/3d_embedding.png")
    image_axis.imshow(image)
    # Frame the airfoil within the lower row using the source image coordinates.
    image_axis.set_xlim(70, 923)
    image_axis.set_ylim(690, 275)
    image_axis.set_axis_off()
    image_axis.set_title(r"$\mathbf{d.}$ 3D Airfoil Embedding", pad=6)

    for method, _, color in METHODS:
        profiles = rank_profiles(groups[method, 15])
        means = profiles.mean(axis=0)
        deviations = profiles.std(axis=0, ddof=1)
        for branch, (mean, deviation) in enumerate(zip(means, deviations)):
            # Place the x, y, and z branches in consecutive blocks. TT bonds start at 1.
            first_site = 1 if len(means) == 1 else branch * len(mean)
            sites = np.arange(first_site, first_site + len(mean))
            rank_axis.plot(sites, mean, color=color, linewidth=1.3)
            rank_axis.fill_between(
                sites, np.maximum(1, mean - deviation), mean + deviation,
                color=color, alpha=0.18, linewidth=0,
            )
    rank_axis.set_yscale("log")
    rank_axis.set_xlim(-0.5, 45.5)
    rank_axis.set_ylim(1, 3500)
    rank_axis.set_xticks([0, 15, 30, 45])
    rank_axis.set_yticks([10, 100, 1000])
    rank_axis.tick_params(axis="both", labelsize=18, length=3, pad=2)
    rank_axis.set_title(r"$\mathbf{c.}$ Rank distribution", pad=9)
    rank_axis.set_xlabel("Bond index", labelpad=2)
    rank_axis.set_ylabel("Bond rank", labelpad=3)
    rank_axis.text(
        0.97, 0.93, r"$M=15$", transform=rank_axis.transAxes, fontsize=11, va="top", ha="right",
    )

    style_handles = [
        (
            Patch(**band_style("0.25")),
            Line2D([], [], color="0.25", linestyle="-", marker="o", markersize=4, linewidth=1.6),
        ),
        (
            Patch(**band_style("0.25", striped=True)),
            Line2D([], [], color="0.25", linestyle="--", marker="x", markersize=5, linewidth=1.4),
        ),
    ]
    style_labels = ["RMSE", "Build time"]
    if coarse_times:
        style_handles.append(Line2D([], [], color="0.25", **coarse_marker))
        style_labels.append("Coarse build")
    time_axis.legend(
        handles=style_handles, labels=style_labels, handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="upper center", ncol=len(style_labels), frameon=False,
        fontsize=13 if coarse_times else 14,
        borderpad=0.15, borderaxespad=0.43, columnspacing=0.7 if coarse_times else 1.5,
    )
    compression_axis.legend(
        handles=method_handles, loc="upper right", frameon=False, fontsize=14,
    )
    for axis in (error_axis, time_axis, compression_axis, rank_axis):
        for spine in axis.spines.values():
            spine.set_linewidth(1.05)

    if output is None:
        output = METRICS / "plots/wing/3d" / f"{strategy}_pivots"
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{strategy}_pivots_three_panel"
    if show_coarse_build:
        stem += "_passing_coarse_build"
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{extension}", dpi=200, facecolor="white")
    plt.close(fig)
    print(output / f"{stem}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=("random", "global"))
    args = parser.parse_args()
    for strategy in (args.strategy,) if args.strategy else ("random", "global"):
        groups = load_rows(strategy)
        render(strategy, groups=groups)
        if strategy == "global":
            render(strategy, groups=groups, show_coarse_build=True)
