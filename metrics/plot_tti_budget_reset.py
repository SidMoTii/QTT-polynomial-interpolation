#!/usr/bin/env python3
"""Plot the twelve unified-kernel benchmark methods in the 3x4 format."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator, NullLocator
import numpy as np
import torch as tn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics.mutils import f_h3  # noqa: E402
from metrics.split_1d_data import load_comparison  # noqa: E402


ROWS = (
    ("f", r"$f$", ("cross", "TTI Keys", "TTI K")),
    ("d", r"$\partial_x f$", ("d cross", "d TTI Keys", "d TTI K")),
    ("dd", r"$\partial_x^2 f$", ("dd cross", "dd TTI B3", "dd TTI K")),
)
COMPRESSION_METHODS = {
    "f": ("cross", "TTI Keys"),
    "d": ("d cross", "d TTI Keys"),
    "dd": ("dd cross", "dd TTI B3"),
}
LABELS = {
    "cross": "Teneva maxvol",
    "d cross": "Teneva maxvol",
    "dd cross": "Teneva maxvol",
    "TTI Keys": r"TTI Keys $C^1$",
    "TTI K": r"TTI six-tap $K$",
    "d TTI Keys": r"TTI Keys $C^1$",
    "dd TTI Keys": r"TTI Keys $C^1$",
    "TTI B3": r"TTI unfiltered $B_3$",
    "d TTI B3": r"TTI unfiltered $B_3$",
    "d TTI K": r"TTI six-tap $K$",
    "dd TTI B3": r"TTI unfiltered $B_3$",
    "dd TTI K": r"TTI six-tap $K$",
}
STYLES = {
    "cross": ("#111111", "--", "s"),
    "d cross": ("#111111", "--", "s"),
    "dd cross": ("#111111", "--", "s"),
    "TTI Keys": ("#1f77b4", "-", "o"),
    "TTI K": ("#2ca02c", "-", "D"),
    "d TTI Keys": ("#1f77b4", "-", "o"),
    "dd TTI Keys": ("#1f77b4", "-", "o"),
    "TTI B3": ("#ff7f0e", "-", "^"),
    "d TTI B3": ("#ff7f0e", "-", "^"),
    "d TTI K": ("#2ca02c", "-", "D"),
    "dd TTI B3": ("#ff7f0e", "-", "^"),
    "dd TTI K": ("#2ca02c", "-", "D"),
}
ROW_COLORS = {"f": "#1f77b4", "d": "#ff7f0e", "dd": "#2ca02c"}
CAPPED = {"sweep_limit", "nswp", "rank_cap"}
BACKEND_LABELS = {"teneva": "Teneva maxvol", "prrlu": "prrLU", "tti": "TTI"}
BACKEND_STYLES = {
    "teneva": ("#111111", "--", "s"),
    "prrlu": ("#9467bd", "-.", "v"),
    "tti": ("#111111", "--", "s"),
}
METRIC_LABELS = {
    "uniform_full_rmse": ("full uniform RMSE", "Uniform RMSE"),
    "tt_amplitude_weighted_mc_rmse": ("TT-amplitude-weighted sampled RMSE", "Sampled RMSE"),
}


def load(path: Path) -> list[dict]:
    unique = {}
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            key = (row.get("experiment"), row.get("cross_backend"),
                   row.get("rep"), int(row["scale"]), row["method"])
            unique[key] = row
    rows = [row for row in unique.values() if row.get("cross_stop") not in CAPPED]
    if not rows:
        raise ValueError(f"No usable rows in {path}")
    return rows


def aggregate(rows: list[dict], field: str) -> dict[tuple[str, int], tuple[float, float]]:
    groups = defaultdict(list)
    for row in rows:
        value = row.get(field)
        if value is not None and np.isfinite(float(value)):
            groups[row["method"], int(row["scale"])].append(float(value))
    result = {}
    for key, values in groups.items():
        array = np.asarray(values)
        sem = float(array.std(ddof=1) / np.sqrt(len(array))) if len(array) > 1 else 0.0
        result[key] = float(array.mean()), sem
    return result


def pass_rates(rows: list[dict]) -> dict[tuple[str, int], float]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], int(row["scale"])].append(bool(row["accuracy_met"]))
    return {key: float(np.mean(values)) for key, values in groups.items()}


def exact_curves(points: int = 8192) -> tuple[np.ndarray, list[np.ndarray]]:
    x = tn.linspace(0.0, 1.0, points, dtype=tn.float64, requires_grad=True)
    value = f_h3(x)
    first = tn.autograd.grad(value, x, tn.ones_like(value), create_graph=True)[0]
    second = tn.autograd.grad(first, x, tn.ones_like(first))[0]
    return x.detach().numpy(), [item.detach().numpy() for item in (value, first, second)]


def configure_style():
    """Typography from the notebook's 3x4 figure (cell 9)."""
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.unicode_minus": False,
        "font.size": 18, "axes.labelsize": 26, "axes.titlesize": 32,
        "legend.fontsize": 26, "xtick.labelsize": 24, "ytick.labelsize": 24,
        "lines.linewidth": 2.0, "axes.grid": False,
    })


def plotting_rows(rows):
    """Keep cross backends separate and count shared TTI repetitions once."""
    backends = sorted({row['cross_backend'] for row in rows},
                      key=lambda name: ('teneva', 'prrlu', 'tti').index(name))
    unique = {}
    for source in rows:
        row = dict(source)
        if row['method'].endswith('cross'):
            backend = row['cross_backend']
            row['method'] = f"{row['method']}::{backend}"
            LABELS[row['method']] = BACKEND_LABELS[backend]
            STYLES[row['method']] = BACKEND_STYLES[backend]
        key = (row.get('source_experiment', row['experiment']), row['rep'],
               row['scale'], row['method'])
        unique[key] = row
    return list(unique.values()), backends


def expand_methods(methods, backends):
    return tuple(item for method in methods for item in (
        tuple(f'{method}::{backend}' for backend in backends)
        if method.endswith('cross') else (method,)))


def draw_metric(axis, methods, stats, log=False):
    for method in methods:
        curve = sorted(
            (scale, *values) for (name, scale), values in stats.items() if name == method)
        if not curve:
            continue
        color, linestyle, marker = STYLES[method]
        axis.errorbar(
            [item[0] for item in curve], [item[1] for item in curve],
            yerr=[item[2] for item in curve], color=color, linestyle=linestyle,
            marker=marker, markersize=4.5, linewidth=1.8, elinewidth=0.8,
            capsize=2, label=LABELS[method])
    if log:
        axis.set_yscale("log")
        axis.yaxis.set_major_formatter(LogFormatterMathtext())


def load_bond_profiles(path, budget):
    artifact = json.loads(path.read_text())
    profiles = {}
    for item in artifact['profiles']:
        if item['budget_profile'] not in (budget, 'shared'):
            continue
        ranks = np.asarray(item['ranks'], dtype=int)
        if (len(ranks) != item['scale']+1 or ranks[0] != 1 or ranks[-1] != 1
                or np.any(ranks < 1)):
            raise ValueError(f"Invalid bond profile for {item['method']}")
        profiles[item['cross_backend'], item['method']] = item
    return profiles


def draw_bond_profiles(axis, methods, profiles):
    """Representative internal ranks r_k versus the TT bond index k."""
    inset = axis.inset_axes([0.47, 0.61, 0.51, 0.34])
    inset.set_zorder(0)
    inset.patch.set_alpha(0.0)
    scales, repetitions, peaks = set(), set(), []
    for method in methods:
        name, backend = method.split('::') if '::' in method else (method, 'tti')
        item = profiles[backend, name]
        ranks = item['ranks'][1:-1]
        color, linestyle, marker = STYLES[method]
        inset.plot(range(1, item['scale']), ranks, color=color,
                   linestyle=linestyle, marker=marker, markersize=2.0, linewidth=1.0)
        scales.add(item['scale'])
        repetitions.add(item['rep'])
        peaks.append(max(ranks))
    if len(scales) != 1 or len(repetitions) != 1:
        raise ValueError('Inset curves must share the same level and repetition')
    scale, repetition = scales.pop(), repetitions.pop()
    inset.set_xlim(1, scale-1)
    inset.set_ylim(0, max(peaks)*1.25)
    inset.set_xticks([1, scale//2, scale-1])
    inset.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
    inset.xaxis.set_minor_locator(NullLocator())
    inset.yaxis.set_minor_locator(NullLocator())
    inset.tick_params(labelsize=11, length=2)
    inset.text(0.50, 0.97, rf'$r_k$, $M={scale}$, rep. {repetition}',
               transform=inset.transAxes, ha='center', va='top', fontsize=11)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, action="append", required=True,
                        help="Cross JSONL; repeat to add the shared TTI JSONL")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output stem without extension")
    parser.add_argument("--profile", choices=("hard", "loose"), required=True)
    parser.add_argument('--bond-profiles', type=Path,
                        default=ROOT / 'metrics/data/masks/v8_bond_profiles_M28.json',
                        help='Reconstructed representative internal TT ranks for the insets.')
    parser.add_argument("--preview", action="store_true",
                        help="Compatibility flag; preview status is recorded in the filename/index.")
    args = parser.parse_args()

    rows = [row for row in load_comparison(args.data, args.profile)
            if row.get('cross_stop') not in CAPPED]
    if not rows:
        raise ValueError('No usable rows for this budget profile')
    if {row.get("budget_profile") for row in rows} != {args.profile}:
        raise ValueError("Data budget profile does not match --profile")
    metrics = {row.get("error_metric") for row in rows}
    if len(metrics) != 1 or not metrics.issubset(METRIC_LABELS):
        raise ValueError("Supply only one error measure: full RMSE or sampled")
    backends = {row.get("cross_backend") for row in rows}
    if not backends.issubset(BACKEND_LABELS):
        raise ValueError("Supply known cross backends")
    rows, backends = plotting_rows(rows)

    errors = aggregate(rows, "error")
    times = aggregate(rows, "time")
    compression = {key: (100*mean, 100*sem)
                   for key, (mean, sem) in aggregate(rows, 'erank').items()}
    bond_profiles = load_bond_profiles(args.bond_profiles, args.profile)

    configure_style()
    figure, axes = plt.subplots(
        3, 4, figsize=(24, 13), sharex="col",
        gridspec_kw={"width_ratios": [1.08, 1.0, 1.0, 1.05]})
    figure.subplots_adjust(left=0.035, right=0.985, bottom=0.09, top=0.84,
                           wspace=0.25, hspace=0.18)
    for axis, title in zip(axes[0], (r"\textbf{a.} Function", r"\textbf{b.} RMSE",
                                     r"\textbf{c.} Time (s)",
                                     r"\textbf{d.} Compression (\%)")):
        axis.set_title(title, pad=8)

    x, exact = exact_curves()
    all_scales = sorted({int(row["scale"]) for row in rows})
    ticks = [scale for scale in all_scales if scale % 2 == 0]
    for row_index, (kind, symbol, methods) in enumerate(ROWS):
        methods = expand_methods(methods, backends)
        compression_methods = expand_methods(COMPRESSION_METHODS[kind], backends)
        function_axis, error_axis, time_axis, compression_axis = axes[row_index]
        function_axis.plot(x, exact[row_index], color=ROW_COLORS[kind], linewidth=1.4)
        function_axis.text(0.96, 0.86, symbol, transform=function_axis.transAxes,
                           ha="right", va="top", fontsize=24)
        function_axis.set_xlim(0, 1)

        draw_metric(error_axis, methods, errors, log=True)
        draw_metric(time_axis, methods, times)
        time_axis.set_yscale('linear')
        time_axis.set_ylim(0, max(3.2, time_axis.get_ylim()[1]))
        time_axis.set_yticks([1, 3], labels=['1', '3'])
        time_axis.yaxis.set_minor_locator(NullLocator())
        draw_metric(compression_axis, compression_methods, compression, log=True)
        draw_bond_profiles(compression_axis, compression_methods, bond_profiles)
        for axis in (error_axis, time_axis, compression_axis):
            axis.set_xticks(ticks)

    axes[-1, 0].set_xlabel(r"$x$")
    for axis in axes[-1, 1:]:
        axis.set_xlabel(r"$M$")

    legend_methods = expand_methods(("cross", "TTI Keys", "TTI B3", "TTI K"), backends)
    handles = [
        Line2D([0], [0], color=STYLES[m][0], linestyle=STYLES[m][1],
               marker=STYLES[m][2], linewidth=2, label=LABELS[m])
        for m in legend_methods
    ]
    figure.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
                  bbox_to_anchor=(0.52, 0.975), columnspacing=1.3, handlelength=2.4,
                  fontsize=23 if len(backends) > 1 else 26)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    figure.savefig(args.output.with_suffix(".png"), dpi=190,
                   bbox_inches="tight", facecolor="white")
    print(f"Saved {args.output.with_suffix('.pdf')}")
    print(f"Saved {args.output.with_suffix('.png')}")
    plt.close(figure)


if __name__ == "__main__":
    main()
