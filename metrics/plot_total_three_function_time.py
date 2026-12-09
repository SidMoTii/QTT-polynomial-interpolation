#!/usr/bin/env python3
"""Compare three TT-cross builds with the unified cubic TTI kernels."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator, MaxNLocator, NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics.split_1d_data import load_comparison  # noqa: E402


CAPPED = {"sweep_limit", "nswp", "rank_cap"}
CROSS_METHODS = {"cross", "d cross", "dd cross"}
METHODS = {
    "cross", "TTI Keys", "TTI B3", "TTI K",
    "d cross", "d TTI Keys", "d TTI B3", "d TTI K",
    "dd cross", "dd TTI Keys", "dd TTI B3", "dd TTI K",
}
BACKEND_LABELS = {"teneva": "Teneva maxvol: three TT crosses",
                  "prrlu": "prrLU: three TT crosses"}
BACKEND_STYLES = {"teneva": ("#111111", "--", "s"),
                  "prrlu": ("#9467bd", "-.", "v")}
KERNELS = {
    "keys": (r"Keys $C^1$", "#1f77b4", "o"),
    "bspline": (r"Unfiltered $B_3$", "#ff7f0e", "^"),
    "six_tap": (r"Six-tap $K$", "#2ca02c", "D"),
}
PHASES = (
    ("coarse_ttsvd_time", "Single coarse TT-SVD", "#4c78a8"),
    ("mpo_shifts_time", "MPO shifts + boundaries", "#f58518"),
    ("coarse_round_time", "Labeled coarse round", "#b279a2"),
    ("polynomial_round_time", "Three labeled polynomial rounds", "#54a24b"),
    ("label_contraction_time", "Three label contractions", "#eeca3b"),
)
METRIC_LABELS = {
    "uniform_full_rmse": "full uniform RMSE runs",
    "tt_amplitude_weighted_mc_rmse": "sampled error runs",
}


def load_blocks(paths: list[Path], profile: str) -> list[dict]:
    """Use each complete repetition/level once, paired across all methods."""
    rows = load_comparison(paths, profile)
    metrics = {row.get('error_metric') for row in rows}
    if len(metrics) != 1 or not metrics.issubset(METRIC_LABELS):
        raise ValueError("Supply one error measure at a time: full RMSE or sampled")
    grouped = defaultdict(dict)
    for row in rows:
        key = (row['experiment'], row['cross_backend'], row['rep'], row['scale'])
        grouped[key][row['method']] = row
    blocks = []
    for rows in grouped.values():
        if set(rows) != METHODS or any(
                rows[method].get("cross_stop") in CAPPED for method in CROSS_METHODS):
            continue
        representative = rows["cross"]
        tti_representative = rows['TTI K']
        timings = tti_representative.get("tti_timings", {})
        if set(timings) != set(KERNELS):
            continue
        valid = True
        for kernel in KERNELS:
            parts = timings[kernel]
            fields = [phase[0] for phase in PHASES] + ["fine_time", "total_time"]
            if not all(field in parts and np.isfinite(float(parts[field]))
                       and float(parts[field]) >= 0 for field in fields):
                valid = False
                break
            if not np.isclose(parts["fine_time"],
                              parts["polynomial_round_time"]
                              + parts["label_contraction_time"], rtol=1e-9, atol=1e-12):
                raise ValueError("Inconsistent fine timing sum in input")
            if not np.isclose(parts["total_time"],
                              sum(parts[phase[0]] for phase in PHASES),
                              rtol=1e-9, atol=1e-12):
                raise ValueError("Inconsistent total timing sum in input")
        if not valid:
            continue
        cross_total = sum(float(rows[method]["time"]) for method in CROSS_METHODS)
        if not np.isclose(cross_total, representative["three_cross_total_time"],
                          rtol=1e-9, atol=1e-12):
            raise ValueError("Three-cross total differs from its three method times")
        blocks.append({
            "backend": representative["cross_backend"],
            "scale": int(representative["scale"]),
            "error_metric": representative["error_metric"],
            "three_cross_total_time": cross_total,
            "tti_timings": timings,
            "tti_source_key": (
                tti_representative.get('source_experiment', tti_representative['experiment']),
                tti_representative['rep'], tti_representative['scale']),
        })
    if not blocks:
        raise ValueError("No complete uncapped twelve-method blocks with v7 timings")
    return blocks


def summarize(blocks, field, backend=None, kernel=None):
    groups = defaultdict(list)
    seen_tti = set()
    for block in blocks:
        if backend is None or block["backend"] == backend:
            if kernel is not None:
                if block['tti_source_key'] in seen_tti:
                    continue
                seen_tti.add(block['tti_source_key'])
            source = block if kernel is None else block["tti_timings"][kernel]
            groups[block["scale"]].append(float(source[field]))
    result = []
    for scale, values in sorted(groups.items()):
        array = np.asarray(values, dtype=float)
        sem = array.std(ddof=1) / np.sqrt(array.size) if array.size > 1 else 0.0
        result.append((scale, float(array.mean()), float(sem)))
    return result


def fit_linear_time(curve):
    """OLS of mean time in seconds = intercept + slope*M, one point per level."""
    values = np.asarray(curve, dtype=float)
    if (values.ndim != 2 or values.shape[1] != 3 or len(values) < 2
            or not np.all(np.isfinite(values)) or np.any(values[:, 1] <= 0)
            or len(np.unique(values[:, 0])) < 2):
        raise ValueError('Time fitting requires two finite positive time means')
    x, times = values[:, 0], values[:, 1]
    # Center M for conditioning, then report the ordinary T=a+b*M constants.
    center = float(x.mean())
    slope, offset = np.polyfit(x-center, times, 1)
    intercept = offset-slope*center
    residual = times - (intercept + slope*x)
    sse = float(residual @ residual)
    centered = times - times.mean()
    sst = float(centered @ centered)
    return {
        'intercept_seconds': float(intercept),
        'slope_seconds_per_M': float(slope),
        'r_squared': 1.0-sse/sst if sst > 0 else 1.0,
        'rmse_seconds': float(np.sqrt(sse/len(x))),
        'levels': len(x), 'M_min': int(x.min()), 'M_max': int(x.max()),
    }


def draw(axis, curve, *, label, color, linestyle, marker):
    fit = fit_linear_time(curve)
    axis.errorbar(
        [item[0] for item in curve], [item[1] for item in curve],
        yerr=[item[2] for item in curve], color=color,
        linestyle='None', marker=marker, linewidth=2, markersize=5,
        elinewidth=0.9, capsize=2.5)
    x = np.linspace(fit['M_min'], fit['M_max'], 200)
    trend = fit['intercept_seconds'] + fit['slope_seconds_per_M']*x
    if axis.get_yscale() == 'log' and np.any(trend <= 0):
        raise ValueError('Linear trend must be positive over the displayed log-time interval')
    axis.plot(x, trend, label=label, color=color, linestyle=linestyle, linewidth=2)
    return fit


def integer_log_ticks(axis):
    """Integer QTT levels and integer powers of ten on the time axis."""
    axis.set_yscale('log')
    axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1,)))
    axis.yaxis.set_major_formatter(LogFormatterMathtext(labelOnlyBase=True))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.xaxis.set_minor_locator(NullLocator())
    lower, upper = axis.get_ylim()
    axis.set_ylim(10**np.floor(np.log10(lower)), 10**np.ceil(np.log10(upper)))


def time_ticks(axis, scale):
    if scale == 'log':
        integer_log_ticks(axis)
    else:
        axis.set_yscale('linear')
        axis.set_ylim(bottom=0)
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        axis.yaxis.set_minor_locator(NullLocator())
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.xaxis.set_minor_locator(NullLocator())


def annotate_time_fits(axis, fits, curves):
    """Print color-matched equations in the largest empty vertical band."""
    transform = axis.yaxis.get_transform()
    low, high = transform.transform(axis.get_ylim())
    occupied = []
    for curve, fit in zip(curves, fits):
        measured = np.asarray(curve, dtype=float)
        fitted = (fit['intercept_seconds']
                  + fit['slope_seconds_per_M']*measured[:, 0])
        lower = measured[:, 1]-measured[:, 2]
        if axis.get_yscale() == 'log':
            lower = np.maximum(lower, np.finfo(float).tiny)
        upper = measured[:, 1]+measured[:, 2]
        bottom, top = transform.transform((min(lower.min(), fitted.min()),
                                           max(upper.max(), fitted.max())))
        occupied.append(((bottom-low)/(high-low), (top-low)/(high-low)))
    gaps, cursor = [], 0.0
    for bottom, top in sorted(occupied):
        if bottom > cursor:
            gaps.append((cursor, bottom))
        cursor = max(cursor, top)
    if cursor < 1:
        gaps.append((cursor, 1.0))
    bottom, top = max(gaps or [(0.05, 0.95)], key=lambda band: band[1]-band[0])
    positions = np.linspace(top, bottom, len(fits)+2)[1:-1]
    for fit, position in zip(fits, positions):
        method = fit['method']
        if method == 'TTI K':
            symbol, color = 'K', KERNELS['six_tap'][1]
        else:
            symbol = r'\mathrm{maxvol}' if method == 'teneva' else r'\mathrm{prrLU}'
            color = BACKEND_STYLES[method][0]
        slope = fit['slope_seconds_per_M']
        intercept = fit['intercept_seconds']
        equation = (rf'$T_{{{symbol}}}=({intercept:.4f}{slope:+.5f}M)'
                    rf'\,\mathrm{{s}}$')
        axis.text(0.045, position, equation, transform=axis.transAxes,
                  color=color, fontsize=17, ha='left', va='center')


def plot_k_only(blocks, args):
    """One coarse setup for K versus the sum of three independent crosses."""
    from metrics.plot_tti_budget_reset import configure_style

    configure_style()
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.set_yscale(args.time_scale)
    figure.subplots_adjust(left=0.12, right=0.97, bottom=0.13, top=0.76)
    fits, curves = [], []
    for backend in sorted({block['backend'] for block in blocks}):
        color, linestyle, marker = BACKEND_STYLES[backend]
        label = 'TT-cross (maxvol)' if backend == 'teneva' else 'TT-cross (prrLU)'
        curve = summarize(blocks, 'three_cross_total_time', backend)
        curves.append(curve)
        fit = draw(axis, curve,
                   label=label, color=color, linestyle=linestyle, marker=marker)
        fits.append({'method': backend, **fit})
    curve = summarize(blocks, 'total_time', kernel='six_tap')
    curves.append(curve)
    fit = draw(axis, curve,
               label=r'TTI $K$', color=KERNELS['six_tap'][1], linestyle='-', marker='D')
    fits.append({'method': 'TTI K', **fit})
    time_ticks(axis, args.time_scale)
    annotate_time_fits(axis, fits, curves)
    axis.set_xlabel(r'$M$')
    axis.set_title(r"Total time (s): $f$, $\partial_x f$, $\partial_x^2 f$", pad=16,
                   fontsize=25)
    figure.legend(*axis.get_legend_handles_labels(), loc='upper center',
                  bbox_to_anchor=(0.53, 0.98), frameon=False, fontsize=18, ncol=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fit_path = args.output.parent / (args.output.name + '_fits.csv')
    with fit_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fits[0].keys())
        writer.writeheader()
        writer.writerows(fits)
    print(f'Saved {fit_path}')
    for extension in ('.pdf', '.png'):
        path = args.output.with_suffix(extension)
        figure.savefig(path, dpi=190, bbox_inches='tight', facecolor='white')
        print(f'Saved {path}')
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, action="append", required=True,
                        help="Repeat for each backend; use one error measure at a time")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output stem without extension")
    parser.add_argument("--profile", choices=("hard", "loose"), required=True)
    parser.add_argument('--k-only', action='store_true',
                        help='Plot only the total K construction time and the TT-cross totals.')
    parser.add_argument('--time-scale', choices=('log', 'linear'), default='log',
                        help='Vertical time-axis scale; the fit remains T = a + b M.')
    parser.add_argument('--preview', action='store_true',
                        help='Label the incomplete prrLU comparison as a preview.')
    args = parser.parse_args()

    blocks = load_blocks(args.data, args.profile)
    if args.k_only:
        plot_k_only(blocks, args)
        return
    plt.rcParams.update({
        "font.family": "serif", "font.size": 12,
        "axes.labelsize": 14, "axes.titlesize": 15,
        "legend.fontsize": 10, "xtick.labelsize": 11,
        "ytick.labelsize": 11, "axes.grid": False,
    })
    figure, axes = plt.subplots(1, 2, figsize=(15, 7),
                                gridspec_kw={"width_ratios": [1.12, 1]})
    axes[0].set_yscale(args.time_scale)
    figure.subplots_adjust(left=0.075, right=0.98, bottom=0.34,
                           top=0.81, wspace=0.34)

    for backend in sorted({block["backend"] for block in blocks}):
        curve = summarize(blocks, "three_cross_total_time", backend)
        color, linestyle, marker = BACKEND_STYLES[backend]
        draw(axes[0], curve, label=BACKEND_LABELS[backend], color=color,
             linestyle=linestyle, marker=marker)
    for kernel, (label, color, marker) in KERNELS.items():
        draw(axes[0], summarize(blocks, "total_time", kernel=kernel),
             label=f"TTI {label}: three outputs", color=color,
             linestyle="-", marker=marker)
    axes[0].set_title("a. Aggregate method comparison", pad=10)
    axes[0].set_xlabel(r"$M$")
    time_ticks(axes[0], args.time_scale)
    axes[0].legend(frameon=False, loc="upper center",
                   bbox_to_anchor=(0.5, -0.23), ncol=1)

    level = max(block["scale"] for block in blocks)
    selected = [block for block in blocks if block["scale"] == level]
    selected = list({block['tti_source_key']: block for block in selected}.values())
    bottom = np.zeros(len(KERNELS))
    positions = np.arange(len(KERNELS))
    for field, label, color in PHASES:
        heights = np.asarray([
            np.mean([block["tti_timings"][kernel][field] for block in selected])
            for kernel in KERNELS
        ])
        axes[1].bar(positions, heights, bottom=bottom, width=0.6,
                    label=label, color=color)
        bottom += heights
    axes[1].set_xticks(positions, [value[0] for value in KERNELS.values()])
    axes[1].set_title(f"b. TTI timing decomposition at $p={level}$", pad=10)
    axes[1].set_ylim(0, max(bottom)*1.12)
    axes[1].legend(frameon=False, loc="upper center",
                   bbox_to_anchor=(0.5, -0.23), ncol=1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight",
                   facecolor="white")
    figure.savefig(args.output.with_suffix(".png"), dpi=190,
                   bbox_inches="tight", facecolor="white")
    print(f"Saved {args.output.with_suffix('.pdf')}")
    print(f"Saved {args.output.with_suffix('.png')}")


if __name__ == "__main__":
    main()
