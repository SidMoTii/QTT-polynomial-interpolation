"""Plot 1D mask-function, first-derivative, and second-derivative metrics.

Run from the ``metrics`` directory (or any directory):

    python plot_1d_function_derivatives.py

It reads ``data/masks/1d_function_ed.jsonl`` and writes a new pair of
plots to ``plots/one_dimensional/derivatives/1d_function_ed_3x4.[pdf|png]`` without altering
plotting.ipynb.
"""

from pathlib import Path
import argparse
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator
import numpy as np


METRICS_DIR = Path(__file__).resolve().parent
DATA_PATH = METRICS_DIR / "data" / "masks" / "1d_function_ed_vld_r5.jsonl"
OUTPUT_STEM = METRICS_DIR / "plots" / "one_dimensional" / "derivatives" / "1d_function_ed_vld_r5_3x4"
FAMILIES = ("QTT-I", "QTT-C", "PRRLU")
MARKERS = {"QTT-I": "o", "QTT-C": "s", "PRRLU": "^"}


def load_records(path: Path) -> list[dict]:
    """Load valid JSONL records and fail clearly when there is nothing to plot."""
    records = []
    with path.open() as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc

    if not records:
        raise ValueError(f"No metric records found in {path}")
    return records


def aggregate(records: list[dict], value: str) -> list[dict]:
    """Return mean and sample standard deviation per curve and scale."""
    groups: dict[tuple[str, str, float], list[float]] = {}
    for record in records:
        if value in record:
            groups.setdefault((record["kind"], record["family"], record["scale"]), []).append(record[value])
    return [
        {"kind": kind, "family": family, "scale": scale,
         "value": float(np.mean(values)),
         "spread": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}
        for (kind, family, scale), values in sorted(groups.items())
    ]


def error_aggregate(records: list[dict]) -> list[dict]:
    """Use reported standard errors as weights, with a safe unweighted fallback."""
    groups: dict[tuple[str, str, float], list[dict]] = {}
    for record in records:
        groups.setdefault((record["kind"], record["family"], record["scale"]), []).append(record)

    rows = []
    for (kind, family, scale), group in sorted(groups.items()):
        values = np.asarray([record["error"] for record in group], dtype=float)
        reported = np.asarray([record["serror"] for record in group], dtype=float)
        valid_weights = np.isfinite(reported) & (reported > 0.0)
        if valid_weights.any():
            weights = 1.0 / reported[valid_weights] ** 2
            mean = np.average(values[valid_weights], weights=weights)
            spread = np.sqrt(1.0 / weights.sum())
        else:
            mean = np.mean(values)
            spread = np.std(values, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
        rows.append({"kind": kind, "family": family, "scale": scale,
                     "value": mean, "spread": spread})
    return rows


def gaussian(x: np.ndarray, center: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - center) / width) ** 2)


def f_h3_numpy(x: np.ndarray) -> np.ndarray:
    """NumPy version of f_h3, used only for the small function insets."""
    chirp = np.sin(2.0 * np.pi * (5.0 * x + 0.5 * (18.0 - 5.0) * x**2))
    base = (
        0.28 * np.sin(16.0 * np.pi * x) * gaussian(x, 0.20, 0.07)
        + 0.24 * np.cos(44.0 * np.pi * x) * gaussian(x, 0.36, 0.05)
        + 0.20 * chirp * gaussian(x, 0.58, 0.12)
        + 0.18 * np.sin(120.0 * np.pi * x) * gaussian(x, 0.73, 0.03)
    )
    background = (
        0.07 * np.sin(2.0 * np.pi * 1.8 * x + 0.2)
        + 0.05 * np.cos(2.0 * np.pi * 3.3 * x + 0.9)
    )

    def right_bump(center: float, width: float, weight: float) -> np.ndarray:
        return weight * np.maximum(x - center, 0.0) ** 3 * gaussian(x, center, width)

    kinks = (
        right_bump(0.22, 0.030, +0.8)
        + right_bump(0.37, 0.025, -0.6)
        + right_bump(0.61, 0.035, +0.7)
        + right_bump(0.82, 0.022, -0.5)
    )
    pads = (
        -0.6 * np.maximum(0.28 - x, 0.0) ** 3 * gaussian(x, 0.28, 0.030)
        + 0.5 * np.maximum(0.42 - x, 0.0) ** 3 * gaussian(x, 0.42, 0.028)
        - 0.5 * np.maximum(0.68 - x, 0.0) ** 3 * gaussian(x, 0.68, 0.030)
        + 0.4 * np.maximum(0.88 - x, 0.0) ** 3 * gaussian(x, 0.88, 0.022)
    )
    return np.tanh((base + background + kinks + pads) / 2.5)


def draw_curves(axis, stats: list[dict], kind: str, color, linestyle_map: dict) -> None:
    for family in FAMILIES:
        curve = sorted(
            (entry for entry in stats if entry["kind"] == kind and entry["family"] == family),
            key=lambda entry: entry["scale"],
        )
        if not curve:
            continue
        axis.errorbar(
            [entry["scale"] for entry in curve],
            [entry["value"] for entry in curve],
            yerr=[entry["spread"] for entry in curve],
            color=color, linestyle=linestyle_map[family], marker=MARKERS[family], markersize=4,
            linewidth=1.8, elinewidth=0.9, capsize=0,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH,
                        help="JSONL metrics input (default: finite-difference/direct-cross results).")
    parser.add_argument("--output", type=Path, default=OUTPUT_STEM,
                        help="Output path stem, without .pdf or .png.")
    parser.add_argument("--prrlu-data", type=Path,
                        help="PRRLU JSONL; compare common repetitions/dimensions and use TTI from --data.")
    parser.add_argument("--error-title", default="RMSE",
                        help="Short title for the error column.")
    parser.add_argument("--error-ylabel", default="RMSE",
                        help="Y-axis label for the error column.")
    args = parser.parse_args()
    data_path = args.data
    output_stem = args.output

    if not data_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {data_path}")

    raw_records = load_records(data_path)
    capped_stops = {'sweep_limit', 'nswp'}
    before = len(raw_records)
    raw_records = [row for row in raw_records
                   if row.get('cross_stop') not in capped_stops]
    if len(raw_records) != before:
        print(f'Excluded {before - len(raw_records)} sweep-capped rows from {data_path}')
    if args.prrlu_data:
        loaded_prrlu = load_records(args.prrlu_data)
        prrlu_records = [row for row in loaded_prrlu
                         if (row['method'] in ('cross', 'd cross', 'dd cross')
                             and row.get('cross_stop') not in capped_stops)]
        excluded = sum(row.get('cross_stop') in capped_stops
                       for row in loaded_prrlu)
        if excluded:
            print(f'Excluded {excluded} sweep-capped rows from {args.prrlu_data}')
        # Pair all three methods at each repetition/dimension; avoid counting
        # the duplicate TTI baselines from the PRRLU experiment twice.
        base_keys = {(row.get('rep'), row['scale'], row['method']) for row in raw_records}
        prrlu_keys = {(row.get('rep'), row['scale'], row['method']) for row in prrlu_records}
        tti_to_cross = {'TTI': 'cross', 'd TTI': 'd cross', 'd TTTI': 'd cross',
                        'dd TTI': 'dd cross', 'dd TTTI': 'dd cross'}
        raw_records = [row for row in raw_records if (
            row.get('rep'), row['scale'], tti_to_cross.get(row['method'], row['method']))
            in prrlu_keys]
        raw_records += [dict(row, plot_family='PRRLU') for row in prrlu_records
                        if (row.get('rep'), row['scale'], row['method']) in base_keys]
        print(f'Paired preview: {len(raw_records)} records, dimensions '
              f'{sorted({row["scale"] for row in raw_records})}')
    required = {"method", "scale", "error", "serror", "time", "rmax", "erank"}
    missing = required - set().union(*(record.keys() for record in raw_records))
    if missing:
        raise ValueError(f"Missing metric columns: {sorted(missing)}")

    name_map = {
        "cross": ("f", "QTT-C"), "TTI": ("f", "QTT-I"),
        "d cross": ("d1", "QTT-C"), "d TTI": ("d1", "QTT-I"),
        "d TTTI": ("d1", "QTT-I"),
        "dd cross": ("d2", "QTT-C"), "dd TTI": ("d2", "QTT-I"),
        "dd TTTI": ("d2", "QTT-I"),
    }
    records = []
    numeric_columns = required - {"method"}
    for raw_record in raw_records:
        mapped = name_map.get(raw_record["method"])
        if mapped is None:
            continue
        try:
            record = {key: float(raw_record[key]) for key in numeric_columns}
        except (KeyError, TypeError, ValueError):
            continue
        if not all(np.isfinite(record[key]) for key in numeric_columns):
            continue
        record["kind"], record["family"] = mapped
        record["family"] = raw_record.get('plot_family', record["family"])
        record['accuracy_met'] = raw_record.get('accuracy_met', True)
        record['accuracy_budget'] = raw_record.get('accuracy_budget')
        records.append(record)
    if not records:
        raise ValueError("No recognized f, d, or dd metric rows are available to plot")

    error_stats = error_aggregate(records)
    time_stats = aggregate(records, "time")
    rank_stats = aggregate(records, "rmax")
    compression_stats = aggregate(records, "erank")

    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
        "font.family": "serif", "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.unicode_minus": False, "font.size": 18,
        "axes.labelsize": 26, "axes.titlesize": 32, "legend.fontsize": 26,
        "xtick.labelsize": 24, "ytick.labelsize": 24, "lines.linewidth": 2.0,
        "axes.grid": False,
    })
    colors = {"f": "#1f77b4", "d1": "#ff7f0e", "d2": "#2ca02c"}
    line_styles = {"QTT-I": "-", "QTT-C": "--", "PRRLU": "-."}
    rows = [("f", r"$f$"), ("d1", r"$\partial_x f$"), ("d2", r"$\partial_x^2 f$")]

    x = np.linspace(0.0, 1.0, 100_000, endpoint=False)
    y = f_h3_numpy(x)
    dy = np.gradient(y, x, edge_order=2)
    ddy = np.gradient(dy, x, edge_order=2)
    inset_values = {"f": y, "d1": dy, "d2": ddy}

    even_scales = sorted({int(record["scale"]) for record in records if int(record["scale"]) % 2 == 0})
    if not even_scales:
        even_scales = sorted({int(record["scale"]) for record in records})

    figure, axes = plt.subplots(
        3, 4, figsize=(24.0, 13.0), sharex="col",
        gridspec_kw={"width_ratios": [1.08, 1.0, 1.0, 1.08]},
    )
    figure.subplots_adjust(
        left=0.055, right=0.985, bottom=0.09, top=0.84,
        wspace=0.46, hspace=0.14,
    )
    titles = [r"\textbf{a.} Function",
              rf"\textbf{{b.}} {args.error_title}",
              r"\textbf{c.} Time (s)", r"\textbf{d.} Max rank \& Comp."]
    for axis, title in zip(axes[0], titles):
        axis.set_title(title, pad=10)

    for row, (kind, label) in enumerate(rows):
        color = colors[kind]
        function_axis, error_axis, time_axis, rank_axis = axes[row]
        function_axis.plot(x, inset_values[kind], color=color, linewidth=1.8)
        function_axis.set_xlim(0.0, 1.0)
        function_axis.text(0.96, 0.08, label, transform=function_axis.transAxes,
                           ha="right", va="bottom", fontsize=24)
        draw_curves(error_axis, error_stats, kind, color, line_styles)
        draw_curves(time_axis, time_stats, kind, color, line_styles)
        draw_curves(rank_axis, rank_stats, kind, color, line_styles)
        if args.prrlu_data:
            budgets = {record['accuracy_budget'] for record in records
                       if record['kind'] == kind and record['accuracy_budget'] is not None}
            if len(budgets) != 1:
                raise ValueError(f'Expected one shared accuracy budget for {kind}: {budgets}')
            budget = budgets.pop()
            error_axis.axhline(budget, color='0.45', linestyle=':', linewidth=1.2)
            error_axis.text(0.02, 0.96, rf'Budget: $10^{{{np.log10(budget):.0f}}}$',
                            transform=error_axis.transAxes, va='top', fontsize=15)
            failed = {(record['family'], record['scale']) for record in records
                      if record['kind'] == kind and not record['accuracy_met']}
            for entry in error_stats:
                if entry['kind'] == kind and (entry['family'], entry['scale']) in failed:
                    error_axis.plot(entry['scale'], entry['value'], 'x', color='crimson',
                                    markersize=9, markeredgewidth=1.7)

        for axis, y_label, log_scale in (
            (error_axis, args.error_ylabel, True), (time_axis, "Time (s)", True),
            (rank_axis, r"$r_{\max}$", False),
        ):
            axis.set_ylabel(y_label)
            axis.set_xticks(even_scales)
            if log_scale:
                axis.set_yscale("log")
                axis.yaxis.set_major_formatter(LogFormatterMathtext())

        compression = [entry for entry in compression_stats if entry["kind"] == kind]
        if compression:
            compression_inset = rank_axis.inset_axes([0.12, 0.30, 0.62, 0.58])
            for family in FAMILIES:
                curve = sorted(
                    (entry for entry in compression if entry["family"] == family),
                    key=lambda entry: entry["scale"],
                )
                if not curve:
                    continue
                compression_inset.errorbar(
                    [entry["scale"] for entry in curve],
                    [100.0 * entry["value"] for entry in curve],
                    yerr=[100.0 * entry["spread"] for entry in curve], color=color,
                    linestyle=line_styles[family], marker=MARKERS[family], markersize=2.5,
                    linewidth=1.0, elinewidth=0.7,
                )
            compression_inset.set_yscale("log")
            compression_inset.yaxis.set_major_formatter(LogFormatterMathtext())
            compression_inset.tick_params(labelsize=10, width=1, length=2)
            compression_inset.text(0.08, 0.06, r"Compression (\%)",
                                   transform=compression_inset.transAxes,
                                   fontsize=18, ha="left", va="bottom")

    axes[-1, 0].set_xlabel(r"$x$")
    for axis in axes[-1, 1:]:
        axis.set_xlabel(r"$M$")

    type_handles = [
        Line2D([0], [0], color=colors["f"], marker="o", markersize=16, linestyle="None", label=r"$f$"),
        Line2D([0], [0], color=colors["d1"], marker="o", markersize=16, linestyle="None", label=r"$\partial_x f$"),
        Line2D([0], [0], color=colors["d2"], marker="o", markersize=16, linestyle="None", label=r"$\partial_x^2 f$"),
    ]
    family_handles = [
        Line2D([0], [0], color="black", linewidth=3.2, linestyle="-", label="QTT-I"),
        Line2D([0], [0], color="black", linewidth=3.2, linestyle="--", label="QTT-C"),
    ]
    if args.prrlu_data:
        family_handles = [
            Line2D([0], [0], color='black', linewidth=2.5,
                   linestyle=line_styles[family], marker=MARKERS[family],
                   label=label)
            for family, label in (
                ('QTT-I', 'TTI'), ('QTT-C', 'TT-cross (Teneva)'),
                ('PRRLU', 'TT-cross (PRRLU)'))
        ]
        family_handles.append(Line2D(
            [0], [0], color='crimson', marker='x', linestyle='None',
            label='Budget missed'))
    handles = type_handles + family_handles
    figure.legend(handles=handles, ncol=len(handles), loc="upper center", frameon=False,
                  bbox_to_anchor=(0.52, 0.975), handlelength=2.7, columnspacing=1.35)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    figure.savefig(output_stem.with_suffix(".png"), dpi=220, bbox_inches="tight", facecolor="white")
    print(f"Saved {output_stem.with_suffix('.pdf')} and {output_stem.with_suffix('.png')}")


if __name__ == "__main__":
    main()
