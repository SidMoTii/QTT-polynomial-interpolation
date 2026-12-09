"""Compare on-demand autodiff and Richardson derivative fits for Figure 4."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, PercentFormatter, StrMethodFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIG4 = ROOT / 'metrics/prrlu_kbaseline_hard_v4_uniform_pass20_M24_local_v1.json'
METHODS = ('d cross', 'dd cross')
ORACLES = {
    'richardson': ('Richardson', '#A94315', 's'),
    'autodiff': ('On-demand autodiff', '#006C9A', 'o'),
}
PROTOCOL_FIELDS = (
    'run_group', 'cross_backend', 'budget_profile', 'accuracy_budget',
    'cross_initial_seed', 'validation_size', 'validation_target_policy',
    'sweep_cap', 'worsening_patience', 'worsening_rtol', 'worsening_min_sweeps',
    'core_dtype', 'returned_iterate',
)


def read_rows(path):
    with path.open() as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
        for line in stream:
            if line.strip():
                yield json.loads(line)


def record_key(row):
    return row['method'], row['scale'], row['rep']


def check_row(row):
    if (row['error_metric'] != 'uniform_full_rmse'
            or row['error_points'] != 2**row['scale']):
        raise ValueError(f'Expected full uniform grid scoring at {record_key(row)}')
    if not all(np.isfinite(row[field]) and row[field] >= 0 for field in ('error', 'time')):
        raise ValueError(f'Invalid RMSE or fit time at {record_key(row)}')


def load_pairs(config, directory, levels, reps):
    sources = {ROOT / config['method_sources'][method]['file'] for method in METHODS}
    reference = {}
    for path in sources:
        if hashlib.sha256(path.read_bytes()).hexdigest() != config['cached_derivative_source_sha256']:
            raise ValueError(f'Figure 4 derivative checkpoint has changed: {path}')
        for row in read_rows(path):
            method, level, rep = key = record_key(row)
            if method not in METHODS or level not in levels or not 1 <= rep <= reps:
                continue
            if (row.get('cross_derivative_oracle', 'richardson') != 'richardson'
                    or row['experiment_family'] != config['method_sources'][method]['experiment_family']
                    or row['accuracy_budget'] != config['budgets'][METHODS.index(method) + 1]
                    or key in reference):
                raise ValueError(f'Unexpected Figure 4 checkpoint {key}')
            check_row(row)
            reference[key] = row
    if len(reference) != len(METHODS) * len(levels) * reps:
        raise ValueError('The selected Richardson checkpoint rows are incomplete')

    autodiff = {}
    for path in sorted(directory.rglob('*.jsonl')):
        for row in read_rows(path):
            method, level, rep = key = record_key(row)
            if method not in METHODS or level not in levels or not 1 <= rep <= reps:
                continue
            if row.get('cross_derivative_oracle') != 'autodiff' or key in autodiff:
                raise ValueError(f'Expected one autodiff result for {key}, found {path}')
            check_row(row)
            mismatches = [field for field in PROTOCOL_FIELDS if row[field] != reference[key][field]]
            if mismatches:
                raise ValueError(f'Different benchmark protocol for {key}: {mismatches}')
            autodiff[key] = row
    return {key: (reference[key], row) for key, row in autodiff.items()}


def summarize_group(matched, budget):
    jointly_passing = [pair for pair in matched if all(row['error'] <= budget for row in pair)]
    result = {'paired_repetitions': len(matched), 'jointly_passing': len(jointly_passing)}
    for index, oracle in enumerate(ORACLES):
        rows = [pair[index] for pair in matched]
        result[oracle] = {
            'pass_count': sum(row['error'] <= budget for row in rows),
            'mean_rmse': float(np.mean([row['error'] for row in rows])) if rows else None,
            'mean_fit_s': float(np.mean([row['time'] for row in rows])) if rows else None,
            'median_fit_s': float(np.median([row['time'] for row in rows])) if rows else None,
            'mean_jointly_passing_fit_s': (
                float(np.mean([pair[index]['time'] for pair in jointly_passing]))
                if jointly_passing else None),
        }
    return result


def summarize(pairs, levels, reps, config):
    result = {
        'expected_pairs': len(METHODS) * len(levels) * reps,
        'completed_pairs': len(pairs),
        'repetitions_per_level': reps,
        'target_levels': levels,
        'timing_definition': 'Fit time includes oracle queries and excludes full-grid scoring.',
        'per_derivative': {},
    }
    for order, method in enumerate(METHODS, 1):
        budget = config['budgets'][order]
        result['per_derivative'][method] = {
            'budget': budget,
            'overall': summarize_group([pair for key, pair in pairs.items() if key[0] == method], budget),
            'by_level': [{'M': level, **summarize_group(
                [pair for key, pair in pairs.items() if key[:2] == (method, level)], budget)}
                for level in levels],
        }
    return result


def plot(result, output):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.labelcolor': '#303A44',
                         'xtick.color': '#46525E', 'ytick.color': '#46525E',
                         'axes.titlecolor': '#202A34', 'figure.facecolor': 'white'})
    figure, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True)
    figure.subplots_adjust(left=.113, right=.99, top=.785, bottom=.151, wspace=.31, hspace=.31)
    for axis, title in zip(axes[0], ('Full-grid RMSE', 'Fit time (s)', 'Pass rate')):
        axis.set_title(title, pad=10)
    count = result['completed_pairs']
    expected = result['expected_pairs']
    title = 'TT-Cross derivative fits with matched seeds'
    if count != expected:
        title += f' · {count}/{expected} pairs complete'
    figure.suptitle(title, fontsize=18, y=.97, color='#202A34')
    handles = [Line2D([], [], color=color, marker=marker, label=label, lw=1.8)
               for label, color, marker in ORACLES.values()]
    handles.append(Line2D([], [], color='#79838A', linestyle=':', label='RMSE budget', lw=1.5))
    figure.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .9),
                  ncol=3, frameon=False)

    for row, (method, label) in enumerate(zip(METHODS, (r"$f'$", r"$f''$"))):
        rmse_ax, time_ax, pass_ax = axes[row]
        derivative = result['per_derivative'][method]
        levels = result['target_levels']
        series = derivative['by_level']
        for oracle, (_, color, marker) in ORACLES.items():
            def values(field):
                return np.asarray([entry[oracle][field] for entry in series], dtype=float)

            styles = {'color': color, 'marker': marker, 'ms': 4, 'lw': 1.7, 'zorder': 3}
            rmse_ax.plot(levels, values('mean_rmse'), **styles)
            time_ax.plot(levels, values('median_fit_s'), **styles)
            time_ax.plot(levels, values('mean_fit_s'),
                         color=color, ls='--', lw=1.25, zorder=4)
            pass_ax.plot(levels, [entry[oracle]['pass_count'] / entry['paired_repetitions']
                                 if entry['paired_repetitions'] else np.nan for entry in series],
                         **styles)
        rmse_ax.axhline(derivative['budget'], color='#79838A', linestyle=':', lw=1.5)
        rmse_ax.set_yscale('log')
        position = rmse_ax.get_position()
        figure.text(.026, (position.y0 + position.y1) / 2, label,
                    fontsize=16, color='#303A44', va='center', ha='center', rotation=90)
        time_ax.set_yscale('log')
        time_ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
        time_ax.yaxis.set_minor_formatter(NullFormatter())
        time_ax.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
        pass_ax.set_ylim(-.025, 1.055)
        pass_ax.set_yticks([0, .25, .5, .75, 1])
        pass_ax.yaxis.set_major_formatter(PercentFormatter(1))
        for axis in axes[row]:
            axis.grid(axis='y', color='#DFE5E9', lw=.6)
            axis.set_xticks(levels)
            axis.set_axisbelow(True)
    for axis in axes[-1]:
        axis.set_xlabel(r'Grid level $M$')
    figure.text(.113, .05, 'RMSE shows means over matched starts. Fit time shows the median (solid) and mean (dashed).\n'
                'Fit time covers TT-Cross and its derivative queries.',
                fontsize=9, color='#46525E', va='center')
    for extension in ('.pdf', '.png'):
        figure.savefig(output.with_suffix(extension), dpi=190)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--autodiff-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path, help='Output stem for PNG, PDF and JSON')
    parser.add_argument('--reference-manifest', type=Path, default=FIG4)
    parser.add_argument('--levels', nargs='+', type=int)
    parser.add_argument('--reps', type=int)
    parser.add_argument('--allow-partial', action='store_true', help='Render a labeled preview')
    args = parser.parse_args()
    config = json.loads(args.reference_manifest.read_text())
    levels = sorted(set(args.levels or config['target_levels']))
    reps = config['repetitions'] if args.reps is None else args.reps
    if not set(levels).issubset(config['target_levels']) or not 1 <= reps <= config['repetitions']:
        parser.error('Levels and repetitions must be a subset of the cached Figure 4 benchmark')
    pairs = load_pairs(config, args.autodiff_dir, levels, reps)
    result = summarize(pairs, levels, reps, config)
    count, expected = result['completed_pairs'], result['expected_pairs']
    if not count or (count != expected and not args.allow_partial):
        raise SystemExit(f'Autodiff benchmark incomplete ({count}/{expected} matched fits)')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot(result, args.output)
    args.output.with_suffix('.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(f'{count}/{expected} paired fits · {args.output.with_suffix(".png")}')


if __name__ == '__main__':
    main()
