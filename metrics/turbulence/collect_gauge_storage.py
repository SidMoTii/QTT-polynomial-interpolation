"""Collect validated fixed-rank storage results for a turbulence campaign."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ENCODINGS = {'interleaved': ('QTT-I', 'tab:blue'), 'tucker': ('QTT-T', 'tab:green')}
COMPONENTS = ('x', 'y', 'z')
PACKING_FORMAT = 'fixed-rank identity pivot blocks'
MAX_RELATIVE_ERROR = 1e-9


def component_rows(path, encoding, level, seed, tolerance):
    data = json.loads(path.read_text(encoding='utf-8'))
    grid_size = 2**level
    dense = grid_size**3
    expected = dict(encoding=encoding, seed=seed, scales=level, levels=level,
                    grid_size=grid_size, interpolation='labeled',
                    rounding_tolerance=tolerance, interpolation_tolerance=0.0,
                    earlier_rounding_tolerance=None, octave_variance_normalized=False,
                    manuscript_octaves=False, grouped_octaves=False)
    if encoding == 'interleaved':
        expected.update(nrank=10, rrank=None, coarse_rank_cap=5)
    else:
        expected.update(nrank=20, rrank=250, coarse_rank_cap=None)
    if any(key not in data or data[key] != value for key, value in expected.items()):
        raise ValueError(f'{path} has unexpected rank-sweep settings')

    storage = data['packed_storage']
    sample_count = storage['sample_count']
    sample_seed = storage['sample_seed']
    raw_sizes = data['after']['parameters']
    raw_fractions = data['after']['compression']
    packed_components = storage['components']
    if (storage['format'] != PACKING_FORMAT or type(sample_count) is not int or sample_count < 1
            or type(sample_seed) is not int or sample_seed < 0
            or any(len(items) != len(COMPONENTS) for items in
                   (raw_sizes, raw_fractions, packed_components))):
        raise ValueError(f'{path} has invalid packed-storage metadata')

    rows = []
    for axis, raw_size, fraction, packed in zip(COMPONENTS, raw_sizes, raw_fractions, packed_components):
        raw = packed['dense_float_entries']
        size = packed['packed_float_entries']
        pivots = packed['pivot_index_count']
        relative_error = packed['relative_sample_error']
        max_error = packed['max_absolute_sample_error']
        if (any(type(value) is not int for value in (raw, size, pivots, raw_size))
                or not 0 < size <= raw == raw_size or not 0 <= pivots <= raw - size
                or (raw > size) != (pivots > 0)
                or not math.isclose(fraction, raw / dense, rel_tol=1e-12)):
            raise ValueError(f'{path} has inconsistent storage counts for component {axis}')
        if (not math.isfinite(relative_error) or not 0.0 <= relative_error <= MAX_RELATIVE_ERROR
                or not math.isfinite(max_error) or max_error < 0.0):
            raise ValueError(f'{path} failed sampled unpacking validation for component {axis}')
        rows.append(dict(M=level, encoding=encoding, seed=seed, component=axis,
                         dense_grid_entries=dense, raw_float_entries=raw,
                         packed_float_entries=size, saved_float_entries=raw-size,
                         pivot_index_count=pivots, raw_percent_dense=100 * raw / dense,
                         packed_percent_dense=100 * size / dense,
                         reduction_percent_raw=100 * (raw - size) / raw,
                         sample_count=sample_count, sample_seed=sample_seed,
                         relative_sample_error=relative_error, max_absolute_sample_error=max_error))
    return rows


def summarize(level, encoding, runs, tolerance):
    values = []
    fields = ('raw_float_entries', 'packed_float_entries', 'saved_float_entries', 'pivot_index_count')
    for components in runs:
        totals = {key: sum(row[key] for row in components) for key in fields}
        dense = sum(row['dense_grid_entries'] for row in components)
        totals.update(raw_percent_dense=100 * totals['raw_float_entries'] / dense,
                      packed_percent_dense=100 * totals['packed_float_entries'] / dense,
                      reduction_percent_raw=100 * totals['saved_float_entries'] / totals['raw_float_entries'])
        values.append(totals)
    summary = dict(M=level, encoding=encoding, seeds=len(runs), components_per_seed=len(COMPONENTS),
                   rounding_tolerance=tolerance, packing_format=PACKING_FORMAT,
                   dense_grid_entries_per_seed=len(COMPONENTS) * (2**level)**3,
                   max_relative_sample_error=max(row['relative_sample_error'] for run in runs for row in run),
                   max_absolute_sample_error=max(row['max_absolute_sample_error'] for run in runs for row in run))
    for key in values[0]:
        series = [run[key] for run in values]
        summary[f'{key}_mean'] = statistics.mean(series)
        summary[f'{key}_sd'] = statistics.stdev(series) if len(series) > 1 else 0.0
    return summary


def collect(campaign, levels, seeds, tolerance, *, exact_seeds):
    rows = []
    summary = []
    for level in levels:
        directory = campaign / 'ranks' / f'M{level}'
        for encoding in ENCODINGS:
            filenames = {f'{encoding}-{seed}.json' for seed in seeds}
            present = {path.name for path in directory.glob(f'{encoding}-*.json')}
            missing = filenames - present
            unexpected = (present - filenames) if exact_seeds else set()
            if missing or unexpected:
                raise ValueError(f'{directory} {encoding}: missing {sorted(missing)}, '
                                 f'unexpected {sorted(unexpected)}')
            runs = [component_rows(directory / f'{encoding}-{seed}.json', encoding,
                                   level, seed, tolerance) for seed in seeds]
            rows.extend(row for run in runs for row in run)
            summary.append(summarize(level, encoding, runs, tolerance))
    if len({(row['sample_count'], row['sample_seed']) for row in rows}) != 1:
        raise ValueError('Packing sample count and sample seed must agree across the campaign')
    return rows, summary


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def plot(directory, summary):
    figure, axis = plt.subplots(figsize=(7.2, 4.3), layout='constrained')
    for encoding, (label, color) in ENCODINGS.items():
        rows = [row for row in summary if row['encoding'] == encoding]
        levels = [row['M'] for row in rows]
        for key, style, caption in (('raw', 'o--', 'raw'), ('packed', 's-', 'packed')):
            mean = np.array([row[f'{key}_percent_dense_mean'] for row in rows])
            sd = np.array([row[f'{key}_percent_dense_sd'] for row in rows])
            axis.plot(levels, mean, style, color=color, label=f'{label} {caption}')
            axis.fill_between(levels, np.maximum(mean - sd, .01 * mean), mean + sd,
                              color=color, alpha=.15, linewidth=0)
    axis.axhline(100, color='0.5', linewidth=1, linestyle=':')
    axis.set(xlabel=r'Number of scales $M$', ylabel='Float entries (% of dense grid)',
             xticks=levels, yscale='log')
    axis.legend(frameon=False, ncol=2)
    figure.supxlabel('Means and one standard deviation across seeds. Pivot indices are reported separately.',
                     fontsize=8)
    figure.savefig(directory / 'gauge_storage.pdf', metadata={'CreationDate': None, 'ModDate': None})
    figure.savefig(directory / 'gauge_storage.png', dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path, help='campaign directory containing ranks/M*')
    parser.add_argument('--levels', type=int, nargs='+', default=range(5, 13), help='defaults to 5 through 12')
    parser.add_argument('--seeds', type=int, nargs='+', help='optional subset of seeds (default: exactly 0 to 19)')
    parser.add_argument('--tolerance', type=float, default=1e-8, help='final velocity rounding tolerance')
    parser.add_argument('--output', type=Path, help='output directory (default: campaign)')
    args = parser.parse_args()
    seeds = args.seeds if args.seeds is not None else range(20)
    if (min(args.levels) < 3 or min(seeds) < 0 or len(set(args.levels)) != len(args.levels)
            or len(set(seeds)) != len(seeds) or not math.isfinite(args.tolerance) or args.tolerance <= 0):
        parser.error('Use distinct levels >= 3, distinct nonnegative seeds, and a positive finite tolerance.')
    try:
        rows, summary = collect(args.campaign, sorted(args.levels), sorted(seeds), args.tolerance,
                                exact_seeds=args.seeds is None)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    destination = args.output or args.campaign
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination, prefix='.gauge-storage-') as temporary:
        staged = Path(temporary)
        write_csv(staged / 'gauge_storage_components.csv', rows)
        write_csv(staged / 'gauge_storage_summary.csv', summary)
        plot(staged, summary)
        for path in sorted(staged.iterdir()):
            path.replace(destination / path.name)
    print(f'Wrote {len(rows)} component records and {len(summary)} summary rows to {destination}')


if __name__ == '__main__':
    main()
