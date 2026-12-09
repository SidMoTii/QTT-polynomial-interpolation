"""Collect per-snapshot turbulence diagnostics and matched legacy comparisons."""

import argparse
import csv
import json
from pathlib import Path
import statistics


ENCODINGS = ('interleaved', 'tucker')
DIVERGENCE = tuple(
    f'divergence_{measure}_{stage}'
    for measure in ('rms', 'relative')
    for stage in ('before', 'after', 'change')
)


def write_csv(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(directory, seeds, legacy_seeds, *, sampled=False):
    sampling_settings = ('levels', 'grid_size', 'sample_count', 'sample_derivative',
                         'samples_per_finest_cell')
    statistical_fields = DIVERGENCE + (
        'max_rank_before', 'max_rank_after',
        'mean_compression_before', 'mean_compression_after',
    )
    if not sampled:
        statistical_fields += ('velocity_relative_change',)
    runs = []
    summary = []
    comparison = []
    for encoding in ENCODINGS:
        paired = []
        for seed in range(seeds):
            path = directory / f'{encoding}-{seed}.json'
            data = json.loads(path.read_text())
            row = {
                'encoding': encoding,
                'seed': seed,
                'scales': data['scales'],
                'rounding_tolerance': data['rounding_tolerance'],
                **{key: data[key] for key in DIVERGENCE},
                'max_rank_before': max(data['before']['max_ranks']),
                'max_rank_after': max(data['after']['max_ranks']),
                'mean_compression_before': statistics.mean(data['before']['compression']),
                'mean_compression_after': statistics.mean(data['after']['compression']),
                'cascade_seconds': data['cascade_seconds'],
            }
            if (data['encoding'], data['seed']) != (encoding, seed):
                raise ValueError(f'{path.name} does not contain the expected encoding and seed')
            if sampled:
                row.update({key: data[key] for key in sampling_settings})
                row['sample_seed'] = data['sample_seed']
                row.update({f'{key}_mc_se': data[f'{key}_mc_se'] for key in DIVERGENCE})
            else:
                row['velocity_relative_change'] = data['velocity_relative_change']
            paired.append(row)
            if seed < legacy_seeds:
                old = json.loads((directory / 'legacy' / path.name).read_text())
                settings = ('encoding', 'scales', 'seed', 'rounding_tolerance', 'nrank', 'rrank')
                if any(data[key] != old[key] for key in settings):
                    raise ValueError(f'{path.name} has unmatched legacy settings')
                comparison.append({
                    'encoding': encoding,
                    'seed': seed,
                    'legacy_max_rank': max(old['after']['max_ranks']),
                    'labeled_max_rank': row['max_rank_after'],
                    'legacy_mean_compression': statistics.mean(old['after']['compression']),
                    'labeled_mean_compression': row['mean_compression_after'],
                    'legacy_cascade_seconds': old['cascade_seconds'],
                    'labeled_cascade_seconds': row['cascade_seconds'],
                })
        runs.extend(paired)
        row = {
            'encoding': encoding,
            'scales': paired[0]['scales'],
            'seeds': len(paired),
            'rounding_tolerance': paired[0]['rounding_tolerance'],
        }
        settings = ('scales', 'rounding_tolerance')
        if sampled:
            row.update({key: paired[0][key] for key in sampling_settings})
            settings += sampling_settings
        if any(run[key] != row[key] for run in paired for key in settings):
            raise ValueError(f'{encoding} seed files have inconsistent settings')
        for key in statistical_fields:
            values = [run[key] for run in paired]
            row[f'{key}_mean'] = statistics.mean(values)
            row[f'{key}_sd'] = statistics.stdev(values) if len(values) > 1 else 0.
        summary.append(row)

    write_csv(directory / 'per_seed.csv', runs)
    write_csv(directory / 'summary.csv', summary)
    if comparison:
        write_csv(directory / 'legacy_comparison.csv', comparison)
    return runs, summary


def summarize_sweep(directory, levels, seeds, mode):
    shift, derivative = {
        'centered': (0, 'periodic_centered4'),
        'cell_cubic': (3, 'cell_cubic'),
    }[mode]
    runs_by_m = []
    summary_by_m = []
    for m in sorted(levels):
        grid_size = 2 ** (m + shift)
        scale_dir = directory / f'{mode}_{grid_size}'
        runs, summary = summarize(scale_dir, seeds, 0, sampled=True)
        for row in summary:
            if (row['levels'], row['grid_size'], row['sample_derivative']) != (
                    m, grid_size, derivative):
                raise ValueError(f'{scale_dir} has unexpected sampling settings for M={m}')
        runs_by_m.extend({'M': m, **row} for row in runs)
        summary_by_m.extend({'M': m, **row} for row in summary)
    write_csv(directory / f'{mode}_per_seed_by_M.csv', runs_by_m)
    write_csv(directory / f'{mode}_summary_by_M.csv', summary_by_m)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--sampled', action='store_true', help='collect sampled divergence runs')
    parser.add_argument('--sweep', choices=('centered', 'cell_cubic'),
                        help='collect sampled results across cascade scales')
    parser.add_argument('--levels', nargs='+', type=int, default=range(5, 13),
                        help='cascade scales for the sweep')
    parser.add_argument('--legacy-seeds', type=int, help='number of matched legacy seeds')
    args = parser.parse_args()
    if args.sweep:
        if (args.seeds < 1 or args.legacy_seeds not in (None, 0)
                or min(args.levels) < 3 or len(set(args.levels)) != len(args.levels)):
            parser.error('choose positive seeds and distinct cascade scales of at least three')
        summarize_sweep(args.directory, args.levels, args.seeds, args.sweep)
    else:
        legacy_seeds = args.legacy_seeds
        if legacy_seeds is None:
            legacy_seeds = 0 if args.sampled else 5
        if args.seeds < 1 or not 0 <= legacy_seeds <= args.seeds:
            parser.error('choose a positive seed count and a legacy count between zero and that count')
        summarize(args.directory, args.seeds, legacy_seeds, sampled=args.sampled)
