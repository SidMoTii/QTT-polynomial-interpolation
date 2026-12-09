"""Collect a complete matched-tolerance sweep and render its diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


ENCODINGS = (('interleaved', 'QTT-I', 'tab:blue'), ('tucker', 'QTT-T', 'tab:green'))


def collect(directory, mode, tolerance, *, last_scale=12, suffix='', seed_selection=None):
    raw = []
    summaries = []
    for m in range(5, last_scale + 1):
        for encoding, _, _ in ENCODINGS:
            runs = []
            seeds = (seed_selection or {}).get(f'{mode}/M{m}/{encoding}', list(range(20)))
            if len(seeds) != 20 or len(set(seeds)) != 20:
                raise ValueError('Each selected ensemble must contain 20 distinct seeds')
            for seed in seeds:
                path = directory / mode / f'M{m}' / f'{encoding}-{seed}.json'
                data = json.loads(path.read_text())
                expected = dict(encoding=encoding, seed=seed, levels=m,
                                scales=m if mode == 'ranks' else m + 3,
                                rounding_tolerance=tolerance, interpolation_tolerance=0.,
                                earlier_rounding_tolerance=None)
                if encoding == 'interleaved':
                    expected.update(coarse_rank_cap=5, octave_variance_normalized=False)
                if mode == 'divergence':
                    expected.update(sample_count=None if m < 7 else 1000000, samples_per_finest_cell=16)
                if any(data[key] != value for key, value in expected.items()):
                    raise ValueError(f'Unexpected sweep settings in {path}')
                if mode == 'ranks':
                    values = dict(max_rank=max(data['after']['max_ranks']),
                                  storage_percent=100 * np.mean(data['after']['compression']))
                else:
                    values = {stage: data[f'divergence_mean_abs_{stage}'] for stage in ('before', 'after')}
                runs.append(values)
                raw.append(dict(M=m, encoding=encoding, seed=seed, **values))
            row = dict(M=m, encoding=encoding, seeds=len(runs))
            for key in runs[0]:
                values = [run[key] for run in runs]
                row.update({f'{key}_mean': np.mean(values), f'{key}_sd': np.std(values, ddof=1)})
            summaries.append(row)
    for label, rows in (('per_seed', raw), ('summary', summaries)):
        with (directory / f'{mode}_{label}{suffix}.csv').open('w', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return summaries


def plot(directory, tolerance, rank_rows, divergence_rows, *, suffix='', selection_note=''):
    fig, (rank_ax, div_ax) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    storage_ax = rank_ax.twinx()

    def series(rows, field):
        return np.array([row[field] for row in rows])

    def band(ax, rows, key, style, color, label=None):
        m = series(rows, 'M')
        mean = series(rows, f'{key}_mean')
        sd = series(rows, f'{key}_sd')
        ax.plot(m, mean, style, color=color, ms=4, label=label)
        ax.fill_between(m, np.maximum(mean - sd, mean * 0.01), mean + sd, color=color, alpha=.16)

    for encoding, label, color in ENCODINGS:
        structural = [row for row in rank_rows if row['encoding'] == encoding]
        div = [row for row in divergence_rows if row['encoding'] == encoding]
        rank_ax.errorbar(series(structural, 'M'), series(structural, 'max_rank_mean'),
                         yerr=series(structural, 'max_rank_sd'), fmt='o--', ms=4,
                         color=color, label=label)
        band(storage_ax, structural, 'storage_percent', 's-', color)
        band(div_ax, div, 'before', 'o--', color, f'{label} before')
        band(div_ax, div, 'after', 'o-', color, f'{label} after')
    rank_ax.set(xlabel=r'$M$', ylabel='Maximum bond rank', xticks=[6, 8, 10, 12])
    rank_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    storage_ax.set(yscale='log', ylabel='Stored parameters / grid entries (%)')
    div_ax.set(xlabel=r'$M$', ylabel='Mean absolute divergence', yscale='log', xticks=[6, 8, 10, 12])
    rank_ax.legend(frameon=False, fontsize=8)
    div_ax.legend(frameon=False, fontsize=8)
    exponent = int(np.log10(tolerance))
    fig.suptitle(rf'Final rounding tolerance $10^{{{exponent}}}$')
    footer = 'Means over 20 realizations. Bands and error bars show one standard deviation.'
    if selection_note:
        footer += '\n' + selection_note
    fig.supxlabel(footer, fontsize=9)
    for ext in ('png', 'pdf'):
        fig.savefig(directory / f'rounding_diagnostics{suffix}.{ext}', dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('tolerance', type=float)
    parser.add_argument('--last-scale', type=int, choices=range(5, 13), default=12)
    parser.add_argument('--seed-selection', type=Path,
                        help='explicit seed selection manifest; original files remain untouched')
    parser.add_argument('--suffix', default='', help='distinct output suffix for a selected sample')
    args = parser.parse_args()
    selection = json.loads(args.seed_selection.read_text()) if args.seed_selection else None
    if selection and not args.suffix:
        parser.error('--seed-selection requires a distinct --suffix')
    kwargs = dict(last_scale=args.last_scale, suffix=args.suffix,
                  seed_selection=selection['selected_seeds'] if selection else None)
    ranks = collect(args.directory, 'ranks', args.tolerance, **kwargs)
    divergence = collect(args.directory, 'divergence', args.tolerance, **kwargs)
    note = selection['plot_note'] if selection else ''
    plot(args.directory, args.tolerance, ranks, divergence,
         suffix=args.suffix, selection_note=note)
    if selection:
        receipt = dict(selection, last_scale=args.last_scale,
                       source_manifest=str(args.seed_selection.resolve()))
        (args.directory / f'seed_selection_applied{args.suffix}.json').write_text(
            json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
