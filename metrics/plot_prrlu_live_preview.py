"""Plot a partial preview from completed prrLU pass-collection levels."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


METHODS = (
    ('f', r'$f$'),
    ('d', r"$f'$"),
    ('dd', r"$f''$"),
)


def accepted_rows(root, name, level):
    directory = root/name/f'M{level}'/'attempts'
    if not directory.exists():
        return []
    rows = [json.loads(path.read_text()) for path in sorted(directory.glob('attempt*.json'))]
    return [row for row in rows if row.get('meets_target')]


def mean_sem(values):
    values = np.asarray(values, dtype=float)
    sem = values.std(ddof=1)/np.sqrt(len(values)) if len(values) > 1 else 0.
    return values.mean(), sem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--target-passes', type=int, default=20)
    args = parser.parse_args()

    levels = []
    for level in range(19, 29):
        if all(len(accepted_rows(args.root, name, level)) >= args.target_passes
               for name, _ in METHODS):
            levels.append(level)
    if not levels:
        raise SystemExit('No level has complete accepted coverage for all three targets')

    plt.rcParams.update({
        'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 11,
        'axes.labelsize': 13, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    })
    figure, axes = plt.subplots(3, 3, figsize=(10.2, 7.2), sharex='col',
                                layout='constrained')
    metrics = (
        ('full_rmse', 'RMSE', True),
        ('time', 'time', False),
        ('rank_max', 'rank', False),
    )
    color = '#335f8a'
    rng = np.random.default_rng(20261130)
    for row_index, (name, label) in enumerate(METHODS):
        for column, (key, title, logarithmic) in enumerate(metrics):
            axis = axes[row_index, column]
            means, sems = [], []
            for level in levels:
                rows = accepted_rows(args.root, name, level)[:args.target_passes]
                values = np.asarray([row[key] for row in rows], dtype=float)
                means.append(mean_sem(values)[0])
                sems.append(mean_sem(values)[1])
                offsets = rng.uniform(-.07, .07, len(values))
                axis.scatter(level+offsets, values, s=8, color=color, alpha=.16,
                             linewidths=0, zorder=1)
            axis.errorbar(levels, means, yerr=sems, color=color, marker='o',
                          markersize=4.5, linewidth=1.4, capsize=2.5, zorder=2)
            if logarithmic:
                axis.set_yscale('log')
            axis.set_xticks(levels)
            axis.set_xlabel(r'$M$')
            if row_index == 0:
                axis.set_title(title)
            if column == 0:
                axis.text(.035, .91, label, transform=axis.transAxes,
                          ha='left', va='top', fontsize=16)
            axis.grid(alpha=.16, linewidth=.6)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.pdf'):
        figure.savefig(args.output.with_suffix(suffix), dpi=200, bbox_inches='tight')
    plt.close(figure)
    print(json.dumps({'complete_levels': levels, 'target_passes': args.target_passes,
                      'png': str(args.output.with_suffix('.png'))}))


if __name__ == '__main__':
    main()
