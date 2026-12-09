"""Compare independent timing repeats without dropping slower accepted fits."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_level(root, level):
    directory = root/f'M{level}'
    config = json.loads((directory/'configuration.json').read_text())
    rows = [json.loads(path.read_text())
            for path in sorted((directory/'attempts').glob('attempt*.json'))]
    accepted = [row for row in rows if row['meets_target']]
    if len(accepted) != 20:
        raise ValueError(f'Expected 20 accepted runs at {directory}')
    if any(row['full_rmse'] > 1e-14 or row['sweeps'] > 20 for row in accepted):
        raise ValueError(f'Accepted fit violates the requested criteria at {directory}')
    return config, rows, accepted


def statistics(rows):
    times = np.asarray([row['time'] for row in rows])
    return {
        'count': len(rows), 'mean_seconds': float(times.mean()),
        'sem_seconds': float(times.std(ddof=1)/np.sqrt(len(times))),
        'median_seconds': float(np.median(times)),
        'sweep_counts': dict(sorted(Counter(row['sweeps'] for row in rows).items())),
        'rank_counts': dict(sorted(Counter(row['rank_max'] for row in rows).items())),
        'mean_full_rmse': float(np.mean([row['full_rmse'] for row in rows])),
        'worst_full_rmse': max(row['full_rmse'] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    original_root = ROOT/protocol['source_collection']
    repeat_root = ROOT/protocol['collection_directory']
    matched_fields = (
        'level', 'derivative_order', 'target_passes', 'max_attempts',
        'target_rmse', 'max_sweeps', 'max_rank', 'validation_size',
        'validation_seed', 'validation_rmse_target', 'worsening_patience',
        'threads', 'openblas_threads', 'full_rmse_batch', 'returned_iterate',
        'solver_sha256', 'worker_sha256', 'oracle_helper_sha256',
        'execution_host', 'cpu_affinity',
    )
    original, pooled, repeats = {}, {}, {}
    report = {'protocol': str(args.protocol), 'levels': {},
              'timing_population': 'All accepted fits; no runtime-based exclusions',
              'original_curve_modified': False}
    for level in range(19, 29):
        cfg, attempts, rows = load_level(original_root, level)
        original[level] = statistics(rows)
        pooled[level] = statistics(rows)
        if level not in protocol['target_levels']:
            continue
        repeat_cfg, repeat_attempts, repeat_rows = load_level(repeat_root, level)
        for field in matched_fields:
            if cfg[field] != repeat_cfg[field]:
                raise ValueError(f'M={level}: inconsistent {field}')
        old_seeds = {row['training_seed'] for row in attempts}
        if old_seeds & {row['training_seed'] for row in repeat_attempts}:
            raise ValueError(f'M={level}: repeated training seeds')
        old_pivots = {tuple(row['initial_pivot']) for row in attempts}
        if old_pivots & {tuple(row['initial_pivot']) for row in repeat_attempts}:
            raise ValueError(f'M={level}: repeated initial pivots')
        repeats[level] = statistics(repeat_rows)
        pooled[level] = statistics(rows+repeat_rows)
        report['levels'][level] = {
            'original': original[level], 'repeat': repeats[level],
            'pooled': pooled[level], 'repeat_attempts': len(repeat_attempts),
        }

    levels = np.asarray(sorted(original))
    pooled_means = np.asarray([pooled[level]['mean_seconds'] for level in levels])
    slope, intercept = np.polyfit(levels, pooled_means, 1)
    fit = slope*levels+intercept
    r2 = 1-np.sum((pooled_means-fit)**2)/np.sum((pooled_means-pooled_means.mean())**2)
    report['linear_fit_to_pooled_means'] = {
        'slope_seconds_per_core': float(slope), 'intercept_seconds': float(intercept),
        'r_squared': float(r2),
        'population': '40 accepted fits at M23 and M27; 20 accepted fits at other M',
    }
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm',
                         'font.size': 13, 'axes.labelsize': 17})
    figure, axis = plt.subplots(figsize=(10.5, 6.3), layout='constrained')
    axis.errorbar(levels, [original[level]['mean_seconds'] for level in levels],
                  yerr=[original[level]['sem_seconds'] for level in levels],
                  marker='o', color='0.6', linewidth=1.3, markersize=4,
                  capsize=3, label='Original batch (20 accepted per M)')
    repeated = np.asarray(sorted(repeats))
    axis.errorbar(repeated, [repeats[level]['mean_seconds'] for level in repeated],
                  yerr=[repeats[level]['sem_seconds'] for level in repeated],
                  marker='s', linestyle='none', markersize=7, color='#2268a2',
                  capsize=4, label='Independent repeat (20 accepted per M)')
    axis.errorbar(repeated, [pooled[level]['mean_seconds'] for level in repeated],
                  yerr=[pooled[level]['sem_seconds'] for level in repeated],
                  marker='D', linestyle='none', markersize=5, color='#bf682a',
                  capsize=4, label='Both batches (40 accepted per M)')
    axis.plot(levels, fit, color='#2268a2', linestyle='--', linewidth=1.2,
              label=rf'Fit to pooled means: $t={slope:.3f}M{intercept:+.3f}$ s; $R^2={r2:.4f}$')
    axis.set_xlabel('$M$')
    axis.set_ylabel('Time (s)')
    axis.set_xticks(levels)
    axis.set_ylim(bottom=0)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    axis.grid(axis='y', alpha=.15)
    axis.legend(loc='lower left', bbox_to_anchor=(0, 1.01), frameon=False, fontsize=11)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('.png', '.pdf'):
        figure.savefig(args.output.with_suffix(extension), dpi=190, bbox_inches='tight')
    plt.close(figure)
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
