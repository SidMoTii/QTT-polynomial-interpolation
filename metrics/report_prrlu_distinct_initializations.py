"""Report every fixed pivot trial and independently verify the best final TTs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics.mutils import f_h3

DATA = ROOT / 'metrics/data/masks/diagnostics'
SOURCES = [DATA/'prrlu_distinct_pivots_f1e14_M19to23_v1',
           DATA/'prrlu_uniform_pivots_f1e14_M20_v1']
STEM = ROOT / 'metrics/plots/one_dimensional/prrlu_vs_k/diagnostics/prrlu_distinct_pivots_f1e14_M19to23_combined'


def verify_tensor(row):
    directory = Path(row['directory'])
    path = directory / f"final_TT_M{row['level']}_trial{row['trial']:02d}.npz"
    with np.load(path) as archive:
        cores = [archive[f'core{k}'] for k in range(row['level'])]
    assert all(core.dtype == np.float64 for core in cores)
    ranks = [cores[0].shape[0], *(core.shape[2] for core in cores)]
    assert ranks == row['ranks']
    # A separate contraction path from torchtt.TT.full used by the experiment.
    state = np.ones((1, 1), dtype=np.float64)
    for core in cores:
        state = (state @ core.reshape(core.shape[0], -1)).reshape(-1, core.shape[2])
    prediction = state[:, 0]
    total = 2**row['level']
    squared_error = 0.
    linf = 0.
    for start in range(0, total, 2**18):
        stop = min(total, start+2**18)
        with torch.no_grad():
            truth = f_h3(torch.arange(start, stop, dtype=torch.float64)/total).numpy()
        residual = prediction[start:stop]-truth
        squared_error += float(residual @ residual)
        linf = max(linf, float(np.max(np.abs(residual))))
    return {'numpy_contraction_full_rmse': float(np.sqrt(squared_error/total)),
            'numpy_contraction_linf': linf,
            'core_file': str(path.relative_to(ROOT))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows, configurations = [], []
    for directory in SOURCES:
        config = json.loads((directory/'configuration.json').read_text())
        group = [json.loads(line) for line in (directory/'results.jsonl').read_text().splitlines()
                 if line.strip()]
        keys = {(row['level'], row['trial']) for row in group}
        assert len(keys) == len(group)
        if not args.allow_partial:
            assert keys == {(level,trial) for level in config['levels']
                            for trial in range(1, config['trials_per_level']+1)}
        for row in group:
            assert row['returned_iterate'] == 'last'
            assert row['full_error_points'] == 2**row['level']
            assert row['meets_target'] == (row['full_rmse'] <= 1e-14)
            pivots = json.loads((directory/row['pivot_file']).read_text())
            structural = [(p['sweep'],p['bond'],p['prefix'],p['suffix']) for p in pivots]
            assert hashlib.sha256(json.dumps(structural).encode()).hexdigest() == row['pivot_trajectory_sha256']
            assert pivots[0]['prefix']+pivots[0]['suffix'] == row['initial_pivot']
            row.update(directory=str(directory), initialization=config['initialization'])
            rows.append(row)
        configurations.append(config)
    assert len({config['solver_sha256'] for config in configurations}) == 1
    assert hashlib.sha256((ROOT/'metrics/masks/prrlu_ttcross.py').read_bytes()).hexdigest() == configurations[0]['solver_sha256']
    audit = json.loads((SOURCES[0]/'earlier_repetitions_audit.json').read_text())
    summaries = []
    for level in range(19, 24):
        group = [row for row in rows if row['level'] == level]
        assert len({tuple(row['initial_pivot']) for row in group}) == len(group)
        assert len({row['pivot_trajectory_sha256'] for row in group}) == len(group)
        old = next(item for item in audit['levels'] if item['M'] == level)
        assert old['distinct_initial_pivots'] == old['distinct_seeds'] == 20
        assert not ({tuple(row['initial_pivot']) for row in group}
                    & {tuple(row['initial_pivot']) for row in old['records']})
        best = min(group, key=lambda row:row['full_rmse'])
        errors = np.asarray([row['full_rmse'] for row in group],dtype=float)
        std = float(errors.std(ddof=1)) if len(errors)>1 else 0.
        summary = {
            'M': level, 'trials': len(group),
            'successful_starts': sum(row['meets_target'] for row in group),
            'distinct_initial_pivots': len(group), 'distinct_pivot_trajectories': len(group),
            'best_full_rmse': best['full_rmse'],
            'mean_full_rmse':float(errors.mean()), 'std_full_rmse':std,
            'sem_full_rmse':std/np.sqrt(len(errors)),
            'median_full_rmse': float(np.median(errors)),
            'worst_full_rmse': max(row['full_rmse'] for row in group),
            'best_training_seed': best['training_seed'], 'best_trial': best['trial'],
            'best_rank': best['rank_max'], 'best_sweeps': best['sweeps'],
            'best_initialization': best['initialization'],
            'best_initial_pivot': best['initial_pivot'],
            'earlier_successful_starts': old['full_rmse_passes_1e14'],
        }
        if best['meets_target']:
            summary.update(verify_tensor(best))
            assert summary['numpy_contraction_full_rmse'] <= 1e-14
        summaries.append(summary)
    STEM.parent.mkdir(parents=True, exist_ok=True)
    STEM.with_suffix('.json').write_text(json.dumps({
        'configurations': configurations, 'error_metric': 'absolute uniform full-grid RMSE',
        'earlier_repetition_audit': str((SOURCES[0]/'earlier_repetitions_audit.json').relative_to(ROOT)),
        'all_final_results_retained': True, 'summaries': summaries,
        'source_directories': [str(path.relative_to(ROOT)) for path in SOURCES],
        'interpretation': 'Best entries are across distinct initializations, each at its returned last sweep; '
                          'they are not best-sweep snapshots. No benchmark files were replaced.',
    }, indent=2)+'\n')
    with STEM.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    plt.rcParams.update({'font.family':'serif', 'mathtext.fontset':'cm', 'font.size':15})
    figure, axis = plt.subplots(figsize=(10, 5.8), layout='constrained')
    policies = [config['initialization'] for config in configurations]
    for policy, color, marker, label in zip(
            policies, ('#517ca4','#d48428'), ('o','^'),
            ('20 distinct strong starts per level', '20 additional uniform starts at M=20')):
        for level in range(19, 24):
            group = [row for row in rows if row['level']==level and row['initialization']==policy]
            if group:
                axis.scatter(level+np.linspace(-.12,.12,len(group)),
                             [row['full_rmse'] for row in group],
                             s=25, color=color, marker=marker, alpha=.7, label=label)
                label = None
    axis.errorbar([item['M'] for item in summaries], [item['mean_full_rmse'] for item in summaries],
                  yerr=[item['sem_full_rmse'] for item in summaries],
                  fmt='s-', color='#111111', capsize=3, label='Arithmetic mean '+r'$\pm$ SEM')
    axis.axhline(1e-14, color='.3', linestyle='--', linewidth=1.2, label=r'Requested $10^{-14}$ RMSE')
    axis.set_yscale('log')
    axis.set_xticks(range(19,24))
    axis.set_xlabel('$M$', fontsize=19)
    axis.legend(frameon=False, fontsize=10, loc='upper right')
    for extension in ('.png','.pdf'):
        figure.savefig(STEM.with_suffix(extension), dpi=190, bbox_inches='tight')
    plt.close(figure)
    print(json.dumps([{key: row[key] for key in (
        'M', 'trials', 'successful_starts', 'mean_full_rmse', 'best_full_rmse',
        'numpy_contraction_full_rmse', 'best_rank', 'best_sweeps',
        'best_training_seed')} for row in summaries], indent=2))
    print('Saved',STEM.with_suffix('.png'))


if __name__=='__main__':
    main()
