"""Compare more sweeps with another initial pivot set on one fixed grid.

Only scalar diagnostics are retained after each sweep. The production solver,
oracle values and pivot updates are unchanged; no earlier TT is saved.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullLocator
import numpy as np
import torch
import torchtt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from metrics.mutils import f_h3, ind_to_r_g
from metrics.masks import prrlu_ttcross as cross

DATA = ROOT/'metrics/data/masks/diagnostics/prrlu_f1e13_p19'
STEM = ROOT/'metrics/plots/one_dimensional/prrlu_vs_k/diagnostics/prrlu_f1e13_p19_sweeps_and_pivots'
SOURCE = ROOT/'metrics/data/masks/1d_function_ed_vld_Kref_prrlu_hard_v3_f1e13_only_worsening_fullrmse_r1to20_s100.jsonl'
LEVEL = 19
BUDGET = 1e-13
CASES = {'more_sweeps': (100190, False), 'new_pivots': (300190, True)}


def run_case(name):
    seed, budget_stop = CASES[name]
    path = DATA/(name+'.jsonl')
    if path.exists():
        raise FileExistsError(f'Preserve existing diagnostic: {path}')
    DATA.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))

    def oracle(indices):
        x = ind_to_r_g(indices, a=[0], b=[1], d=1, pdp=1)[:, 0]
        return f_h3(torch.tensor(x, dtype=torch.float64)).numpy()

    # Keep the repetition-1 validation set fixed when changing training pivots.
    iv = np.random.default_rng(10000+LEVEL).integers(
        0, 2, size=(4096, LEVEL), dtype=np.int64)
    yv = oracle(iv)
    reference_rms = float(np.linalg.norm(yv)/np.sqrt(len(yv)))
    with torch.no_grad():
        truth = f_h3(torch.arange(2**LEVEL, dtype=torch.float64)/2**LEVEL)
    evaluate, visit = cross.evaluate, cross._Bond.visit
    bonds, records = {}, []
    owner = None
    dirty = False
    diagnostic_seconds = 0.0

    def track_visit(bond, oracle_owner, *args, **kwargs):
        nonlocal owner, dirty
        owner, dirty = oracle_owner, True
        bonds[len(bond.left[0])] = bond
        return visit(bond, oracle_owner, *args, **kwargs)

    def observe(cores, indices):
        nonlocal dirty, diagnostic_seconds
        prediction = evaluate(cores, indices)
        if indices is not iv or not dirty:
            return prediction
        started = perf_counter()
        sweep = len(records)+1
        with torch.no_grad():
            dense = torchtt.TT([torch.as_tensor(g) for g in cores]).full().reshape(-1)
            residual = dense-truth
            rmse = float(torch.linalg.vector_norm(residual)/np.sqrt(2**LEVEL))
            del residual, dense
        row = {'sweep': sweep, 'full_rmse': rmse,
               'validation_rmse': float(np.linalg.norm(prediction-yv)/np.sqrt(len(yv))),
               'relative_validation_error': float(np.linalg.norm(prediction-yv)/np.linalg.norm(yv)),
               'rank_max': max(g.shape[2] for g in cores)}
        if sweep in (5, 10, 12, 16, 25, 34, 40, 60, 100):
            conditions = []
            for k, bond in sorted(bonds.items()):
                matrix = np.asarray([owner.cache[a+b] for a in bond.left
                                     for b in bond.right]).reshape(bond.rank, bond.rank)
                condition = float(np.linalg.cond(matrix))
                conditions.append({'bond': k, 'rank': bond.rank,
                                   'condition': condition if np.isfinite(condition) else None})
            row['skeleton_conditions'] = conditions
        records.append(row)
        with path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())
        print(name, 'sweep', sweep, 'rank', row['rank_max'],
              'full RMSE', f'{rmse:.6e}', flush=True)
        dirty = False
        diagnostic_seconds += perf_counter()-started
        return prediction

    started = perf_counter()
    with patch.object(cross._Bond, 'visit', track_visit), patch.object(cross, 'evaluate', observe):
        result = cross.fit(
            oracle, [2]*LEVEL, max_rank=201, max_sweeps=100, seed=seed,
            dtype=np.float64, rtol=0.0, atol=0.0, min_validation_rank=5,
            I_vld=iv, y_vld=yv, e_vld=BUDGET/reference_rms if budget_stop else 0.0,
            validation_size=0, worsening_patience=3 if budget_stop else None,
            worsening_rtol=.01, worsening_min_sweeps=5)
    assert len(records) == result.sweeps
    assert np.isclose(records[-1]['relative_validation_error'],
                      result.relative_validation_error, rtol=1e-12, atol=1e-30)
    first_pass = next((row['sweep'] for row in records if row['full_rmse']<=BUDGET), None)
    best = min(records, key=lambda row: row['full_rmse'])
    summary = {'case': name, 'level': LEVEL, 'training_seed': seed,
               'validation_seed': 10000+LEVEL, 'validation_points': len(iv),
               'budget': BUDGET, 'max_sweeps': 100, 'max_rank': 201,
               'budget_stop_enabled': budget_stop,
               'worsening_stop_enabled': budget_stop,
               'full_error_points_per_sweep': 2**LEVEL,
               'first_full_rmse_below_budget_sweep': first_pass,
               'best_full_rmse_sweep': best['sweep'], 'best_full_rmse': best['full_rmse'],
               'final_full_rmse': records[-1]['full_rmse'],
               'final_validation_rmse': records[-1]['validation_rmse'],
               'final_rank': max(result.ranks), 'stop_reason': result.stop_reason,
               'sweeps': result.sweeps, 'returned_iterate': result.returned_iterate,
               'saved_TT_snapshots': 0, 'production_pivoting_modified': False,
               'wall_seconds': perf_counter()-started,
               'diagnostic_seconds': diagnostic_seconds,
               'solver_sha256': hashlib.sha256(Path(cross.__file__).read_bytes()).hexdigest(),
               'source_checkpoint_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest()}
    path.with_suffix('.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


def plot():
    cases = {name: [json.loads(line) for line in (DATA/(name+'.jsonl')).read_text().splitlines()]
             for name in CASES}
    summaries = {name: json.loads((DATA/(name+'.json')).read_text()) for name in CASES}
    benchmark = [json.loads(line) for line in SOURCE.read_text().splitlines()]
    original = next(row for row in benchmark if row['rep']==1 and row['scale']==LEVEL)
    prefix = cases['more_sweeps'][:original['cross_sweeps']]
    reproduced = np.array_equal(
        [row['relative_validation_error'] for row in prefix],
        [error for sweep,error in original['validation_history']])
    assert reproduced, 'Diagnostic no longer reproduces the failing benchmark'
    checksum = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    for name, rows in cases.items():
        assert len(rows)==summaries[name]['sweeps']
        assert [row['sweep'] for row in rows]==list(range(1,len(rows)+1))
        assert summaries[name]['source_checkpoint_sha256']==checksum
        assert all(np.isfinite(row['full_rmse']) for row in rows)
    cohort = []
    for level in range(19,29):
        rows = [row for row in benchmark if row['scale']==level]
        errors = [row['error'] for row in rows]
        cohort.append({'level':level, 'repetitions':len(rows),
                       'full_rmse_budget_passes':sum(row['accuracy_met'] for row in rows),
                       'validation_budget_passes':sum(row['validation_target_reached'] for row in rows),
                       'sweep_cap_stops':sum(row['sweep_limit_reached'] for row in rows),
                       'mean_full_rmse':float(np.mean(errors)),
                       'median_full_rmse':float(np.median(errors)),
                       'max_full_rmse':max(errors)})
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10'],
                         'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
                         'font.size': 16, 'axes.titleweight': 'normal',
                         'axes.labelsize': 19, 'axes.titlesize': 21})
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    figure.subplots_adjust(left=.08, right=.985, bottom=.16, top=.76, wspace=.27)
    for axis in axes:
        for (name, rows), color, label in zip(cases.items(), ('tab:blue', 'tab:orange'),
                                            ('Original initial pivots, up to 100 sweeps',
                                             'Different initial pivots, budget stopping')):
            axis.plot([row['sweep'] for row in rows], [row['full_rmse'] for row in rows],
                      '.-', color=color, linewidth=1.8, markersize=4, label=label)
        axis.axhline(BUDGET, color='.35', linestyle='--', linewidth=1.3,
                     label=r'$10^{-13}$ guide')
        benchmark_stop = next(row for row in cases['more_sweeps'] if row['sweep']==34)
        axis.plot(34, benchmark_stop['full_rmse'], 'x', color='tab:red', markersize=10,
                  markeredgewidth=2, label='Previous worsening stop (sweep 34)')
        axis.set_yscale('log')
        axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1,), numticks=8))
        axis.yaxis.set_major_formatter(LogFormatterMathtext(labelOnlyBase=True))
        axis.yaxis.set_minor_locator(NullLocator())
        axis.set_xlabel('Sweep')
        axis.set_ylabel('Full uniform RMSE')
        axis.set_xlim(1, 101)
    axes[0].set_title(r'$f$, $M=19$: convergence')
    axes[1].set_title('Near the requested accuracy')
    axes[1].set_xlim(8, 101)
    axes[1].set_ylim(1e-14, 1e-9)
    axes[1].set_yticks([1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9])
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='upper center', ncol=2, frameon=False,
                  bbox_to_anchor=(.53, 1.0), fontsize=14)
    STEM.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('.png', '.pdf'):
        figure.savefig(STEM.with_suffix(extension), dpi=190,
                       bbox_inches='tight', facecolor='white')
    plt.close(figure)
    STEM.with_suffix('.json').write_text(json.dumps({
        'error_metric': 'uniform_full_rmse', 'full_error_points_per_sweep': 2**LEVEL,
        'failing_benchmark_prefix_reproduced_exactly':bool(reproduced),
        'benchmark_source':str(SOURCE.relative_to(ROOT)),
        'benchmark_source_sha256':checksum, 'benchmark_level_summary':cohort,
        'cases': summaries, 'data_files': {name: str((DATA/(name+'.jsonl')).relative_to(ROOT))
                                         for name in CASES}}, indent=2)+'\n')
    print(STEM.with_suffix('.png'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=(*CASES, 'plot'), required=True)
    args = parser.parse_args()
    plot() if args.case=='plot' else run_case(args.case)


if __name__=='__main__':
    main()
