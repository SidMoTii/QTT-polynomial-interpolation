"""Fixed-size initialization experiment for f_h3, with full-grid final errors.

Every trial supplies a distinct explicit starting entry. By default choose
uniformly among random probes with magnitude >= 25% of their pool maximum;
uniform_nonzero instead samples any nonzero probe, without magnitude bias.
Validation is held fixed within each level. Retain every outcome, including
failed and capped fits; no
best-sweep snapshots, retries until success, or changes to prrLU updates.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchtt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from metrics.mutils import f_h3, ind_to_r_g
from metrics.masks import prrlu_ttcross as cross

DEFAULT_OUTPUT = ROOT / 'metrics/data/masks/diagnostics/prrlu_distinct_pivots_f1e14_M19to23_v1'
DEFAULT_PLOT = ROOT / 'metrics/plots/one_dimensional/prrlu_vs_k/diagnostics/prrlu_distinct_pivots_f1e14_M19to23_v1'


def oracle(indices):
    points = ind_to_r_g(indices, a=[0], b=[1], d=1, pdp=1)[:, 0]
    with torch.no_grad():
        return f_h3(torch.tensor(points, dtype=torch.float64)).numpy()


def starting_pivot(level, seed, used, initialization='strong_probes', oracle_fn=oracle):
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    for _ in range(100):
        probes = rng.integers(0, 2, size=(64, level), dtype=np.int64)
        values = np.abs(oracle_fn(probes))
        minimum = .25*values.max() if initialization == 'strong_probes' else 0.
        eligible = [index for index, value in enumerate(values)
                    if value > 0 and value >= minimum
                    and tuple(probes[index]) not in used]
        if eligible:
            chosen = int(rng.choice(eligible))
            return tuple(map(int, probes[chosen])), float(values[chosen])
    raise RuntimeError('Could not find a distinct nonzero starting pivot')


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_row(path, row):
    with path.open('a') as stream:
        stream.write(json.dumps(row, allow_nan=False)+'\n')
        stream.flush()
        os.fsync(stream.fileno())


def make_full_reference(level, batch_size=None, derivative=0):
    """Cache the full reference once; bound function-evaluation temporaries."""
    total = 2**level
    def evaluate(start, stop):
        x = torch.arange(start, stop, dtype=torch.float64)/total
        if derivative == 0:
            with torch.no_grad():
                return f_h3(x)
        with torch.enable_grad():
            x.requires_grad_(True)
            values = f_h3(x)
            first, = torch.autograd.grad(
                values, x, grad_outputs=torch.ones_like(values),
                create_graph=derivative == 2)
            if derivative == 1:
                return first.detach()
            second, = torch.autograd.grad(
                first, x, grad_outputs=torch.ones_like(first))
            return second.detach()
    if batch_size is None:
        return evaluate(0, total)
    reference = torch.empty(total, dtype=torch.float64)
    for start in range(0, total, batch_size):
        stop = min(total, start+batch_size)
        reference[start:stop] = evaluate(start, stop)
    return reference


def full_grid_errors(cores, reference, batch_size=None):
    """Measure every grid point; keep residuals in bounded-size blocks."""
    with torch.no_grad():
        dense = torchtt.TT([torch.as_tensor(core) for core in cores]).full().reshape(-1)
        if batch_size is None:
            residual = dense-reference
            return (float(torch.linalg.vector_norm(residual)/np.sqrt(len(reference))),
                    float(torch.max(torch.abs(residual))))
        squared_error, linf = 0., 0.
        for start in range(0, len(reference), batch_size):
            residual = dense[start:start+batch_size]-reference[start:start+batch_size]
            squared_error += float(torch.dot(residual, residual))
            linf = max(linf, float(torch.max(torch.abs(residual))))
        return float(np.sqrt(squared_error/len(reference))), linf


def summarize(directory, plot_stem, config, *, passing_only=False):
    rows = read_rows(directory / 'results.jsonl')
    summary = []
    for level in config['levels']:
        group = [row for row in rows if row['level'] == level]
        if not group:
            continue
        assert len({tuple(row['initial_pivot']) for row in group}) == len(group)
        assert len({row['pivot_trajectory_sha256'] for row in group}) == len(group)
        passed = [row for row in group if row['full_rmse'] <= config['target_rmse']]
        included = passed if passing_only else group
        best = min(included, key=lambda row: row['full_rmse']) if included else None
        errors = np.asarray([row['full_rmse'] for row in included], dtype=float)
        std = float(errors.std(ddof=1)) if len(errors) > 1 else (0. if len(errors) else None)
        summary.append({
            'M': level, 'trials': len(group),
            'selection': 'passed' if passing_only else 'all',
            'included_starts': len(included),
            'distinct_initial_pivots': len({tuple(row['initial_pivot']) for row in group}),
            'distinct_pivot_trajectories': len({row['pivot_trajectory_sha256'] for row in group}),
            'passes': len(passed),
            'best_full_rmse': best['full_rmse'] if best else None,
            'mean_full_rmse': float(errors.mean()) if len(errors) else None,
            'std_full_rmse': std,
            'sem_full_rmse': std/np.sqrt(len(errors)) if len(errors) else None,
            'median_full_rmse': float(np.median(errors)) if len(errors) else None,
            'worst_full_rmse': float(errors.max()) if len(errors) else None,
            'all_starts_mean_full_rmse': float(np.mean([row['full_rmse'] for row in group])),
            'best_trial': best['trial'] if best else None,
            'best_training_seed': best['training_seed'] if best else None,
            'best_rank': best['rank_max'] if best else None,
            'best_sweeps': best['sweeps'] if best else None,
        })
    if not summary:
        return
    (directory / 'summary.json').write_text(json.dumps(
        {'configuration': config, 'summary_selection': 'passed' if passing_only else 'all',
         'levels': summary}, indent=2)+'\n')
    with (directory / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm',
                         'font.size': 14, 'axes.labelsize': 18})
    figure, axis = plt.subplots(figsize=(9, 5.4), layout='constrained')
    for level in config['levels']:
        group = [row for row in rows if row['level'] == level
                 and (not passing_only or row['full_rmse'] <= config['target_rmse'])]
        offsets = np.linspace(-.13, .13, len(group))
        axis.scatter(level+offsets, [row['full_rmse'] for row in group],
                     s=22, color='#517ca4', alpha=.7,
                     label=('Passing full-grid fits' if passing_only else 'All final fits')
                     if level == config['levels'][0] else None)
    means = [np.nan if item['mean_full_rmse'] is None else item['mean_full_rmse']
             for item in summary]
    sems = [np.nan if item['sem_full_rmse'] is None else item['sem_full_rmse']
            for item in summary]
    axis.errorbar([item['M'] for item in summary],
                  means, yerr=sems,
                  fmt='s-', color='#111111', markersize=6, capsize=3,
                  label=('Passing-start mean ' if passing_only else 'Arithmetic mean ')
                  +r'$\pm$ SEM')
    axis.axhline(config['target_rmse'], color='0.3', linestyle='--', linewidth=1.1,
                 label=r'Requested $10^{-14}$ RMSE')
    axis.set_yscale('log')
    axis.set_xticks(config['levels'])
    axis.set_xlabel('$M$')
    axis.legend(frameon=False, fontsize=11)
    plot_stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('.png', '.pdf'):
        figure.savefig(plot_stem.with_suffix(extension), dpi=190, bbox_inches='tight')
    plt.close(figure)
    print('SUMMARY '+json.dumps([
        {'M': item['M'], 'trials': item['trials'], 'passes': item['passes'],
         'mean_full_rmse': item['mean_full_rmse']} for item in summary]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--levels', type=int, nargs='+', default=list(range(19, 24)))
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--first-seed-repetition', type=int, default=21)
    parser.add_argument('--max-sweeps', type=int, default=100)
    parser.add_argument('--validation-rmse', type=float, default=5e-15)
    parser.add_argument('--initialization', choices=('strong_probes', 'uniform_nonzero'),
                        default='strong_probes')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--plot-stem', type=Path, default=DEFAULT_PLOT)
    parser.add_argument('--full-rmse-batch', type=int,
                        help='Bound reference evaluation and residual blocks to this many points.')
    parser.add_argument('--save-all-final', action='store_true',
                        help='Store the returned final cores for failed-budget fits as well.')
    parser.add_argument('--passing-only', action='store_true',
                        help='Plot and summarize only full-grid RMSE passes; retain all raw starts.')
    parser.add_argument('--stop-after-trials', type=int,
                        help='Collect only this prefix of the predeclared trials, for a preview.')
    args = parser.parse_args()
    if (args.trials < 1 or min(args.levels) < 2
            or args.full_rmse_batch is not None and args.full_rmse_batch < 1):
        parser.error('Use positive trials and levels >= 2')
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        'levels': args.levels, 'trials_per_level': args.trials,
        'first_seed_repetition': args.first_seed_repetition,
        'target_rmse': 1e-14, 'validation_rmse_guide': args.validation_rmse,
        'validation_size': 4096, 'validation_seed_policy': '10000+M, fixed across trials',
        'training_seed_policy': '100000*(first_seed_repetition+trial-1)+10*M',
        'initialization': ('uniform among 64 random probes with abs(f)>=.25*max(abs(f))'
                           if args.initialization == 'strong_probes' else
                           'uniform among 64 random nonzero probes'),
        'explicit_distinct_initial_pivots': True,
        'max_sweeps': args.max_sweeps, 'max_rank': 1+2*args.max_sweeps,
        'worsening_patience': 3, 'worsening_rtol': .01, 'worsening_min_sweeps': 5,
        'returned_iterate': 'last', 'full_error_evaluation': 'all 2**M grid points',
        'selection_policy': 'Fixed trial count; retain all outcomes; no success-driven retries',
        'solver_sha256': hashlib.sha256(Path(cross.__file__).read_bytes()).hexdigest(),
    }
    if args.full_rmse_batch is not None:
        config['full_rmse_batch'] = args.full_rmse_batch
        config['reference_policy'] = 'full dyadic grid cached once, evaluated in bounded blocks'
    if args.save_all_final:
        config['save_all_final_cores'] = True
    config_path = args.output / 'configuration.json'
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError('Existing experiment has another configuration; use a new output directory')
    else:
        config_path.write_text(json.dumps(config, indent=2)+'\n')
    results = args.output / 'results.jsonl'
    previous = read_rows(results)
    completed = {(row['level'], row['trial']) for row in previous}
    if len(completed) != len(previous):
        raise ValueError('Duplicate level/trial records')
    used = {level: {tuple(row['initial_pivot']) for row in previous if row['level'] == level}
            for level in args.levels}
    validation, reference = {}, {}
    for level in args.levels:
        indices = np.random.default_rng(10000+level).integers(
            0, 2, size=(4096, level), dtype=np.int64)
        values = oracle(indices)
        validation[level] = indices, values, float(np.linalg.norm(values)/np.sqrt(len(values)))
        reference[level] = make_full_reference(level, args.full_rmse_batch)
    count = min(args.trials, args.stop_after_trials or args.trials)
    for trial in range(1, count+1):
        for level in args.levels:
            if (level, trial) in completed:
                continue
            seed = 100000*(args.first_seed_repetition+trial-1)+10*level
            initial, magnitude = starting_pivot(level, seed, used[level], args.initialization)
            indices, values, rms = validation[level]
            started = perf_counter()
            result = cross.fit(
                oracle, [2]*level, max_rank=config['max_rank'],
                max_sweeps=args.max_sweeps, rtol=0., atol=0., dtype=np.float64,
                seed=seed, initial_pivot=initial, I_vld=indices, y_vld=values,
                e_vld=args.validation_rmse/rms, min_validation_rank=5, validation_size=0,
                worsening_patience=3, worsening_rtol=.01, worsening_min_sweeps=5)
            fit_seconds = perf_counter()-started
            assert result.returned_iterate == 'last'
            assert all(core.dtype == np.float64 for core in result.cores)
            first = result.pivots[0]
            assert first.prefix+first.suffix == initial
            evaluation_started = perf_counter()
            full_rmse, linf = full_grid_errors(result.cores, reference[level], args.full_rmse_batch)
            evaluation_seconds = perf_counter()-evaluation_started
            pivots = [{'sweep': int(p.sweep), 'bond': int(p.bond),
                       'prefix': p.prefix, 'suffix': p.suffix,
                       'schur_value': float(p.schur_value)} for p in result.pivots]
            pivot_path = args.output / f'pivots_M{level}_trial{trial:02d}.json'
            pivot_path.write_text(json.dumps(pivots)+'\n')
            structural = [(p.sweep,p.bond,p.prefix,p.suffix) for p in result.pivots]
            trajectory_hash = hashlib.sha256(json.dumps(structural).encode()).hexdigest()
            row = {
                'level': level, 'trial': trial, 'training_seed': seed,
                'initial_pivot': initial, 'initial_value_magnitude': magnitude,
                'pivot_trajectory_sha256': trajectory_hash, 'pivot_count': len(pivots),
                'full_rmse': full_rmse, 'full_linf_error': linf, 'full_error_points': 2**level,
                'meets_target': full_rmse <= 1e-14,
                'validation_rmse': result.relative_validation_error*rms,
                'validation_history': [(sweep, error*rms) for sweep,error in result.validation_history],
                'stop_reason': result.stop_reason, 'sweeps': result.sweeps,
                'ranks': result.ranks, 'rank_max': max(result.ranks),
                'fit_seconds': fit_seconds, 'fit_queries': result.unique_fit_queries,
                'full_error_seconds': evaluation_seconds,
                'returned_iterate': result.returned_iterate,
                'pivot_file': pivot_path.name,
            }
            append_row(results, row)
            used[level].add(initial)
            completed.add((level, trial))
            if row['meets_target'] or args.save_all_final:
                np.savez_compressed(args.output / f'final_TT_M{level}_trial{trial:02d}.npz',
                                    **{f'core{k}':core for k,core in enumerate(result.cores)})
            print(f"M={level} trial={trial}/{args.trials} seed={seed} "
                  f"RMSE={full_rmse:.6e} rank={max(result.ranks)} "
                  f"sweeps={result.sweeps} stop={result.stop_reason}", flush=True)
            del result
        summarize(args.output, args.plot_stem, config, passing_only=args.passing_only)
    summarize(args.output, args.plot_stem, config, passing_only=args.passing_only)


if __name__ == '__main__':
    main()
