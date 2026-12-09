"""Reconstruct representative v8 TT bonds without rerunning dense error checks.

The original checkpoints contain maximum ranks and storage fractions only.
This separate artifact records actual core dimensions, using the saved seeds,
validation indices, targets, and sweep caps. It never changes benchmark rows.
"""

import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def benchmark_definitions():
    """Load the benchmark's existing definitions before its execution section."""
    path = ROOT / 'metrics/masks/1d_metrics_ed.py'
    tree = ast.parse(path.read_text(), filename=str(path))
    definitions = []
    for node in tree.body:
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and ast.unparse(node.value.func) == 'jsonl_path.parent.mkdir'):
            break
        definitions.append(node)
    else:
        raise ValueError('Could not identify the benchmark execution section')
    namespace = {'__file__': str(path), '__name__': 'v8_bond_profile_definitions'}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'),
         namespace)
    return namespace


def representative_rows(scale, repetition):
    rows = {}
    data = ROOT / 'metrics/data/masks'
    for path in sorted(data.glob('1d_function_ed_vld_reset_v8_split_*fullrmse_r*.jsonl')):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row['scale'] != scale or row['rep'] != repetition:
                continue
            key = row['cross_backend'], row['budget_profile'], row['method']
            if key in rows:
                raise ValueError(f'Duplicate representative checkpoint: {key}')
            rows[key] = row
    if len(rows) != 21:
        raise ValueError('Expected twelve cross and nine shared TTI checkpoints')
    if any(row.get('cross_stop') in {'sweep_limit', 'nswp', 'rank_cap'}
           for row in rows.values()):
        raise ValueError('Select a repetition with uncapped cross results')
    return rows


def profile_record(value, source, info=None):
    cores = value if isinstance(value, list) else value.cores
    ranks = [int(cores[0].shape[0]), *(int(core.shape[2]) for core in cores)]
    scale = int(source['scale'])
    if len(ranks) != scale+1 or ranks[0] != 1 or ranks[-1] != 1:
        raise ValueError('Unexpected TT core shapes')
    storage = sum(int(np.prod(core.shape)) for core in cores) / 2**scale
    matched = max(ranks) == source['rmax'] and storage == source['erank']
    record = {
        'cross_backend': source['cross_backend'],
        'budget_profile': source['budget_profile'], 'method': source['method'],
        'scale': scale, 'rep': source['rep'], 'ranks': ranks,
        'rmax': max(ranks), 'erank': storage,
        'saved_rmax': source['rmax'], 'saved_erank': source['erank'],
        'matches_saved_rank_summary': matched,
        'source_experiment': source['experiment'],
    }
    if info is not None:
        record.update(cross_stop=info['stop'], cross_sweeps=info['nswp'],
                      validation_relative_error=info['e_vld'],
                      cross_initial_seed=source['cross_initial_seed'])
    print(f"{source['cross_backend']}/{source['budget_profile']}/{source['method']}: "
          f"rmax={max(ranks)}, storage={storage:.9g}, saved summary matches={matched}",
          flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scale', type=int, default=28)
    parser.add_argument('--rep', type=int, default=1)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'metrics/data/masks/v8_bond_profiles_M28.json')
    args = parser.parse_args()
    saved = representative_rows(args.scale, args.rep)
    benchmark = benchmark_definitions()
    torch = benchmark['tn']
    torch.set_num_threads(18)
    benchmark['Nvalidation'] = next(iter(saved.values())).get('validation_size', 4096)
    profiles = []
    validation = benchmark['make_validation_data'](args.scale, args.rep)
    indices, references = validation
    oracles = dict(zip(('cross', 'd cross', 'dd cross'),
                       (benchmark['fu'], benchmark['fud'], benchmark['fudd'])))
    for backend in ('teneva', 'prrlu'):
        benchmark['CROSS_BACKEND'] = backend
        for budget in ('hard', 'loose'):
            for method, oracle in oracles.items():
                source = saved[backend, budget, method]
                assert source['validation_size'] == len(indices)
                seed = source['cross_initial_seed']
                np.random.seed(seed)
                initial = benchmark['ten'].rand([2]*args.scale, 5, seed=seed)
                info = {}
                value = benchmark['run_cross'](
                    oracle, initial, seed=seed, m=None, e=None,
                    nswp=source['sweep_cap'], dr_min=1, dr_max=2, log=False,
                    cache=None, m_cache_scale=5, info=info, I_vld=indices,
                    y_vld=references[method],
                    e_vld=source['validation_relative_target'])
                profiles.append(profile_record(value, source, info))
    coarse_level = benchmark['p_coarse']
    points = torch.arange(2**coarse_level, dtype=torch.float64) / 2**coarse_level
    values = benchmark['f_h3'](points).detach()
    boundary = benchmark['f_h3'](torch.tensor(1.0, dtype=torch.float64)).detach()
    coarse, timings = benchmark['build_tti_coarse'](values, boundary)
    outputs, _, _ = benchmark['build_tti_fine'](coarse, timings, args.scale)
    for method, value in outputs.items():
        profiles.append(profile_record(value, saved['tti', 'shared', method]))
    artifact = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'description': 'Reconstructed representative core ranks; boundary ranks included. '
                       'Construction is shared across full-RMSE and sampled-error runs.',
        'scale': args.scale, 'rep': args.rep, 'profiles': profiles,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(artifact, indent=2))
    temporary.replace(args.output)
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
