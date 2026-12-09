"""Uniform-grid checks of f, f', f'' for coarse QTT level 18.

Compare the corrected periodic six-tap kernel with its direct cubic-ghost
construction and with the original benchmark kernels. --unfiltered-only
compares the unfiltered B-spline with its quadratic-boundary periodic
correction. Construction stays in TT format; dense reconstruction is used
only for this small-grid diagnostic. --keys-only compares the function and
first derivative of Keys' C1 cubic kernel (a=-1/2).
"""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch as tn
import torchtt as tntt

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from metrics.mutils import f_h3
from src.qtt_interpolation.int_tools import qtt_I_1D, qtt_I_1D_6tap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--unfiltered-only', action='store_true',
                           help='Compare direct and corrected unfiltered B-splines only.')
    selection.add_argument('--keys-only', action='store_true',
                           help="Compare direct and corrected Keys' cubic f and f'.")
    args = parser.parse_args()
    if args.output is None:
        name = ('periodic_corrected_keys_h18_f_d.csv' if args.keys_only else
                'periodic_corrected_unfiltered_h18_f_d_dd.csv'
                if args.unfiltered_only else 'periodic_corrected_h18_f_d_dd.csv')
        args.output = BASE_DIR / 'metrics/data/masks' / name
    tn.set_default_dtype(tn.float64)
    tn.set_num_threads(1)
    eps, pc = 1e-14, 18
    n = 2**pc
    coarse_x = tn.arange(n, dtype=tn.float64) / n
    coarse = tntt.TT(f_h3(coarse_x).detach(), [2]*pc, eps=eps)
    endpoint = f_h3(tn.tensor(1., dtype=tn.float64)).detach()
    print(f'coarse level={pc}, input rank={max(coarse.R)}, eps={eps}', flush=True)
    rows = []
    for p in range(19, 23):
        size = 2**p
        estimates, level_rows = {}, {}
        for derivative in range(2 if args.keys_only else 3):
            methods = (('keys_quadratic', 'keys_corrected') if args.keys_only else
                       ('unfiltered_quadratic', 'unfiltered_corrected')
                       if args.unfiltered_only else
                       ('benchmark', 'six_tap_cubic', 'six_tap_corrected'))
            for method in methods:
                started = perf_counter()
                if method.startswith('keys_'):
                    local = qtt_I_1D(
                        coarse, p, endpoint, eps=eps, order=1,
                        p_derivative=derivative,
                        boundary=('quadratic' if method == 'keys_quadratic'
                                  else 'periodic_corrected'))
                elif method.startswith('unfiltered_'):
                    local = qtt_I_1D(
                        coarse, p, endpoint, eps=eps, order=2,
                        p_derivative=derivative,
                        boundary=('quadratic' if method == 'unfiltered_quadratic'
                                  else 'periodic_corrected'),
                        boundary_correction='quadratic')
                elif method == 'benchmark':
                    local = qtt_I_1D(
                        coarse, p, endpoint, eps=eps,
                        order=2 if derivative == 2 else 1,
                        p_derivative=derivative, boundary='quadratic')
                else:
                    local = qtt_I_1D_6tap(
                        coarse, p, endpoint, eps=eps, p_derivative=derivative,
                        boundary=('cubic' if method == 'six_tap_cubic'
                                  else 'periodic_corrected'))
                elapsed = perf_counter() - started
                assert all(core.dtype == tn.float64 for core in local.cores)
                # Chain rule for derivatives in physical x, where x=h*(i+u).
                estimates[derivative, method] = (
                    n**derivative * local).full().reshape(-1).detach().numpy()
                level_rows[derivative, method] = {
                    'coarse_level': pc, 'target_level': p,
                    'derivative': derivative, 'method': method, 'tt_eps': eps,
                    'max_rank': int(max(local.R)),
                    'ranks': json.dumps([int(r) for r in local.R]),
                    'tt_parameters': sum(core.numel() for core in local.cores),
                    'construction_seconds': elapsed,
                    'sse': 0., 'linf': 0.,
                }
        # Uniform RMSE on every target-grid point; no TT-weighted sampling.
        for start in range(0, size, 2**16):
            stop = min(size, start + 2**16)
            x = (tn.arange(start, stop, dtype=tn.float64) / size).requires_grad_(True)
            value = f_h3(x)
            first = tn.autograd.grad(
                value, x, tn.ones_like(value), create_graph=True)[0]
            second = tn.autograd.grad(first, x, tn.ones_like(first))[0]
            refs = [v.detach().numpy() for v in (value, first, second)]
            for (derivative, method), estimate in estimates.items():
                residual = estimate[start:stop] - refs[derivative]
                row = level_rows[derivative, method]
                row['sse'] += float(residual @ residual)
                row['linf'] = max(row['linf'], float(np.max(np.abs(residual))))
        for (derivative, method), row in level_rows.items():
            row['uniform_rmse'] = float(np.sqrt(row.pop('sse') / size))
            if method == 'six_tap_corrected':
                difference = (estimates[derivative, method]
                              - estimates[derivative, 'six_tap_cubic'])
                row['difference_from_cubic_rmse'] = float(
                    np.sqrt(np.mean(difference**2)))
            else:
                row['difference_from_cubic_rmse'] = ''
            if method in ('unfiltered_corrected', 'keys_corrected'):
                baseline = ('keys_quadratic' if method == 'keys_corrected'
                            else 'unfiltered_quadratic')
                difference = (estimates[derivative, method]
                              - estimates[derivative, baseline])
                row['difference_from_direct_rmse'] = float(
                    np.sqrt(np.mean(difference**2)))
            else:
                row['difference_from_direct_rmse'] = ''
            rows.append(row)
            print(f'p={p} d={derivative} {method:19s} '
                  f'rank={row["max_rank"]:3d} '
                  f'RMSE={row["uniform_rmse"]:.10e} '
                  f'Linf={row["linf"]:.10e}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
