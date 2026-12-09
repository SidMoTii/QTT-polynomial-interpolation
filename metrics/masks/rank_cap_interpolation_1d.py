"""Compare capped and tolerance-based QTT rounding for 1D cubic interpolation."""

import json
from pathlib import Path
import sys
from time import perf_counter

import matplotlib
import numpy as np
from scipy.interpolate import CubicHermiteSpline
import torch
import torchtt as tt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DECADE_TOLERANCES = tuple(10.0**-exponent for exponent in range(4, 15))
TIMING_REPEATS = 15

from metrics.mutils import f_h3
from src.qtt_interpolation.int_tools import (
    qtt_I_1D_from_prepared,
    qtt_I_1D_prepare,
    qtt_I_1D_round_coarse,
)


def reverse(cores):
    return [core.transpose(0, 2).contiguous() for core in reversed(cores)]


def right_canonical(cores):
    cores = list(cores)
    for site in range(len(cores) - 1, 0, -1):
        left, mode, right = cores[site].shape
        q, r = torch.linalg.qr(cores[site].reshape(left, mode * right).T)
        cores[site] = q.T.reshape(-1, mode, right)
        cores[site - 1] = cores[site - 1] @ r.T
    return cores


def bond_spectra(cores):
    """Measure the original unfolding spectra by moving the orthogonality center."""
    cores = right_canonical(cores)
    spectra = []
    for site in range(len(cores) - 1):
        left, mode, right = cores[site].shape
        _, r = torch.linalg.qr(cores[site].reshape(left * mode, right))
        spectra.append(torch.linalg.svdvals(r))
        cores[site + 1] = torch.einsum('ba,asc->bsc', r, cores[site + 1])
    return spectra


def two_site_sweep(cores, target, cap):
    """Fit each neighboring pair to the target in its orthonormal basis."""
    cores = list(cores)
    count = len(cores)
    edge = target[0].new_ones((1, 1))
    right = [None] * (count + 1)
    right[-1] = edge
    for site in range(count - 1, 1, -1):
        right[site] = torch.einsum(
            'asb,bc,usc->au', cores[site], right[site + 1], target[site])

    left = edge
    for site in range(count - 1):
        projected = torch.einsum(
            'au,usv,vtw,bw->astb', left, target[site], target[site + 1], right[site + 2])
        left_rank, first_mode, second_mode, right_rank = projected.shape
        matrix = projected.reshape(left_rank * first_mode, second_mode * right_rank)
        u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
        active = int((singular > singular[0] * 1e-14).sum())
        rank = min(cap, max(1, active))
        cores[site] = u[:, :rank].reshape(left_rank, first_mode, rank)
        cores[site + 1] = (singular[:rank, None] * vh[:rank]).reshape(
            rank, second_mode, right_rank)
        left = torch.einsum('au,asb,usc->bc', left, cores[site], target[site])
    return cores


def parameter_count(field):
    return sum(core.numel() for core in field.cores)


def compare(reference, truth, caps, sweep_pairs):
    norm = float(reference.norm())
    truth_norm = float(truth.norm())
    dense_reference = reference.full().reshape(-1)
    spectra = bond_spectra(reference.cores)
    if max(abs(float(spectrum.norm()) / norm - 1) for spectrum in spectra) > 1e-10:
        raise RuntimeError('Inconsistent norm across reference bond spectra')

    rev_reference = tt.TT(reverse(reference.cores))
    bits = len(reference.N)
    rows = []
    for cap in caps:
        rounded = reference.round(eps=1e-14, rmax=cap)
        rev_rounded = tt.TT(reverse(rev_reference.round(eps=1e-14, rmax=cap).cores))
        right_error = float((reference - rounded).norm()) / norm
        left_error = float((reference - rev_rounded).norm()) / norm
        initial = rounded if right_error <= left_error else rev_rounded
        cores = right_canonical(initial.cores)
        errors = []
        for _ in range(sweep_pairs):
            cores = two_site_sweep(cores, reference.cores, cap)
            cores = reverse(two_site_sweep(reverse(cores), rev_reference.cores, cap))
            fitted = tt.TT(cores)
            errors.append(float((reference - fitted).norm()) / norm)

        bounds = [float(spectrum[cap:].norm()) / norm for spectrum in spectra]
        floor = max(bounds)
        trajectory = [min(right_error, left_error), *errors]
        dense_fit = fitted.full().reshape(-1)
        dense_error = float((dense_reference - dense_fit).norm()) / norm
        if (errors[-1] + 1e-12 < floor or np.any(np.diff(trajectory) > 1e-12)
                or abs(dense_error - errors[-1]) > 1e-12 or max(fitted.R) > cap):
            raise RuntimeError(f'Inconsistent rank or error at cap {cap}')

        padded_ranks = [min(cap, 2**min(k, bits - k)) for k in range(bits + 1)]
        rows.append({
            'cap': cap,
            'round_right_to_left': right_error,
            'round_left_to_right': left_error,
            'sweep_errors': errors,
            'cut_lower_bound': floor,
            'limiting_bond': bounds.index(floor) + 1 if floor else None,
            'function_error': float((truth - dense_fit).norm()) / truth_norm,
            'ranks': fitted.R,
            'parameters': parameter_count(fitted),
            'padded_parameters': sum(2 * a * b for a, b in zip(padded_ranks, padded_ranks[1:])),
        })
    return rows


def adaptive_rounding(reference, truth, interpolation_error):
    """Time rounds and verify the residual against the requested tolerance."""
    norm = float(reference.norm())
    truth_norm = float(truth.norm())
    dense_reference = reference.full().reshape(-1)
    sources = [
        ('right_to_left', reference),
        ('left_to_right', tt.TT(reverse(reference.cores))),
    ]
    tolerances = set(DECADE_TOLERANCES)
    tolerances.update(fraction * interpolation_error for fraction in (1.0, 0.1, 0.01))
    results = []
    for tolerance in sorted(tolerances, reverse=True):
        round_times = [[], []]
        convergence_times = [[], []]
        pair_times = []
        for _ in range(TIMING_REPEATS):
            trials = []
            pair_start = perf_counter()
            for index, (name, source) in enumerate(sources):
                start = perf_counter()
                fitted = source.round(eps=tolerance)
                if name == 'left_to_right':
                    fitted = tt.TT(reverse(fitted.cores))
                rounded = perf_counter()
                error = float((reference - fitted).norm()) / norm
                verified = perf_counter()
                if error > tolerance:
                    raise RuntimeError(f'{name} rounding residual {error:g} exceeds {tolerance:g}')
                round_times[index].append(rounded - start)
                convergence_times[index].append(verified - start)
                trials.append((name, fitted, error))
            pair_times.append(perf_counter() - pair_start)

        directions = []
        for (name, fitted, error), rounding, convergence in zip(
                trials, round_times, convergence_times, strict=True):
            dense_fit = fitted.full().reshape(-1)
            dense_error = float((dense_reference - dense_fit).norm()) / norm
            if dense_error > tolerance:
                raise RuntimeError(f'{name} dense residual {dense_error:g} exceeds {tolerance:g}')
            directions.append({
                'direction': name,
                'compression_error': error,
                'dense_compression_error': dense_error,
                'function_error': float((truth - dense_fit).norm()) / truth_norm,
                'ranks': fitted.R,
                'peak_rank': max(fitted.R),
                'parameters': parameter_count(fitted),
                'rounding_seconds': float(np.median(rounding)),
                'convergence_seconds': float(np.median(convergence)),
            })
        best = min(directions, key=lambda row: (row['parameters'], row['compression_error']))
        results.append({
            'interpolation_error_fraction': tolerance / interpolation_error,
            'relative_tolerance': tolerance,
            'selected_direction': best['direction'],
            'both_directions_seconds': float(np.median(pair_times)),
            'directions': directions,
        })
    return results


def selected_fit(trial):
    return next(row for row in trial['directions']
                if row['direction'] == trial['selected_direction'])


def plot(result, output):
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ranks_ax, error_ax) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    bonds = np.arange(result['fine_bits'] + 1)
    ranks_ax.plot(bonds, result['reference_ranks'], color='#17627b', marker='o', ms=3,
                  label='Original interpolant')
    ranks_ax.axvline(result['coarse_bits'], color='#677680', linestyle=':', label='Coarse–fine split')
    for cap, color in [(4, '#b65c26'), (12, '#705a95')]:
        fit = next(fit for fit in result['fits'] if fit['cap'] == cap)
        ranks_ax.plot(bonds, fit['ranks'], color=color, label=f'After sweeps, cap {cap}')
    adaptive = next(trial for trial in result['adaptive_rounding']
                    if trial['relative_tolerance'] == 0.1 * result['interpolation_error'])
    fit = selected_fit(adaptive)
    ranks_ax.plot(bonds, fit['ranks'], color='#187653', linestyle='--',
                  label='Adaptive, 10% error budget')
    ranks_ax.set(xlabel='Bond after k bits', ylabel='Bond rank', yscale='log',
                 title='Coarse-to-fine rank profile')
    ranks_ax.set_xticks(range(0, result['fine_bits'] + 1, 2))
    ranks_ax.legend(frameon=False, fontsize=8)

    fits = result['fits']
    caps = [fit['cap'] for fit in fits]
    errors = [
        ('Best directional rounding', '#17627b', '--', [min(
            fit['round_left_to_right'], fit['round_right_to_left']) for fit in fits]),
        ('After six sweep pairs', '#b65c26', '-', [fit['sweep_errors'][-1] for fit in fits]),
        ('Cut lower bound', '#677680', ':', [fit['cut_lower_bound'] or np.nan for fit in fits]),
    ]
    for name, color, style, values in errors:
        error_ax.plot(caps, values, label=name, color=color, linestyle=style, marker='o', ms=3)
    error_ax.axhline(result['interpolation_error'], color='#705a95', linestyle='-.',
                     label='Uncompressed interpolation error')
    error_ax.set(xlabel='Common rank cap', ylabel='Relative error', yscale='log',
                 title='Compression error vs. rank cap')
    error_ax.set_xticks([2, 4, 6, 8, 12, 16, 24, 29])
    error_ax.legend(frameon=False, fontsize=8)
    for axis in (ranks_ax, error_ax):
        axis.grid(axis='y', alpha=0.2)
        axis.spines[['top', 'right']].set_visible(False)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_adaptive(result, output):
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    by_tolerance = {trial['relative_tolerance']: trial for trial in result['adaptive_rounding']}
    trials = [by_tolerance[tolerance] for tolerance in DECADE_TOLERANCES]
    fits = [selected_fit(trial) for trial in trials]
    exponents = np.arange(4, 15)
    color = '#17627b'
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.5), layout='constrained')
    fig.suptitle('Adaptive QTT rounding of a 1D cubic spline', fontsize=15)
    residual_ax, rank_ax, time_ax, profile_ax = axes.flat

    residual_ax.plot(exponents, DECADE_TOLERANCES, color='#70767c',
                     linestyle='--', label='Requested tolerance')
    residual_ax.plot(exponents, [fit['compression_error'] for fit in fits],
                     color=color, marker='o', ms=4, label='Measured residual')
    residual_ax.set(title='Compression error', ylabel='Relative L₂ error', yscale='log')
    residual_ax.legend(frameon=False, fontsize=8)

    rank_ax.plot(exponents, [fit['peak_rank'] for fit in fits], color=color, marker='o', ms=4)
    rank_ax.axhline(max(result['reference_ranks']), color='#70767c', linestyle='--',
                    label='Original peak rank')
    rank_ax.set(title='Peak bond rank', ylabel='Rank')
    rank_ax.legend(frameon=False, fontsize=8)

    time_ax.plot(exponents, [1e3 * trial['both_directions_seconds'] for trial in trials],
                 color=color, marker='o', ms=4, label='Both directions')
    time_ax.plot(exponents, [1e3 * fit['convergence_seconds'] for fit in fits],
                 color='#b65c26', marker='o', ms=4, label='Selected direction')
    time_ax.set(title=f'Time to meet tolerance (median of {TIMING_REPEATS} runs)',
                ylabel='Wall time (ms)', ylim=(0, None))
    time_ax.legend(frameon=False, fontsize=8)

    bonds = np.arange(result['fine_bits'] + 1)
    profile_ax.plot(bonds, result['reference_ranks'], color='#70767c', linestyle='--',
                    label='Original interpolant')
    for tolerance, hue in [(1e-6, '#187653'), (1e-10, color), (1e-14, '#b65c26')]:
        fit = selected_fit(by_tolerance[tolerance])
        profile_ax.plot(bonds, fit['ranks'], color=hue, label=f'{tolerance:.0e}')
    profile_ax.axvline(result['coarse_bits'], color='#70767c', linestyle=':')
    profile_ax.set(title='Coarse-to-fine rank profile', xlabel='Bond after k bits',
                   ylabel='Rank', xticks=range(0, result['fine_bits'] + 1, 4))
    profile_ax.legend(frameon=False, fontsize=8)

    for axis in (residual_ax, rank_ax, time_ax):
        axis.set(xlabel='Relative tolerance', xticks=exponents[::2],
                 xticklabels=[rf'$10^{{-{k}}}$' for k in exponents[::2]])
    for axis in axes.flat:
        axis.grid(axis='y', alpha=0.2)
        axis.spines[['top', 'right']].set_visible(False)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    coarse_bits, fine_bits = 12, 20
    coarse_grid = torch.arange(2**coarse_bits + 1, dtype=torch.float64) / 2**coarse_bits
    fine_grid = torch.arange(2**fine_bits, dtype=torch.float64) / 2**fine_bits
    values = f_h3(coarse_grid)
    coarse = tt.TT(values[:-1], [2] * coarse_bits, eps=1e-14)
    prepared = qtt_I_1D_prepare(coarse, fine_bits, values[-1], kernel='keys')
    reference = qtt_I_1D_from_prepared(qtt_I_1D_round_coarse(prepared, eps=1e-14), eps=1e-14)
    reference = reference.round(eps=1e-13)
    truth = f_h3(fine_grid)
    dense_reference = reference.full().reshape(-1)

    samples = values.numpy()
    ghosts = [3 * samples[0] - 3 * samples[1] + samples[2],
              3 * samples[-1] - 3 * samples[-2] + samples[-3]]
    extended = np.r_[ghosts[0], samples, ghosts[1]]
    slopes = (extended[2:] - extended[:-2]) * 2**(coarse_bits - 1)
    hermite = CubicHermiteSpline(coarse_grid.numpy(), samples, slopes)(fine_grid.numpy())
    dense_check = float(np.max(np.abs(dense_reference.numpy() - hermite)))
    if dense_check > 1e-11:
        raise RuntimeError(f'TTI disagrees with the dense Keys spline by {dense_check:g}')

    interpolation_error = float((truth - dense_reference).norm() / truth.norm())
    result = {
        'function': 'metrics.mutils.f_h3',
        'kernel': 'Keys cubic with quadratic endpoint closure',
        'coarse_bits': coarse_bits,
        'fine_bits': fine_bits,
        'sweep_pairs': 6,
        'reference_ranks': reference.R,
        'reference_parameters': parameter_count(reference),
        'interpolation_error': interpolation_error,
        'dense_spline_max_abs_difference': dense_check,
        'fits': compare(reference, truth, [2, 4, 6, 8, 12, 13, 14, 15, 16, 24, 29], 6),
        'adaptive_timing_repeats': TIMING_REPEATS,
    }
    start = perf_counter()
    result['adaptive_rounding'] = adaptive_rounding(reference, truth, interpolation_error)
    result['adaptive_benchmark_seconds'] = perf_counter() - start
    output = ROOT / 'metrics/data/masks/rank_cap_interpolation_1d.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    plot(result, ROOT / 'metrics/plots/one_dimensional/rank_cap_interpolation_1d.png')
    plot_adaptive(result, ROOT / 'metrics/plots/one_dimensional/adaptive_tolerances_1d.png')
    print(f"Reference ranks {reference.R}, interpolation error {result['interpolation_error']:.6g}")
    for fit in result['fits']:
        start = min(fit['round_left_to_right'], fit['round_right_to_left'])
        print(f"{fit['cap']:2d}  initial={start:.6g}  swept={fit['sweep_errors'][-1]:.6g}"
              f"  bound={fit['cut_lower_bound']:.6g}  truth={fit['function_error']:.6g}"
              f"  bond={fit['limiting_bond']}  parameters={fit['parameters']}")

    for run in result['adaptive_rounding']:
        fit = selected_fit(run)
        print(f"Adaptive tolerance={run['relative_tolerance']:.6g}"
              f"  error={fit['compression_error']:.6g}  peak_rank={fit['peak_rank']}"
              f"  one_ms={1e3 * fit['convergence_seconds']:.3f}"
              f"  both_ms={1e3 * run['both_directions_seconds']:.3f}")
    print(f"Adaptive benchmark seconds={result['adaptive_benchmark_seconds']:.3f}")


if __name__ == '__main__':
    with torch.no_grad():
        main()
