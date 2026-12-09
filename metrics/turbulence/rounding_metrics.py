"""Paired diagnostics for the synthetic turbulence cascade."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import fft
import torch as tn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from metrics.turbulence.qttcascade import gen_qTT_cascade_3d
from metrics.turbulence.absolute_divergence import (
    dense_absolute_divergence, sampled_absolute_divergence, tucker_full_derivative,
)
from metrics.turbulence.sampled_divergence import (
    _add_cell_derivative,
    morton_evaluator,
    sampled_diagnostics,
    tucker_evaluator,
)
from src.qtt_interpolation.comb import (
    comb_max_rank,
    combqtt_full,
    gen_comb_cascade_3d,
    get_R,
)


def morton_full(field, derivative_axis=None, samples_per_cell=None):
    """Reconstruct in xyz order, contracting small blocks of fine Morton bits."""
    cores = field.cores
    bits = len(cores) // 3
    split_bits = bits // 2
    if samples_per_cell is not None:
        split_bits = min(split_bits, bits - samples_per_cell.bit_length() + 1)
    split = 3 * split_bits
    left = cores[0][0]
    for core in cores[1:split]:
        left = left @ core.flatten(1)
        left = left.reshape(-1, core.shape[-1])
    right = cores[-1][:, :, 0]
    for core in reversed(cores[split:-1]):
        right = (core.flatten(0, 1) @ right).reshape(core.shape[0], -1)

    if derivative_axis is not None:
        tail_depth = len(cores) - split
        side = 2**(tail_depth // 3)
        axes = [0] + [site for axis in range(3) for site in range(axis + 1, tail_depth + 1, 3)]
        xyz = right.numpy().reshape((-1,) + (2,) * tail_depth).transpose(axes)
        xyz = xyz.reshape(-1, side, side, side)
        derivative = np.zeros_like(xyz)
        _add_cell_derivative(xyz, derivative_axis + 1, 2**bits, samples_per_cell, derivative)
        right = tn.from_numpy(derivative.reshape((-1,) + (2,) * tail_depth)
                             .transpose(np.argsort(axes)).reshape(right.shape))

    prefix = min(split_bits, max(0, bits - 7))
    fine_bits = bits - prefix
    block_size = 2**fine_bits
    rows_per_block = 2**(split - 3 * prefix)
    xyz_order = [site for axis in range(3) for site in range(axis, 3 * fine_bits, 3)]
    result = left.new_empty((2**bits,) * 3)
    for code in range(8**prefix):
        xyz = [0, 0, 0]
        for bit in range(prefix):
            for axis in range(3):
                xyz[axis] |= ((code >> (3 * bit + 2 - axis)) & 1) << bit
        slices = tuple(slice(i * block_size, (i + 1) * block_size) for i in xyz)
        start = code * rows_per_block
        block = (left[start:start + rows_per_block] @ right).reshape((2,) * (3 * fine_bits))
        result[slices] = block.permute(xyz_order).reshape((block_size,) * 3)
    return result.numpy()


def periodic_flatness(field, workers):
    """All longitudinal separations via periodic correlations along x."""
    n = field.shape[0]
    fourth = np.zeros(n // 2 + 1)
    second = np.zeros_like(fourth)
    # Bound the temporary FFT workspaces independently of the grid size.
    width = max(1, 2**21 // n**2)
    for start in range(0, n, width):
        slab = np.ascontiguousarray(field[:, start:start + width, :].transpose(1, 2, 0))
        square = slab**2
        value_hat = fft.rfft(slab, axis=-1, workers=workers)
        squared_hat = fft.rfft(square, axis=-1, workers=workers)
        cubed_hat = fft.rfft(square * slab, axis=-1, workers=workers)
        power = np.sum(np.abs(value_hat)**2, axis=(0, 1))
        second += power
        fourth += np.sum(
            6 * np.abs(squared_hat)**2 - 8 * (cubed_hat.conj() * value_hat).real,
            axis=(0, 1))
    c2 = fft.irfft(second)
    c4 = fft.irfft(fourth)
    increments2 = 2 * (c2[0] - c2[1:n // 2 + 1]) / n**3
    increments4 = (c4[1:n // 2 + 1] - c4[0]) / n**3
    return np.divide(increments4, increments2**2, out=np.zeros_like(increments2),
                     where=increments2 > 0)



def sampled_flatness(evaluate, n, samples, seed, batch_size):
    """Estimate longitudinal flatness at logarithmically spaced grid separations."""
    separations = np.unique(np.rint(np.geomspace(1, n // 2, 24)).astype(np.int64))
    origins = np.random.default_rng(seed).integers(0, n, size=(samples, 3))
    squares = np.empty((len(separations), samples))
    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        points = origins[start:stop]
        shifted = np.broadcast_to(points, (len(separations), len(points), 3)).copy()
        shifted[:, :, 0] = (points[:, 0] + separations[:, None]) % n
        increments = evaluate(shifted.reshape(-1, 3)).reshape(shifted.shape[:2]) - evaluate(points)
        squares[:, start:stop] = increments**2
        print(f'Sampled flatness at {stop:,} / {samples:,} points', flush=True)

    fourth = squares**2
    mean_square = squares.mean(axis=1, keepdims=True)
    mean_fourth = fourth.mean(axis=1, keepdims=True)
    flatness = mean_fourth / mean_square**2
    influence = (fourth - mean_fourth) / mean_square**2
    influence -= 2 * flatness * (squares - mean_square) / mean_square
    error = influence.std(axis=1, ddof=1) / np.sqrt(samples)
    return {
        'separation': (separations / n).tolist(),
        'value': flatness[:, 0].tolist(),
        'mc_se': error.tolist(),
        'sample_count': samples,
        'sample_seed': seed,
    }


def spectral_diagnostics(before, after, reconstruct, n, workers, *, figure_metrics=True):
    """Measure the two sampled fields and their difference on the periodic unit cube.

    The gradient uses Fourier differentiation with the directional Nyquist
    coefficient set to zero. The denominator is the Frobenius RMS of the
    corresponding velocity gradient. The change uses a transform of the
    real-space difference, so a small rounding signal survives a large
    discretization residual in the original sampled field.
    """
    shape = (n, n, n // 2 + 1)
    div_after = np.zeros(shape, dtype=np.complex128)
    div_change = np.zeros_like(div_after)
    k = 2 * np.pi * fft.fftfreq(n, d=1 / n)
    k_half = 2 * np.pi * fft.rfftfreq(n, d=1 / n)
    derivative = k.copy()
    derivative[n // 2] = 0
    derivative_half = k_half.copy()
    derivative_half[-1] = 0
    multiplicity = np.ones(n // 2 + 1)
    multiplicity[1:-1] = 2
    axes = (derivative[:, None, None], derivative[None, :, None], derivative_half)
    n_slab = max(1, 2**20 // (n * shape[-1]))
    slabs = [slice(start, min(start + n_slab, n)) for start in range(0, n, n_slab)]

    gradient_before = gradient_after = speed_before = speed_after = speed_change = 0.
    if figure_metrics:
        edges = np.linspace(0, np.sqrt(3) * k_half[-1], n // 2 + 1)
        energy = np.zeros(n // 2)

    for axis, (before_field, after_field) in enumerate(zip(before, after, strict=True)):
        after_grid = reconstruct(after_field)
        if figure_metrics and axis == 0:
            flatness = periodic_flatness(after_grid, workers)
        delta_grid = reconstruct(before_field)
        # Reconstruction returns independent storage for every call.
        np.subtract(after_grid, delta_grid, out=delta_grid)
        after_hat = fft.rfftn(after_grid, norm='forward', workers=workers)
        del after_grid
        change_hat = fft.rfftn(delta_grid, norm='forward', workers=workers)
        del delta_grid

        for band in slabs:
            a = after_hat[band]
            d = change_hat[band]
            directional_k = axes[0][band] if axis == 0 else axes[axis]
            div_after[band] += directional_k * a
            div_change[band] += directional_k * d
            after_power = np.abs(a)**2 * multiplicity
            before_power = np.abs(a - d)**2 * multiplicity
            gradient_k2 = axes[0][band]**2 + axes[1]**2 + axes[2]**2
            speed_after += after_power.sum()
            speed_before += before_power.sum()
            speed_change += np.sum(np.abs(d)**2 * multiplicity)
            gradient_after += np.sum(gradient_k2 * after_power)
            gradient_before += np.sum(gradient_k2 * before_power)
            if figure_metrics:
                radius = np.sqrt(k[band, None, None]**2 + k[None, :, None]**2 + k_half**2)
                shell = (radius / edges[1]).astype(np.intp)
                np.minimum(shell, n // 2 - 1, out=shell)
                energy += np.bincount(
                    shell.ravel(), weights=after_power.ravel() / 2, minlength=n // 2)
        del a, d, after_hat, change_hat
        print(f'FFT diagnostics complete for component {"xyz"[axis]}', flush=True)

    norm_before = norm_after = norm_change = 0.
    for band in slabs:
        a = div_after[band]
        d = div_change[band]
        norm_after += np.sum(np.abs(a)**2 * multiplicity)
        norm_before += np.sum(np.abs(a - d)**2 * multiplicity)
        norm_change += np.sum(np.abs(d)**2 * multiplicity)

    def relative(numerator, denominator):
        return float(np.sqrt(numerator / denominator)) if denominator else None

    results = {
        'divergence_rms_before': float(np.sqrt(norm_before)),
        'divergence_rms_after': float(np.sqrt(norm_after)),
        'divergence_rms_change': float(np.sqrt(norm_change)),
        'divergence_relative_before': relative(norm_before, gradient_before),
        'divergence_relative_after': relative(norm_after, gradient_after),
        'divergence_relative_change': relative(norm_change, gradient_before),
        'gradient_rms_before': float(np.sqrt(gradient_before)),
        'gradient_rms_after': float(np.sqrt(gradient_after)),
        'velocity_rms_before': float(np.sqrt(speed_before)),
        'velocity_rms_after': float(np.sqrt(speed_after)),
        'velocity_relative_change': relative(speed_change, speed_before),
    }
    if figure_metrics:
        results['energy_spectrum'] = {
            'k': ((edges[:-1] + edges[1:]) / 2).tolist(),
            'E_k': (energy / np.diff(edges)).tolist(),
        }
        results['flatness'] = {
            'separation': (np.arange(1, n // 2 + 1) / n).tolist(),
            'value': flatness.tolist(),
        }
    return results


def structure(fields, encoding, n):
    sizes = []
    ranks = []
    for field in fields:
        if encoding == 'interleaved':
            ranks.append(max(field.R))
            sizes.append(sum(core.numel() for core in field.cores))
        else:
            ranks.append(comb_max_rank(field))
            sizes.append(sum(core.numel() for branch in field for core in branch))
    return {
        'max_ranks': ranks,
        'parameters': sizes,
        'compression': [size / n**3 for size in sizes],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('encoding', choices=('interleaved', 'tucker'))
    parser.add_argument('--scales', type=int, default=10)
    parser.add_argument('--levels', type=int, help='exclusive upper limit for cascade octaves')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--eps', type=float)
    parser.add_argument('--final-eps', type=float, help='override the last velocity round for QTT-T')
    parser.add_argument('--final-round-only', action='store_true',
                        help='skip intermediate velocity rounds for QTT-T')
    parser.add_argument('--no-interpolation-truncation', action='store_true',
                        help='use exact labeled spline interpolation')
    parser.add_argument('--nrank', type=int)
    parser.add_argument('--rrank', type=int, default=250)
    parser.add_argument('--legacy', action='store_true')
    octave_mode = parser.add_mutually_exclusive_group()
    octave_mode.add_argument('--manuscript-octaves', action='store_true',
                             help='draw binary rank-nrank octaves directly for QTT-I')
    octave_mode.add_argument('--grouped-octaves', action='store_true',
                             help='draw rank-nrank octaves with physical dimension eight and split them into binary cores')
    octave_mode.add_argument('--capped-octaves', type=int, nargs='?', const=5, metavar='RANK',
                             help='cap grouped QTT octave ranks without rescaling their variance (default cap 5)')
    parser.add_argument('--ranks-only', action='store_true')
    parser.add_argument('--bond-ranks', action='store_true',
                        help='save each final spatial bond rank for every velocity component')
    parser.add_argument('--packed-storage-samples', type=int, metavar='COUNT',
                        help='measure packed storage at fixed ranks and check COUNT grid points')
    parser.add_argument('--divergence-only', action='store_true')
    parser.add_argument('--absolute-divergence', action='store_true',
                        help='compute mean absolute divergence with the cell-local derivative')
    parser.add_argument('--samples', type=int, help='measure divergence on uniform grid samples')
    parser.add_argument('--flatness-samples', type=int, help='estimate flatness without a dense grid')
    parser.add_argument('--sample-seed', type=int, default=0)
    parser.add_argument('--sample-batch', type=int, default=8192)
    parser.add_argument('--cell-cubic', action='store_true',
                        help='differentiate a cubic within each finest spline cell')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '2'))
    tn.set_num_threads(workers)
    tn.set_num_interop_threads(1)

    if args.capped_octaves is not None and args.capped_octaves < 1:
        parser.error('the coarse rank cap must be positive')
    if args.packed_storage_samples is not None and (
            not args.ranks_only or args.packed_storage_samples < 1):
        parser.error('--packed-storage-samples requires --ranks-only and a positive count')
    interleaved = args.encoding == 'interleaved'
    if (args.manuscript_octaves or args.grouped_octaves or args.capped_octaves) and not interleaved:
        parser.error('octave initialization options apply to QTT-interleaved only')
    eps = args.eps if args.eps is not None else (1e-8 if interleaved else 1e-12)
    if args.final_eps is not None and (interleaved or args.final_eps <= 0):
        parser.error('--final-eps requires QTT-T and a positive tolerance')
    if args.final_round_only and interleaved:
        parser.error('--final-round-only applies to QTT-T only')
    final_eps = eps if args.final_eps is None else args.final_eps
    nrank = args.nrank if args.nrank is not None else (10 if interleaved else 20)
    n = 2**args.scales
    levels = args.scales if args.levels is None else args.levels
    if not 3 <= levels <= args.scales or eps <= 0:
        parser.error('require 3 <= levels <= scales and a positive rounding tolerance')
    samples_per_cell = 2**(args.scales - levels + 1)
    if args.samples is not None and (args.samples < 2 or args.sample_batch < 1):
        parser.error('require at least two samples and a positive sample batch size')
    flatness_only = args.flatness_samples is not None
    if flatness_only and (args.flatness_samples < 2 or args.sample_batch < 1):
        parser.error('sampled flatness requires at least two samples and a positive batch size')
    if flatness_only and (args.samples is not None or args.ranks_only or args.divergence_only
                          or args.absolute_divergence):
        parser.error('--flatness-samples selects its own diagnostic')
    if args.cell_cubic and (args.samples is None or samples_per_cell < 4):
        parser.error('--cell-cubic requires --samples and at least four samples per finest cell')
    if args.absolute_divergence and (args.ranks_only or samples_per_cell < 4):
        parser.error('--absolute-divergence requires at least four grid points per finest cell')
    if args.no_interpolation_truncation and args.legacy:
        parser.error('--no-interpolation-truncation requires labeled interpolation')

    interpolation_eps = 0. if args.no_interpolation_truncation else min(eps, 1e-14)
    config = dict(Nscales=args.scales, nrank=nrank, levels=levels, seed=args.seed, epsilon=1.,
                  eps=eps, var=1., order=2, field='velocity',
                  return_pre_round=not flatness_only, labeled_tti=not args.legacy,
                  interpolation_eps=interpolation_eps)
    start = perf_counter()
    if interleaved:
        fields = gen_qTT_cascade_3d(
            manuscript_octaves=args.manuscript_octaves, grouped_octaves=args.grouped_octaves,
            capped_octaves=args.capped_octaves is not None, coarse_rank_cap=args.capped_octaves or 5,
            **config)
        reconstruct = morton_full
    else:
        fields = gen_comb_cascade_3d(rrank=args.rrank, final_eps=final_eps,
                                     round_each_octave=not args.final_round_only, **config)

        def reconstruct(field):
            return combqtt_full(field).detach().numpy()

    if flatness_only:
        after = fields
    else:
        before, after = fields
    results = {
        'encoding': args.encoding,
        'interpolation': 'legacy' if args.legacy else 'labeled',
        'octave_variance_normalized': interleaved and not (
            args.manuscript_octaves or args.grouped_octaves or args.capped_octaves),
        'manuscript_octaves': args.manuscript_octaves,
        'grouped_octaves': args.grouped_octaves,
        'coarse_rank_cap': (args.capped_octaves or 5) if interleaved and not (
            args.manuscript_octaves or args.grouped_octaves) else None,
        'scales': args.scales,
        'levels': levels,
        'seed': args.seed,
        'grid_size': n,
        'box_length': 1,
        'rounding_tolerance': final_eps,
        'interpolation_tolerance': eps if args.legacy else interpolation_eps,
        'earlier_rounding_tolerance': eps if not interleaved and not args.final_round_only else None,
        'nrank': nrank,
        'rrank': args.rrank if not interleaved else None,
        'cascade_seconds': perf_counter() - start,
        'after': structure(after, args.encoding, n),
    }
    if not flatness_only:
        results['before'] = structure(before, args.encoding, n)
    if args.bond_ranks:
        results['after']['bond_ranks'] = [
            [field.R[1:-1]] if interleaved else [get_R(branch)[1:-1] for branch in field]
            for field in after
        ]
    print(json.dumps(results), flush=True)
    if args.packed_storage_samples is not None:
        from metrics.turbulence.gauge_storage import gauge_storage

        del before, fields
        packing_start = perf_counter()
        results['packed_storage'] = gauge_storage(
            after, args.encoding, n, args.packed_storage_samples, args.sample_seed,
        )
        results['packed_storage']['seconds'] = perf_counter() - packing_start
    if args.absolute_divergence:
        results.update(levels=levels, grid_cell_count=n**3, samples_per_finest_cell=samples_per_cell,
                       sample_derivative='cell_cubic', sample_count=args.samples)
        if args.samples is not None:
            results['sample_seed'] = args.sample_seed
            points = np.random.default_rng(args.sample_seed).integers(0, n, size=(args.samples, 3))
        for stage, velocity in (('before', before), ('after', after)):
            key = f'divergence_mean_abs_{stage}'
            if args.samples is None:
                derivative = morton_full if interleaved else tucker_full_derivative
                results[key] = dense_absolute_divergence(velocity, derivative, n, samples_per_cell)
            else:
                results[key], results[key + '_mc_se'] = sampled_absolute_divergence(
                    velocity, args.encoding, points, n, samples_per_cell, args.sample_batch)
            print(f'{key} = {results[key]:.8e}', flush=True)
    elif args.samples is not None:
        def evaluators(fields):
            if interleaved:
                return [morton_evaluator(field) for field in fields]
            return [tucker_evaluator(field) for field in fields]

        results['levels'] = levels
        results.update(sampled_diagnostics(
            evaluators(before), evaluators(after), n, samples=args.samples,
            seed=args.sample_seed, batch_size=args.sample_batch,
            samples_per_cell=samples_per_cell if args.cell_cubic else None))
    elif flatness_only:
        evaluate = morton_evaluator(after[0]) if interleaved else tucker_evaluator(after[0])
        results['flatness'] = sampled_flatness(
            evaluate, n, args.flatness_samples, args.sample_seed, args.sample_batch)
    elif not args.ranks_only:
        results.update(spectral_diagnostics(
            before, after, reconstruct, n, workers, figure_metrics=not args.divergence_only))
    results['total_seconds'] = perf_counter() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    temporary.replace(args.output)


if __name__ == '__main__':
    main()
