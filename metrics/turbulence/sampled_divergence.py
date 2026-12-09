"""Divergence from sampled QTT values and local derivative stencils."""

import numpy as np

from src.qtt_interpolation.qtt_morton_cross import contract_binary_side, evaluate_binary_tt


_CUBIC_WEIGHTS = np.array([
    [-11, 18, -9, 2], [-2, -3, 6, -1],
    [1, -6, 3, 2], [-2, 9, -18, 11],
])


def _add_cell_derivative(values, axis, n, cell_size, out):
    values = np.moveaxis(values, axis, 0)
    out = np.moveaxis(out, axis, 0)
    for offset in range(cell_size):
        first = min(max(offset - 1, 0), cell_size - 4)
        reference = values[first::cell_size]
        weights = _CUBIC_WEIGHTS[offset - first, 1:] * (n / 6)
        target = out[offset::cell_size]
        for shift, weight in enumerate(weights, start=1):
            target += weight * (values[first + shift::cell_size] - reference)


def _reverse_bits(coordinates, bits):
    codes = np.zeros_like(coordinates)
    for shift in range(bits):
        codes = (codes << 1) | ((coordinates >> shift) & 1)
    return codes


def morton_evaluator(field):
    cores = [core.detach().numpy() for core in field.cores]
    bits = len(cores) // 3
    shifts = np.arange(bits - 1, -1, -1)

    def evaluate(points):
        digits = ((points[:, None, :] >> shifts[None, :, None]) & 1)
        return evaluate_binary_tt(cores, digits.reshape(len(points), 3 * bits))

    return evaluate


def _tucker_branch_evaluator(branch, n, samples_per_cell):
    cores = [core.detach().numpy().transpose(2, 1, 0) for core in reversed(branch[1:])]
    bits = len(cores)
    tail_states = None
    if samples_per_cell is not None:
        # Differentiate the low-bit factors within a cell before contracting
        # the coarse cores. Differencing the full branch amplifies roundoff.
        tail_bits = samples_per_cell.bit_length() - 1
        tail_codes = _reverse_bits(np.arange(samples_per_cell), tail_bits)
        tail = contract_binary_side(cores[:tail_bits], tail_codes)
        derivative_tail = np.zeros_like(tail)
        _add_cell_derivative(tail, 0, n, samples_per_cell, derivative_tail)
        tail_states = derivative_tail[tail_codes]
        cores = cores[tail_bits:]

    def evaluate(coordinates):
        return contract_binary_side(cores, _reverse_bits(coordinates, bits),
                                    prefix_states=tail_states)

    return evaluate


def tucker_axis_factors(field, derivative_axis, n, samples_per_cell):
    return [_tucker_branch_evaluator(branch, n, samples_per_cell if axis == derivative_axis else None)
            for axis, branch in enumerate(field)]


def tucker_evaluator(field, *, derivative_axis=None, n=None, samples_per_cell=None):
    heads = [branch[0][0].detach().numpy() for branch in field]
    branches = tucker_axis_factors(field, derivative_axis, n, samples_per_cell)
    left_rank, right_rank = heads[0].shape[0], heads[2].shape[0]
    batch_size = max(1, 2**20 // (left_rank * right_rank))

    def evaluate(points):
        states = []
        inverse = []
        for coordinates, factor in zip(points.T, branches, strict=True):
            unique, indices = np.unique(coordinates, return_inverse=True)
            states.append(factor(unique))
            inverse.append(indices)
        left, middle, right = states
        ix, iy, iz = inverse
        left = left @ heads[0].T
        right = right @ heads[2].T
        ordered = np.argsort(iy, kind='stable')
        offsets = np.r_[0, np.bincount(iy, minlength=len(middle)).cumsum()]
        values = np.empty(len(points), dtype=left.dtype)

        for start in range(0, len(middle), batch_size):
            stop = min(start + batch_size, len(middle))
            matrices = (middle[start:stop] @ heads[1].T).reshape(
                -1, left_rank, right_rank)
            for y, matrix in enumerate(matrices, start):
                rows = ordered[offsets[y]:offsets[y + 1]]
                rotated = left[ix[rows]] @ matrix
                values[rows] = np.einsum('bi,bi->b', rotated, right[iz[rows]])
        return values

    return evaluate

def stencil(points, n, samples_per_cell):
    """Return sample coordinates and derivative weights for each axis."""
    coordinates = points.T
    if samples_per_cell is None:
        shifts = np.array([-2, -1, 1, 2])
        nodes = (coordinates[:, None, :] + shifts[None, :, None]) % n
        weights = np.broadcast_to(
            np.array([1, -8, 8, -1])[None, :, None], nodes.shape) * (n / 12)
    else:
        offset = coordinates % samples_per_cell
        first = coordinates - offset + np.clip(offset - 1, 0, samples_per_cell - 4)
        nodes = first[:, None, :] + np.arange(4)[None, :, None]
        weights = _CUBIC_WEIGHTS[coordinates - first].transpose(0, 2, 1) * (n / 6)
    requests = np.broadcast_to(points, (3, 4, len(points), 3)).copy()
    for axis in range(3):
        requests[axis, :, :, axis] = nodes[axis]
    return requests.reshape(-1, 3), weights


def estimate(numerator, denominator):
    """RMS or ratio of RMS values, with an IID Monte Carlo standard error."""
    scale = np.mean(denominator)
    if scale == 0:
        return None, None
    norm = np.sqrt(np.mean(numerator) / scale)
    if norm == 0:
        return 0., 0.
    scaled = numerator - norm**2 * denominator
    se = np.std(scaled, ddof=1) / (2 * norm * scale * np.sqrt(len(numerator)))
    return float(norm), float(se)


def sampled_diagnostics(before, after, n, *, samples, seed, batch_size,
                        samples_per_cell=None):
    """Estimate the pre-round, post-round, and paired-change divergences."""
    if samples < 2 or batch_size < 1:
        raise ValueError('at least two samples and a positive batch size are required')
    if samples_per_cell is not None and (samples_per_cell < 4 or n % samples_per_cell):
        raise ValueError('the local cubic stencil requires at least four samples per cell')
    points = np.random.default_rng(seed).integers(0, n, size=(samples, 3))
    divergence = np.zeros((3, samples))
    gradient = np.zeros((2, samples))

    def slopes(values, weights):
        # Remove a local constant before differencing to reduce cancellation.
        return np.sum(weights * (values - values[:, :1, :]), axis=1)

    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        band = slice(start, stop)
        requests, weights = stencil(points[band], n, samples_per_cell)
        for axis, (before_evaluate, after_evaluate) in enumerate(zip(before, after, strict=True)):
            b = before_evaluate(requests).reshape(weights.shape)
            a = after_evaluate(requests).reshape(weights.shape)
            grad_b = slopes(b, weights)
            grad_a = slopes(a, weights)
            divergence[0, band] += grad_b[axis]
            divergence[1, band] += grad_a[axis]
            divergence[2, band] += slopes(a - b, weights)[axis]
            gradient[0, band] += np.sum(grad_b**2, axis=0)
            gradient[1, band] += np.sum(grad_a**2, axis=0)
        print(f'Sampled divergence at {stop:,} / {samples:,} points', flush=True)

    result = {
        'sample_count': samples,
        'sample_seed': seed,
        'sample_derivative': 'cell_cubic' if samples_per_cell is not None else 'periodic_centered4',
        'samples_per_finest_cell': samples_per_cell,
    }
    for values, scale, stage in zip(divergence, gradient[[0, 1, 0]],
                                    ('before', 'after', 'change'), strict=True):
        squared = values**2
        for mode, denominator in (('rms', np.ones(samples)), ('relative', scale)):
            name = f'divergence_{mode}_{stage}'
            result[name], result[f'{name}_mc_se'] = estimate(squared, denominator)
    return result
