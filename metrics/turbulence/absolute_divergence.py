"""Mean absolute divergence on the grid or on uniform samples of it."""

import numpy as np
from scipy.sparse import csc_matrix

from src.qtt_interpolation.qtt_morton_cross import contract_binary_side

from .sampled_divergence import _add_cell_derivative, tucker_axis_factors, tucker_evaluator


def dense_absolute_divergence(fields, reconstruct_derivative, n, cell_size):
    divergence = np.zeros((n, n, n))
    for axis, field in enumerate(fields):
        divergence += reconstruct_derivative(field, axis, cell_size)
    np.abs(divergence, out=divergence)
    return float(divergence.mean())


def tucker_full_derivative(field, axis, cell_size):
    n = 2**(len(field[0]) - 1)
    coordinates = np.arange(n)
    factors = tucker_axis_factors(field, axis, n, cell_size)
    heads = [branch[0][0].detach().numpy() for branch in field]
    left = factors[0](coordinates) @ heads[0].T
    right = (factors[2](coordinates) @ heads[2].T).T
    middle = (factors[1](coordinates) @ heads[1].T).reshape(n, left.shape[1], right.shape[0])
    return ((left @ middle) @ right).transpose(1, 0, 2)


def _morton_codes(bits, reverse=False):
    coordinates = np.arange(2**bits, dtype=np.int64)
    table = np.zeros_like(coordinates)
    for bit in range(bits):
        shift = bits - 1 - bit if reverse else bit
        table |= ((coordinates >> bit) & 1) << (3 * shift)
    x_shift, z_shift = (0, 2) if reverse else (2, 0)

    def pack(points):
        x, y, z = points.T
        return (table[x] << x_shift) | (table[y] << 1) | (table[z] << z_shift)

    return pack


def _core_matrices(cores):
    matrices = []
    for core in cores:
        digits = []
        for digit in (0, 1):
            plane = core[:, digit, :]
            if plane.size >= 4096 and np.count_nonzero(plane) * 8 < plane.size:
                plane = csc_matrix(plane)
            digits.append(plane)
        matrices.append(digits)
    return matrices


def morton_derivative_evaluator(field, axis, n, cell_size, *, exploit_zeros=True):
    cores = [core.detach().numpy() for core in field.cores]
    tail_bits = cell_size.bit_length() - 1
    tail_depth = 3 * tail_bits
    split = min(len(cores) // 2, len(cores) - tail_depth)
    right_depth = len(cores) - split
    right = [core.transpose(2, 1, 0) for core in reversed(cores[split:])]
    tail = contract_binary_side(right[:tail_depth], np.arange(cell_size**3))
    offsets = np.indices((cell_size,) * 3).reshape(3, -1).T
    codes = _morton_codes(tail_bits, reverse=True)(offsets)
    tail_grid = tail[codes].reshape(cell_size, cell_size, cell_size, -1)
    derivative_tail = np.zeros_like(tail_grid)
    _add_cell_derivative(tail_grid, axis, n, cell_size, derivative_tail)
    tail[codes] = derivative_tail.reshape(tail.shape)
    pack = _morton_codes(len(cores) // 3)
    pack_reversed = _morton_codes(len(cores) // 3, reverse=True)
    batch_size = max(1, 2**21 // tail.shape[1])
    left_matrices = _core_matrices(cores[:split]) if exploit_zeros else None
    right_matrices = _core_matrices(right[tail_depth:]) if exploit_zeros else None

    def evaluate(points):
        rhs, right_inverse = contract_binary_side(
            right[tail_depth:], pack_reversed(points) >> split,
            return_inverse=True, prefix_states=tail, matrices=right_matrices)
        if not split:
            return rhs[right_inverse, 0]
        lhs, left_inverse = contract_binary_side(
            cores[:split], pack(points) >> right_depth, return_inverse=True, matrices=left_matrices)
        values = np.empty(len(points), dtype=lhs.dtype)
        for start in range(0, len(points), batch_size):
            rows = slice(start, start + batch_size)
            values[rows] = np.einsum('ij,ij->i', lhs[left_inverse[rows]], rhs[right_inverse[rows]])
        return values

    return evaluate


def sampled_absolute_divergence(fields, encoding, points, n, cell_size, batch_size):
    divergence = np.zeros(len(points))
    for axis, field in enumerate(fields):
        if encoding == 'interleaved':
            evaluate = morton_derivative_evaluator(field, axis, n, cell_size)
            for start in range(0, len(points), batch_size):
                rows = slice(start, start + batch_size)
                divergence[rows] += evaluate(points[rows])
        else:
            evaluate = tucker_evaluator(field, derivative_axis=axis, n=n,
                                        samples_per_cell=cell_size)
            divergence += evaluate(points)
        print(f'Sampled divergence component {"xyz"[axis]} at {len(points):,} points', flush=True)
    np.abs(divergence, out=divergence)
    return float(divergence.mean()), float(divergence.std(ddof=1) / np.sqrt(len(points)))
