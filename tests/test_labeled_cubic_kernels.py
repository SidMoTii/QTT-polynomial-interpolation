"""Independent audit of shared coarse/fine TT construction for cubic kernels."""

from contextlib import ExitStack
import unittest
from unittest.mock import patch

import numpy as np
import torch as tn
import torchtt as tntt

from src.qtt_interpolation import int_tools


KERNELS = {
    'keys': ('quadratic', (-1, 0, 1, 2)),
    'bspline': ('quadratic', (-1, 0, 1, 2)),
    'six_tap': ('cubic', (-2, -1, 0, 1, 2, 3)),
}


def dense_ghost_shifts(values, endpoint, offsets, degree):
    """Extrapolate ghost samples using independent scalar polynomial fits."""
    n = len(values)
    left = np.polynomial.Polynomial.fit(
        np.arange(degree + 1), values[:degree + 1], degree).convert()
    right = np.polynomial.Polynomial.fit(
        np.arange(-degree, 1), np.r_[values[-degree:], endpoint], degree).convert()

    def sample(index):
        if index < 0:
            return left(index)
        if index >= n:
            return right(index - n)
        return values[index]

    return np.array([[sample(i + shift) for shift in offsets] for i in range(n)])


def kernel_derivative(distance, kernel, order):
    """Evaluate radial kernels directly, including right-cell limits at knots."""
    t = np.abs(distance)
    sign = np.sign(distance)
    # Keys is only C1. At a knot, use x -> x+ consistently with u in [0,1).
    below = lambda bound: (t < bound) | ((t == bound) & (distance < 0))
    if kernel == 'keys':
        if order == 0:
            inner = 1 - 2.5*t*t + 1.5*t*t*t
            outer = 2 - 4*t + 2.5*t*t - 0.5*t*t*t
        elif order == 1:
            inner = sign*(-5*t + 4.5*t*t)
            outer = sign*(-4 + 5*t - 1.5*t*t)
        else:
            inner = -5 + 9*t
            outer = 5 - 3*t
        return np.where(below(1), inner, np.where(below(2), outer, 0))
    if kernel == 'bspline':
        if order == 0:
            inner, outer = 2/3 - t*t + t*t*t/2, (2-t)**3/6
        elif order == 1:
            inner, outer = sign*(-2*t + 1.5*t*t), -sign*(2-t)**2/2
        else:
            inner, outer = -2 + 3*t, 2-t
        return np.where(t < 1, inner, np.where(t < 2, outer, 0))
    if kernel == 'six_tap':
        if order == 0:
            inner = (15 - 27*t*t + 14*t*t*t)/18
            middle = (69 - 117*t + 63*t*t - 11*t*t*t)/36
            outer = -(3-t)**3/36
        elif order == 1:
            inner = sign*(-3*t + 7*t*t/3)
            middle = sign*(-117 + 126*t - 33*t*t)/36
            outer = sign*(3-t)**2/12
        else:
            inner = -3 + 14*t/3
            middle = (126 - 66*t)/36
            outer = -(3-t)/6
        return np.where(t < 1, inner,
                        np.where(t < 2, middle, np.where(t < 3, outer, 0)))
    raise ValueError(kernel)


class LabeledCubicKernelsTest(unittest.TestCase):
    def prepare(self, coarse, target, endpoint, kernel):
        raw = int_tools.qtt_I_1D_prepare(
            coarse, target, endpoint, kernel=kernel,
            boundary=KERNELS[kernel][0])
        return int_tools.qtt_I_1D_round_coarse(raw, eps=1e-14)

    def test_single_dense_svd_shared_by_all_kernels_and_no_fine_coarse_work(self):
        ni = 4
        n = 2**ni
        x = tn.arange(n, dtype=tn.float64)/n
        samples = 1 + x + tn.sin(2*x)
        endpoint = tn.tensor(2 + np.sin(2), dtype=tn.float64)
        dense_decompositions, round_shapes = [], []
        original_init, original_round = tntt.TT.__init__, tntt.TT.round

        def audited_init(instance, source, *args, **kwargs):
            if tn.is_tensor(source):
                shape = kwargs.get('shape', args[0] if args else source.shape)
                if shape is not None and len(shape) > 1:
                    dense_decompositions.append(tuple(source.shape))
            original_init(instance, source, *args, **kwargs)

        def audited_round(instance, *args, **kwargs):
            round_shapes.append(tuple(instance.N))
            return original_round(instance, *args, **kwargs)

        with patch.object(tntt.TT, '__init__', audited_init), \
                patch.object(tntt.TT, 'round', audited_round), \
                patch.object(tntt.TT, 'full', side_effect=AssertionError('dense reconstruction')):
            coarse = tntt.TT(samples, [2]*ni, eps=1e-14)
            shared_four = None
            for kernel, (_, offsets) in KERNELS.items():
                begin = len(round_shapes)
                if kernel == 'bspline':
                    prepared = dict(shared_four, kernel='bspline')
                    self.assertIs(prepared['coarse_block'], shared_four['coarse_block'])
                    self.assertEqual(round_shapes[begin:], [])
                else:
                    prepared = self.prepare(coarse, ni+1, endpoint, kernel)
                    if kernel == 'keys':
                        shared_four = prepared
                    self.assertEqual(
                        round_shapes[begin:],
                        [tuple([2]*ni+[len(offsets)])])
                label_count = len(offsets)
                self.assertEqual(prepared['coarse_block'].N, [2]*ni+[label_count])
                for extra_modes in (1, 3):
                    prepared['nc'] = extra_modes
                    prepared['fscale'] = ni + extra_modes
                    for q in (0, 1, 2):
                        with self.subTest(kernel=kernel, extra_modes=extra_modes, order=q):
                            with ExitStack() as stack:
                                for name in ('L_qtt', 'R_qtt', 'dmpo', 'dmps'):
                                    stack.enter_context(patch.object(
                                        int_tools, name,
                                        side_effect=AssertionError('coarse work during fine construction')))
                                start = len(round_shapes)
                                tails = int_tools.qtt_I_1D_polynomial_tails(
                                    prepared, q, eps=1e-14)
                                self.assertEqual(
                                    round_shapes[start:],
                                    [tuple([label_count]+[2]*extra_modes)])
                                with patch.object(tntt.TT, 'round', side_effect=AssertionError('final round')):
                                    result = int_tools.qtt_I_1D_from_prepared(
                                        prepared, q, eps=1e-14, polynomial_tails=tails)
                                self.assertEqual(result.N, [2]*(ni+extra_modes))
        self.assertEqual(dense_decompositions, [(n,)])
        self.assertEqual(round_shapes.count(tuple([2]*ni+[4])), 1)
        self.assertEqual(round_shapes.count(tuple([2]*ni+[6])), 1)

    def test_all_boundary_shifts_and_outputs_against_dense_kernel(self):
        ni = 4
        n = 2**ni
        values = np.random.default_rng(946).normal(size=n)
        endpoint = 0.271
        coarse = tntt.TT(tn.tensor(values), [2]*ni, eps=1e-14)
        for kernel, (boundary, offsets) in KERNELS.items():
            expected_shifts = dense_ghost_shifts(
                values, endpoint, offsets, 2 if boundary == 'quadratic' else 3)
            prepared = self.prepare(coarse, ni+1, endpoint, kernel)
            tn.testing.assert_close(
                prepared['coarse_block'].full().reshape(n, len(offsets)),
                tn.tensor(expected_shifts), rtol=2e-11, atol=2e-11)
            for extra_modes in (1, 3):
                prepared['nc'] = extra_modes
                prepared['fscale'] = ni + extra_modes
                u = np.arange(2**extra_modes)/2**extra_modes
                for q in (0, 1, 2):
                    with self.subTest(kernel=kernel, extra_modes=extra_modes, order=q):
                        weights = kernel_derivative(
                            u[:, None] - np.array(offsets)[None, :], kernel, q)
                        expected = (expected_shifts @ weights.T).reshape(-1)*n**q
                        tails = int_tools.qtt_I_1D_polynomial_tails(prepared, q, eps=1e-14)
                        result = int_tools.qtt_I_1D_from_prepared(
                            prepared, q, eps=1e-14, polynomial_tails=tails)
                        tn.testing.assert_close(
                            result.full().reshape(-1)*n**q, tn.tensor(expected),
                            rtol=3e-10, atol=3e-9)

    def test_polynomial_reproduction_and_unfiltered_bspline_bias(self):
        ni, extra_modes = 4, 3
        n = 2**ni
        x = tn.arange(n, dtype=tn.float64)/n
        xf = tn.arange(n*2**extra_modes, dtype=tn.float64)/(n*2**extra_modes)
        for kernel in KERNELS:
            if kernel == 'six_tap':
                value = lambda x: 1+2*x-3*x*x+x*x*x
                reference = (value(xf), 2-6*xf+3*xf*xf, -6+6*xf)
            else:
                value = lambda x: 1+2*x-3*x*x
                bias = -1/n**2 if kernel == 'bspline' else 0.0
                reference = (value(xf)+bias, 2-6*xf, -6*tn.ones_like(xf))
            coarse = tntt.TT(value(x), [2]*ni, eps=1e-14)
            endpoint = value(tn.tensor(1., dtype=tn.float64))
            prepared = self.prepare(coarse, ni+extra_modes, endpoint, kernel)
            for q in (0, 1, 2):
                with self.subTest(kernel=kernel, order=q):
                    tails = int_tools.qtt_I_1D_polynomial_tails(prepared, q, eps=1e-14)
                    result = int_tools.qtt_I_1D_from_prepared(
                        prepared, q, eps=1e-14, polynomial_tails=tails)
                    tn.testing.assert_close(
                        result.full().reshape(-1)*n**q, reference[q],
                        rtol=1e-9, atol=1e-9)

    def test_matches_previous_kernel_formulas_for_all_derivative_orders(self):
        ni = 4
        n = 2**ni
        x = tn.arange(n, dtype=tn.float64)/n
        value = lambda x: tn.exp(x) + tn.sin(3*x)
        coarse = tntt.TT(value(x), [2]*ni, eps=1e-14)
        endpoint = value(tn.tensor(1., dtype=tn.float64))
        for extra_modes in (1, 3):
            target = ni + extra_modes
            for kernel in KERNELS:
                prepared = self.prepare(coarse, target, endpoint, kernel)
                for q in (0, 1, 2):
                    with self.subTest(kernel=kernel, extra_modes=extra_modes, order=q):
                        tails = int_tools.qtt_I_1D_polynomial_tails(prepared, q, eps=1e-14)
                        result = int_tools.qtt_I_1D_from_prepared(
                            prepared, q, eps=1e-14, polynomial_tails=tails)
                        if kernel == 'six_tap':
                            reference = int_tools.qtt_I_1D_6tap(
                                coarse, target, endpoint, eps=1e-14,
                                p_derivative=q, boundary='periodic_corrected')
                        else:
                            reference = int_tools.qtt_I_1D(
                                coarse, target, endpoint, eps=1e-14,
                                order=1 if kernel == 'keys' else 2,
                                p_derivative=q, boundary='periodic_corrected',
                                boundary_correction='quadratic')
                        tn.testing.assert_close(
                            n**q*result.full(), n**q*reference.full(),
                            rtol=2e-9, atol=2e-9)


if __name__ == '__main__':
    unittest.main()
