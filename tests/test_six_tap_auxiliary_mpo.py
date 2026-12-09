"""Audit the single dense TT-SVD, labeled MPO shifts, and label contraction."""

import unittest
from unittest.mock import patch

import torch as tn
import torchtt as tntt

from src.qtt_interpolation.int_tools import (
    qtt_I_1D_6tap_from_prepared,
    qtt_I_1D_6tap_polynomial_tails,
    qtt_I_1D_6tap_prepare,
    qtt_I_1D_6tap_round_coarse,
)


class SixTapAuxiliaryMPOTest(unittest.TestCase):
    def test_one_dense_svd_cubic_boundaries_and_both_tail_depths(self):
        ni = 5
        n = 2**ni
        x = tn.arange(n, dtype=tn.float64) / n

        def cubic(x):
            return 1 + 2*x - 3*x*x + x*x*x

        dense_sources = []
        original_init = tntt.TT.__init__

        def audited_init(instance, source, *args, **kwargs):
            if tn.is_tensor(source):
                shape = kwargs.get('shape', args[0] if args else source.shape)
                # A tail with one mode is a two-value core, wrapped without
                # any SVD.  Only tensors split across modes invoke TT-SVD.
                if shape is not None and len(shape) > 1:
                    dense_sources.append(tuple(source.shape))
            original_init(instance, source, *args, **kwargs)

        with patch.object(tntt.TT, '__init__', audited_init):
            coarse = tntt.TT(cubic(x), [2]*ni, eps=1e-14)
            raw = qtt_I_1D_6tap_prepare(
                coarse, ni+1, tn.tensor(1., dtype=tn.float64), eps=1e-14)
            prepared = qtt_I_1D_6tap_round_coarse(raw, eps=1e-14)
            block = prepared['coarse_block']
            expected_shifts = tn.stack(
                [cubic(x+shift/n) for shift in (-2, -1, 0, 1, 2, 3)], dim=1)
            tn.testing.assert_close(
                block.full().reshape(n, 6), expected_shifts,
                rtol=1e-12, atol=1e-12)

            for extra_modes in (1, 3):
                prepared['nc'] = extra_modes
                target = ni + extra_modes
                xf = tn.arange(2**target, dtype=tn.float64) / 2**target
                references = (cubic(xf), 2-6*xf+3*xf*xf, -6+6*xf)
                for q in (0, 1, 2):
                    with self.subTest(extra_modes=extra_modes, derivative=q):
                        tails = qtt_I_1D_6tap_polynomial_tails(
                            prepared, q, eps=1e-14)
                        self.assertEqual(tails.N[0], 6)
                        with patch.object(
                                tntt.TT, 'round',
                                side_effect=AssertionError('unexpected final round')):
                            result = qtt_I_1D_6tap_from_prepared(
                                prepared, q, eps=1e-14, polynomial_tails=tails)
                        self.assertEqual(result.N, [2]*target)
                        tn.testing.assert_close(
                            n**q * result.full().reshape(-1), references[q],
                            rtol=1e-9, atol=1e-9)

        self.assertEqual(dense_sources, [(n,)])


if __name__ == '__main__':
    unittest.main()
