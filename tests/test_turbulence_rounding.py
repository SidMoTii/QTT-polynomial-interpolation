"""Regression checks for 3D periodic spline and paired velocity diagnostics."""

import unittest
from unittest.mock import patch

import numpy as np
import torch as tn
import torchtt as tntt

from metrics.turbulence.absolute_divergence import (
    dense_absolute_divergence,
    sampled_absolute_divergence,
    tucker_full_derivative,
)
from metrics.turbulence.qttcascade import gen_noisy_qtt, gen_qTT_cascade_3d
from metrics.turbulence.rounding_metrics import (
    morton_full,
    periodic_flatness,
    spectral_diagnostics,
)
from metrics.turbulence.sampled_divergence import (
    morton_evaluator,
    sampled_diagnostics,
    tucker_evaluator,
)
from src.qtt_interpolation.comb import (
    combqtt_full,
    gen_comb_cascade_3d,
    qttc_from_TT,
    tree_compress_2,
)
from src.qtt_interpolation.volume_interpolation import (
    interpolate_comb_cubic,
    interpolate_morton_cubic,
    prepare_comb_cubic,
    prepare_morton_cubic,
)


def bspline(u, order):
    distance = np.abs(u)
    if order == 0:
        return np.where(distance < 1, 2/3 - distance**2 + distance**3/2,
                        np.maximum(2 - distance, 0)**3/6)
    return np.sign(u) * np.where(distance < 1, -2 * distance + 1.5 * distance**2,
                                 -np.maximum(2 - distance, 0)**2/2)


class TurbulenceRoundingTest(unittest.TestCase):
    def test_interleaved_octave_normalization_preserves_rank_cap(self):
        tn.manual_seed(6)
        for octave in gen_noisy_qtt(6, 10, var=2.5, dims=1, pdim=8):
            self.assertLessEqual(max(octave.R), 5)
            self.assertAlmostEqual(octave.full().var(unbiased=False).item(), 2.5, places=12)

    def test_manuscript_octaves_are_the_direct_binary_draws(self):
        tn.manual_seed(18)
        octaves = gen_noisy_qtt(5, 10, var=1, cap_and_normalize=False)
        tn.manual_seed(18)
        for m, octave in enumerate(octaves, start=2):
            expected = tntt.randn([2] * (3 * m), [1] + [10] * (3 * m - 1) + [1])
            self.assertEqual(max(octave.R), 10)
            for actual, reference in zip(octave.cores, expected.cores, strict=True):
                tn.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_uncapped_grouped_octaves_preserve_the_original_mps_values(self):
        tn.manual_seed(18)
        octaves = gen_noisy_qtt(5, 10, dims=1, pdim=8, cap_and_normalize=False)
        tn.manual_seed(18)
        for m, octave in enumerate(octaves, start=2):
            expected = tntt.randn([8] * m, [1] + [10] * (m - 1) + [1])
            self.assertEqual(octave.N, [2] * (3 * m))
            tn.testing.assert_close(octave.full().reshape([8] * m), expected.full())
        self.assertGreater(max(octaves[-1].R), 5)

    def test_tucker_final_tolerance_leaves_the_pre_round_field_identical(self):
        settings = dict(Nscales=5, nrank=4, rrank=5, seed=7, eps=1e-12,
                        order=2, field='velocity', return_pre_round=True)
        before_default, _ = gen_comb_cascade_3d(**settings)
        before, after = gen_comb_cascade_3d(final_eps=1e-8, **settings)
        for original, previous, rounded in zip(before, before_default, after, strict=True):
            tn.testing.assert_close(combqtt_full(original), combqtt_full(previous), rtol=0, atol=0)
            tn.testing.assert_close(combqtt_full(rounded),
                                    combqtt_full(tree_compress_2(original, eps=1e-8)))

    def test_tucker_final_round_only_rounds_each_component_once(self):
        with patch('src.qtt_interpolation.comb.tree_compress_2', wraps=tree_compress_2) as compress:
            before, _ = gen_comb_cascade_3d(
                Nscales=5, nrank=4, rrank=5, seed=7, eps=1e-12, final_eps=1e-8,
                order=2, field='velocity', return_pre_round=True, round_each_octave=False)
        self.assertEqual(compress.call_count, 3)
        for call, component in zip(compress.call_args_list, before, strict=True):
            self.assertIs(call.args[0], component)
            self.assertEqual(call.kwargs, {'eps': 1e-8})

    def test_labeled_derivatives_match_periodic_tensor_product(self):
        bits = 2
        n = 2**bits
        m = 16
        rng = np.random.default_rng(195)
        coarse = rng.normal(size=(n,) * 3)
        interleave = [axis * bits + bit for bit in range(bits) for axis in range(3)]
        core_tensor = tn.tensor(coarse).reshape((2,) * (3 * bits)).permute(interleave)
        morton = prepare_morton_cubic(tntt.TT(core_tensor), eps=1e-14)
        comb = prepare_comb_cubic(qttc_from_TT(tn.tensor(coarse), eps=1e-14), eps=1e-14)
        exact_morton = prepare_morton_cubic(tntt.TT(core_tensor), eps=0.)
        exact_comb = prepare_comb_cubic(qttc_from_TT(tn.tensor(coarse), eps=1e-14), eps=0.)

        cells, frac = np.divmod(np.arange(m) * n / m, 1)
        factors = []
        for order in range(2):
            weights = np.zeros((m, n))
            for shift in (-1, 0, 1, 2):
                weights[np.arange(m), (cells.astype(int) + shift) % n] += bspline(
                    frac - shift, order)
            factors.append(weights)

        for derivative in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1)):
            expected = np.einsum('ia,jb,kc,abc->ijk',
                                 *(factors[order] for order in derivative), coarse)
            with self.subTest(derivative=derivative):
                morton_field = interpolate_morton_cubic(morton, 4, derivatives=derivative)
                comb_field = interpolate_comb_cubic(comb, 4, derivatives=derivative)
                np.testing.assert_allclose(morton_full(morton_field), expected, atol=5e-13)
                np.testing.assert_allclose(combqtt_full(comb_field).numpy(), expected, atol=5e-13)
                np.testing.assert_allclose(morton_full(interpolate_morton_cubic(
                    exact_morton, 4, eps=0., derivatives=derivative)), expected, atol=5e-13)
                np.testing.assert_allclose(combqtt_full(interpolate_comb_cubic(
                    exact_comb, 4, eps=0., derivatives=derivative)).numpy(), expected, atol=5e-13)
                points = rng.integers(0, m, size=(221, 3))
                for evaluate in (morton_evaluator(morton_field), tucker_evaluator(comb_field)):
                    np.testing.assert_allclose(evaluate(points), expected[tuple(points.T)], atol=5e-13)

    def test_mean_absolute_divergence_matches_dense_and_sampled_stencils(self):
        bits = 5
        n = 2**bits
        x, y, z = tn.meshgrid(*(tn.arange(n, dtype=tn.float64) / n,) * 3, indexing='ij')
        # Every axis contributes and the signed divergence has both signs.
        velocity = ((x - 0.5) ** 2, 2 * (y - 0.5) ** 2, -3 * (z - 0.5) ** 2)
        expected = (2 * (x + 2 * y - 3 * z)).numpy()
        points = np.random.default_rng(1).integers(0, n, size=(2000, 3))
        interleave = [axis * bits + bit for bit in range(bits) for axis in range(3)]
        fields = {
            'interleaved': [tntt.TT(grid.reshape((2,) * (3 * bits)).permute(interleave))
                            for grid in velocity],
            'tucker': [qttc_from_TT(grid, eps=1e-14) for grid in velocity],
        }
        for encoding, reconstruct in (('interleaved', morton_full), ('tucker', tucker_full_derivative)):
            with self.subTest(encoding=encoding):
                dense = dense_absolute_divergence(fields[encoding], reconstruct, n, 4)
                sampled, _ = sampled_absolute_divergence(fields[encoding], encoding, points, n, 4, 257)
                np.testing.assert_allclose(dense, np.abs(expected).mean(), atol=1e-12)
                np.testing.assert_allclose(sampled, np.abs(expected[tuple(points.T)]).mean(), atol=1e-12)

    def test_reported_pair_brackets_the_last_component_round(self):
        eps = 1e-3
        settings = dict(Nscales=4, nrank=4, seed=87, eps=eps, field='velocity',
                        order=2, return_pre_round=True)
        for generate, to_grid, final_round in (
            (gen_qTT_cascade_3d, morton_full, lambda field: field.round(eps)),
            (gen_comb_cascade_3d, combqtt_full, lambda field: tree_compress_2(field, eps)),
        ):
            with self.subTest(encoding=generate.__name__):
                before, after = generate(**settings)
                for original, rounded in zip(before, after, strict=True):
                    unrounded = to_grid(original)
                    result = to_grid(rounded)
                    np.testing.assert_allclose(result, to_grid(final_round(original)), atol=1e-13)
                    self.assertGreater(np.linalg.norm(result - unrounded), 1e-7)

    def test_fft_detects_known_perturbation_to_solenoidal_field(self):
        n = 16
        x, y, _ = np.meshgrid(*(np.arange(n) * 2*np.pi/n,) * 3, indexing='ij')
        before = (np.cos(x) * np.sin(y), -np.sin(x) * np.cos(y), np.zeros_like(x))
        amplitude = 1e-7
        after = (before[0] + amplitude * np.sin(x), before[1], before[2])
        metrics = spectral_diagnostics(before, after, np.copy, n, 1, figure_metrics=False)
        self.assertLess(metrics['divergence_rms_before'], 1e-13)
        expected = amplitude * 2*np.pi / np.sqrt(2)
        np.testing.assert_allclose(metrics['divergence_rms_after'], expected, rtol=1e-8)
        np.testing.assert_allclose(metrics['divergence_rms_change'], expected, rtol=1e-8)
        np.testing.assert_allclose(metrics['velocity_relative_change'], amplitude, rtol=1e-8)

    def test_sampled_cell_cubic_differentiates_an_exact_curl(self):
        n = 32
        amplitude = 1e-7

        def vx(points):
            x, y, _ = points.T / n
            return 3 * x**3 * y**2

        def vy(points):
            x, y, _ = points.T / n
            return -3 * x**2 * y**3

        def zero(points):
            return np.zeros(len(points))

        def perturbed(points):
            return vx(points) + amplitude * points[:, 0] / n

        metrics = sampled_diagnostics(
            (vx, vy, zero), (perturbed, vy, zero), n, samples=1024,
            seed=12, batch_size=512, samples_per_cell=8)
        self.assertLess(metrics['divergence_rms_before'], 1e-13)
        for stage in ('after', 'change'):
            np.testing.assert_allclose(metrics[f'divergence_rms_{stage}'], amplitude, rtol=1e-7)

    def test_fft_flatness_matches_periodic_increments(self):
        rng = np.random.default_rng(196)
        field = rng.normal(size=(16,) * 3)
        expected = []
        for sep in range(1, 9):
            increment = np.roll(field, sep, axis=0) - field
            expected.append(np.mean(increment**4) / np.mean(increment**2)**2)
        np.testing.assert_allclose(periodic_flatness(field, 1), expected, rtol=1e-13)


if __name__ == '__main__':
    unittest.main()
