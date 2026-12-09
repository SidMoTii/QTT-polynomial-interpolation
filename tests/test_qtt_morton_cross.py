"""Check the Morton prrLU layout and validation-guided rank schedule."""

import unittest

import numpy as np

from src.qtt_interpolation.qtt_morton_cross import evaluate_binary_tt, fit


class MortonCrossTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18)
        self.grid = rng.normal(size=(4, 4, 4)) + 1j * rng.normal(size=(4, 4, 4))
        self.indices = np.indices(self.grid.shape).reshape(3, -1).T

    def oracle(self, indices):
        return self.grid[tuple(indices.T)]

    def test_rank_growth_recovers_morton_tensor(self):
        result = fit(self.oracle, 2, initial_rank=1, rank_step=2, max_sweeps=None,
                     budget=1e-12, validation_indices=self.indices,
                     validation_values=self.grid.ravel())

        self.assertEqual([step["rank_cap"] for step in result.validation_history],
                         [1, 3, 5, 7, 9])
        self.assertEqual(result.stop_reason, "budget")
        self.assertEqual(result.ranks, (1, 2, 4, 8, 4, 2, 1))
        self.assertLessEqual(result.unique_fit_queries, self.grid.size)
        np.testing.assert_allclose(result.evaluate(self.indices), self.grid.ravel(), atol=1e-12)

        x, y, z = self.indices.T
        morton_digits = np.column_stack((z >> 1, y >> 1, x >> 1, z & 1, y & 1, x & 1))
        np.testing.assert_allclose(evaluate_binary_tt(result.cores, morton_digits),
                                   self.grid.ravel(), atol=1e-12)

    def test_validation_values_only_control_stopping(self):
        options = dict(initial_rank=1, rank_step=1, max_sweeps=2, budget=0,
                       validation_indices=self.indices[::3])
        left = fit(self.oracle, 2, validation_values=np.full(22, 3.0), **options)
        right = fit(self.oracle, 2, validation_values=np.full(22, 7.0), **options)

        self.assertEqual(left.unique_fit_queries, right.unique_fit_queries)
        self.assertNotEqual(left.validation_error, right.validation_error)
        for first, second in zip(left.cores, right.cores):
            np.testing.assert_array_equal(first, second)

    def test_warm_start_reuses_pivots_and_reevaluates_the_new_oracle(self):
        initial = fit(self.oracle, 2, initial_rank=1, rank_step=0, max_sweeps=1)
        old_pivots = tuple(tuple(None if p is None else p.copy() for p in side)
                           for side in initial.pivot_sets)
        old_cores = tuple(core.copy() for core in initial.cores)
        new_grid = 2.0 * self.grid + 0.25
        queries = []

        def new_oracle(indices):
            queries.extend(map(tuple, indices))
            return new_grid[tuple(indices.T)]

        result = fit(new_oracle, 2, initial_fit=initial, initial_rank=1,
                     rank_step=8, adaptive_rank=True, max_sweeps=1,
                     validation_indices=self.indices, validation_values=new_grid.ravel(),
                     budget=1e-12)

        self.assertEqual(result.stop_reason, "budget")
        self.assertEqual(result.validation_history[0]["rank_cap"], initial.max_rank + 8)
        self.assertEqual(result.unique_fit_queries, len(set(queries)))
        self.assertGreater(result.unique_fit_queries, 0)
        np.testing.assert_allclose(result.evaluate(self.indices), new_grid.ravel(), atol=1e-12)
        for before, after in zip(old_cores, initial.cores):
            np.testing.assert_array_equal(before, after)
        for before_side, after_side in zip(old_pivots, initial.pivot_sets):
            for before, after in zip(before_side, after_side):
                if before is not None:
                    np.testing.assert_array_equal(before, after)

    def test_warm_start_requires_matching_grid_and_pivots(self):
        initial = fit(self.oracle, 2, initial_rank=1, rank_step=0, max_sweeps=1)
        with self.assertRaisesRegex(ValueError, "same grid"):
            fit(self.oracle, 3, initial_fit=initial, max_sweeps=1)
        initial.pivot_sets = None
        with self.assertRaisesRegex(ValueError, "pivot sets"):
            fit(self.oracle, 2, initial_fit=initial, max_sweeps=1)

    def test_sweep_observer_preserves_fit_and_reports_attained_storage(self):
        options = dict(initial_rank=2, rank_step=1, adaptive_rank=True,
                       max_sweeps=3, budget=0, seed=29,
                       validation_indices=self.indices, validation_values=self.grid.ravel())
        reference = fit(self.oracle, 2, **options)
        observed = []

        def record(step):
            observed.append(dict(step))
            step["rmse"] = -1  # A monitoring callback must not change stored diagnostics.

        result = fit(self.oracle, 2, sweep_callback=record, **options)
        strip_time = lambda history: [{key: value for key, value in step.items()
                                       if key != "elapsed_seconds"} for step in history]
        self.assertEqual(strip_time(result.validation_history), strip_time(reference.validation_history))
        self.assertEqual(result.unique_fit_queries, reference.unique_fit_queries)
        self.assertEqual(len(observed), 3)
        for first, second in zip(result.cores, reference.cores):
            np.testing.assert_array_equal(first, second)
        for step in observed:
            ranks = step["ranks"]
            self.assertEqual(step["parameter_count"], sum(2*a*b for a,b in zip(ranks, ranks[1:])))
        self.assertEqual(observed[-1]["parameter_count"], result.parameter_count)


if __name__ == "__main__":
    unittest.main()
