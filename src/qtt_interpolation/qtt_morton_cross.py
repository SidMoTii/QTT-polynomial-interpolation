"""Two-site partial rank-revealing LU cross on a Morton-interleaved QTT.

The sweep uses the interpolative gauge and full Schur-complement pivoting
shared with the QTT-Tucker implementation.
"""

from dataclasses import dataclass
from itertools import count
from operator import index
from time import perf_counter

import numpy as np

from .qtt_tucker_cross import (
    _Oracle, _coordinates, _pack as _pack_coordinates, _paired_projections,
    _prrlu, _search_global_pivots, _validation_sample,
)


def contract_binary_side(cores, codes, *, return_inverse=False, prefix_states=None,
                         matrices=None):
    """Contract distinct paths with grouped matrix products.

    Return the rows in sample order by default or expose the unique states
    and gather map so later contractions can keep repeated rows implicit.
    With prefix_states, the high bits index a table of already contracted states.
    Matrices can supply precomputed slices of the core at each binary digit.
    """
    codes, inverse = np.unique(codes, return_inverse=True)
    if not cores and prefix_states is not None:
        states = prefix_states[codes]
        return (states, inverse) if return_inverse else states[inverse]
    levels = [codes]
    parents = []
    for _ in cores[1:]:
        codes, parent = np.unique(codes >> 1, return_inverse=True)
        levels.append(codes)
        parents.append(parent)
    if prefix_states is None:
        parents.append(np.zeros(len(codes), dtype=np.intp))
        state = np.ones((1, 1), dtype=cores[0].dtype)
    else:
        parents.append(codes >> 1)
        state = prefix_states
    for site, (core, level, parent) in enumerate(zip(cores, reversed(levels), reversed(parents))):
        result = np.empty((len(level), core.shape[-1]), dtype=state.dtype)
        digits = level & 1
        batch_size = max(1, 2**22 // max(core.shape[0], core.shape[-1]))
        for digit in (0, 1):
            matrix = core[:, digit, :] if matrices is None else matrices[site][digit]
            rows = np.flatnonzero(digits == digit)
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                result[batch] = state[parent[batch]] @ matrix
        state = result
    return (state, inverse) if return_inverse else state[inverse]


def evaluate_binary_tt(cores, indices):
    """Evaluate a binary TT through a middle bond without dense core gathers."""
    split = len(cores) // 2
    left_weights = 1 << np.arange(split - 1, -1, -1, dtype=np.int64)
    right_weights = 1 << np.arange(len(cores) - split, dtype=np.int64)
    left, left_inverse = contract_binary_side(
        cores[:split], indices[:, :split] @ left_weights, return_inverse=True)
    right, right_inverse = contract_binary_side(
        [core.transpose(2, 1, 0) for core in cores[split:][::-1]],
        indices[:, split:] @ right_weights, return_inverse=True)

    output = np.empty(len(indices), dtype=np.result_type(left.dtype, right.dtype))
    batch_size = max(1, 2**22 // left.shape[-1])
    for start in range(0, len(indices), batch_size):
        stop = min(start + batch_size, len(indices))
        lhs = left[left_inverse[start:stop]]
        rhs = right[right_inverse[start:stop]]
        output[start:stop] = np.einsum("ni,ni->n", lhs, rhs)
    return output


def _digit_masks(bits):
    return np.array([1 << ((2 - axis) * bits + shift)
                     for shift in range(bits - 1, -1, -1)
                     for axis in (2, 1, 0)], dtype=np.int64)


@dataclass
class QTTMortonFit:
    """An interleaved binary TT with physical order z, y, x at each bit."""

    cores: tuple
    unique_fit_queries: int
    validation_history: tuple
    stop_reason: str
    pivot_sets: tuple | None = None

    @property
    def ranks(self):
        return (1, *(core.shape[-1] for core in self.cores))

    @property
    def max_rank(self):
        return max(self.ranks)

    @property
    def parameter_count(self):
        return sum(core.size for core in self.cores)

    @property
    def validation_error(self):
        return self.validation_history[-1]["rmse"]

    def evaluate(self, indices):
        """Contract at integer coordinate rows of shape (m, 3)."""
        bits = len(self.cores) // 3
        packed = _pack_coordinates(_coordinates(indices, bits), bits)
        return self._evaluate_packed(packed, _digit_masks(bits))

    def _evaluate_packed(self, packed, masks):
        output = np.empty(len(packed), dtype=self.cores[0].dtype)
        for start in range(0, len(packed), 2048):
            batch = packed[start:start + 2048]
            indices = (batch[:, None] & masks) != 0
            output[start:start + len(batch)] = evaluate_binary_tt(self.cores, indices)
        return output


def _augment(pivots, packed, masks, bond_caps):
    for cut, (mask, cap) in enumerate(zip(masks, bond_caps), 1):
        previous = [] if pivots[cut] is None else pivots[cut].tolist()
        candidates = dict.fromkeys(previous + (packed & mask).tolist())
        pivots[cut] = np.fromiter(candidates, dtype=np.int64, count=min(cap, len(candidates)))


def _initial_pivots(initial_fit, depth, prefix_masks, suffix_masks):
    """Copy a fitted cross's pivot state without carrying its oracle cache."""
    if not isinstance(initial_fit, QTTMortonFit) or len(initial_fit.cores) != depth:
        raise ValueError("initial_fit must be a QTTMortonFit on the same grid")
    if initial_fit.pivot_sets is None or len(initial_fit.pivot_sets) != 2:
        raise ValueError("initial_fit must contain fitted pivot sets")
    prefix, suffix = initial_fit.pivot_sets
    if len(prefix) != depth + 1 or len(suffix) != depth + 1:
        raise ValueError("initial_fit pivot sets do not match the tensor depth")
    prefix = [None if points is None else np.asarray(points).copy() for points in prefix]
    suffix = [None if points is None else np.asarray(points).copy() for points in suffix]
    if (prefix[0] is None or suffix[depth] is None
            or not np.array_equal(prefix[0], [0]) or not np.array_equal(suffix[depth], [0])):
        raise ValueError("initial_fit must contain scalar boundary pivots")
    for cut, (left_mask, right_mask) in enumerate(zip(prefix_masks, suffix_masks), 1):
        rank = initial_fit.cores[cut - 1].shape[-1]
        for points, mask in ((prefix[cut], left_mask), (suffix[cut], right_mask)):
            if (points is None or points.shape != (rank,) or points.dtype.kind not in "iu"
                    or np.any(points < 0) or np.any(points.astype(np.int64) & ~mask)
                    or len(np.unique(points)) != len(points)):
                raise ValueError("initial_fit contains invalid pivot coordinates")
    return ([None if points is None else points.astype(np.int64, copy=False) for points in prefix],
            [None if points is None else points.astype(np.int64, copy=False) for points in suffix])


def fit(oracle, bits, *, initial_rank=20, rank_step=5, max_sweeps=8, adaptive_rank=False,
        validation_indices=None, validation_values=None, budget=1e-3,
        pivot_rtol=1e-12, initial_indices=None, seed=0, log=False,
        global_probes=None, confirmation=None, confirmation_budget=None,
        initial_fit=None, sweep_callback=None, snapshot_callback=None):
    """Fit an oracle accepting integer xyz coordinate rows.

    Complete-pivot prrLU operates on consecutive two-site blocks. Each sweep
    visits the chain in both directions, increasing the rank cap by rank_step
    for the next sweep. Fresh training probes augment the retained pivot sets
    in residual order. The supplied validation points control only stopping.
    With adaptive_rank, each bond may gain up to rank_step pivots relative to
    its previous attained rank, if its Schur complement admits them.
    Set max_sweeps=None to continue until the validation budget is reached.
    Optional global_probes(sweep) supplies training coordinates for residual
    search and paired pivot proposals. A separate confirmation sample can
    require a second RMSE check before stopping.
    Optional initial_fit transfers the pivots and approximation from a prior
    fit on the same grid. Every new fit starts a fresh oracle cache and
    re-evaluates its pivots against the new oracle before checking convergence.
    Adaptive ranks begin at the previous fit's attained ranks plus rank_step.
    Optional sweep_callback receives a copy of each sweep's diagnostics after
    its stopping checks. It does not change the training or rank schedule.
    Optional snapshot_callback receives the fitted tensor and the sweep
    diagnostics. It may return True to stop after that completed sweep.
    """
    bits, initial_rank, rank_step = map(index, (bits, initial_rank, rank_step))
    if max_sweeps is not None:
        max_sweeps = index(max_sweeps)
        if max_sweeps < 1:
            raise ValueError("max_sweeps must be positive or None")
    elif validation_indices is None:
        raise ValueError("uncapped sweeps require validation data")
    if not 1 <= bits <= 21:
        raise ValueError("bits must be between 1 and 21 for packed 3D indices")
    if initial_rank < 1 or rank_step < 0:
        raise ValueError("initial_rank must be positive and rank_step nonnegative")
    if not np.isfinite(budget) or not np.isfinite(pivot_rtol) or min(budget, pivot_rtol) < 0:
        raise ValueError("budget and pivot_rtol must be finite and nonnegative")
    if (validation_indices is None) != (validation_values is None):
        raise ValueError("supply validation_indices and validation_values together")
    validation_packed = None
    if validation_indices is not None:
        validation_indices, validation_values = _validation_sample(validation_indices, validation_values, bits)
        validation_packed = _pack_coordinates(validation_indices, bits)
    if confirmation is not None:
        if validation_packed is None:
            raise ValueError("confirmation requires validation data")
        confirmation_indices, confirmation_values = _validation_sample(*confirmation, bits)
        confirmation_packed = _pack_coordinates(confirmation_indices, bits)
        confirmation_budget = budget if confirmation_budget is None else confirmation_budget
        if not np.isfinite(confirmation_budget) or not 0 <= confirmation_budget <= budget:
            raise ValueError("confirmation_budget must be between zero and budget")
    elif confirmation_budget is not None:
        raise ValueError("confirmation_budget requires confirmation data")
    if initial_indices is not None:
        initial_indices = _coordinates(initial_indices, bits)

    start = perf_counter()
    target = _Oracle(oracle, bits)
    rng = np.random.default_rng(seed)
    masks = _digit_masks(bits)
    digits = np.column_stack([np.zeros_like(masks), masks])
    depth = len(masks)
    prefix_masks = np.bitwise_or.accumulate(masks)[:-1]
    grid_mask = np.bitwise_or.reduce(masks)
    suffix_masks = grid_mask ^ prefix_masks
    prefix = [np.zeros(1, dtype=np.int64)] + [None] * depth
    suffix = [None] * depth + [np.zeros(1, dtype=np.int64)]
    if initial_fit is not None:
        prefix, suffix = _initial_pivots(initial_fit, depth, prefix_masks, suffix_masks)

    def sample_block(site):
        rows = np.bitwise_or.outer(prefix[site], digits[site]).ravel()
        cols = np.bitwise_or.outer(digits[site + 1], suffix[site + 2]).ravel()
        return rows, cols, target.values(np.bitwise_or.outer(rows, cols))

    history = []
    result = initial_fit
    last_confirmation = -5
    sweeps = count(1) if max_sweeps is None else range(1, max_sweeps + 1)
    for sweep in sweeps:
        if adaptive_rank and result is not None:
            bond_caps = [rank + rank_step for rank in result.ranks[1:-1]]
        else:
            starting_rank = max(initial_rank, initial_fit.max_rank) if initial_fit is not None else initial_rank
            bond_caps = [starting_rank + (sweep - 1) * rank_step] * (depth - 1)
        cap = max(bond_caps)
        probes = rng.integers(0, 1 << bits, size=(max(1024, 32 * cap), 3))
        if sweep == 1 and initial_indices is not None:
            probes = np.concatenate((initial_indices, probes))
        packed = _pack_coordinates(probes, bits)
        residual = target.values(packed)
        if result is not None:
            residual = residual - result._evaluate_packed(packed, masks)
        errors = np.abs(residual)
        ordered = packed[np.argsort(-errors, kind="stable")]
        global_added = 0
        if global_probes is not None and result is not None:
            targeted = _pack_coordinates(_coordinates(global_probes(sweep), bits), bits)
            if len(targeted):
                ordered = _search_global_pivots(
                    target, lambda points: result._evaluate_packed(points, masks), packed, errors, targeted)
                for cut, (left_mask, right_mask, cut_cap) in enumerate(
                        zip(prefix_masks, suffix_masks, bond_caps), 1):
                    prefix[cut], suffix[cut], inserted = _paired_projections(
                        prefix[cut], suffix[cut], left_mask, right_mask, cut_cap, cut_cap, ordered)
                    global_added += inserted
        _augment(prefix, ordered, prefix_masks, bond_caps)
        _augment(suffix, ordered, suffix_masks, bond_caps)

        for site in range(depth - 1):
            rows, cols, block = sample_block(site)
            selected_rows, selected_cols, _ = _prrlu(block, bond_caps[site], pivot_rtol, False)
            prefix[site + 1] = rows[selected_rows]
            suffix[site + 1] = cols[selected_cols]

        cores = [None] * depth
        for site in range(depth - 2, -1, -1):
            rows, cols, block = sample_block(site)
            selected_cols, selected_rows, interpolation = _prrlu(block.T, bond_caps[site], pivot_rtol, True)
            prefix[site + 1] = rows[selected_rows]
            suffix[site + 1] = cols[selected_cols]
            cores[site + 1] = interpolation.T.reshape(len(selected_cols), 2, -1)
        cores[0] = target.values(np.bitwise_or.outer(digits[0], suffix[1]))[None, :, :]
        cores = tuple(core.astype(target.dtype, copy=False) for core in cores)
        result = QTTMortonFit(cores, len(target.cache), (), "max_sweeps")
        rmse = None
        if validation_packed is not None:
            residual = result._evaluate_packed(validation_packed, masks) - validation_values
            rmse = float(np.sqrt(np.mean(np.abs(residual) ** 2)))
        passed = rmse is not None and rmse <= budget
        step = {
            "sweep": sweep,
            "rank_cap": cap,
            "max_rank": result.max_rank,
            "parameter_count": result.parameter_count,
            "ranks": result.ranks,
            "rmse": rmse,
            "unique_fit_queries": result.unique_fit_queries,
        }
        if global_probes is not None:
            step["global_pivot_projections"] = global_added
        if confirmation is not None:
            if passed and (sweep - last_confirmation >= 5 or sweep == max_sweeps):
                residual = result._evaluate_packed(confirmation_packed, masks) - confirmation_values
                step["confirmation_rmse"] = float(np.sqrt(np.mean(np.abs(residual) ** 2)))
                last_confirmation = sweep
            passed = step.get("confirmation_rmse", np.inf) <= confirmation_budget
        step["elapsed_seconds"] = perf_counter() - start
        history.append(step)
        if log:
            extras = ""
            if global_probes is not None:
                extras += f" | global projections {global_added}"
            if "confirmation_rmse" in step:
                extras += f" | confirm RMSE {step['confirmation_rmse']:.8g}"
            print(f"Morton prrLU sweep {sweep} | cap {cap} | rank {result.max_rank} | "
                  f"RMSE {rmse} | calls {result.unique_fit_queries:,}{extras} | "
                  f"elapsed {step['elapsed_seconds']:.3f} s", flush=True)
        if sweep_callback is not None:
            sweep_callback(dict(step, stopping_checks_passed=bool(passed)))
        stop_requested = snapshot_callback is not None and snapshot_callback(result, step.copy())
        if passed or stop_requested:
            result.stop_reason = "budget" if passed else "snapshot_callback"
            break
    result.validation_history = tuple(history)
    result.pivot_sets = (
        tuple(None if points is None else points.copy() for points in prefix),
        tuple(None if points is None else points.copy() for points in suffix),
    )
    return result
