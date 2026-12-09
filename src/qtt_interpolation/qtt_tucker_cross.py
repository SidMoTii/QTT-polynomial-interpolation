"""Two-site cross interpolation on a Tucker root with three binary QTT branches.

The sweep follows the interpolative gauge of Tindall et al. (arXiv:2410.03572,
Sec. 3). Local partial rank-revealing LU uses full Schur-complement pivoting
as in Núñez Fernández et al. (arXiv:2407.02454, Sec. 3.3).
"""

from dataclasses import dataclass
from itertools import count
from operator import index
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular


@dataclass
class QTTTuckerFit:
    """The core holds oracle values; branch cores have axes (parent, bit, child)."""

    core: np.ndarray
    branches: tuple
    unique_fit_queries: int
    validation_history: tuple
    stop_reason: str
    bit_order: str

    @property
    def ranks(self):
        return tuple(tuple(site.shape[0] for site in branch) for branch in self.branches)

    @property
    def max_rank(self):
        return max(map(max, self.ranks))

    @property
    def parameter_count(self):
        return self.core.size + sum(site.size for branch in self.branches for site in branch)

    @property
    def validation_error(self):
        return self.validation_history[-1]["rmse"]

    def evaluate(self, indices):
        """Contract at integer coordinate rows of shape (m, 3)."""
        bits = len(self.branches[0])
        coordinates = _coordinates(indices, bits)
        out = np.empty(len(coordinates), dtype=self.core.dtype)
        shifts = range(bits) if self.bit_order == "msb" else range(bits - 1, -1, -1)
        nx, ny, nz = self.core.shape
        root_matrix = self.core.reshape(nx, ny * nz)
        batch_size = min(1024, max(1, 2**20 // (ny * nz)))
        for start in range(0, len(coordinates), batch_size):
            batch = coordinates[start:start + batch_size]
            factors = []
            for axis, branch in enumerate(self.branches):
                state = np.ones((len(batch), 1), dtype=out.dtype)
                for shift, site in zip(shifts, reversed(branch)):
                    digit = (batch[:, axis] >> shift) & 1
                    entries = site[:, digit, :].transpose(1, 0, 2)
                    state = np.einsum("mij,mj->mi", entries, state)
                factors.append(state)
            # Use a matrix product for the first root contraction.
            root_yz = (factors[0] @ root_matrix).reshape(len(batch), ny, nz)
            root_z = np.einsum("myz,my->mz", root_yz, factors[1])
            out[start:start + len(batch)] = np.einsum("mz,mz->m", root_z, factors[2])
        return out

    def to_comb(self):
        """Split the root into the comb layout, preserving the branch bit order."""
        import torch

        nx, ny, nz = self.core.shape
        heads = (
            np.eye(nx, dtype=self.core.dtype)[None, :, :],
            self.core.transpose(0, 2, 1).reshape(1, nx * nz, ny),
            np.eye(nz, dtype=self.core.dtype)[None, :, :],
        )
        return [
            [torch.from_numpy(head.copy()), *(torch.from_numpy(site.copy()) for site in branch)]
            for head, branch in zip(heads, self.branches)
        ]


def _coordinates(indices, bits):
    coordinates = np.asarray(indices)
    if (coordinates.ndim != 2 or coordinates.shape[1] != 3 or coordinates.dtype.kind not in "iu"
            or np.any(coordinates < 0) or np.any(coordinates >= (1 << bits))):
        raise ValueError("indices must be integer coordinate rows within the grid")
    return coordinates.astype(np.int64, copy=False)


def _pack(coordinates, bits):
    x, y, z = coordinates.T
    return (x << (2 * bits)) | (y << bits) | z


def _unpack(packed, bits):
    mask = (1 << bits) - 1
    return np.column_stack([(packed >> shift) & mask for shift in (2 * bits, bits, 0)])


class _Oracle:
    """Cache queried points using their packed MSB-first binary coordinates."""

    def __init__(self, fn, bits):
        self.fn = fn
        self.bits = bits
        self.cache = {}
        self.dtype = np.dtype(np.float64)

    def values(self, packed):
        keys = packed.ravel().tolist()
        missing = list(dict.fromkeys(key for key in keys if key not in self.cache))
        if missing:
            packed_new = np.asarray(missing, dtype=np.int64)
            coordinates = _unpack(packed_new, self.bits)
            values = np.asarray(self.fn(coordinates))
            if values.shape != (len(missing),) or values.dtype.kind not in "biufc":
                raise ValueError("the oracle must return one numerical value per coordinate row")
            self.dtype = np.result_type(self.dtype, values.dtype)
            values = values.astype(self.dtype, copy=False)
            if not np.all(np.isfinite(values)):
                raise ValueError("the oracle must return finite values")
            self.cache.update(zip(missing, values.tolist()))
        return np.asarray([self.cache[key] for key in keys], dtype=self.dtype).reshape(packed.shape)


def _prrlu(matrix, rank_cap, rtol, interpolation_needed):
    """Select pivot rows and columns and form C P^-1 from the lower LU factor."""
    work = matrix.copy()
    rows = np.arange(matrix.shape[0])
    cols = np.arange(matrix.shape[1])
    threshold = max(rtol, 8 * np.finfo(matrix.real.dtype).eps) * np.max(np.abs(matrix))
    rank = 0
    for k in range(min(rank_cap, *matrix.shape)):
        trailing = work[k:, k:]
        i, j = np.unravel_index(np.argmax(np.abs(trailing)), trailing.shape)
        i, j = i + k, j + k
        if abs(work[i, j]) <= threshold:
            break
        work[[k, i], :] = work[[i, k], :]
        work[:, [k, j]] = work[:, [j, k]]
        rows[[k, i]] = rows[[i, k]]
        cols[[k, j]] = cols[[j, k]]
        work[k + 1:, k] /= work[k, k]
        trailing[1:, 1:] -= trailing[1:, :1] * trailing[:1, 1:]
        rank = k + 1

    interpolation = None
    if rank == 0:
        # A rank-one zero block keeps valid index sets for the next visit.
        rank = 1
        if interpolation_needed:
            interpolation = np.zeros((len(rows), 1), dtype=matrix.dtype)
            interpolation[0, 0] = 1
    elif interpolation_needed:
        lower = np.tril(work[:, :rank], k=-1)
        lower[np.arange(rank), np.arange(rank)] = 1
        interpolant = solve_triangular(lower[:rank].T, lower.T, unit_diagonal=True).T
        interpolation = np.empty_like(interpolant)
        interpolation[rows] = interpolant
        interpolation[rows[:rank]] = np.eye(rank, dtype=matrix.dtype)
    return rows[:rank], cols[:rank], interpolation


def _search_global_pivots(target, evaluate_packed, uniform, uniform_errors, targeted):
    """Refine high-residual starts by testing all one-bit changes in each step."""
    targeted_errors = np.abs(target.values(targeted) - evaluate_packed(targeted))
    points = np.concatenate((uniform, targeted))
    errors = np.concatenate((uniform_errors, targeted_errors))
    starts = np.concatenate((uniform[np.argsort(-uniform_errors, kind="stable")[:4]],
                             targeted[np.argsort(-targeted_errors, kind="stable")[:4]]))
    starts = np.unique(starts)
    bit_masks = 1 << np.arange(3 * target.bits, dtype=np.int64)
    for _ in range(2):
        neighbors = np.column_stack((starts, starts[:, None] ^ bit_masks))
        candidates, inverse = np.unique(neighbors, return_inverse=True)
        residual = target.values(candidates) - evaluate_packed(candidates)
        candidate_errors = np.abs(residual)
        winners = np.argmax(candidate_errors[inverse].reshape(neighbors.shape), axis=1)
        next_starts = np.unique(neighbors[np.arange(len(starts)), winners])
        points = np.concatenate((points, candidates))
        errors = np.concatenate((errors, candidate_errors))
        if np.array_equal(next_starts, starts):
            break
        starts = next_starts
    ordered = points[np.argsort(-errors, kind="stable")]
    _, first = np.unique(ordered, return_index=True)
    return ordered[np.sort(first)]


def _paired_projections(left, right, left_mask, right_mask, left_cap, right_cap, candidates):
    """Keep the existing projections and reserve room for paired global candidates."""
    left = dict.fromkeys(left.tolist())
    right = dict.fromkeys(right.tolist())
    left_cap = min(left_cap, 1 << int(left_mask).bit_count())
    right_cap = min(right_cap, 1 << int(right_mask).bit_count())
    added = 0
    for point in candidates:
        a, b = point & left_mask, point & right_mask
        new_left, new_right = a not in left, b not in right
        if (new_left and len(left) >= left_cap) or (new_right and len(right) >= right_cap):
            continue
        left[a] = right[b] = None
        added += new_left + new_right
        if len(left) >= left_cap and len(right) >= right_cap:
            break
    return np.fromiter(left, dtype=np.int64), np.fromiter(right, dtype=np.int64), added


def _add_global_pivots(pivots, edges, edge_masks, bond_caps, candidates):
    """Reserve pivot projections from the same complete coordinates on both sides."""
    added = 0
    for edge in edges:
        reverse = edge[::-1]
        pivots[edge], pivots[reverse], inserted = _paired_projections(
            pivots[edge], pivots[reverse], edge_masks[edge], edge_masks[reverse],
            bond_caps[edge], bond_caps[reverse], candidates)
        added += inserted
    return added


def _validation_sample(indices, values, bits):
    indices = _coordinates(indices, bits)
    values = np.asarray(values)
    if (len(indices) == 0 or values.shape != (len(indices),)
            or values.dtype.kind not in "biufc" or not np.all(np.isfinite(values))):
        raise ValueError("validation points need matching finite reference values")
    return indices, values


def _rmse(result, indices, values):
    return float(np.sqrt(np.mean(np.abs(result.evaluate(indices) - values) ** 2)))


def fit(oracle, bits, *, initial_rank=20, rank_step=5, max_sweeps=8, adaptive_rank=False,
        validation_indices=None, validation_values=None, budget=1e-2,
        pivot_rtol=1e-12, initial_indices=None, seed=0, bit_order="msb", log=False,
        global_probes=None, confirmation=None, confirmation_budget=None):
    """Fit an oracle accepting integer coordinate rows.

    A sweep moves the center out and back along each branch. Each two-site
    block is evaluated on the adjacent bonds' pivots and factored by prrLU.
    Current pivots are augmented with projections of fresh training probes,
    ordered by their residual against the previous sweep. This lets a sweep
    discover support outside its existing pivot sets. The rank cap starts at
    initial_rank and increases by rank_step after each sweep. Independent
    validation data is used only to stop once absolute RMSE meets the budget.
    With adaptive_rank, each bond may gain up to rank_step pivots relative to
    its previous attained rank, if its Schur complement admits them.
    Set max_sweeps=None to continue until that budget is reached.
    Optional initial_indices extend the first training probe batch. Use
    bit_order="lsb" to put the least significant bit nearest the root.
    Optional global_probes(sweep) supplies additional training coordinates for
    residual search and paired pivot proposals. If confirmation is supplied as
    (indices, values), stopping also requires its RMSE to pass confirmation_budget.
    """
    bits, initial_rank, rank_step = map(index, (bits, initial_rank, rank_step))
    if max_sweeps is not None:
        max_sweeps = index(max_sweeps)
        if max_sweeps < 1:
            raise ValueError("max_sweeps must be positive or None")
    elif validation_indices is None:
        raise ValueError("uncapped sweeps require validation data")
    if bit_order not in {"msb", "lsb"}:
        raise ValueError('bit_order must be "msb" or "lsb"')
    if not 1 <= bits <= 21:
        raise ValueError("bits must be between 1 and 21 for packed 3D indices")
    if initial_rank < 1 or rank_step < 0:
        raise ValueError("initial_rank must be positive and rank_step nonnegative")
    if not np.isfinite(budget) or not np.isfinite(pivot_rtol) or min(budget, pivot_rtol) < 0:
        raise ValueError("budget and pivot_rtol must be finite and nonnegative")
    if (validation_indices is None) != (validation_values is None):
        raise ValueError("supply validation_indices and validation_values together")
    if validation_indices is not None:
        validation_indices, validation_values = _validation_sample(validation_indices, validation_values, bits)
    if confirmation is not None:
        if validation_indices is None:
            raise ValueError("confirmation requires validation data")
        confirmation = _validation_sample(*confirmation, bits)
        confirmation_budget = budget if confirmation_budget is None else confirmation_budget
        if not np.isfinite(confirmation_budget) or not 0 <= confirmation_budget <= budget:
            raise ValueError("confirmation_budget must be between zero and budget")
    elif confirmation_budget is not None:
        raise ValueError("confirmation_budget requires confirmation data")

    start = perf_counter()
    target = _Oracle(oracle, bits)
    rng = np.random.default_rng(seed)
    if initial_indices is not None:
        initial_indices = _coordinates(initial_indices, bits)

    # Node zero is the unlabelled Tucker root. Each other node owns one bit.
    paths = [tuple(range(axis * bits + 1, (axis + 1) * bits + 1)) for axis in range(3)]
    neighbors = [[] for _ in range(3 * bits + 1)]
    shifts = range(bits - 1, -1, -1) if bit_order == "msb" else range(bits)
    digit_masks = [[1 << ((2 - axis) * bits + shift) for shift in shifts] for axis in range(3)]
    digits = [None] + [np.array([0, mask]) for masks in digit_masks for mask in masks]
    pivots = {}
    edge_masks = {}
    grid_mask = (1 << (3 * bits)) - 1
    walks = []
    for axis, path in enumerate(paths):
        edges = tuple(zip((0, *path), path))
        walks.append(edges)
        for depth, (parent, child) in enumerate(edges):
            neighbors[parent].append(child)
            neighbors[child].append(parent)
            subtree_mask = sum(digit_masks[axis][depth:])
            edge_masks[child, parent] = subtree_mask
            edge_masks[parent, child] = grid_mask ^ subtree_mask

    def configurations(node, excluded=None):
        factors = [digits[node]] if node else []
        factors.extend(pivots[neighbor, node] for neighbor in neighbors[node] if neighbor != excluded)
        values = factors[0]
        for factor in factors[1:]:
            values = np.bitwise_or.outer(values, factor)
        return values

    def move(center, adjacent, store_core=False):
        rows = configurations(center, adjacent).ravel()
        cols = configurations(adjacent, center).ravel()
        block = target.values(np.bitwise_or.outer(rows, cols))
        selected_rows, selected_cols, interpolant = _prrlu(
            block, bond_caps[center, adjacent], pivot_rtol, store_core)
        pivots[center, adjacent] = rows[selected_rows]
        pivots[adjacent, center] = cols[selected_cols]
        if store_core:
            sites[center] = interpolant.T.reshape(len(selected_rows), 2, -1)

    history = []
    result = None
    last_confirmation = -5
    sweeps = count(1) if max_sweeps is None else range(1, max_sweeps + 1)
    for sweep in sweeps:
        if adaptive_rank and result is not None:
            bond_caps = {edge: len(pivots[edge]) + rank_step for edge in edge_masks}
        else:
            bond_caps = dict.fromkeys(edge_masks, initial_rank + (sweep - 1) * rank_step)
        cap = max(bond_caps.values())
        probes = rng.integers(0, 1 << bits, size=(max(1024, 32 * cap), 3))
        if sweep == 1 and initial_indices is not None:
            probes = np.concatenate((initial_indices, probes))
        packed = _pack(probes, bits)
        residual = target.values(packed)
        if result is not None:
            residual = residual - result.evaluate(probes)
        errors = np.abs(residual)
        ordered = packed[np.argsort(-errors, kind="stable")]
        global_added = 0
        if global_probes is not None and result is not None:
            targeted = _pack(_coordinates(global_probes(sweep), bits), bits)
            if len(targeted):
                ordered = _search_global_pivots(
                    target, lambda points: result.evaluate(_unpack(points, bits)), packed, errors, targeted)
                global_added = _add_global_pivots(
                    pivots, (edge for walk in walks for edge in walk), edge_masks, bond_caps, ordered)
        for edge, mask in edge_masks.items():
            candidates = (ordered & mask).tolist()
            if edge in pivots:
                candidates = pivots[edge].tolist() + candidates
            unique = list(dict.fromkeys(candidates))[:bond_caps[edge]]
            pivots[edge] = np.asarray(unique, dtype=np.int64)

        sites = {}
        for walk in walks:
            for parent, child in walk:
                move(parent, child)
            for parent, child in reversed(walk):
                move(child, parent, store_core=True)
        core = target.values(configurations(0))
        branches = tuple(tuple(sites[node] for node in path) for path in paths)
        result = QTTTuckerFit(core, branches, len(target.cache), (), "max_sweeps", bit_order)
        rmse = None
        if validation_indices is not None:
            rmse = _rmse(result, validation_indices, validation_values)
        passed = rmse is not None and rmse <= budget
        step = {
            "sweep": sweep,
            "rank_cap": cap,
            "max_rank": result.max_rank,
            "rmse": rmse,
            "unique_fit_queries": result.unique_fit_queries,
        }
        if global_probes is not None:
            step["global_pivot_projections"] = global_added
        if confirmation is not None:
            # Space expensive confirmation checks from the first qualifying sweep.
            if passed and (sweep - last_confirmation >= 5 or sweep == max_sweeps):
                step["confirmation_rmse"] = _rmse(result, *confirmation)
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
            print(f"QTT-Tucker sweep {sweep} | cap {cap} | rank {result.max_rank} | "
                  f"RMSE {rmse} | calls {result.unique_fit_queries:,}{extras} | "
                  f"elapsed {step['elapsed_seconds']:.3f} s", flush=True)
        if passed:
            result.stop_reason = "budget"
            break
    result.validation_history = tuple(history)
    return result
