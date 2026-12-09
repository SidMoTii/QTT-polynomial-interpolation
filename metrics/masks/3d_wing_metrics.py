"""Benchmark coarse-to-fine interpolation and direct cross on the 3D wing mask."""

import argparse
import fcntl
from itertools import count
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import teneva as ten
import torch as tn
import torchtt as tntt
from teneva.cross import _func as teneva_cross_block, _iter as teneva_maxvol_update

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from metrics.mutils import chord, wing_mask, wing_mask_pc, y_t, z_planform
from src.qtt_interpolation.comb import combqtt_full, get_roott, qttc_from_TT
from src.qtt_interpolation.qtt_morton_cross import (
    QTTMortonFit,
    contract_binary_side,
    evaluate_binary_tt,
)

DIRECT_CROSS_METHODS = ("cross", "cross-prrlu", "qtt-tucker-prrlu")
METHODS = ("cross", "cross-prrlu", "cross_int", "svd_int", "qtt-tucker", "qtt-tucker-prrlu")
AXIS_MIN = np.array([-2.0, -2.0, -1 / 16])
AXIS_SPAN = -2 * AXIS_MIN
BENCHMARK_VERSION = "3d_wing_absolute_rmse_v3"
DEFAULT_OUTPUT = BASE_DIR / "metrics" / "data" / "masks" / "3d_wing_budget_prrlu.jsonl"


def wing_values(indices, bits):
    """Evaluate the wing at integer grid coordinates in x, y, z order."""
    points = AXIS_MIN + AXIS_SPAN * np.asarray(indices) / (2**bits)
    return wing_mask_pc(*points.T)


def morton_bits(indices, bits):
    """Convert xyz coordinates to MSB-first TT modes in z, y, x order."""
    shifts = np.arange(bits - 1, -1, -1)
    return ((indices[:, None, ::-1] >> shifts[None, :, None]) & 1).reshape(-1, 3 * bits)


def xyz_indices(indices, bits):
    """Reverse the Morton-bit layout used by the interleaved TT."""
    weights = 1 << np.arange(bits - 1, -1, -1)
    return weights @ indices.reshape(-1, bits, 3)[:, :, ::-1]


def seed_for(base, rep, bits, stream):
    return int(np.random.SeedSequence([base, rep, bits, stream]).generate_state(1)[0])


def reference_sample(bits, count, seed):
    indices = np.random.default_rng(seed).integers(0, 2**bits, size=(count, 3))
    return indices, wing_values(indices, bits)


def wing_grid_slabs(bits, xy_bounds=None):
    n = 2**bits
    axes = [start + span * np.arange(n) / n
            for start, span in zip(AXIS_MIN, AXIS_SPAN)]
    x_offset = 0
    if xy_bounds is not None:
        x_bound, y_bound = xy_bounds
        x_offset = x_bound.start
        axes[0], axes[1] = axes[0][x_bound], axes[1][y_bound]
    # Limit the geometry oracle's dense temporary arrays to a slab.
    slab_size = max(1, (2**22) // (len(axes[1]) * n))
    for start in range(0, len(axes[0]), slab_size):
        stop = min(start + slab_size, len(axes[0]))
        yield x_offset + start, wing_mask(
            *np.meshgrid(axes[0][start:stop], axes[1], axes[2], indexing="ij", copy=False))


def dense_wing_grid(bits):
    n = 2**bits
    grid = tn.empty((n, n, n), dtype=tn.float64)
    for start, slab in wing_grid_slabs(bits):
        grid[start:start + len(slab)] = slab
    return grid


def morton_wing_support(bits):
    coordinates = np.arange(2**bits, dtype=np.int64)
    spread = np.zeros_like(coordinates)
    for bit in range(bits):
        spread |= ((coordinates >> bit) & 1) << (3 * bit)
    codes, values = [], []
    n = 2**bits
    # The reference mask is zero outside eta [-1,1] and xi [-.5,.5].
    x_bound = slice(n // 4, 3 * n // 4 + 1)
    y_bound = slice((3 * n + 7) // 8, 5 * n // 8 + 1)
    for start, slab in wing_grid_slabs(bits, (x_bound, y_bound)):
        indexes = slab.nonzero(as_tuple=True)
        x, y, z = (axis.numpy() for axis in indexes)
        codes.append(spread[start + x] | (spread[y_bound.start + y] << 1) | (spread[z] << 2))
        values.append(slab[indexes])
    return np.concatenate(codes), tn.cat(values)


def compact_grid_bounds(grid):
    """Crop zero-only spatial slices before the three-mode TT-SVD."""
    present = grid != 0
    bounds = []
    for axis in range(3):
        others = tuple(i for i in range(3) if i != axis)
        active = present.any(dim=others).nonzero().flatten()
        bounds.append(slice(int(active[0]), int(active[-1]) + 1) if len(active) else slice(0, 1))
    bounds = tuple(bounds)
    return grid[bounds].contiguous(), bounds


def comb_from_compact_grid(grid, bounds, bits, eps):
    """Restore the original mode lengths before quantizing the TT branches."""
    coarse = tntt.TT(grid, eps=eps)
    cores = []
    for core, interval in zip(coarse.cores, bounds):
        left, _, right = core.shape
        expanded = core.new_zeros((left, 2**bits, right))
        expanded[:, interval, :] = core
        cores.append(expanded)
    return qttc_from_TT(tntt.TT(cores), eps=eps)


def dense_morton_layout(grid, bits):
    axes = tuple(axis * bits + digit
                 for digit in range(bits) for axis in (2, 1, 0))
    return grid.reshape([2] * (3 * bits)).permute(axes).contiguous()


def evaluate_comb(comb, indices, bits):
    """Reuse the contracted root slice for all samples with the same y."""
    factors, coordinate_ids = [], []
    shifts = np.arange(bits, dtype=np.int64)
    for axis, branch in enumerate(comb):
        cores = [core.numpy().transpose(2, 1, 0) for core in branch[:0:-1]]
        coordinates, inverse = np.unique(indices[:, axis], return_inverse=True)
        # Reverse the bits because the branches contract from leaf to root.
        codes = ((coordinates[:, None] >> shifts) & 1) @ (1 << shifts[::-1])
        factors.append(contract_binary_side(cores, codes))
        coordinate_ids.append(inverse)

    x_id, y_id, z_id = coordinate_ids
    left = factors[0] @ comb[0][0][0].numpy().T
    right = factors[2] @ comb[2][0][0].numpy().T
    middle = comb[1][0][0].numpy()
    sample_order = np.argsort(y_id, kind="stable")
    boundaries = np.searchsorted(y_id[sample_order], np.arange(len(factors[1]) + 1))
    result = np.empty(len(indices), dtype=left.dtype)
    # Keep the root-slice workspace bounded even at large spatial ranks.
    step = max(1, 2**22 // middle.shape[0])
    for start in range(0, len(factors[1]), step):
        stop = min(start + step, len(factors[1]))
        root_slices = (factors[1][start:stop] @ middle.T).reshape(
            -1, left.shape[1], right.shape[1])
        for center, root_slice in enumerate(root_slices, start):
            rows = sample_order[boundaries[center]:boundaries[center + 1]]
            contracted = left[x_id[rows]] @ root_slice
            result[rows] = np.einsum("nr,nr->n", contracted, right[z_id[rows]])
    return result


def evaluate(approximation, indices, bits):
    if isinstance(approximation, tntt.TT):
        cores = [core.numpy() for core in approximation.cores]
        return evaluate_binary_tt(cores, morton_bits(indices, bits))
    if isinstance(approximation, list):
        return evaluate_comb(approximation, indices, bits)
    return approximation.evaluate(indices)


def approximation_size(approximation):
    if isinstance(approximation, tntt.TT):
        return list(approximation.R), sum(core.numel() for core in approximation.cores)
    if isinstance(approximation, list):
        root = [1] + [int(core.shape[2]) for core in get_roott(approximation)]
        branches = [[1] + [int(core.shape[2]) for core in branch]
                    for branch in approximation]
        parameters = sum(core.numel() for branch in approximation for core in branch)
        return [root, *branches], parameters
    return approximation.ranks, approximation.parameter_count


def maxvol_sweep(oracle, initial, *, pivot_sets=None, rank_growth=0):
    """Retain pivots across adaptive sweeps and let rectangular maxvol add rows."""
    tensor = ten.copy(initial)
    depth = len(tensor)
    digits = [np.arange(core.shape[1], dtype=int)[:, None] for core in tensor]
    starting_ranks = ten.ranks(initial)
    if pivot_sets is None:
        left, right = [None] * (depth + 1), [None] * (depth + 1)
        passes = (False, True)
    else:
        left, right = pivot_sets
        passes = (True,)
    info = {"m": 0, "m_max": None}
    # Teneva initializes the pivots, then samples the target in both directions.
    # Its full-TT change norm is unused because validation controls stopping.
    for sample_target in passes:
        for left_to_right in (True, False):
            sites = range(depth) if left_to_right else range(depth - 1, -1, -1)
            pivots = left if left_to_right else right
            bridge = np.ones((1, 1))
            for site in sites:
                incoming = site if left_to_right else site + 1
                outgoing = site + 1 if left_to_right else site
                if sample_target:
                    block = teneva_cross_block(oracle, digits[site], left[site], right[site + 1], info)
                elif left_to_right:
                    block = np.tensordot(bridge, tensor[site], 1)
                else:
                    block = np.tensordot(tensor[site], bridge, 1)
                growth = 0
                if sample_target and rank_growth:
                    left_rank, mode, right_rank = block.shape
                    width = (min(left_rank * mode, right_rank) if left_to_right
                             else min(left_rank, mode * right_rank))
                    # Share one per-bond growth allowance across both directions.
                    growth = min(rank_growth, max(0, starting_ranks[outgoing] + rank_growth - width))
                tensor[site], bridge, pivots[outgoing] = teneva_maxvol_update(
                    block, digits[site], pivots[incoming], dr_min=0, dr_max=growth,
                    ltr=left_to_right)
            if left_to_right:
                tensor[-1] = np.tensordot(tensor[-1], bridge, 1)
            else:
                tensor[0] = np.tensordot(bridge, tensor[0], 1)
    return tensor, (left, right)


def fit_morton_cross(bits, validation, args, seed):
    """Fit the Morton TT by maxvol with scheduled or adaptive ranks."""
    started = perf_counter()
    validation_indices, reference = validation
    validation_bits = morton_bits(validation_indices, bits)
    shape = [2] * (3 * bits)
    rng = np.random.default_rng(seed)
    previous = None
    pivots = None
    cache = {}
    history = []
    # One integer key per point avoids Teneva's tuples of 3*p NumPy integers.
    weights = 1 << np.arange(len(shape) - 1, -1, -1, dtype=np.int64)

    def oracle(indices):
        keys = (indices @ weights).tolist()
        missing = {key: row for row, key in enumerate(keys) if key not in cache}
        if missing:
            rows = np.fromiter(missing.values(), dtype=np.intp, count=len(missing))
            values = wing_values(xyz_indices(indices[rows], bits), bits)
            cache.update(zip(missing, values.tolist()))
        return np.fromiter((cache[key] for key in keys), dtype=np.float64, count=len(keys))

    sweeps = count(1) if args.max_sweeps is None else range(1, args.max_sweeps + 1)
    for sweep in sweeps:
        if args.adaptive_rank and previous is not None:
            cap = int(max(ten.ranks(previous))) + args.rank_step
            previous, pivots = maxvol_sweep(
                oracle, previous, pivot_sets=pivots, rank_growth=args.rank_step)
        else:
            cap = args.initial_rank + (sweep - 1) * args.rank_step
            ranks = [min(cap, 2**min(k, len(shape) - k))
                     for k in range(len(shape) + 1)]
            initial = ten.rand(shape, ranks, seed=rng)
            if previous is not None:
                for core, old in zip(initial, previous):
                    left, _, right = old.shape
                    # A path through the added ranks uses at least two new couplings.
                    # Small couplings preserve the previous fit while seeding pivots.
                    core *= 1e-3
                    core[:left, :, :right] = old
            previous, pivots = maxvol_sweep(oracle, initial)
        squared_error = 0.0
        for start in range(0, len(reference), args.batch_size):
            stop = start + args.batch_size
            residual = evaluate_binary_tt(previous, validation_bits[start:stop]) - reference[start:stop]
            squared_error += float(residual @ residual)
        rmse = float(np.sqrt(squared_error / len(reference)))
        history.append({
            "sweep": sweep,
            "rank_cap": cap,
            "max_rank": int(max(ten.ranks(previous))),
            "rmse": rmse,
            "unique_fit_queries": len(cache),
            "elapsed_seconds": perf_counter() - started,
        })
        if args.log:
            print(f"  maxvol sweep {sweep}, cap {cap}, rank {history[-1]['max_rank']}, "
                  f"RMSE {rmse:.6g}, calls {len(cache):,}", flush=True)
        if rmse <= args.cross_budget:
            break

    tt = tntt.TT([tn.as_tensor(core, dtype=tn.float64) for core in previous])
    diagnostics = fit_diagnostics(
        history, "e_vld" if rmse <= args.cross_budget else "sweep_limit", len(cache))
    if not args.adaptive_rank:
        diagnostics["rank_extension_scale"] = 1e-3
    return tt, perf_counter() - started, diagnostics


def fit_diagnostics(history, stop_reason, queries):
    return {
        "fit_queries": queries,
        "cross_stop": stop_reason,
        "cross_sweeps": len(history),
        "validation_history": history,
    }


def wing_training_seeds(bits, count, seed):
    if not count:
        return None
    rng = np.random.default_rng(seed_for(seed, 0, bits, 3))
    # Draw training probes near the thin wing using its physical bounds.
    points = rng.uniform((-1.0, -0.5, -0.01), (1.0, 0.5, 0.01), size=(count, 3))
    return ((points - AXIS_MIN) / AXIS_SPAN * 2**bits).astype(np.int64)


def wing_boundary_probes(bits, count, seed):
    rng = np.random.default_rng(seed_for(seed, 0, bits, 5))
    grid_size = 1 << bits
    spacing = AXIS_SPAN / grid_size

    def sample(sweep):
        x, y = rng.uniform((-1.0, -0.5), (1.0, 0.5), size=(count, 2)).T
        edge_count = count // 4
        signs = rng.choice((-1, 1), size=(3, count))
        offsets = rng.choice((1, 2, 4, 8), size=count)
        x[:edge_count] = signs[0, :edge_count] + signs[1, :edge_count] * offsets[:edge_count] * spacing[0]
        band = slice(edge_count, 2 * edge_count)
        y[band] = 0.5 * signs[0, band] + signs[1, band] * offsets[band] * spacing[1]
        surface = z_planform(x) + signs[2] * chord(x) * y_t(np.clip(y + 0.5, 0.0, 1.0))
        z = surface + rng.choice((-1, 1), size=count) * offsets * spacing[2]
        points = np.column_stack((x, y, z))
        return np.clip(np.floor((points - AXIS_MIN) / spacing), 0, grid_size - 1).astype(np.int64)

    return sample


def fit_prrlu(method, bits, validation, args, seed, confirmation=None):
    if method == "cross-prrlu":
        from src.qtt_interpolation.qtt_morton_cross import fit
        options = {}
        boundary_probes = args.morton_boundary_probes
    else:
        from src.qtt_interpolation.qtt_tucker_cross import fit
        options = {"bit_order": args.tucker_bit_order}
        boundary_probes = args.tucker_boundary_probes
    if boundary_probes:
        options["global_probes"] = wing_boundary_probes(bits, boundary_probes, seed)
    if confirmation is not None:
        options.update(confirmation=confirmation, confirmation_budget=args.confirmation_budget)

    started = perf_counter()
    indices, reference = validation
    initial = wing_training_seeds(bits, args.tucker_wing_seeds, seed)
    result = fit(
        lambda coords: wing_values(coords, bits), bits,
        initial_rank=args.initial_rank, rank_step=args.rank_step, adaptive_rank=args.adaptive_rank,
        max_sweeps=args.max_sweeps, validation_indices=indices,
        validation_values=reference, budget=args.cross_budget, seed=seed, log=args.log,
        initial_indices=initial, **options,
    )
    diagnostics = fit_diagnostics(
        result.validation_history, result.stop_reason, result.unique_fit_queries)
    if confirmation is not None:
        diagnostics["confirmation_rmse"] = result.validation_history[-1].get("confirmation_rmse")
    return result, perf_counter() - started, diagnostics


def prepare_interpolation(method, validation, args, rep):
    """Build and time the reusable coarse representation and labeled shifts."""
    from src.qtt_interpolation.volume_interpolation import (
        interpolate_comb_cubic,
        interpolate_morton_cubic,
        prepare_comb_cubic,
        prepare_morton_cubic,
        morton_tt_svd,
    )

    diagnostics = {}
    input_seconds = 0.0
    if method == "cross_int":
        coarse, build_time, diagnostics = fit_morton_cross(
            args.p_coarse, validation, args,
            seed_for(args.seed, rep, args.p_coarse, 2))
    else:
        if args.log:
            print(f"  building the p={args.p_coarse} coarse input", flush=True)
        input_started = perf_counter()
        if method == "svd_int":
            codes, values = morton_wing_support(args.p_coarse)
            started = perf_counter()
            input_seconds = started - input_started
            coarse = morton_tt_svd(codes, values, args.p_coarse, eps=args.coarse_eps)
            del codes, values
        else:
            grid = dense_wing_grid(args.p_coarse)
            started = perf_counter()
            input_seconds = started - input_started
            compact, bounds = compact_grid_bounds(grid)
            del grid
            coarse = comb_from_compact_grid(compact, bounds, args.p_coarse, args.coarse_eps)
            del compact
        build_time = perf_counter() - started
        if args.log:
            print(f"  coarse decomposition in {build_time:.3f} s", flush=True)

    started = perf_counter()
    if method == "qtt-tucker":
        prepared = prepare_comb_cubic(coarse, eps=args.coarse_eps)
        interpolate = interpolate_comb_cubic
    else:
        prepared = prepare_morton_cubic(coarse, eps=args.coarse_eps)
        interpolate = interpolate_morton_cubic
    timings = {
        "coarse_input_seconds": input_seconds,
        "coarse_build_seconds": build_time,
        "coarse_shift_round_seconds": perf_counter() - started,
    }
    if args.log:
        print(f"  coarse shift and round in {timings['coarse_shift_round_seconds']:.3f} s", flush=True)
    started = perf_counter()
    if method == "cross_int":
        coarse_rmse = diagnostics["validation_history"][-1]["rmse"]
    else:
        coarse_rmse, _, _, _ = error_statistics(
            coarse, args.p_coarse, sampled_batches(validation, args.batch_size, coarse))
    timings["coarse_validation_seconds"] = perf_counter() - started
    coarse_budget = args.cross_budget if method == "cross_int" else args.budget
    coarse_validation = {
        "coarse_validation_rmse": coarse_rmse,
        "coarse_validation_target_reached": coarse_rmse <= coarse_budget,
    }
    return prepared, interpolate, timings, {**coarse_validation, **diagnostics}


def dense_error_statistics(approximation, reference, bits):
    """Compute exact errors by contracting the whole network on small grids."""
    if isinstance(approximation, (tntt.TT, QTTMortonFit)):
        reference = dense_morton_layout(reference, bits)
        if isinstance(approximation, QTTMortonFit):
            approximation = tntt.TT([tn.from_numpy(core) for core in approximation.cores])
        estimated = approximation.full()
    else:
        is_comb = isinstance(approximation, list)
        comb = approximation if is_comb else approximation.to_comb()
        estimated = combqtt_full(comb)
        if not is_comb and approximation.bit_order == "lsb":
            axes = [axis * bits + digit
                    for axis in range(3) for digit in range(bits - 1, -1, -1)]
            estimated = estimated.reshape([2] * (3 * bits)).permute(axes).reshape_as(reference)
    residual = (estimated - reference).reshape(-1)
    count = residual.numel()
    rmse = tn.linalg.vector_norm(residual).item() / np.sqrt(count)
    return float(rmse), residual.abs().max().item(), count, 0.0


def full_reference_batches(bits, batch_size):
    n = 2**bits
    for start in range(0, n**3, batch_size):
        flat = np.arange(start, min(start + batch_size, n**3), dtype=np.int64)
        coordinates = np.column_stack((flat // n**2, flat // n % n, flat % n))
        yield coordinates, wing_values(coordinates, bits)


def error_statistics(approximation, bits, batches):
    count = 0
    squared_sum = 0.0
    squared_sum_squares = 0.0
    max_error = 0.0
    for indices, reference in batches:
        residual = evaluate(approximation, indices, bits) - reference
        squared = residual**2
        count += len(residual)
        squared_sum += float(np.sum(squared))
        squared_sum_squares += float(np.dot(squared, squared))
        max_error = max(max_error, float(np.max(np.abs(residual))))
    mse = squared_sum / count
    rmse = np.sqrt(mse)
    standard_error = 0.0
    if count > 1 and rmse > 0:
        variance = max(0.0, (squared_sum_squares - count * mse**2) / (count - 1))
        standard_error = np.sqrt(variance / count) / (2 * rmse)
    return float(rmse), max_error, count, float(standard_error)


def sampled_batches(sample, batch_size, approximation=None):
    if isinstance(approximation, list):
        # Comb evaluation bounds its own workspace and shares slices across samples.
        yield sample
        return
    indices, reference = sample
    if isinstance(approximation, tntt.TT):
        rank = max(approximation.R)
        if rank >= 256:
            # Larger batches share many short paths. Bound each unique-state
            # table by 2**27 float64 entries, including at higher ranks.
            batch_size = max(batch_size, 2**27 // rank)
    for start in range(0, len(indices), batch_size):
        stop = start + batch_size
        yield indices[start:stop], reference[start:stop]


def load_completed(path, config, tti_kernel):
    if not path.exists():
        return set()
    completed = set()
    with path.open() as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (isinstance(row, dict)
                    and row.get("benchmark_version") == BENCHMARK_VERSION
                    and row.get("config") == config):
                method = row["method"]
                if method in DIRECT_CROSS_METHODS or row.get("tti_kernel", "bspline") == tti_kernel:
                    completed.add((row["rep"], row["scale"], method))
    return completed


def append_checkpoint(path, row):
    line = (json.dumps(row, allow_nan=False) + "\n").encode()
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if stream.tell():
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                stream.write(b"\n")
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p-coarse", type=int, default=10)
    parser.add_argument("--p-final", type=int, default=15)
    parser.add_argument("--p-start", type=int, help="First fine scale to evaluate")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--rep-start", type=int, default=1)
    parser.add_argument("--methods", default=",".join(METHODS),
                        help=f"Comma-separated methods from {', '.join(METHODS)}")
    parser.add_argument("--budget", type=float,
                        help="Absolute RMSE budget for interpolation and default override for cross")
    parser.add_argument("--cross-budget", type=float,
                        help="Absolute stopping RMSE for cross fits (default 1e-3)")
    parser.add_argument("--initial-rank", type=int, default=20)
    parser.add_argument("--rank-step", type=int, default=5)
    parser.add_argument("--adaptive-rank", action="store_true",
                        help="Allow rank-step new pivots per bond based on each sweep's local factorizations")
    sweep_limit = parser.add_mutually_exclusive_group()
    sweep_limit.add_argument("--max-sweeps", type=int, default=40)
    sweep_limit.add_argument("--no-sweep-limit", dest="max_sweeps", action="store_const",
                             const=None, help="Continue cross sweeps until validation meets the budget")
    parser.add_argument("--validation-size", type=int, default=2**16)
    parser.add_argument("--tucker-bit-order", choices=("msb", "lsb"), default="msb",
                        help="Which bit is nearest the Tucker root")
    parser.add_argument("--tucker-wing-seeds", type=int, default=0,
                        help="Additional training-only probes near the wing for prrLU")
    parser.add_argument("--tucker-boundary-probes", type=int, default=0,
                        help="Wing-boundary global training probes per sweep for QTT-Tucker prrLU")
    parser.add_argument("--morton-boundary-probes", type=int, default=0,
                        help="Wing-boundary global training probes per sweep for interleaved prrLU")
    parser.add_argument("--confirmation-size", type=int, default=0,
                        help="Independent stopping sample size for prrLU")
    parser.add_argument("--confirmation-budget", type=float,
                        help="Stopping RMSE on the confirmation sample (default cross budget)")
    parser.add_argument("--samples", type=int, default=2**14)
    parser.add_argument("--batch-size", type=int, default=2**11)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--coarse-eps", type=float, default=1e-12)
    parser.add_argument("--interpolation-eps", type=float, default=1e-14)
    parser.add_argument("--tti-kernel", choices=("keys", "bspline"), default="keys",
                        help="Four-tap cubic kernel for TTI (Keys a=-1/2 by default)")
    parser.add_argument("--error-metric", choices=("uniform_sampled_rmse", "uniform_full_rmse"),
                        default="uniform_sampled_rmse")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--log", action="store_true", help="Show progress after each cross sweep")
    args = parser.parse_args()
    if args.cross_budget is None:
        args.cross_budget = 1e-3 if args.budget is None else args.budget
    if args.budget is None:
        args.budget = 1e-2
    args.methods = tuple(dict.fromkeys(method.strip() for method in args.methods.split(",")))
    if any(method not in METHODS for method in args.methods):
        parser.error(f"--methods must be a comma-separated selection from {', '.join(METHODS)}")
    if not 0 < args.p_coarse < args.p_final:
        parser.error("require 0 < --p-coarse < --p-final")
    if args.p_start is None:
        args.p_start = args.p_coarse + 1
    if not args.p_coarse < args.p_start <= args.p_final:
        parser.error("require --p-coarse < --p-start <= --p-final")
    if args.p_coarse < 2 and any(
            method in {"cross_int", "svd_int", "qtt-tucker"} for method in args.methods):
        parser.error("--p-coarse must be at least 2 for cubic interpolation")
    if args.max_sweeps is not None and args.max_sweeps < 1:
        parser.error("--max-sweeps must be positive")
    for field in ("reps", "rep_start", "initial_rank", "rank_step", "validation_size",
                  "samples", "batch_size"):
        if getattr(args, field) < 1:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    for field in ("budget", "cross_budget", "coarse_eps", "interpolation_eps"):
        value = getattr(args, field)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"--{field.replace('_', '-')} must be finite and positive")
    if args.seed < 0 or args.tucker_wing_seeds < 0:
        parser.error("--seed and --tucker-wing-seeds must be nonnegative")
    for field in ("tucker_boundary_probes", "morton_boundary_probes", "confirmation_size"):
        if getattr(args, field) < 0:
            parser.error(f"--{field.replace('_', '-')} must be nonnegative")
    if args.tucker_boundary_probes and "qtt-tucker-prrlu" not in args.methods:
        parser.error("--tucker-boundary-probes requires qtt-tucker-prrlu")
    if args.morton_boundary_probes and "cross-prrlu" not in args.methods:
        parser.error("--morton-boundary-probes requires cross-prrlu")
    if args.confirmation_size and not {"cross-prrlu", "qtt-tucker-prrlu"}.intersection(args.methods):
        parser.error("--confirmation-size requires a prrLU method")
    if args.confirmation_budget is not None and (
            not args.confirmation_size or not 0 < args.confirmation_budget <= args.cross_budget):
        parser.error("--confirmation-budget requires --confirmation-size and must be within --cross-budget")
    return args


def main():
    args = parse_args()
    tn.set_default_dtype(tn.float64)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = {field: getattr(args, field) for field in (
        "p_coarse", "budget", "cross_budget", "initial_rank", "rank_step", "max_sweeps",
        "validation_size", "samples", "batch_size", "seed", "coarse_eps",
        "interpolation_eps", "error_metric", "tucker_bit_order", "tucker_wing_seeds",
    )}
    if args.adaptive_rank:
        config["adaptive_rank"] = True
    if args.tucker_boundary_probes:
        config["tucker_boundary_probes"] = args.tucker_boundary_probes
    if args.morton_boundary_probes:
        config["morton_boundary_probes"] = args.morton_boundary_probes
    if args.confirmation_size:
        config.update(confirmation_size=args.confirmation_size,
                      confirmation_budget=args.confirmation_budget or args.cross_budget)
    completed = load_completed(args.output, config, args.tti_kernel)
    for rep in range(args.rep_start, args.rep_start + args.reps):
        coarse_cache = {}
        coarse_validation = None
        for bits in range(args.p_start, args.p_final + 1):
            pending = [method for method in args.methods
                       if (rep, bits, method) not in completed]
            if not pending:
                continue
            validation = reference_sample(
                bits, args.validation_size, seed_for(args.seed, rep, bits, 0))
            sample, dense_reference = None, None
            if args.error_metric == "uniform_sampled_rmse":
                sample = reference_sample(
                    bits, args.samples, seed_for(args.seed, rep, bits, 1))
            elif bits <= 7:
                dense_reference = dense_wing_grid(bits)
            for method in pending:
                print(f"rep {rep}, scale {bits}, {method}", flush=True)
                seed = seed_for(args.seed, rep, bits, 2)
                timings = {}
                if method == "cross":
                    approximation, build_seconds, diagnostics = fit_morton_cross(
                        bits, validation, args, seed)
                elif method in DIRECT_CROSS_METHODS:
                    confirmation = None
                    if args.confirmation_size:
                        confirmation = reference_sample(
                            bits, args.confirmation_size, seed_for(args.seed, rep, bits, 4))
                    approximation, build_seconds, diagnostics = fit_prrlu(
                        method, bits, validation, args, seed, confirmation=confirmation)
                else:
                    if method not in coarse_cache:
                        if coarse_validation is None:
                            coarse_seed = seed_for(args.seed, rep, args.p_coarse, 0)
                            coarse_validation = reference_sample(
                                args.p_coarse, args.validation_size, coarse_seed)
                        coarse_cache[method] = prepare_interpolation(
                            method, coarse_validation, args, rep)
                    prepared, interpolate, coarse_timings, diagnostics = coarse_cache[method]
                    timings = dict(coarse_timings)
                    started = perf_counter()
                    approximation = interpolate(
                        prepared, bits, eps=args.interpolation_eps, kernel=args.tti_kernel)
                    timings["fine_interpolation_seconds"] = perf_counter() - started
                    build_seconds = sum(timings[key] for key in (
                        "coarse_build_seconds", "coarse_shift_round_seconds", "fine_interpolation_seconds"))

                budget = args.cross_budget if method in DIRECT_CROSS_METHODS else args.budget
                validation_started = perf_counter()
                history = diagnostics.get("validation_history") if not timings else None
                if history:
                    validation_rmse = history[-1]["rmse"]
                else:
                    validation_rmse, _, _, _ = error_statistics(
                        approximation, bits, sampled_batches(validation, args.batch_size, approximation))
                fine_validation_seconds = perf_counter() - validation_started
                evaluation_started = perf_counter()
                if dense_reference is not None:
                    rmse, linf, count, stderr = dense_error_statistics(
                        approximation, dense_reference, bits)
                else:
                    batches = (full_reference_batches(bits, args.batch_size) if sample is None
                               else sampled_batches(sample, args.batch_size, approximation))
                    rmse, linf, count, stderr = error_statistics(approximation, bits, batches)
                evaluation_seconds = perf_counter() - evaluation_started
                ranks, parameters = approximation_size(approximation)
                max_rank = (max(map(max, ranks)) if method.startswith("qtt-tucker")
                            else max(ranks))
                row = {
                    "benchmark_version": BENCHMARK_VERSION,
                    "config": config,
                    "rep": rep,
                    "method": method,
                    "scale": bits,
                    "accuracy_budget": budget,
                    "accuracy_met": rmse <= budget,
                    "validation_rmse": validation_rmse,
                    "validation_target_reached": validation_rmse <= budget,
                    "validation_size": args.validation_size,
                    "error": rmse,
                    "serror": stderr if sample is not None else 0.0,
                    "error_metric": args.error_metric,
                    "error_points": count,
                    "linf_error": linf,
                    "time": build_seconds,
                    "fine_validation_seconds": fine_validation_seconds,
                    "error_evaluation_seconds": evaluation_seconds,
                    "rmax": int(max_rank),
                    "ranks": ranks,
                    "parameter_count": int(parameters),
                    "erank": parameters / 2**(3 * bits),
                }
                if timings:
                    row["tti_kernel"] = args.tti_kernel
                    row["tti_boundary"] = "periodic"
                    row["interpolation_timings"] = timings
                    row["coarse_setup_reused_across_scales"] = True
                    row["final_global_round_count"] = 0
                    row["coarse_labeled_round_count"] = 3
                    row["fine_polynomial_round_count"] = 1
                    for field in ("coarse_validation_rmse", "coarse_validation_target_reached"):
                        row[field] = diagnostics[field]
                if method == "cross_int":
                    row["coarse_cross"] = {
                        field: diagnostics[field] for field in (
                            "fit_queries", "cross_stop", "cross_sweeps", "validation_history"
                        )
                    }
                else:
                    row.update(diagnostics)
                append_checkpoint(args.output, row)
                print(f"  RMSE {rmse:.6g}, validation {validation_rmse:.6g}, "
                      f"rank {max_rank}, time {build_seconds:.3f} s", flush=True)


if __name__ == "__main__":
    main()
