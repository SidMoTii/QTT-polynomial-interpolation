"""Exhaustive, streamed four-tap TTI second-derivative error."""

from pathlib import Path
import csv
import os
import sys
from time import perf_counter

import numpy as np
import torch as tn
import torchtt as tntt


BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from metrics.mutils import f_h3  # noqa: E402
from src.qtt_interpolation.int_tools import qtt_I_1D  # noqa: E402


COARSE_LEVEL = 18
TARGET_LEVEL = int(os.environ.get("QTT_TARGET_LEVEL", "28"))
TT_EPS = 1e-14
CELL_BLOCK = int(os.environ.get("QTT_CELL_BLOCK", str(2**12)))
REFERENCE_BATCH = int(os.environ.get("QTT_REFERENCE_BATCH", str(2**18)))
OUTPUT_PATH = (BASE_DIR / "metrics" / "data" / "masks" /
               f"four_tap_tti_dd_dense_p{TARGET_LEVEL}.csv")


def expand_prefix(cores: list[tn.Tensor]) -> tn.Tensor:
    """Return one split-interface row for every coarse binary index."""
    interface = tn.ones((1, 1), dtype=cores[0].dtype)
    for core in cores:
        interface = tn.einsum("ir,rbs->ibs", interface, core)
        interface = interface.reshape(-1, core.shape[-1])
    return interface


def expand_tail(cores: list[tn.Tensor]) -> tn.Tensor:
    """Return split-rank by local-grid matrix for the fine TT modes."""
    split_rank = cores[0].shape[0]
    interface = tn.eye(split_rank, dtype=cores[0].dtype).reshape(
        split_rank, 1, split_rank)
    for core in cores:
        interface = tn.einsum("ipr,rbs->ipbs", interface, core)
        interface = interface.reshape(
            split_rank, -1, core.shape[-1])
    return interface[:, :, 0]


def exact_second_derivative(start: int, stop: int, size: int) -> np.ndarray:
    x = (tn.arange(start, stop, dtype=tn.float64) / size).requires_grad_(True)
    value = f_h3(x)
    first = tn.autograd.grad(
        value, x, tn.ones_like(value), create_graph=True)[0]
    second = tn.autograd.grad(first, x, tn.ones_like(first))[0]
    return second.detach().numpy()


def main() -> None:
    if TARGET_LEVEL <= COARSE_LEVEL:
        raise ValueError("target level must exceed coarse level")
    tn.set_default_dtype(tn.float64)
    tn.set_num_threads(min(18, tn.get_num_threads()))
    try:
        tn.set_num_interop_threads(1)
    except RuntimeError:
        pass

    coarse_size = 2**COARSE_LEVEL
    target_size = 2**TARGET_LEVEL
    refinement = 2**(TARGET_LEVEL - COARSE_LEVEL)
    x_nodes = tn.arange(coarse_size + 1, dtype=tn.float64) / coarse_size
    y_nodes = f_h3(x_nodes).detach()
    x_coarse = x_nodes[:-1]
    coarse_qtt = tntt.TT(
        y_nodes[:-1], [2]*COARSE_LEVEL, eps=TT_EPS)
    boundary_value = y_nodes[-1]

    # Exact float64 evaluation of the unfiltered four-tap formula, without
    # coarse-TT compression or output-TT rounding.
    extended = tn.empty(coarse_size + 3, dtype=tn.float64)
    extended[1:coarse_size + 2] = y_nodes
    extended[0] = 3*y_nodes[0] - 3*y_nodes[1] + y_nodes[2]
    extended[-1] = 3*y_nodes[-1] - 3*y_nodes[-2] + y_nodes[-3]
    u = tn.arange(refinement, dtype=tn.float64) / refinement
    direct_weights = tn.stack((
        1-u,
        -2+3*u,
        1-3*u,
        u,
    ))

    started = perf_counter()
    local_dd = qtt_I_1D(
        coarse_qtt,
        TARGET_LEVEL,
        boundary_value,
        eps=TT_EPS,
        order=2,
        p_derivative=2,
        boundary="quadratic",
    )
    construction_seconds = perf_counter() - started

    prefix = expand_prefix(local_dd.cores[:COARSE_LEVEL])
    tail = expand_tail(local_dd.cores[COARSE_LEVEL:])
    if prefix.shape[1] != tail.shape[0]:
        raise RuntimeError("TT split dimensions do not match")

    squared_error = 0.0
    maximum_error = 0.0
    weighted_squared_error = 0.0
    weight_sum = 0.0
    direct_squared_error = 0.0
    direct_maximum_error = 0.0
    direct_weighted_squared_error = 0.0
    direct_weight_sum = 0.0
    tti_direct_squared_difference = 0.0
    tti_direct_maximum_difference = 0.0
    processed = 0
    started = perf_counter()

    for cell_start in range(0, coarse_size, CELL_BLOCK):
        cell_stop = min(cell_start + CELL_BLOCK, coarse_size)
        approximation = (coarse_size**2 *
                         (prefix[cell_start:cell_stop] @ tail))
        approximation = approximation.reshape(-1).numpy()
        cells = tn.arange(cell_start, cell_stop)
        direct_samples = tn.stack((
            extended[cells],
            extended[cells + 1],
            extended[cells + 2],
            extended[cells + 3],
        ), dim=1)
        direct_approximation = (
            coarse_size**2 * (direct_samples @ direct_weights))
        direct_approximation = direct_approximation.reshape(-1).numpy()
        point_start = cell_start * refinement
        point_stop = cell_stop * refinement

        for start in range(point_start, point_stop, REFERENCE_BATCH):
            stop = min(start + REFERENCE_BATCH, point_stop)
            local_start = start - point_start
            local_stop = stop - point_start
            estimate = approximation[local_start:local_stop]
            direct_estimate = direct_approximation[local_start:local_stop]
            reference = exact_second_derivative(start, stop, target_size)
            residual = estimate - reference
            residual_squared = residual**2
            weights = estimate**2
            squared_error += float(np.sum(residual_squared))
            maximum_error = max(
                maximum_error, float(np.max(np.abs(residual))))
            weighted_squared_error += float(np.dot(weights, residual_squared))
            weight_sum += float(np.sum(weights))

            direct_residual = direct_estimate - reference
            direct_residual_squared = direct_residual**2
            direct_weights_squared = direct_estimate**2
            direct_squared_error += float(np.sum(direct_residual_squared))
            direct_maximum_error = max(
                direct_maximum_error,
                float(np.max(np.abs(direct_residual))))
            direct_weighted_squared_error += float(np.dot(
                direct_weights_squared, direct_residual_squared))
            direct_weight_sum += float(np.sum(direct_weights_squared))

            tti_direct_difference = estimate - direct_estimate
            tti_direct_squared_difference += float(np.dot(
                tti_direct_difference, tti_direct_difference))
            tti_direct_maximum_difference = max(
                tti_direct_maximum_difference,
                float(np.max(np.abs(tti_direct_difference))))
            processed += stop - start

        blocks_done = (cell_stop + CELL_BLOCK - 1) // CELL_BLOCK
        blocks_total = (coarse_size + CELL_BLOCK - 1) // CELL_BLOCK
        if blocks_done == 1 or blocks_done % 8 == 0 or cell_stop == coarse_size:
            elapsed = perf_counter() - started
            print(f"blocks {blocks_done:3d}/{blocks_total}; "
                  f"points {processed:,}/{target_size:,}; {elapsed:.1f}s",
                  flush=True)

    evaluation_seconds = perf_counter() - started
    row = {
        "coarse_level": COARSE_LEVEL,
        "target_level": TARGET_LEVEL,
        "number_of_points": target_size,
        "coarse_h": 2.0**(-COARSE_LEVEL),
        "target_dx": 2.0**(-TARGET_LEVEL),
        "uniform_rmse": np.sqrt(squared_error / target_size),
        "linf_error": maximum_error,
        "tt_weighted_rmse_exact": np.sqrt(
            weighted_squared_error / weight_sum),
        "direct_uniform_rmse": np.sqrt(
            direct_squared_error / target_size),
        "direct_linf_error": direct_maximum_error,
        "direct_self_weighted_rmse": np.sqrt(
            direct_weighted_squared_error / direct_weight_sum),
        "tti_vs_direct_rmse": np.sqrt(
            tti_direct_squared_difference / target_size),
        "tti_vs_direct_linf": tti_direct_maximum_difference,
        "max_rank": int(max(local_dd.R)),
        "split_rank": int(local_dd.R[COARSE_LEVEL]),
        "construction_seconds": construction_seconds,
        "evaluation_seconds": evaluation_seconds,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)

    print(f"uniform RMSE       = {row['uniform_rmse']:.12e}")
    print(f"Linf error         = {row['linf_error']:.12e}")
    print(f"TT-weighted RMSE   = {row['tt_weighted_rmse_exact']:.12e}")
    print(f"direct dense RMSE  = {row['direct_uniform_rmse']:.12e}")
    print(f"direct weighted    = {row['direct_self_weighted_rmse']:.12e}")
    print(f"TTI-direct RMSE    = {row['tti_vs_direct_rmse']:.12e}")
    print(f"max/split TT ranks = {row['max_rank']}/{row['split_rank']}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
