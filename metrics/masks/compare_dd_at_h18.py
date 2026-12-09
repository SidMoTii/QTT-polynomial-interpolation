"""Compare unfiltered cubic B-spline and six-tap TTI at h = 2^-18."""

from pathlib import Path
import csv
import sys
from time import perf_counter

import numpy as np
from scipy.interpolate import make_interp_spline
import torch as tn
import torchtt as tntt


BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from metrics.mutils import f_h3  # noqa: E402
from src.qtt_interpolation.int_tools import qtt_I_1D, qtt_I_1D_6tap  # noqa: E402


COARSE_LEVEL = 18
EVALUATION_LEVEL = 22
BATCH_SIZE = 2**18
TT_EPS = 1e-14
OUTPUT_PATH = BASE_DIR / "metrics" / "data" / "masks" / "dd_error_at_h18.csv"


def values(x: np.ndarray) -> np.ndarray:
    return f_h3(tn.from_numpy(x)).detach().numpy()


def exact_second_derivative(start: int, stop: int, denominator: int) -> np.ndarray:
    x = (tn.arange(start, stop, dtype=tn.float64) / denominator).requires_grad_(True)
    y = f_h3(x)
    first = tn.autograd.grad(y, x, tn.ones_like(y), create_graph=True)[0]
    second = tn.autograd.grad(first, x, tn.ones_like(first), create_graph=False)[0]
    return second.detach().numpy()


def direct_six_tap_second_derivative(
        y_nodes: np.ndarray, evaluation_size: int) -> np.ndarray:
    """Dense reference evaluation of the same six shifted polynomials."""
    coarse_size = y_nodes.size - 1
    refinement = evaluation_size // coarse_size
    if refinement * coarse_size != evaluation_size:
        raise ValueError("evaluation size must be a multiple of coarse size")

    # Indices -2, -1, 0, ..., N, N+1, N+2 with cubic extrapolation.
    extended = np.empty(coarse_size + 5, dtype=np.float64)
    extended[2:coarse_size + 3] = y_nodes
    extended[1] = 4*y_nodes[0] - 6*y_nodes[1] + 4*y_nodes[2] - y_nodes[3]
    extended[0] = 10*y_nodes[0] - 20*y_nodes[1] + 15*y_nodes[2] - 4*y_nodes[3]
    extended[-2] = 4*y_nodes[-1] - 6*y_nodes[-2] + 4*y_nodes[-3] - y_nodes[-4]
    extended[-1] = 10*y_nodes[-1] - 20*y_nodes[-2] + 15*y_nodes[-3] - 4*y_nodes[-4]

    coefficients = np.asarray([
        [-1,   3,  -3,   1],
        [ 4, -24,  30, -11],
        [30,   0, -54,  28],
        [ 4,  24,  30, -28],
        [-1,  -3,  -3,  11],
        [ 0,   0,   0,  -1],
    ], dtype=np.float64) / 36.0
    fine_indices = np.arange(evaluation_size)
    cells = fine_indices // refinement
    u = (fine_indices % refinement) / refinement
    result = np.zeros(evaluation_size, dtype=np.float64)
    for tap in range(6):
        second_weight = 2*coefficients[tap, 2] + 6*coefficients[tap, 3]*u
        result += extended[cells + tap] * second_weight
    return coarse_size**2 * result


def direct_four_tap_second_derivative(
        y_nodes: np.ndarray, evaluation_size: int,
        boundary: str = "linear") -> np.ndarray:
    """Dense raw cubic B-spline used by qtt_I_1D(order=2)."""
    coarse_size = y_nodes.size - 1
    refinement = evaluation_size // coarse_size
    if refinement * coarse_size != evaluation_size:
        raise ValueError("evaluation size must be a multiple of coarse size")

    # qtt_I_1D calls the linear option 'lineare'.  Its fallback uses the
    # quadratic ghost extrapolation below (and is currently selected by the
    # benchmark's boundary='linear' spelling).
    extended = np.empty(coarse_size + 3, dtype=np.float64)
    extended[1:coarse_size + 2] = y_nodes
    if boundary == "linear":
        extended[0] = 2*y_nodes[0] - y_nodes[1]
        extended[-1] = 2*y_nodes[-1] - y_nodes[-2]
    elif boundary == "quadratic":
        extended[0] = 3*y_nodes[0] - 3*y_nodes[1] + y_nodes[2]
        extended[-1] = 3*y_nodes[-1] - 3*y_nodes[-2] + y_nodes[-3]
    else:
        raise ValueError("boundary must be 'linear' or 'quadratic'")

    coefficients = np.asarray([
        [1, -3,  3, -1],
        [4,  0, -6,  3],
        [1,  3,  3, -3],
        [0,  0,  0,  1],
    ], dtype=np.float64) / 6.0
    fine_indices = np.arange(evaluation_size)
    cells = fine_indices // refinement
    u = (fine_indices % refinement) / refinement
    result = np.zeros(evaluation_size, dtype=np.float64)
    for tap in range(4):
        second_weight = 2*coefficients[tap, 2] + 6*coefficients[tap, 3]*u
        result += extended[cells + tap] * second_weight
    return coarse_size**2 * result


def main() -> None:
    tn.set_default_dtype(tn.float64)
    tn.set_num_threads(min(24, tn.get_num_threads()))
    try:
        tn.set_num_interop_threads(1)
    except RuntimeError:
        pass

    coarse_size = 2**COARSE_LEVEL
    evaluation_size = 2**EVALUATION_LEVEL
    h = 1.0 / coarse_size

    # Raw nodal values, including x=1 for the classical B-spline.
    x_nodes = np.linspace(0.0, 1.0, coarse_size + 1)
    y_nodes = values(x_nodes)

    started = perf_counter()
    bspline = make_interp_spline(x_nodes, y_nodes, k=3)
    x_eval = np.arange(evaluation_size, dtype=np.float64) / evaluation_size
    bspline_dd = bspline(x_eval, nu=2)
    bspline_time = perf_counter() - started

    started = perf_counter()
    direct_six_tap_dd = direct_six_tap_second_derivative(y_nodes, evaluation_size)
    direct_six_tap_time = perf_counter() - started

    started = perf_counter()
    direct_four_tap_linear_dd = direct_four_tap_second_derivative(
        y_nodes, evaluation_size, boundary="linear")
    direct_four_tap_quadratic_dd = direct_four_tap_second_derivative(
        y_nodes, evaluation_size, boundary="quadratic")
    direct_four_tap_time = perf_counter() - started

    # TTI stores the left endpoint of every coarse cell; x=1 is supplied as
    # the explicit right-boundary value.
    started = perf_counter()
    coarse_qtt = tntt.TT(
        tn.from_numpy(y_nodes[:-1]), [2]*COARSE_LEVEL, eps=TT_EPS)
    # Use the quadratic boundary explicitly; older benchmark data obtained
    # the same behavior accidentally by passing the unrecognized 'linear'.
    four_tap_legacy_local_dd = qtt_I_1D(
        coarse_qtt,
        EVALUATION_LEVEL,
        tn.tensor(y_nodes[-1], dtype=tn.float64),
        eps=TT_EPS,
        order=2,
        p_derivative=2,
        boundary='quadratic',
    )
    four_tap_legacy_dd = (
        coarse_size**2 * four_tap_legacy_local_dd).full().reshape(-1).numpy()
    four_tap_legacy_time = perf_counter() - started

    started = perf_counter()
    four_tap_linear_local_dd = qtt_I_1D(
        coarse_qtt,
        EVALUATION_LEVEL,
        tn.tensor(y_nodes[-1], dtype=tn.float64),
        eps=TT_EPS,
        order=2,
        p_derivative=2,
        boundary='lineare',
    )
    four_tap_linear_dd = (
        coarse_size**2 * four_tap_linear_local_dd).full().reshape(-1).numpy()
    four_tap_linear_time = perf_counter() - started

    started = perf_counter()
    local_dd = qtt_I_1D_6tap(
        coarse_qtt,
        EVALUATION_LEVEL,
        tn.tensor(y_nodes[-1], dtype=tn.float64),
        eps=TT_EPS,
        p_derivative=2,
        boundary='cubic',
    )
    six_tap_dd = (coarse_size**2 * local_dd).full().reshape(-1).numpy()
    six_tap_time = perf_counter() - started

    accumulators = {
        "interpolating cubic B-spline": {"sse": 0.0, "linf": 0.0},
        "four-tap direct quadratic BC": {"sse": 0.0, "linf": 0.0},
        "four-tap TTI benchmark BC": {"sse": 0.0, "linf": 0.0},
        "four-tap direct linear BC": {"sse": 0.0, "linf": 0.0},
        "four-tap TTI linear BC": {"sse": 0.0, "linf": 0.0},
        "six-tap direct": {"sse": 0.0, "linf": 0.0},
        "six-tap TTI": {"sse": 0.0, "linf": 0.0},
    }
    for start in range(0, evaluation_size, BATCH_SIZE):
        stop = min(start + BATCH_SIZE, evaluation_size)
        reference = exact_second_derivative(start, stop, evaluation_size)
        for name, approximation in (
            ("interpolating cubic B-spline", bspline_dd),
            ("four-tap direct quadratic BC", direct_four_tap_quadratic_dd),
            ("four-tap TTI benchmark BC", four_tap_legacy_dd),
            ("four-tap direct linear BC", direct_four_tap_linear_dd),
            ("four-tap TTI linear BC", four_tap_linear_dd),
            ("six-tap direct", direct_six_tap_dd),
            ("six-tap TTI", six_tap_dd),
        ):
            residual = approximation[start:stop] - reference
            accumulators[name]["sse"] += float(np.dot(residual, residual))
            accumulators[name]["linf"] = max(
                accumulators[name]["linf"], float(np.max(np.abs(residual))))

    rows = []
    for name, elapsed in (
        ("interpolating cubic B-spline", bspline_time),
        ("four-tap direct quadratic BC", direct_four_tap_time),
        ("four-tap TTI benchmark BC", four_tap_legacy_time),
        ("four-tap direct linear BC", direct_four_tap_time),
        ("four-tap TTI linear BC", four_tap_linear_time),
        ("six-tap direct", direct_six_tap_time),
        ("six-tap TTI", six_tap_time),
    ):
        rows.append({
            "method": name,
            "coarse_level": COARSE_LEVEL,
            "evaluation_level": EVALUATION_LEVEL,
            "h": h,
            "rmse": np.sqrt(accumulators[name]["sse"] / evaluation_size),
            "linf_error": accumulators[name]["linf"],
            "construction_and_evaluation_seconds": elapsed,
            "max_rank": (int(max(local_dd.R)) if name == "six-tap TTI" else
                         int(max(four_tap_legacy_local_dd.R))
                         if name == "four-tap TTI benchmark BC" else
                         int(max(four_tap_linear_local_dd.R))
                         if name == "four-tap TTI linear BC" else ""),
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"h = 2^-{COARSE_LEVEL} = {h:.12e}")
    print(f"evaluation grid = 2^{EVALUATION_LEVEL} points")
    for row in rows:
        rank = "-" if row["max_rank"] == "" else str(row["max_rank"])
        print(f"{row['method']:30s} RMSE={row['rmse']:.12e}  "
              f"Linf={row['linf_error']:.12e}  rank={rank}  "
              f"time={row['construction_and_evaluation_seconds']:.3f}s")
    difference = six_tap_dd - direct_six_tap_dd
    print("TTI versus direct six-tap: "
          f"RMSE={np.sqrt(np.mean(difference**2)):.12e}  "
          f"Linf={np.max(np.abs(difference)):.12e}")
    difference = four_tap_legacy_dd - direct_four_tap_quadratic_dd
    print("Four-tap benchmark-BC TTI versus direct: "
          f"RMSE={np.sqrt(np.mean(difference**2)):.12e}  "
          f"Linf={np.max(np.abs(difference)):.12e}")
    difference = four_tap_linear_dd - direct_four_tap_linear_dd
    print("Four-tap linear-BC TTI versus direct: "
          f"RMSE={np.sqrt(np.mean(difference**2)):.12e}  "
          f"Linf={np.max(np.abs(difference)):.12e}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
