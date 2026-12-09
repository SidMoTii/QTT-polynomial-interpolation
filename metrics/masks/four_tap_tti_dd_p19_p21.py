"""Four-tap TTI second-derivative errors for coarse level 18."""

from pathlib import Path
import csv
import json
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
TARGET_LEVELS = (19, 20, 21)
TT_EPS = 1e-14
BATCH_SIZE = 2**18
OUTPUT_PATH = (BASE_DIR / "metrics" / "data" / "masks" /
               "four_tap_tti_dd_p19_p21.csv")
JSON_PATH = (BASE_DIR / "metrics" / "data" / "masks" /
             "1d_function_ed_vld_r5.jsonl")


def exact_second_derivative(start: int, stop: int, size: int) -> np.ndarray:
    x = (tn.arange(start, stop, dtype=tn.float64) / size).requires_grad_(True)
    y = f_h3(x)
    first = tn.autograd.grad(y, x, tn.ones_like(y), create_graph=True)[0]
    second = tn.autograd.grad(first, x, tn.ones_like(first))[0]
    return second.detach().numpy()


def json_error_means() -> dict[int, float]:
    values = {level: [] for level in TARGET_LEVELS}
    if not JSON_PATH.exists():
        return {}
    with JSON_PATH.open() as stream:
        for line in stream:
            row = json.loads(line)
            level = row.get("scale")
            if row.get("method") == "dd TTI" and level in values:
                values[level].append(float(row["error"]))
    return {level: float(np.mean(items))
            for level, items in values.items() if items}


def main() -> None:
    tn.set_default_dtype(tn.float64)
    tn.set_num_threads(min(18, tn.get_num_threads()))
    try:
        tn.set_num_interop_threads(1)
    except RuntimeError:
        pass

    coarse_size = 2**COARSE_LEVEL
    x_coarse = tn.arange(coarse_size, dtype=tn.float64) / coarse_size
    coarse_qtt = tntt.TT(
        f_h3(x_coarse).detach(), [2]*COARSE_LEVEL, eps=TT_EPS)
    boundary_value = f_h3(tn.tensor(1.0, dtype=tn.float64)).detach()
    stored_errors = json_error_means()
    rows = []

    for level in TARGET_LEVELS:
        started = perf_counter()
        local_dd = qtt_I_1D(
            coarse_qtt,
            level,
            boundary_value,
            eps=TT_EPS,
            order=2,
            p_derivative=2,
            boundary="quadratic",
        )
        physical_dd = coarse_size**2 * local_dd
        approximation = physical_dd.full().reshape(-1).numpy()
        elapsed = perf_counter() - started

        size = 2**level
        squared_error = 0.0
        maximum_error = 0.0
        # This is exactly the distribution used by tt_mc_sample: probability
        # proportional to the squared second-derivative TT amplitude.
        weighted_squared_error = 0.0
        weight_sum = 0.0
        for start in range(0, size, BATCH_SIZE):
            stop = min(start + BATCH_SIZE, size)
            reference = exact_second_derivative(start, stop, size)
            estimate = approximation[start:stop]
            residual = estimate - reference
            residual_squared = residual**2
            weights = estimate**2
            squared_error += float(np.sum(residual_squared))
            maximum_error = max(maximum_error, float(np.max(np.abs(residual))))
            weighted_squared_error += float(np.dot(weights, residual_squared))
            weight_sum += float(np.sum(weights))

        rows.append({
            "coarse_level": COARSE_LEVEL,
            "target_level": level,
            "coarse_h": 2.0**(-COARSE_LEVEL),
            "target_dx": 2.0**(-level),
            "uniform_rmse": np.sqrt(squared_error / size),
            "linf_error": maximum_error,
            "tt_weighted_rmse_exact": np.sqrt(weighted_squared_error / weight_sum),
            "json_dd_tti_mean": stored_errors.get(level, np.nan),
            "max_rank": int(max(local_dd.R)),
            "seconds": elapsed,
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("coarse level 18; quadratic boundary; TT eps=1e-14")
    print(" target   uniform RMSE      Linf       TT-weighted RMSE    JSON mean    rank")
    for row in rows:
        print(f" {row['target_level']:6d}  {row['uniform_rmse']:.12e}  "
              f"{row['linf_error']:.12e}  "
              f"{row['tt_weighted_rmse_exact']:.12e}  "
              f"{row['json_dd_tti_mean']:.12e}  {row['max_rank']:4d}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
