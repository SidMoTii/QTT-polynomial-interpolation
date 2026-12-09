"""Convergence of the six-tap TTI kernel for the second derivative of f_h3."""

from pathlib import Path
import csv
import sys
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch as tn
import torchtt as tntt


BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from metrics.mutils import f_h3  # noqa: E402
from src.qtt_interpolation.int_tools import qtt_I_1D_6tap  # noqa: E402


COARSE_LEVELS = tuple(range(8, 15))
EVALUATION_LEVEL = 18
TT_EPS = 1e-14
FIT_LEVELS = 4

DATA_PATH = BASE_DIR / "metrics" / "data" / "masks" / "tii_6tap_dd_convergence.csv"
PLOT_STEM = BASE_DIR / "metrics" / "plots" / "one_dimensional" / "derivatives" / "tii_6tap_dd_convergence"


def exact_second_derivative(x: tn.Tensor) -> tn.Tensor:
    x = x.detach().clone().requires_grad_(True)
    values = f_h3(x)
    first = tn.autograd.grad(
        values, x, grad_outputs=tn.ones_like(values), create_graph=True)[0]
    return tn.autograd.grad(
        first, x, grad_outputs=tn.ones_like(first), create_graph=False)[0]


def rates(errors: np.ndarray, steps: np.ndarray) -> np.ndarray:
    result = np.full(errors.shape, np.nan)
    result[1:] = np.log(errors[:-1] / errors[1:]) / np.log(steps[:-1] / steps[1:])
    return result


def fitted_rate(errors: np.ndarray, steps: np.ndarray) -> float:
    return float(np.polyfit(
        np.log(steps[-FIT_LEVELS:]), np.log(errors[-FIT_LEVELS:]), 1)[0])


def main() -> None:
    tn.set_default_dtype(tn.float64)
    fine_size = 2**EVALUATION_LEVEL
    x_fine = tn.arange(fine_size, dtype=tn.float64) / fine_size
    reference_dd = exact_second_derivative(x_fine).detach().numpy()

    rows = []
    for coarse_level in COARSE_LEVELS:
        coarse_size = 2**coarse_level
        h = 1.0 / coarse_size
        x_coarse = tn.arange(coarse_size, dtype=tn.float64) / coarse_size
        coarse_values = f_h3(x_coarse)
        coarse_qtt = tntt.TT(
            coarse_values.detach(), [2]*coarse_level, eps=TT_EPS)

        started = perf_counter()
        local_dd = qtt_I_1D_6tap(
            coarse_qtt,
            EVALUATION_LEVEL,
            f_h3(tn.tensor(1.0, dtype=tn.float64)),
            eps=TT_EPS,
            p_derivative=2,
            boundary='cubic',
        )
        approximate_dd = (coarse_size**2 * local_dd).full().reshape(-1).numpy()
        elapsed = perf_counter() - started

        residual = approximate_dd - reference_dd
        rmse = float(np.sqrt(np.mean(residual**2)))
        linf = float(np.max(np.abs(residual)))
        rows.append({
            "coarse_level": coarse_level,
            "intervals": coarse_size,
            "h": h,
            "rmse": rmse,
            "linf_error": linf,
            "max_rank": int(max(local_dd.R)),
            "time_seconds": elapsed,
        })

    steps = np.asarray([row["h"] for row in rows])
    rmse_errors = np.asarray([row["rmse"] for row in rows])
    linf_errors = np.asarray([row["linf_error"] for row in rows])
    rmse_rates = rates(rmse_errors, steps)
    linf_rates = rates(linf_errors, steps)
    for index, row in enumerate(rows):
        row["rmse_rate"] = rmse_rates[index]
        row["linf_rate"] = linf_rates[index]

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DATA_PATH.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    rmse_fit = fitted_rate(rmse_errors, steps)
    linf_fit = fitted_rate(linf_errors, steps)
    print("Six-tap TTI kernel: second derivative of f_h3")
    print(" level       h          RMSE       rate       Linf       rate   rank  time(s)")
    for row in rows:
        rr = "   -  " if np.isnan(row["rmse_rate"]) else f"{row['rmse_rate']:6.3f}"
        ri = "   -  " if np.isnan(row["linf_rate"]) else f"{row['linf_rate']:6.3f}"
        print(
            f" {row['coarse_level']:5d}  {row['h']:.3e}  {row['rmse']:.3e}  {rr}  "
            f"{row['linf_error']:.3e}  {ri}  {row['max_rank']:5d}  "
            f"{row['time_seconds']:.3f}")
    print(f"\nFinest-{FIT_LEVELS} fitted rates: RMSE={rmse_fit:.4f}, Linf={linf_fit:.4f}")

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 13,
    })
    figure, axis = plt.subplots(figsize=(7.2, 5.2))
    axis.loglog(steps, rmse_errors, "o-", label=rf"RMSE (fit ${rmse_fit:.2f}$)")
    axis.loglog(steps, linf_errors, "s--", label=rf"$L^\infty$ (fit ${linf_fit:.2f}$)")

    anchor = -FIT_LEVELS
    for order, style in ((1.0, ":"), (2.0, "-.")):
        reference = rmse_errors[anchor] * (steps / steps[anchor])**order
        axis.loglog(steps, reference, style, color="0.35", label=rf"$h^{{{order:g}}}$")

    axis.invert_xaxis()
    axis.set_xlabel(r"Coarse-grid spacing $h$")
    axis.set_ylabel("Second-derivative error")
    axis.set_title(r"Six-tap TTI approximation of $f''$")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()

    PLOT_STEM.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(PLOT_STEM.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(PLOT_STEM.with_suffix(".png"), dpi=220, bbox_inches="tight")
    print(f"Saved table: {DATA_PATH}")
    print(f"Saved plots: {PLOT_STEM.with_suffix('.pdf')} and {PLOT_STEM.with_suffix('.png')}")


if __name__ == "__main__":
    main()
