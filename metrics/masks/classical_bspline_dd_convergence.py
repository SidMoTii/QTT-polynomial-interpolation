"""Classical convergence study for the second derivative of f_h3.

The approximation is the second derivative of an interpolating cubic B-spline
built directly from raw uniform-grid samples.  No smoothing or filtering is
applied.  Errors are measured against the PyTorch-autodiff second derivative
on one fixed dense grid, independent of the interpolation step size.
"""

from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline
import torch as tn


BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from metrics.mutils import f_h3  # noqa: E402


# The first levels resolve the highest-frequency smooth component; the finest
# levels expose the rate imposed by the deliberately C^2 (not C^3) hinges.
LEVELS = tuple(range(8, 15))
EVALUATION_LEVEL = 18
FIT_LEVELS = 4

DATA_PATH = BASE_DIR / "metrics" / "data" / "masks" / "classical_bspline_dd_convergence.csv"
PLOT_STEM = BASE_DIR / "metrics" / "plots" / "one_dimensional" / "derivatives" / "classical_bspline_dd_convergence"


def exact_values_and_second_derivative(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate f_h3 and its reference second derivative with autodiff."""
    xt = tn.tensor(x, dtype=tn.float64, requires_grad=True)
    values = f_h3(xt)
    first = tn.autograd.grad(
        values, xt, grad_outputs=tn.ones_like(values), create_graph=True)[0]
    second = tn.autograd.grad(
        first, xt, grad_outputs=tn.ones_like(first), create_graph=False)[0]
    return values.detach().numpy(), second.detach().numpy()


def observed_rates(errors: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Pairwise rate p satisfying error = O(h^p)."""
    rates = np.full(errors.shape, np.nan, dtype=float)
    rates[1:] = np.log(errors[:-1] / errors[1:]) / np.log(steps[:-1] / steps[1:])
    return rates


def fitted_rate(errors: np.ndarray, steps: np.ndarray, count: int = FIT_LEVELS) -> float:
    """Least-squares slope of log(error) against log(h) on finest levels."""
    return float(np.polyfit(np.log(steps[-count:]), np.log(errors[-count:]), 1)[0])


def main() -> None:
    tn.set_default_dtype(tn.float64)

    # Fixed quadrature/evaluation grid: changing h only changes the B-spline.
    x_eval = np.linspace(0.0, 1.0, 2**EVALUATION_LEVEL + 1)
    _, exact_dd = exact_values_and_second_derivative(x_eval)

    rows = []
    for level in LEVELS:
        intervals = 2**level
        h = 1.0 / intervals
        x_nodes = np.linspace(0.0, 1.0, intervals + 1)
        y_nodes, _ = exact_values_and_second_derivative(x_nodes)

        # Default not-a-knot cubic interpolant in B-spline representation.
        # This is interpolation of the unfiltered nodal values (smoothing = 0).
        spline = make_interp_spline(x_nodes, y_nodes, k=3)
        approximate_dd = spline(x_eval, nu=2)
        residual = approximate_dd - exact_dd

        l2_error = float(np.sqrt(np.trapezoid(residual**2, x_eval)))
        rmse = float(np.sqrt(np.mean(residual**2)))
        linf_error = float(np.max(np.abs(residual)))
        rows.append({
            "level": level,
            "intervals": intervals,
            "h": h,
            "l2_error": l2_error,
            "rmse": rmse,
            "linf_error": linf_error,
        })

    steps = np.asarray([row["h"] for row in rows])
    l2_errors = np.asarray([row["l2_error"] for row in rows])
    rmse_errors = np.asarray([row["rmse"] for row in rows])
    linf_errors = np.asarray([row["linf_error"] for row in rows])
    l2_rates = observed_rates(l2_errors, steps)
    rmse_rates = observed_rates(rmse_errors, steps)
    linf_rates = observed_rates(linf_errors, steps)

    for index, row in enumerate(rows):
        row["l2_rate"] = l2_rates[index]
        row["rmse_rate"] = rmse_rates[index]
        row["linf_rate"] = linf_rates[index]

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DATA_PATH.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    l2_fit = fitted_rate(l2_errors, steps)
    rmse_fit = fitted_rate(rmse_errors, steps)
    linf_fit = fitted_rate(linf_errors, steps)

    print("Unfiltered interpolating cubic B-spline: second derivative")
    print(" level       h          L2 error    rate       RMSE       rate       Linf       rate")
    for row in rows:
        rate_l2 = "   -  " if np.isnan(row["l2_rate"]) else f"{row['l2_rate']:6.3f}"
        rate_rmse = "   -  " if np.isnan(row["rmse_rate"]) else f"{row['rmse_rate']:6.3f}"
        rate_linf = "   -  " if np.isnan(row["linf_rate"]) else f"{row['linf_rate']:6.3f}"
        print(
            f" {row['level']:5d}  {row['h']:.3e}  {row['l2_error']:.3e}  {rate_l2}  "
            f"{row['rmse']:.3e}  {rate_rmse}  {row['linf_error']:.3e}  {rate_linf}")
    print(f"\nFinest-{FIT_LEVELS} fitted rates: L2={l2_fit:.4f}, "
          f"RMSE={rmse_fit:.4f}, Linf={linf_fit:.4f}")

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 13,
    })
    figure, axis = plt.subplots(figsize=(7.2, 5.2))
    axis.loglog(steps, l2_errors, "o-", label=rf"$L^2$ (fit ${l2_fit:.2f}$)")
    axis.loglog(steps, linf_errors, "s--", label=rf"$L^\infty$ (fit ${linf_fit:.2f}$)")

    # Reference slopes anchored at the first of the fitted points.
    anchor = -FIT_LEVELS
    for order, style in ((1.0, ":"), (1.5, "-.")):
        reference = l2_errors[anchor] * (steps / steps[anchor])**order
        axis.loglog(steps, reference, style, color="0.35", label=rf"$h^{{{order:g}}}$")

    axis.invert_xaxis()
    axis.set_xlabel(r"Grid spacing $h$")
    axis.set_ylabel("Second-derivative error")
    axis.set_title(r"Unfiltered cubic B-spline approximation of $f''$")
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
