"""Measure the amplification of a bounded coarse perturbation by K3 derivatives."""

import csv
from math import factorial
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parents[2]
PERTURBATION = 8e-15
TAYLOR_DEGREE = 40
LEVELS = range(3, 19)
REFINEMENT_LEVEL = 5
PI = np.longdouble("3.141592653589793238462643383279502884")
OFFSETS = np.arange(-2, 4)

# Ascending monomial coefficients with common denominator 36, from
# qtt_I_1D_6tap in src/qtt_interpolation/int_tools.py.
TAP_NUMERATORS = (
    (-1, 3, -3, 1),
    (4, -24, 30, -11),
    (30, 0, -54, 28),
    (4, 24, 30, -28),
    (-1, -3, -3, 11),
    (0, 0, 0, -1),
)


def coarse_perturbation(level):
    """Return samples of p_h - f for f(x) = cos(2*pi*x) on [0, 1].

    With S(x) the degree-40 Taylor polynomial for cos(pi*x) and
    delta = pi**42/42!, use p_h(x) = -S(2*x-1) + eta*T_N(S(x)/(1+delta)).
    T_N is Chebyshev with N = 2**level. The normalization keeps its
    argument in [-1, 1], so ||p_h - f||_inf <= eta + delta.
    """
    x = np.arange(2**level, dtype=np.longdouble) / 2**level
    coefficients = [
        np.longdouble((-1)**k) / np.longdouble(factorial(2*k))
        for k in range(TAYLOR_DEGREE//2 + 1)
    ]
    next_power = TAYLOR_DEGREE + 2
    delta = PI**next_power / np.longdouble(factorial(next_power))
    assert PERTURBATION + delta < 1e-14
    base = np.polynomial.polynomial.polyval((PI*x)**2, coefficients) / (1 + delta)
    # Clipping handles last-bit rounding outside the proven bound on the base.
    oscillation = np.clip(base, -1, 1)
    for _ in range(level):
        oscillation = 2*oscillation**2 - 1

    # Evaluate the omitted terms of cos(pi*(2*x-1)) directly to retain the tail.
    argument_sq = (PI*(2*x - 1))**2
    term = -argument_sq**(next_power//2) / np.longdouble(factorial(next_power))
    tail = term.copy()
    for power in range(next_power + 2, next_power + 20, 2):
        term = -term*argument_sq / (power*(power - 1))
        tail += term
    return np.asarray(PERTURBATION*oscillation + tail, dtype=np.float64)


def differentiated_weights(phases, dtype=np.float64):
    """K3 weights and their first two derivatives in the cell coordinate."""
    a, b, c, d = np.asarray(TAP_NUMERATORS, dtype=dtype).T / 36
    u = np.asarray(phases, dtype=dtype)[:, None]
    return (
        ((d*u + c)*u + b)*u + a,
        (3*d*u + 2*c)*u + b,
        6*d*u + 2*c,
    )


def clean_error_amplitudes(phases, weights, intervals, order):
    """Return the complex amplitudes of the clean cosine refinement error."""
    theta = 2*np.pi / intervals
    offsets = 1j*theta*(OFFSETS - phases[:, None])
    # Cubic reproduction cancels the first four local Taylor terms exactly.
    # Evaluate the remainder directly to resolve even the finest-grid errors.
    remainder = sum(offsets**power / float(factorial(power)) for power in range(4, 35))
    return intervals**order * np.exp(1j*theta*phases) * (weights*remainder).sum(axis=1)


def measure(level, phases, weights_by_order):
    intervals = 2**level
    h = 1 / intervals
    e = coarse_perturbation(level)
    taps = np.column_stack([np.roll(e, -int(offset)) for offset in OFFSETS])
    signs = np.where(OFFSETS % 2, -1, 1)
    carrier = np.exp(2j*np.pi*np.arange(intervals) / intervals)
    coarse_rms = np.sqrt(np.mean(e**2))
    rows = []
    for order, weights in enumerate(weights_by_order):
        amplitudes = clean_error_amplitudes(phases, weights, intervals, order)
        clean_ms = np.mean(abs(amplitudes)**2) / 2
        perturbation_ms = total_ms = perturbation_max = 0.0
        for phase_weights, amplitude in zip(weights, amplitudes):
            change = intervals**order * np.einsum("ij,j->i", taps, phase_weights)
            clean_residual = (carrier*amplitude).real
            perturbation_ms += np.mean(change**2)
            total_ms += np.mean((clean_residual + change)**2)
            perturbation_max = max(perturbation_max, np.max(abs(change)))
        perturbation_rms = np.sqrt(perturbation_ms / len(phases))
        alternating_factor = np.sqrt(np.mean((weights @ signs)**2))
        rows.append({
            "level": level,
            "h": h,
            "derivative_order": order,
            "coarse_error_rms": coarse_rms,
            "clean_error_rms": np.sqrt(clean_ms),
            "perturbation_rms": perturbation_rms,
            "total_error_rms": np.sqrt(total_ms / len(phases)),
            "perturbation_max": perturbation_max,
            "alternating_prediction_rms": PERTURBATION*intervals**order*alternating_factor,
        })
    return rows


def plot_errors(rows, output):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
    for order, label, marker in (
        (0, "Function", "o"),
        (1, "First derivative", "s"),
        (2, "Second derivative", "^"),
    ):
        subset = [row for row in rows if row["derivative_order"] == order]
        steps = np.array([row["h"] for row in subset])
        errors = np.array([row["total_error_rms"] for row in subset])
        line, = axis.plot(
            steps, errors, label=label, marker=marker, markersize=4,
            linestyle="none" if order else "-", linewidth=1.7, zorder=3,
        )
        if order:
            # Fit the total RMSE only once the perturbation is at least ten
            # times larger than the clean discretization error.
            dominated = np.array([
                row["perturbation_rms"] >= 10*row["clean_error_rms"]
                for row in subset
            ])
            fit_steps = steps[dominated]
            slope, intercept = np.polyfit(np.log(fit_steps), np.log(errors[dominated]), 1)
            coarser = steps >= fit_steps[0]
            axis.plot(steps[coarser], errors[coarser], color=line.get_color(), linewidth=1.7)
            axis.plot(
                fit_steps, np.exp(intercept)*fit_steps**slope,
                color=line.get_color(), linestyle="--", linewidth=1.7,
                label=rf"Fit $h^{{{slope:.5f}}}$",
            )

    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    tick_levels = range(3, 19, 3)
    axis.set_xticks(
        [2.0**-level for level in tick_levels],
        [rf"$2^{{-{level}}}$" for level in tick_levels],
    )
    axis.invert_xaxis()
    axis.set_xlabel(r"Step size $h$")
    axis.set_ylabel("RMSE")
    axis.grid(True, which="major", alpha=0.25)
    axis.legend(frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    figure.savefig(output.with_suffix(".png"), dpi=200)
    plt.close(figure)


def main():
    refinement = 2**REFINEMENT_LEVEL
    phases = np.arange(refinement) / refinement
    weights = differentiated_weights(phases)
    rows = [row for level in LEVELS for row in measure(level, phases, weights)]

    data_path = BASE_DIR / "metrics/data/masks/k3_cosine_perturbation.csv"
    with data_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_errors(rows, BASE_DIR / "metrics/plots/one_dimensional/derivatives/k3_cosine_perturbation.pdf")


if __name__ == "__main__":
    main()
