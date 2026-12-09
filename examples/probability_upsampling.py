"""Simulate the paper's cubic B-spline probability upsampler.

Install with: python -m pip install pennylane scipy matplotlib
Run from the repo root with: python examples/probability_upsampling.py
Figure rendering requires LaTeX with Computer Modern fonts and dvipng.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
from scipy.interpolate import BSpline
from scipy.stats import lognorm


def cubic_upsampler(n_coarse, n_fine, exercise_index=None):
    """Build the circuit, optionally with a digital payoff flag, and its spline weights."""
    shifts = np.arange(-1, 3)
    local_grid = np.arange(2**n_fine) / 2**n_fine
    spline = BSpline.basis_element(np.arange(-2, 3), extrapolate=False)
    pieces = spline(local_grid[None, :] - shifts[:, None])
    branch_mass = pieces.mean(axis=1)
    labels = shifts % len(shifts)
    control_state = np.empty(len(shifts))
    control_state[labels] = np.sqrt(branch_mass)

    controls = [0, 1]
    coarse_wires = list(range(2, 2 + n_coarse))
    fine_wires = list(range(2 + n_coarse, 2 + n_coarse + n_fine))
    measured_wires = coarse_wires + fine_wires
    payoff_ops = []
    if exercise_index is not None:
        payoff_wire = measured_wires[-1] + 1
        measured_wires = measured_wires + [payoff_wire]
        # Use the gate decomposition to avoid a dense comparator matrix in simulation.
        payoff_ops = qml.IntegerComparator(exercise_index, wires=measured_wires).decomposition()
    device = qml.device("default.qubit", wires=controls + measured_wires)

    @qml.qnode(device)
    def circuit(coarse_probs):
        qml.StatePrep(np.sqrt(coarse_probs), wires=coarse_wires)
        qml.MottonenStatePreparation(control_state, wires=controls)
        qml.QFT(wires=coarse_wires)
        for shift, label, piece in zip(shifts, labels, pieces):
            control_values = [int(bit) for bit in f"{label:02b}"]
            apply_phase = qml.ctrl(
                qml.PhaseShift, control=controls, control_values=control_values
            )
            # The controlled phases between QFT and inverse QFT shift |a> to |a-k>.
            for j, wire in enumerate(coarse_wires):
                apply_phase(-np.pi * shift / 2**j, wires=wire)
            qml.ctrl(
                qml.MottonenStatePreparation,
                control=controls,
                control_values=control_values,
            )(np.sqrt(piece / piece.sum()), wires=fine_wires)
        qml.adjoint(qml.QFT)(wires=coarse_wires)
        for operation in payoff_ops:
            qml.apply(operation)
        return qml.probs(wires=measured_wires)

    return circuit, shifts, pieces


def verify_spline(coarse, upsampled, shifts, pieces):
    # Direct evaluation of the paper's periodic quasi-interpolant.
    shifted_indices = (np.arange(coarse.size)[:, None] + shifts) % coarse.size
    expected = (coarse[shifted_indices] @ pieces / pieces.shape[1]).ravel()
    np.testing.assert_allclose(upsampled, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(upsampled.sum(), 1.0, rtol=0, atol=1e-12)
    print(f"Circuit vs. spline max error {np.max(np.abs(upsampled - expected)):.2e}")


def plot_upsampling(
    name, coarse_x, fine_x, coarse, target, upsampled, *, xlabel, density_title,
    zoom_limits, strike=None,
):
    probability_error = upsampled - target
    relative_l2 = np.linalg.norm(probability_error) / np.linalg.norm(target)
    tv_error = 0.5 * np.abs(probability_error).sum()
    print(f"Relative L2 error to the fine-grid reference {relative_l2:.4%}")
    print(f"Total variation distance to the fine-grid reference {tv_error:.4%}")

    # Divide by grid spacing to compare density on the two resolutions.
    coarse_spacing = coarse_x[1] - coarse_x[0]
    fine_spacing = fine_x[1] - fine_x[0]
    coarse_density = coarse / coarse_spacing
    target_density = target / fine_spacing
    output_density = upsampled / fine_spacing
    density_error = probability_error / fine_spacing
    maximum_density_error = np.max(np.abs(density_error))
    print(f"Maximum absolute density error {maximum_density_error:.4e}")
    error_exponent = -int(np.floor(np.log10(maximum_density_error)))
    coarse_qubits = int(np.log2(coarse.size))
    output_qubits = int(np.log2(upsampled.size))

    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.linewidth": 0.7,
        "axes.unicode_minus": False,
        "legend.fontsize": 7,
    })
    fig, (overview, error_axis) = plt.subplots(2, 1, figsize=(3.375, 3.35), sharex=True)
    fig.subplots_adjust(left=0.17, right=0.96, bottom=0.12, top=0.86, hspace=0.37)
    output_color, target_color, input_color = "tab:blue", "0.2", "tab:orange"
    if strike is None:
        overview.axvspan(*zoom_limits, color=output_color, alpha=0.12, lw=0)
    else:
        overview.fill_between(
            fine_x, target_density, where=fine_x > strike, color=output_color, alpha=0.15,
        )
    output_line, = overview.plot(
        fine_x, output_density, color=output_color, lw=1.1,
        label=f"{output_qubits}-qubit output",
    )
    target_line, = overview.plot(
        fine_x, target_density, color=target_color, lw=0.85, ls="--", label="Reference",
    )
    overview.set_title(r"\textbf{a.} " + density_title, loc="left")
    overview.set(ylabel=r"$\rho$", xlim=(fine_x[0], fine_x[-1] + fine_spacing), ylim=(0, None))

    detail = overview.inset_axes([0.66, 0.40, 0.31, 0.54])
    zoom_coarse = (zoom_limits[0] <= coarse_x) & (coarse_x <= zoom_limits[1])
    zoom_fine = (zoom_limits[0] <= fine_x) & (fine_x <= zoom_limits[1])
    detail.plot(
        fine_x[zoom_fine], output_density[zoom_fine], color=output_color,
        lw=0.7, marker=".", ms=1.5,
    )
    detail.plot(
        fine_x[zoom_fine], target_density[zoom_fine], color=target_color, lw=0.6, ls="--",
    )
    coarse_markers = detail.scatter(
        coarse_x[zoom_coarse], coarse_density[zoom_coarse], s=8,
        facecolors="white", edgecolors=input_color, linewidths=0.65, zorder=3,
        label=f"{coarse_qubits}-qubit input",
    )
    detail.set(xlim=zoom_limits)
    detail.locator_params(nbins=3)
    detail.tick_params(labelsize=6, length=2, pad=1)
    if strike is not None:
        for axis in (overview, detail):
            axis.axvline(strike, color="0.5", lw=0.65, ls=":")
        overview.text(strike, 0.06, r"$K$", transform=overview.get_xaxis_transform(),
                      ha="right", va="bottom")

    error_axis.axhline(0, color="0.65", lw=0.6)
    error_axis.plot(fine_x, 10**error_exponent * density_error, color=output_color, lw=1.1)
    error_axis.set_title(r"\textbf{b.} Full-grid error", loc="left")
    error_axis.set(
        xlabel=xlabel, ylabel=rf"$10^{{{error_exponent}}}(\widehat{{\rho}}-\rho_{{\mathrm{{ref}}}})$",
    )
    error_axis.locator_params(axis="y", nbins=5)
    error_axis.text(
        0.98, 0.95,
        rf"$E_2={100 * relative_l2:.4f}\%$" "\n" rf"$d_{{\rm TV}}={100 * tv_error:.4f}\%$",
        transform=error_axis.transAxes, ha="right", va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )

    fig.legend(
        handles=[coarse_markers, output_line, target_line],
        loc="upper center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False,
        columnspacing=0.9, handletextpad=0.4,
    )
    examples_dir = Path(__file__).resolve().parent
    pdf = examples_dir.parent / "paper" / "figures" / f"{name}.pdf"
    png = examples_dir / "figs" / f"{name}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=350)
    plt.close(fig)
    print(f"Saved {pdf} and {png}")


def main():
    n_coarse, n_fine = 9, 3
    fine_count = 2 ** (n_coarse + n_fine)
    stride = 2**n_fine

    print("Harmonic-oscillator coherent-state superposition")
    position = np.linspace(-5, 5, fine_count, endpoint=False)
    momentum = 5.0
    density = np.exp(-position**2) * np.cos(momentum * position)**2
    coarse = density[::stride] / density[::stride].sum()
    target = density / density.sum()
    circuit, shifts, pieces = cubic_upsampler(n_coarse, n_fine)
    upsampled = np.asarray(circuit(coarse))
    verify_spline(coarse, upsampled, shifts, pieces)
    plot_upsampling(
        "probability_upsampling", position[::stride], position, coarse, target, upsampled,
        xlabel=r"Oscillator position $q$", density_title="Position density",
        zoom_limits=(0.255, 0.375),
    )

    print("Cash-or-nothing European digital call")
    initial_price, strike = 100.0, 110.0
    rate, volatility, maturity = 0.03, 0.20, 1.0
    terminal_price = np.linspace(0, 400, fine_count, endpoint=False)
    risk_neutral = lognorm(
        s=volatility * np.sqrt(maturity),
        scale=initial_price * np.exp((rate - volatility**2 / 2) * maturity),
    )
    density = risk_neutral.pdf(terminal_price)
    coarse = density[::stride] / density[::stride].sum()
    target = density / density.sum()
    exercise_index = int(np.searchsorted(terminal_price, strike, side="right"))
    circuit, shifts, pieces = cubic_upsampler(n_coarse, n_fine, exercise_index)
    joint = np.asarray(circuit(coarse)).reshape(fine_count, 2)
    upsampled = joint.sum(axis=1)
    verify_spline(coarse, upsampled, shifts, pieces)
    np.testing.assert_allclose(joint[:exercise_index, 1], 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(joint[exercise_index:, 0], 0, rtol=0, atol=1e-12)

    discount = np.exp(-rate * maturity)
    print(f"Coarse-grid price {discount * coarse[terminal_price[::stride] > strike].sum():.8f}")
    print(f"Simulated payoff-flag price {discount * joint[:, 1].sum():.8f}")
    print(f"Direct fine-grid price {discount * target[exercise_index:].sum():.8f}")
    print(f"Analytic price {discount * risk_neutral.sf(strike):.8f}")

    strikes = np.linspace(80, 150, 401)
    analytic_prices = discount * risk_neutral.sf(strikes)
    for name, grid, probs in (
        ("Coarse", terminal_price[::stride], coarse),
        ("Upsampled", terminal_price, upsampled),
        ("Direct fine", terminal_price, target),
    ):
        prices = discount * ((grid > strikes[:, None]) @ probs)
        rmse = np.sqrt(np.mean((prices - analytic_prices)**2))
        print(f"{name} price RMSE over strikes from 80 to 150: {rmse:.8f}")

    plot_upsampling(
        "quantum_finance_upsampling", terminal_price[::stride], terminal_price,
        coarse, target, upsampled, xlabel=r"Terminal price $S_T$",
        density_title="Risk-neutral terminal-price density", zoom_limits=(107, 114),
        strike=strike,
    )


if __name__ == "__main__":
    main()
