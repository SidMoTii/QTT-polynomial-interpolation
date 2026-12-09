"""Separate K3 refinement and numerical errors for the C2 f_h3 benchmark."""

import csv
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torchtt

from k3_cosine_perturbation import PERTURBATION, PI, differentiated_weights

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from metrics import mutils
from src.qtt_interpolation.int_tools import (
    qtt_I_1D_from_prepared,
    qtt_I_1D_polynomial_tails,
    qtt_I_1D_prepare,
    qtt_I_1D_round_coarse,
)

LEVELS = range(10, 21)
CHECK_LEVEL = 18
REFINEMENT_LEVEL = 4
TT_EPS = 1e-14
CELL_BATCH = 2**13
ORDERS = (1, 2)
GHOST_WEIGHTS = np.array(((10, -20, 15, -4), (4, -6, 4, -1)))
WIDE_BACKEND = SimpleNamespace(
    sin=np.sin, cos=np.cos, exp=np.exp, tanh=np.tanh,
    relu=lambda x: np.maximum(x, 0), pi=PI,
)


def cubic_taps(values):
    """Make a six-tap view using the benchmark's cubic ghost closure."""
    values = np.asarray(values)
    left = GHOST_WEIGHTS @ values[:4]
    right = GHOST_WEIGHTS[::-1] @ values[-1:-5:-1]
    return np.lib.stride_tricks.sliding_window_view(
        np.concatenate((left, values, right)), 6)


def wide_coarse_values(intervals):
    x = np.arange(intervals + 1, dtype=np.longdouble) / intervals
    # The benchmark and its helpers use only these pointwise torch operations.
    with patch.object(mutils, "tn", WIDE_BACKEND):
        return mutils.f_h3(x)


def reference_derivatives(start, stop, size):
    x = (torch.arange(start, stop, dtype=torch.float64) / size).requires_grad_(True)
    y = mutils.f_h3(x)
    first, = torch.autograd.grad(y.sum(), x, create_graph=True)
    second, = torch.autograd.grad(first.sum(), x)
    return first.detach().numpy(), second.numpy()


def wide_tt_values(tensor):
    """Read the coarse TT cores with extended-precision contractions."""
    values = np.ones((1, 1), dtype=np.longdouble)
    for core in tensor.cores:
        array = core.detach().numpy().astype(np.longdouble)
        values = (values @ array.reshape(array.shape[0], -1)).reshape(-1, array.shape[-1])
    return values[:, 0]


def tti_outputs(level, samples, endpoint):
    coarse = torchtt.TT(samples, [2]*level, eps=TT_EPS)
    prepared = qtt_I_1D_prepare(
        coarse, level + REFINEMENT_LEVEL, endpoint, kernel="six_tap", boundary="cubic",
    )
    prepared = qtt_I_1D_round_coarse(prepared, eps=TT_EPS)
    outputs = []
    for order in ORDERS:
        tail = qtt_I_1D_polynomial_tails(prepared, p_derivative=order, eps=TT_EPS)
        output = qtt_I_1D_from_prepared(
            prepared, p_derivative=order, eps=TT_EPS, polynomial_tails=tail,
        )
        outputs.append((2**(level*order) * output).full().reshape(-1).detach().numpy())
    return wide_tt_values(coarse), outputs


def measure(level, weights_by_order):
    intervals = 2**level
    refinement = 2**REFINEMENT_LEVEL
    fine_size = intervals*refinement
    x = torch.arange(intervals, dtype=torch.float64) / intervals
    sampled = mutils.f_h3(x)
    endpoint = mutils.f_h3(torch.tensor(1.0, dtype=torch.float64))
    clean_nodes = wide_coarse_values(intervals)
    float64_nodes = np.r_[sampled.numpy(), endpoint.item()].astype(np.longdouble)
    compressed, outputs = tti_outputs(level, sampled, endpoint)
    sample_error = float64_nodes - clean_nodes
    coarse_tt_error = np.r_[compressed - float64_nodes[:-1], np.longdouble(0)]
    # The bounded perturbation eta*cos(pi*x/h) has these exact coarse samples.
    injected = PERTURBATION * (1 - 2*(np.arange(intervals + 1) % 2))
    clean_taps = cubic_taps(clean_nodes)
    injected_taps = cubic_taps(injected)
    sampled_taps = cubic_taps(sample_error.astype(float))
    compressed_taps = cubic_taps(coarse_tt_error.astype(float))

    fields = (
        "clean_rmse", "injected_effect_rmse", "perturbed_rmse",
        "float64_sample_effect_rmse", "coarse_tt_effect_rmse",
        "tti_refinement_effect_rmse", "tti_numerical_rmse", "tti_rmse",
    )
    sums = np.zeros((len(ORDERS), len(fields)))
    boundary_sums = np.zeros(len(ORDERS))
    for start in range(0, intervals, CELL_BATCH):
        stop = min(start + CELL_BATCH, intervals)
        cells = slice(start, stop)
        fine = slice(start*refinement, stop*refinement)
        reference = reference_derivatives(fine.start, fine.stop, fine_size)
        centered = clean_taps[cells] - clean_nodes[start:stop, None]
        boundary = (np.arange(start, stop) < 2) | (np.arange(start, stop) >= intervals - 3)
        for index, order in enumerate(ORDERS):
            weights = weights_by_order[order].T * intervals**order
            float64_weights = weights.astype(float)
            clean = (centered @ weights).ravel().astype(float)
            clean_residual = clean - reference[index]
            injected_effect = (injected_taps[cells] @ float64_weights).ravel()
            input_effect = (sampled_taps[cells] @ float64_weights).ravel()
            tt_effect = (compressed_taps[cells] @ float64_weights).ravel()
            tti_residual = outputs[index][fine] - reference[index]
            numerical = outputs[index][fine] - clean
            residuals = (
                clean_residual, injected_effect, clean_residual + injected_effect,
                input_effect, tt_effect, numerical - input_effect - tt_effect,
                numerical, tti_residual,
            )
            sums[index] += [residual @ residual for residual in residuals]
            boundary_residual = numerical.reshape(-1, refinement)[boundary].ravel()
            boundary_sums[index] += boundary_residual @ boundary_residual

    rows = []
    for index, order in enumerate(ORDERS):
        rows.append({
            "coarse_level": level,
            "fine_level": level + REFINEMENT_LEVEL,
            "h": 1/intervals,
            "derivative_order": order,
            "float64_sample_rmse": float(np.sqrt(np.mean(sample_error[:-1]**2))),
            "coarse_tt_rmse": float(np.sqrt(np.mean(coarse_tt_error[:-1]**2))),
            **dict(zip(fields, np.sqrt(sums[index]/fine_size))),
            "tti_numerical_boundary_fraction": boundary_sums[index]/sums[index, -2],
        })
    return rows


def plot(rows, output):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.3), layout="constrained")
    for axis, order, title in zip(axes, ORDERS, ("First derivative", "Second derivative")):
        data = [row for row in rows if row["derivative_order"] == order]
        steps = np.array([row["h"] for row in data])
        for field, label, style in (
            ("clean_rmse", "Clean K3", "o-"),
            ("tti_rmse", "TTI K3", "s-"),
            ("perturbed_rmse", "K3 with injected perturbation", "^-"),
        ):
            axis.plot(steps, [row[field] for row in data], style, label=label, markersize=3.5)

        dominated = [row for row in data if row["injected_effect_rmse"] >= 10*row["clean_rmse"]]
        if len(dominated) >= 2:
            fit_h = np.array([row["h"] for row in dominated])
            slope, intercept = np.polyfit(
                np.log(fit_h), np.log([row["perturbed_rmse"] for row in dominated]), 1,
            )
            axis.plot(
                fit_h, np.exp(intercept)*fit_h**slope, color="0.2", linestyle="--",
                label=rf"Fit $h^{{{slope:.3f}}}$", linewidth=1.3,
            )
            print(f"r={order}, fitted slope {slope:.8f}, prefactor {np.exp(intercept):.8e}, "
                  f"levels {[row['coarse_level'] for row in dominated]}")
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        tick_levels = range(min(LEVELS), max(LEVELS) + 1, 2)
        axis.set_xticks(
            [2.0**-level for level in tick_levels],
            [rf"$2^{{-{level}}}$" for level in tick_levels],
        )
        axis.invert_xaxis()
        axis.axvline(2.0**-CHECK_LEVEL, color="0.65", linestyle=":", linewidth=1)
        axis.set_title(title)
        axis.set_xlabel(r"Step size $h$")
        axis.grid(True, which="major", alpha=0.2)
        axis.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("RMSE")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    figure.savefig(output.with_suffix(".png"), dpi=200)
    plt.close(figure)


def main():
    torch.set_num_threads(1)
    refinement = 2**REFINEMENT_LEVEL
    phases = np.arange(refinement, dtype=np.longdouble) / refinement
    weights = differentiated_weights(phases, dtype=np.longdouble)
    rows = []
    for level in (CHECK_LEVEL, *(level for level in LEVELS if level != CHECK_LEVEL)):
        for row in measure(level, weights):
            rows.append(row)
            print(
                f"h=2^-{level:2d} r={row['derivative_order']} "
                f"clean={row['clean_rmse']:.6e} "
                f"TTI={row['tti_rmse']:.6e} "
                f"TTI numerical={row['tti_numerical_rmse']:.6e} "
                f"injected={row['injected_effect_rmse']:.6e} "
                f"perturbed={row['perturbed_rmse']:.6e}",
                flush=True,
            )
    rows.sort(key=lambda row: (row["coarse_level"], row["derivative_order"]))
    data_path = BASE_DIR / "metrics/data/masks/k3_f_h3_perturbation.csv"
    with data_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, BASE_DIR / "metrics/plots/one_dimensional/derivatives/k3_f_h3_perturbation.pdf")


if __name__ == "__main__":
    main()
