"""Test Gaussian continuation as a direct interleaved prrLU initializer."""

import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from metrics.masks.wing_gaussian import GaussianWing
from src.qtt_interpolation.qtt_morton_cross import fit
from src.qtt_interpolation.qtt_tucker_cross import _Oracle, _pack


def benchmark_module():
    spec = importlib.util.spec_from_file_location("wing_metrics", ROOT / "metrics/masks/3d_wing_metrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_result(path, row, approximation):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(row, indent=2) + "\n")
    temporary.replace(path)
    if approximation is not None:
        np.savez(path.with_suffix(".npz"), **{
            f"core{index}": core for index, core in enumerate(approximation.cores)})
    if path.parent.resolve().is_relative_to(ROOT / "metrics/data/masks/pilots"):
        write_report(path.parent)


def write_report(folder):
    with (folder / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = [(file, json.loads(file.read_text())) for file in sorted(folder.glob("*.json"))]
        lines = [
            "# Gaussian continuation for interleaved prrLU", "",
            "Gaussian widths are fractions of each axis span. A fraction h has physical standard "
            "deviations (4h, 4h, h/8). The convolution extends the original binary wing by zero and "
            "uses analytic Gaussian integration in z and Gauss-Legendre quadrature in x and y.", "",
            "Each fit starts at rank cap 20 and enriches by up to two pivots per bond per sweep. "
            "Pivots transfer between smoothing stages, with a fresh oracle cache at each stage. "
            "The original-wing validation sample chooses the final snapshot across all stages. "
            "Test and confirmation each use 524,288 independent uniform points for the full pilots.", "",
            "A selected positive Gaussian width means the returned tensor was learned on the "
            "smoothed function. It is evaluated against the original wing. Later raw-oracle "
            "sweeps may have higher error. Total build time includes those diagnostic sweeps.", "",
            "Initialization time covers all positive-width Gaussian stages. Refinement time covers "
            "the subsequent original-wing cross. Both include their validation and checkpoint work. "
            "Final independent evaluations are timed separately. Older results without phase timers "
            "show a dash in those columns.", "",
            "| Result | p | Status | Selected width | Original validation RMSE | Best raw-stage validation RMSE | Test RMSE | Confirmation RMSE | Rank | Initialization (s) | Refinement (s) | Total build (s) |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        fields = ("selected_sigma_fraction", "raw_validation_rmse", "raw_refinement_best_validation_rmse", "test_rmse", "confirmation_rmse",
                  "rmax", "initialization_seconds", "refinement_seconds", "build_seconds")
        for file, row in rows:
            values = ["—" if row.get(field) is None else format(row[field], ".6g") for field in fields]
            lines.append(f"| [{file.stem}]({file.name}) | {row['scale']} | {row['status']} | " +
                         " | ".join(values) + " |")
        lines.extend([
            "", "## Phase-specific errors against the original wing", "",
            "The initializer is the last Gaussian-stage tensor passed to the original-wing cross. "
            "The refinement model is selected by validation within the original-wing stage. "
            "Independent samples evaluate both models after selection.", "",
            "| Result | Initializer test RMSE | Initializer confirmation RMSE | Refinement test RMSE | Refinement confirmation RMSE | Refinement sweeps |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for file, row in rows:
            values = ["—" if row.get(field) is None else format(row[field], ".6g") for field in (
                "initializer_test_rmse", "initializer_confirmation_rmse", "refinement_test_rmse",
                "refinement_confirmation_rmse", "raw_refinement_sweeps")]
            lines.append(f"| [{file.stem}]({file.name}) | " + " | ".join(values) + " |")
        temporary = folder / "STATUS.md.tmp"
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(folder / "STATUS.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, default=11)
    parser.add_argument("--rep", type=int, default=1)
    parser.add_argument("--sigmas", default="0.015625,0.0078125,0")
    parser.add_argument("--smooth-sweeps", type=int, default=15)
    parser.add_argument("--total-sweeps", type=int, default=100)
    parser.add_argument("--refinement-sweeps", type=int,
                        help="Separate sweep limit for the original-wing cross after initialization")
    parser.add_argument("--smooth-budget", type=float, default=0.01)
    parser.add_argument("--budget", type=float, default=0.05)
    parser.add_argument("--quadrature-order", type=int, default=12)
    parser.add_argument("--pivot-rtol", type=float, default=1e-3)
    parser.add_argument("--validation-size", type=int, default=131072)
    parser.add_argument("--samples", type=int, default=524288)
    parser.add_argument("--boundary-probes", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sigmas = [float(value) for value in args.sigmas.split(",")]
    if (not sigmas or sigmas[-1] != 0 or not np.all(np.isfinite(sigmas))
            or any(value <= 0 for value in sigmas[:-1])):
        parser.error("--sigmas must end in zero and contain nonnegative widths")
    if args.refinement_sweeps is None and args.total_sweeps <= args.smooth_sweeps * (len(sigmas) - 1):
        parser.error("--total-sweeps must leave sweeps for the original wing")
    for field in ("smooth_sweeps", "total_sweeps", "quadrature_order", "validation_size", "samples", "rep"):
        if getattr(args, field) < 1:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if args.refinement_sweeps is not None and args.refinement_sweeps < 1:
        parser.error("--refinement-sweeps must be positive")
    if args.boundary_probes < 0:
        parser.error("--boundary-probes must be nonnegative")
    for field in ("smooth_budget", "budget", "pivot_rtol"):
        if not np.isfinite(getattr(args, field)) or getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be finite and positive")

    wing = benchmark_module()
    bits, rep = args.scale, args.rep
    seed = wing.seed_for(0, rep, bits, 2)
    reference_started = perf_counter()
    indices, raw_values = wing.reference_sample(bits, args.validation_size, wing.seed_for(0, rep, bits, 0))
    confirmation = wing.reference_sample(bits, args.samples, wing.seed_for(0, rep, bits, 4))
    test = wing.reference_sample(bits, args.samples, wing.seed_for(0, rep, bits, 1))
    boundary = wing.wing_boundary_probes(bits, args.boundary_probes, seed)
    initial = wing.wing_training_seeds(bits, 256, seed)
    reference_setup_seconds = perf_counter() - reference_started
    started = perf_counter()
    current = None
    raw_best = None
    raw_best_rmse = np.inf
    selected_sigma = None
    selected_sweep = None
    history = []
    stages = []
    total_queries = 0
    confirmed = False
    initialization_seconds = 0.0
    refinement_seconds = 0.0
    initializer_fit = None
    refinement_fit = None

    for stage_index, sigma in enumerate(sigmas):
        stage_started = perf_counter()
        oracle = (GaussianWing(bits, sigma_fraction=sigma, quadrature_order=args.quadrature_order)
                  if sigma else lambda coords: wing.wing_values(coords, bits))
        reference = np.asarray(oracle(indices)) if sigma else raw_values
        smoothing_bias = float(np.sqrt(np.mean((reference - raw_values) ** 2)))
        cache = _Oracle(oracle, bits)
        stage_best = None
        stage_best_rmse = np.inf
        stage_best_raw_rmse = np.inf
        stage_start = len(history)
        if sigma:
            stage_limit = args.smooth_sweeps
        else:
            stage_limit = args.refinement_sweeps or args.total_sweeps - len(history)
        stage_budget = args.smooth_budget if sigma else args.budget
        stage_reference_seconds = perf_counter() - stage_started
        cross_call_seconds = 0.0
        monitoring_seconds = 0.0
        checkpoint_seconds = 0.0
        for _ in range(stage_limit):
            step = len(history) + 1
            cross_started = perf_counter()
            current = fit(
                lambda coords: cache.values(_pack(coords, bits)), bits,
                initial_fit=current, initial_rank=20, rank_step=2, adaptive_rank=True,
                max_sweeps=1, validation_indices=indices, validation_values=reference,
                budget=stage_budget, pivot_rtol=args.pivot_rtol,
                initial_indices=initial if current is None else None,
                global_probes=(lambda local_step: boundary(step)) if args.boundary_probes else None,
                seed=wing.seed_for(seed, step, bits, 7),
            )
            cross_seconds = perf_counter() - cross_started
            cross_call_seconds += cross_seconds
            monitor_started = perf_counter()
            stage_rmse = current.validation_error
            raw_rmse = (float(np.sqrt(np.mean((current.evaluate(indices) - raw_values) ** 2)))
                        if sigma else stage_rmse)
            if raw_rmse < raw_best_rmse:
                raw_best, raw_best_rmse = current, raw_rmse
                selected_sigma, selected_sweep = sigma, step
            entry = {
                "sweep": step, "stage": stage_index, "sigma_fraction": sigma,
                "stage_rmse": stage_rmse, "raw_validation_rmse": raw_rmse,
                "rank": current.max_rank, "stage_queries": len(cache.cache),
                "cross_call_seconds": cross_seconds,
            }
            if stage_rmse < stage_best_rmse:
                stage_best, stage_best_rmse = current, stage_rmse
                stage_best_raw_rmse = raw_rmse
            if not sigma and raw_rmse <= stage_budget:
                entry["confirmation_rmse"] = wing.error_statistics(
                    current, bits, wing.sampled_batches(confirmation, 2048, current))[0]
                confirmed = entry["confirmation_rmse"] <= args.budget
                if confirmed:
                    stage_best, stage_best_rmse = current, stage_rmse
                    stage_best_raw_rmse = raw_rmse
            monitoring_seconds += perf_counter() - monitor_started
            entry["elapsed_seconds"] = perf_counter() - started
            entry["stage_elapsed_seconds"] = perf_counter() - stage_started
            history.append(entry)
            print(f"stage {stage_index} | sigma {sigma:g} | sweep {step} | rank {current.max_rank} | "
                  f"stage RMSE {stage_rmse:.7g} | raw RMSE {raw_rmse:.7g} | "
                  f"queries {len(cache.cache):,} | seconds {entry['elapsed_seconds']:.2f}", flush=True)
            progress = {
                "method": "interleaved_prrlu_gaussian_continuation", "config": vars(args) | {"output": str(args.output)},
                "scale": bits, "rep": rep, "history": history, "stages": stages,
                "status": "running", "original_oracle_confirmed": confirmed,
                "selected_sigma_fraction": selected_sigma, "selected_sweep": selected_sweep,
                "raw_validation_rmse": raw_best_rmse, "rmax": raw_best.max_rank,
                "initialization_seconds": initialization_seconds + (perf_counter() - stage_started if sigma else 0),
                "refinement_seconds": refinement_seconds + (0 if sigma else perf_counter() - stage_started),
                "raw_refinement_best_validation_rmse": min(
                    (item["raw_validation_rmse"] for item in history if item["sigma_fraction"] == 0), default=None),
            }
            checkpoint_started = perf_counter()
            save_result(args.output, progress, None)
            checkpoint_seconds += perf_counter() - checkpoint_started
            if (sigma and stage_rmse <= stage_budget) or confirmed:
                break
        stage_wall_seconds = perf_counter() - stage_started
        if sigma:
            initialization_seconds += stage_wall_seconds
        else:
            refinement_seconds += stage_wall_seconds
        stages.append({
            "sigma_fraction": sigma, "smoothing_bias_rmse": smoothing_bias,
            "sweeps": len(history) - stage_start, "fit_queries": len(cache.cache),
            "best_stage_rmse": stage_best_rmse,
            "raw_validation_rmse_at_stage_end": stage_best_raw_rmse,
            "wall_seconds": stage_wall_seconds,
            "reference_seconds": stage_reference_seconds,
            "cross_call_seconds": cross_call_seconds,
            "monitoring_seconds": monitoring_seconds,
            "checkpoint_seconds": checkpoint_seconds,
        })
        total_queries += len(cache.cache)
        current = stage_best
        if sigma:
            initializer_fit = current
        else:
            refinement_fit = current
        print(f"STAGE {stage_index} | sigma {sigma:g} | wall {stage_wall_seconds:.3f} s | "
              f"cross calls {cross_call_seconds:.3f} s | best target RMSE {stage_best_rmse:.7g}", flush=True)

    build_seconds = perf_counter() - started
    current = raw_best
    test_started = perf_counter()
    rmse, maximum, count, stderr = wing.error_statistics(
        current, bits, wing.sampled_batches(test, 2048, current))
    confirmation_rmse = wing.error_statistics(
        current, bits, wing.sampled_batches(confirmation, 2048, current))[0]
    result = {
        "method": "interleaved_prrlu_gaussian_continuation", "config": vars(args) | {"output": str(args.output)},
        "scale": bits, "rep": rep, "history": history, "stages": stages,
        "status": "complete", "original_budget_confirmed": confirmation_rmse <= args.budget,
        "raw_refinement_budget_reached": confirmed,
        "selected_sigma_fraction": selected_sigma, "selected_sweep": selected_sweep,
        "raw_validation_rmse": float(np.sqrt(np.mean((current.evaluate(indices) - raw_values) ** 2))),
        "test_rmse": rmse, "confirmation_rmse": confirmation_rmse,
        "test_max_error": maximum, "test_stderr": stderr, "test_points": count,
        "accuracy_met": rmse <= args.budget, "build_seconds": build_seconds,
        "reference_setup_seconds": reference_setup_seconds,
        "initialization_seconds": initialization_seconds, "refinement_seconds": refinement_seconds,
        "initialization_cross_seconds": sum(stage["cross_call_seconds"] for stage in stages if stage["sigma_fraction"] > 0),
        "refinement_cross_seconds": sum(stage["cross_call_seconds"] for stage in stages if stage["sigma_fraction"] == 0),
        "build_overhead_seconds": max(0.0, build_seconds - initialization_seconds - refinement_seconds),
        "evaluation_seconds": perf_counter() - test_started, "fit_queries": total_queries,
        "rmax": current.max_rank, "ranks": current.ranks,
        "parameter_count": current.parameter_count,
        "selection": "minimum original-wing validation RMSE across all staged prrLU fits",
    }
    raw_steps = [step for step in history if step["sigma_fraction"] == 0]
    result["raw_refinement_best_validation_rmse"] = min(step["raw_validation_rmse"] for step in raw_steps)
    result["raw_refinement_sweeps"] = len(raw_steps)
    result["raw_refinement_last_validation_rmse"] = raw_steps[-1]["raw_validation_rmse"]
    for name, approximation in (("initializer", initializer_fit), ("refinement", refinement_fit)):
        if approximation is None:
            continue
        if approximation is current:
            model_rmse, model_confirmation = rmse, confirmation_rmse
        else:
            model_rmse = wing.error_statistics(
                approximation, bits, wing.sampled_batches(test, 2048, approximation))[0]
            model_confirmation = wing.error_statistics(
                approximation, bits, wing.sampled_batches(confirmation, 2048, approximation))[0]
        result[f"{name}_test_rmse"] = model_rmse
        result[f"{name}_confirmation_rmse"] = model_confirmation
        result[f"{name}_rmax"] = approximation.max_rank
        result[f"{name}_accuracy_met"] = max(model_rmse, model_confirmation) <= args.budget
        np.savez(args.output.with_name(args.output.stem + f"-{name}.npz"), **{
            f"core{index}": core for index, core in enumerate(approximation.cores)})
    result["evaluation_seconds"] = perf_counter() - test_started
    save_result(args.output, result, current)
    print(f"FINAL p={bits} | raw test RMSE {rmse:.8g} | confirmation {confirmation_rmse:.8g} | "
          f"rank {current.max_rank} | initialization {initialization_seconds:.2f} s | "
          f"refinement {refinement_seconds:.2f} s | build {build_seconds:.2f} s", flush=True)
    if initializer_fit is not None:
        print(f"INITIALIZER original test RMSE {result['initializer_test_rmse']:.8g}", flush=True)
    print(f"REFINEMENT original test RMSE {result['refinement_test_rmse']:.8g}", flush=True)


if __name__ == "__main__":
    main()
