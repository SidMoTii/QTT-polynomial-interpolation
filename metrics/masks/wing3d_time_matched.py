"""Time-match Keys-initialized interleaved prrLU to direct QTT-Tucker."""

import argparse
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.qtt_interpolation.qtt_morton_cross import QTTMortonFit, _digit_masks, fit
from src.qtt_interpolation.volume_interpolation import (
    interpolate_morton_cubic,
    morton_tt_svd,
    prepare_morton_cubic,
)
from teneva.cross import _iter as maxvol_update

SOURCE = ROOT / "metrics/data/masks/full/wing3d-3569566"
COARSE_SCALE = 8
START_RANK_CAP = 192
MIN_SELECTION_SWEEP = 5
RANK_STEP = 2


def time_reference(scale):
    """Use the fastest completed Tucker fit that passed its validation stop."""
    reference = []
    for path in sorted(SOURCE.glob(f"qtt-tucker-prrlu-p{scale}-rep*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["scale"] == scale and row["cross_stop"] == "budget":
                reference.append((path, row))
    path, row = min(reference, key=lambda item: item[1]["time"])
    return path, row


def initial_keys_fit(wing, scale):
    """Extract deterministic prefix and suffix pivots from a coarse Keys TT."""
    codes, values = wing.morton_wing_support(COARSE_SCALE)
    coarse = morton_tt_svd(codes, values, COARSE_SCALE, eps=0.03)
    prepared = prepare_morton_cubic(coarse, eps=0.02)
    interpolant = interpolate_morton_cubic(prepared, scale, kernel="keys")
    coarse_cores = [core.numpy() for core in interpolant.round(0.025, rmax=START_RANK_CAP).cores]
    depth = len(coarse_cores)
    working = coarse_cores.copy()
    digits = np.arange(2)[:, None]
    prefixes, suffixes = [None] * (depth + 1), [None] * (depth + 1)
    for left_to_right in (True, False):
        indices = prefixes if left_to_right else suffixes
        bridge = np.ones((1, 1))
        for site in (range(depth) if left_to_right else range(depth - 1, -1, -1)):
            incoming, outgoing = (site, site + 1) if left_to_right else (site + 1, site)
            block = (np.tensordot(bridge, working[site], 1) if left_to_right
                     else np.tensordot(working[site], bridge, 1))
            working[site], bridge, indices[outgoing] = maxvol_update(
                block, digits, indices[incoming], ltr=left_to_right)

    masks = _digit_masks(scale)
    prefix = (np.array([0]), *(prefixes[k] @ masks[:k] for k in range(1, depth)), None)
    suffix = (None, *(suffixes[k] @ masks[k:] for k in range(1, depth)), np.array([0]))
    return QTTMortonFit(tuple(coarse_cores), 0, (), "keys_tti", (prefix, suffix))


def save_json(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(scale, folder, time_limit=None):
    path = folder / f"p{scale}.json"
    if path.is_file() and json.loads(path.read_text()).get("status") == "complete":
        print(f"Already complete {path}", flush=True)
        return

    source, tucker = time_reference(scale)
    available_seconds = tucker["time"] if time_limit is None else time_limit
    wing = importlib.import_module("metrics.masks.3d_wing_metrics")
    rep, seed = tucker["rep"], tucker["config"]["seed"]
    validation = wing.reference_sample(
        scale, tucker["validation_size"], wing.seed_for(seed, rep, scale, 0))

    torch.set_default_dtype(torch.float64)
    start = perf_counter()
    initial = initial_keys_fit(wing, scale)
    initialization_seconds = perf_counter() - start
    row = {
        "status": "running",
        "scale": scale,
        "rep": rep,
        "seed": seed,
        "method": "interleaved-prrlu",
        "initializer": "keys_tti",
        "initializer_coarse_scale": COARSE_SCALE,
        "initializer_rank": initial.max_rank,
        "initialization_seconds": initialization_seconds,
        "time_limit_seconds": available_seconds,
        "minimum_selection_sweep": MIN_SELECTION_SWEEP,
        "rank_step": RANK_STEP,
        "tucker_reference": str(source.relative_to(ROOT)),
        "tucker_build_seconds": tucker["time"],
        "tucker_validation_rmse": tucker["validation_rmse"],
        "tucker_test_rmse": tucker["error"],
        "tucker_sweeps": tucker["cross_sweeps"],
        "validation_points": len(validation[1]),
        "validation_history": [],
    }
    best = None
    save_json(path, row)
    print(f"p={scale} | {available_seconds:.2f} s fit budget | Keys rank {initial.max_rank}", flush=True)

    def observe(model, step):
        nonlocal best
        step["build_elapsed_seconds"] = perf_counter() - start
        row["validation_history"].append(step)
        if (step["sweep"] >= MIN_SELECTION_SWEEP
                and step["build_elapsed_seconds"] <= available_seconds
                and (best is None or step["rmse"] < row["selected_step"]["rmse"])):
            best = model
            row["selected_step"] = step
        if step["sweep"] % 5 == 0:
            save_json(path, row)
        return step["build_elapsed_seconds"] >= available_seconds

    model = fit(
        lambda indices: wing.wing_values(indices, scale), scale,
        initial_fit=initial, rank_step=RANK_STEP, adaptive_rank=True, max_sweeps=None,
        validation_indices=validation[0], validation_values=validation[1], budget=0.0,
        seed=wing.seed_for(seed, rep, scale, 2), log=True, snapshot_callback=observe,
    )
    row["build_seconds"] = perf_counter() - start
    row["total_sweeps"] = len(model.validation_history)
    row["stop_reason"] = "time_limit" if model.stop_reason == "snapshot_callback" else model.stop_reason
    if best is None:
        row["status"] = "no_eligible_snapshot"
        save_json(path, row)
        return

    row["status"] = "evaluating"
    save_json(path, row)
    test = wing.reference_sample(scale, tucker["error_points"], wing.seed_for(seed, rep, scale, 1))
    test_start = perf_counter()
    error, linf, points, stderr = wing.error_statistics(
        best, scale, wing.sampled_batches(test, tucker["config"]["batch_size"], best),
    )
    row.update(
        status="complete", test_rmse=error, test_stderr=stderr,
        test_linf=linf, test_points=points, test_seconds=perf_counter() - test_start,
    )
    save_json(path, row)
    step = row["selected_step"]
    print(f"Selected sweep {step['sweep']} at {step['build_elapsed_seconds']:.2f} s | "
          f"validation {step['rmse']:.8g} | test {error:.8g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, choices=range(11, 16), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-limit", type=float, help="Override the Tucker wall-time budget in seconds")
    args = parser.parse_args()
    if args.time_limit is not None and (not np.isfinite(args.time_limit) or args.time_limit <= 0):
        parser.error("--time-limit must be positive and finite")
    run(args.scale, args.output, args.time_limit)
