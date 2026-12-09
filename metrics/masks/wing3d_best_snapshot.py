"""Independently evaluate the best validation snapshot of each interleaved fit."""

import argparse
from datetime import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.qtt_interpolation.qtt_morton_cross import fit


def source_path(task):
    rep = 1 + task // 10
    scale = 11 + (task % 10) // 2
    strategy = "random" if task % 2 == 0 else "wing-global"
    if strategy == "random":
        relative = f"full/wing3d-3569566/cross-prrlu-p{scale}-rep{rep}.jsonl"
    elif rep <= 2 and scale <= 12:
        relative = f"pilots/wing3d-global-3569677/wing-global-p{scale}-rep{rep}.jsonl"
    else:
        relative = f"full/wing3d-3569746/cross-prrlu-p{scale}-rep{rep}.jsonl"
    return strategy, scale, rep, ROOT / "metrics/data/masks" / relative


def replay(task, folder):
    strategy, scale, rep, path = source_path(task)
    source = json.loads(path.read_text())
    config = source["config"]
    best = min(source["validation_history"], key=lambda step: step["rmse"])
    module_path = ROOT / "metrics/masks/3d_wing_metrics.py"
    spec = importlib.util.spec_from_file_location("wing3d_metrics", module_path)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    seed = benchmark.seed_for(config["seed"], rep, scale, 2)
    indices, reference = benchmark.reference_sample(
        scale, config["validation_size"], benchmark.seed_for(config["seed"], rep, scale, 0))
    initial = benchmark.wing_training_seeds(scale, config["tucker_wing_seeds"], seed)
    options = {}
    probes = config.get("morton_boundary_probes", 0)
    if probes:
        options["global_probes"] = benchmark.wing_boundary_probes(scale, probes, seed)

    started = perf_counter()
    result = fit(
        lambda coords: benchmark.wing_values(coords, scale), scale,
        initial_rank=config["initial_rank"], rank_step=config["rank_step"],
        adaptive_rank=config.get("adaptive_rank", False), max_sweeps=best["sweep"],
        validation_indices=indices, validation_values=reference,
        budget=config["cross_budget"], initial_indices=initial, seed=seed, log=True,
        **options,
    )
    build_seconds = perf_counter() - started
    if len(result.validation_history) != best["sweep"]:
        raise RuntimeError("Replay stopped before the selected source snapshot")
    if result.unique_fit_queries != best["unique_fit_queries"]:
        raise RuntimeError("Replay fit query count differs from the source snapshot")
    np.testing.assert_allclose(result.validation_error, best["rmse"], rtol=1e-12, atol=1e-14)
    if result.max_rank != best["max_rank"]:
        raise RuntimeError("Replay rank differs from the source snapshot")

    row = {
        "strategy": strategy,
        "method": "cross-prrlu",
        "scale": scale,
        "rep": rep,
        "source": str(path.relative_to(ROOT)),
        "source_config": config,
        "selection": "minimum validation RMSE over the source trajectory, first sweep on ties",
        "source_best_sweep": best["sweep"],
        "validation_rmse": result.validation_error,
        "build_seconds": build_seconds,
        "fit_queries": result.unique_fit_queries,
        "rmax": result.max_rank,
        "ranks": result.ranks,
        "parameter_count": result.parameter_count,
        "validation_history": result.validation_history,
        "replay_verified": True,
        "replay_slurm_array": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "replay_node": os.environ.get("SLURMD_NODENAME"),
    }
    for name, stream in (("confirmation", 4), ("test", 1)):
        sample = benchmark.reference_sample(
            scale, config["samples"], benchmark.seed_for(config["seed"], rep, scale, stream))
        started = perf_counter()
        rmse, maximum, count, stderr = benchmark.error_statistics(
            result, scale, benchmark.sampled_batches(sample, config["batch_size"], result))
        row.update({
            f"{name}_rmse": rmse,
            f"{name}_linf": maximum,
            f"{name}_points": count,
            f"{name}_stderr": stderr,
            f"{name}_evaluation_seconds": perf_counter() - started,
        })
    output = folder / f"{strategy}-p{scale}-rep{rep}.jsonl"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(row) + "\n")
    temporary.replace(output)
    print(f"Saved {output.name} | validation {row['validation_rmse']:.8g} | "
          f"confirmation {row['confirmation_rmse']:.8g} | test {row['test_rmse']:.8g} | "
          f"build {build_seconds:.3f} s", flush=True)


def report(folder, job):
    rows = [json.loads(path.read_text()) for path in sorted(folder.glob("*.jsonl"))]
    now = datetime.now(ZoneInfo("Asia/Dubai")).strftime("%Y-%m-%d %H:%M:%S %Z")
    lines = [
        "# Interleaved prrLU best-validation snapshot audit", "",
        f"Slurm array **{job}** · Updated **{now}** · **{len(rows)}/50** replay results saved.", "",
        "The original 100-sweep validation histories select the snapshot. The replay stops at that",
        "snapshot and verifies its validation RMSE, oracle-query count and maximum rank against the source.",
        "The two independent 524,288-point samples evaluate the saved model after selection.",
        "Build time covers the replay through the selected sweep. It excludes the original full search.", "",
    ]
    provenance = folder / "REPLAY_PROVENANCE.json"
    if provenance.is_file():
        retry = json.loads(provenance.read_text())
        lines.extend([
            f"Strict replay verification rejected **{len(retry['failed_tasks'])}** initial tasks on "
            f"node **arzanah**. Retry array **{retry['retry_array']}** repeats those tasks with arzanah excluded. "
            "Saved rows require the original validation RMSE, query count and rank to match.", "",
        ])
    lines.extend([
        "| Strategy | Saved | Test ≤ 0.05 | Test ≤ 0.1 | Test ≤ 0.11 | Test ≤ 0.12 | Worst test RMSE | Worst confirmation RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for strategy in ("random", "wing-global"):
        selected = [row for row in rows if row["strategy"] == strategy]
        if selected:
            counts = [sum(row["test_rmse"] <= threshold for row in selected)
                      for threshold in (0.05, 0.1, 0.11, 0.12)]
            lines.append(f"| {strategy} | {len(selected)}/25 | " + " | ".join(map(str, counts)) +
                         f" | {max(row['test_rmse'] for row in selected):.8g} | "
                         f"{max(row['confirmation_rmse'] for row in selected):.8g} |")
    lines.extend([
        "", "| Strategy | p | Seed | Selected sweep | Rank | Validation RMSE | Confirmation RMSE | Test RMSE | Test RMSE SE | Replay build (s) | Result |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in rows:
        file = f"{row['strategy']}-p{row['scale']}-rep{row['rep']}.jsonl"
        lines.append(f"| {row['strategy']} | {row['scale']} | {row['rep']} | "
                     f"{row['source_best_sweep']} | {row['rmax']} | {row['validation_rmse']:.8g} | "
                     f"{row['confirmation_rmse']:.8g} | {row['test_rmse']:.8g} | "
                     f"{row['test_stderr']:.3g} | {row['build_seconds']:.2f} | [JSONL]({file}) |")
    temporary = folder / "STATUS.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(folder / "STATUS.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report and (args.task_id is None or not 0 <= args.task_id < 50):
        parser.error("--task-id must be between 0 and 49")
    folder = ROOT / "metrics/data/masks/pilots" / f"wing3d-best-snapshot-{args.job_id}"
    folder.mkdir(parents=True, exist_ok=True)
    if args.report:
        with (folder / ".report.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            report(folder, args.job_id)
    else:
        replay(args.task_id, folder)
