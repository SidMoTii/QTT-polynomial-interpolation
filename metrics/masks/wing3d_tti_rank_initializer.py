"""Test random prrLU starts with interleaved TT storage matched to Keys TTI."""

import argparse
from datetime import datetime
import fcntl
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import resource
from statistics import mean, stdev
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.qtt_interpolation.qtt_morton_cross import fit

TARGET = 0.01
REPETITIONS = 10
SCALE_ORDER = (11, 13, 15, 12, 14)


def ansatz_ranks(bits, cap):
    depth = 3 * bits
    return tuple(min(cap, 1 << min(site, depth - site)) for site in range(depth + 1))


def ansatz_parameters(bits, cap):
    ranks = ansatz_ranks(bits, cap)
    return sum(2 * left * right for left, right in zip(ranks, ranks[1:]))


def matching_rank(bits, parameters):
    low, high = 1, 2
    while ansatz_parameters(bits, high) < parameters:
        low, high = high, high * 2
    while low + 1 < high:
        middle = (low + high) // 2
        if ansatz_parameters(bits, middle) < parameters:
            low = middle
        else:
            high = middle
    return min((low, high), key=lambda cap: abs(ansatz_parameters(bits, cap) - parameters))


@lru_cache(maxsize=1)
def plan():
    sources = sorted((ROOT / "metrics/data/masks/full/wing3d-3569566").glob("qtt-tucker-rep*.jsonl"))
    rows = [json.loads(line) for path in sources for line in path.read_text().splitlines() if line.strip()]
    result = {}
    for bits in range(11, 16):
        selected = [row for row in rows if row["scale"] == bits]
        assert len(selected) == 5 and all(row["tti_kernel"] == "keys" for row in selected)
        counts = {row["parameter_count"] for row in selected}
        assert len(counts) == 1
        parameters = counts.pop()
        rank = matching_rank(bits, parameters)
        stored = ansatz_parameters(bits, rank)
        result[bits] = {
            "scale": bits, "tti_method": "QTT-Tucker + Keys TTI", "tti_parameter_count": parameters,
            "initial_rank": rank, "ansatz_parameter_count": stored,
            "ansatz_parameter_ratio": stored / parameters, "ansatz_ranks": ansatz_ranks(bits, rank),
            "tti_sources": [str(path.relative_to(ROOT)) for path in sources],
        }
    return result


def atomic_json(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(row, indent=2) + "\n")
    temporary.replace(path)


def baseline(bits, rep):
    pilots = ROOT / "metrics/data/masks/pilots"
    if bits <= 12 and rep <= 3:
        path = pilots / f"wing3d-random-threshold-3572394/budget-5e2-p{bits}-rep{rep}.jsonl"
    else:
        path = pilots / f"wing3d-random-convergence-3572839/p{bits}-rep{rep}.jsonl"
    row = json.loads(path.read_text().splitlines()[-1])
    assert row["cross_sweeps"] == 100 and row["cross_stop"] == "max_sweeps"
    assert row["config"]["initial_rank"] == 20 and row["config"]["seed"] == 20261125
    assert min(step["rmse"] for step in row["validation_history"]) > row["config"]["cross_budget"]
    return path, row


def run(job, task):
    bits, rep = SCALE_ORDER[task % 5], 1 + task // 5
    match = plan()[bits]
    folder = ROOT / "metrics/data/masks/pilots" / f"wing3d-tti-rank-{job}"
    path = folder / f"p{bits}-rep{rep}.json"
    if path.is_file() and json.loads(path.read_text()).get("status") == "complete":
        print(f"Already complete: {path}", flush=True)
        return
    spec = importlib.util.spec_from_file_location("wing_metrics", ROOT / "metrics/masks/3d_wing_metrics.py")
    wing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wing)
    reference_started = perf_counter()
    validation = wing.reference_sample(bits, 131072, wing.seed_for(20261125, rep, bits, 0))
    confirmation = wing.reference_sample(bits, 524288, wing.seed_for(20261125, rep, bits, 4))
    test = wing.reference_sample(bits, 524288, wing.seed_for(20261125, rep, bits, 1))
    reference_seconds = perf_counter() - reference_started
    history = []
    row = {
        "method": "cross-prrlu", "status": "running", "scale": bits, "rep": rep,
        "match": match, "history": history, "slurm_array": job,
        "node": os.environ.get("SLURMD_NODENAME"),
        "config": {"seed": 20261125, "initial_rank": match["initial_rank"], "rank_step": 2,
                   "adaptive_rank": True, "max_sweeps": 100, "budget": TARGET,
                   "validation_size": 131072, "confirmation_size": 524288, "samples": 524288,
                   "pivot_rtol": 1e-12, "wing_specific_seeds": 0, "boundary_probes": 0},
        "reference_setup_seconds": reference_seconds,
    }
    atomic_json(path, row)
    started = perf_counter()

    def observe(step):
        step["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        history.append(step)
        row.update(build_seconds=perf_counter() - started, latest_validation_rmse=step["rmse"],
                   best_validation_rmse=min(item["rmse"] for item in history))
        atomic_json(path, row)
        if len(history) == 1:
            print(f"INITIAL | requested rank {match['initial_rank']} | attained rank {step['max_rank']} | "
                  f"TTI parameters {match['tti_parameter_count']} | attained parameters {step['parameter_count']} | "
                  f"validation RMSE {step['rmse']:.8g} | peak RSS {step['peak_rss_gib']:.3f} GiB", flush=True)

    try:
        approximation = fit(
            lambda coordinates: wing.wing_values(coordinates, bits), bits,
            initial_rank=match["initial_rank"], rank_step=2, adaptive_rank=True, max_sweeps=100,
            validation_indices=validation[0], validation_values=validation[1], budget=TARGET,
            confirmation=confirmation, confirmation_budget=TARGET, pivot_rtol=1e-12,
            seed=wing.seed_for(20261125, rep, bits, 2), log=True, sweep_callback=observe,
        )
        build_seconds = perf_counter() - started
        row.update(status="evaluating", build_seconds=build_seconds, cross_stop=approximation.stop_reason)
        atomic_json(path, row)
        evaluated = perf_counter()
        test_rmse, maximum, count, stderr = wing.error_statistics(
            approximation, bits, wing.sampled_batches(test, 2048, approximation))
        confirmation_rmse = wing.error_statistics(
            approximation, bits, wing.sampled_batches(confirmation, 2048, approximation))[0]
        row.update(
            status="complete", error=test_rmse, confirmation_rmse=confirmation_rmse,
            validation_rmse=approximation.validation_error, cross_sweeps=len(history),
            error_points=count, test_stderr=stderr, linf_error=maximum,
            error_evaluation_seconds=perf_counter() - evaluated,
            parameter_count=approximation.parameter_count, rmax=approximation.max_rank,
            ranks=approximation.ranks, fit_queries=approximation.unique_fit_queries,
            accuracy_met=(approximation.stop_reason == "budget" and test_rmse <= TARGET
                          and confirmation_rmse <= TARGET and approximation.validation_error <= TARGET),
            peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        )
        np.savez(path.with_suffix(".npz"), **{f"core{site}": core for site, core in enumerate(approximation.cores)})
        atomic_json(path, row)
        print(f"FINAL | p {bits} | rep {rep} | test RMSE {test_rmse:.8g} | "
              f"build {build_seconds:.2f} s | stop {approximation.stop_reason}", flush=True)
    except Exception as error:
        row.update(status="failed", failure=f"{type(error).__name__}: {error}",
                   build_seconds=perf_counter() - started)
        atomic_json(path, row)
        raise


def spread(values):
    if not values:
        return "—"
    return f"{mean(values):.6g} ± {stdev(values):.4g}" if len(values) > 1 else f"{values[0]:.6g} ± —"


def report(job):
    folder = ROOT / "metrics/data/masks/pilots" / f"wing3d-tti-rank-{job}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        atomic_json(folder / "PLAN.json", plan())
        rows = {(p, rep): json.loads(path.read_text()) for p in range(11, 16)
                for rep in range(1, REPETITIONS + 1)
                if (path := folder / f"p{p}-rep{rep}.json").is_file()}
        complete = sum(row["status"] == "complete" for row in rows.values())
        now = datetime.now(ZoneInfo("Asia/Dubai")).strftime("%Y-%m-%d %H:%M:%S %Z")
        lines = [
            "# Interleaved prrLU with TTI-size-matched random starts", "",
            f"Slurm array **{job}** · Updated **{now}** · **{complete}/50** complete, **{len(rows)}/50** started.", "",
            "The reference is QTT-Tucker + Keys TTI, p_coarse=10, from completed array 3569566. "
            "All five TTI repetitions store identical parameter counts at each p. An interleaved "
            "binary TT with d=3p sites uses r_k=min(R,2^k,2^(d-k)), r_0=r_d=1 and "
            "P(R)=sum_k 2 r_(k-1) r_k. Choose the integer R giving the closest P to the TTI count. "
            "This matches stored core entries, without subtracting gauge degrees of freedom. "
            "Both TTI structures represent the same function, but this study uses the more compact "
            "QTT-Tucker + TTI reference, not the larger TT-SVD + TTI storage.", "",
            "Each run starts with random pivot candidates at this rank cap; no TTI core values "
            "or wing-specific seeds enter the fit. Local prrLU can attain smaller ranks, so the first "
            "actual parameter count is recorded. Adaptive enrichment remains up to 2 pivots per "
            "bond per sweep; maximum 100 sweeps; local LU tolerance 1e-12. Parameter matching "
            "sets the starting cap, not a hard storage constraint on later enrichment. Increasing "
            "the cap also increases random training probes under the existing solver rule.", "",
            "Ten starts per p=11–15, seed base 20261125, paired with the completed rank-20 "
            "trajectories from array 3572839 and its six reused 3572394 cases. Seeds and evaluation "
            "samples match across rank conditions. Validation uses 131,072 uniform points, "
            "confirmation 524,288, and independent final testing 524,288. Stopping requires "
            "validation and confirmation RMSE ≤0.01; success also requires final test RMSE ≤0.01. "
            "Failures and interrupted runs are not counted as successes.", "",
            "Resources: 4 CPUs, 256 GiB scheduler memory, maximum 5 days per task, at most 3 "
            "simultaneous tasks. The larger memory allowance accommodates the unchanged oracle "
            "cache. Per-sweep JSON records include peak RSS. Build times include validation and "
            "progress checkpoint writes; reference setup and final testing are separate.", "",
            "## Starting parameter match", "",
            "| p | TTI parameters | Starting rank cap | TT ansatz parameters | Difference |",
            "|---|---:|---:|---:|---:|",
        ]
        for p, match in plan().items():
            lines.append(f"| {p} | {match['tti_parameter_count']} | {match['initial_rank']} | "
                         f"{match['ansatz_parameter_count']} | {100*(match['ansatz_parameter_ratio']-1):+.3f}% |")
        lines.extend([
            "", "## Comparison with starting rank 20", "",
            "Baseline statistics use all ten completed starts; high-rank statistics use the shown "
            "completed/observed subset and remain preliminary until ten finish. Best validation "
            "errors are diagnostics; they do not substitute for independent errors or stopping.", "",
            "| p | High-rank complete | High-rank pass | Lowest validation, rank 20 | Lowest validation, high rank | Final test RMSE, rank 20 | Final test RMSE, high rank | High-rank build (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for p in range(11, 16):
            low = [baseline(p, rep)[1] for rep in range(1, REPETITIONS + 1)]
            high = [row for (scale, _), row in rows.items() if scale == p]
            done = [row for row in high if row["status"] == "complete"]
            high_best = [step["rmse"] for row in high for step in row["history"]]
            low_best = min(step["rmse"] for row in low for step in row["validation_history"])
            high_text = f"{min(high_best):.7g}" if high_best else "—"
            lines.append(f"| {p} | {len(done)}/10 | {sum(row['accuracy_met'] for row in done)} | "
                         f"{low_best:.7g} | {high_text} | {spread([row['error'] for row in low])} | "
                         f"{spread([row['error'] for row in done])} | {spread([row['build_seconds'] for row in done])} |")
        lines.extend([
            "", "## Per-run progress", "",
            "Per-sweep progress is written atomically by the native solver callback. The callback "
            "only observes diagnostics; it does not restart fits or reset random/oracle state. "
            "This Markdown report refreshes when tasks exit and can be refreshed manually mid-run. "
            "Scheduler termination can leave a running/evaluating JSON; inspect the linked logs.", "",
            "| p | Seed | Status | Sweeps | First rank | First parameters | Best validation RMSE | Latest validation RMSE | Final test RMSE | Build (s) | Peak RSS (GiB) | Log |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for p in range(11, 16):
            for rep in range(1, REPETITIONS + 1):
                task = (rep - 1) * 5 + SCALE_ORDER.index(p)
                link = f"[stdout](../../../../../cluster/masks/wing3d-tti-rank.{job}_{task}.out)"
                row = rows.get((p, rep))
                prefix = f"| {p} | {rep} |"
                if row is None:
                    lines.append(prefix + " Not started | " + " | ".join(["—"] * 8) + f" | {link} |")
                    continue
                history = row["history"]
                first = history[0] if history else {}
                best = min((step["rmse"] for step in history), default=None)
                values = [len(history), first.get("max_rank"), first.get("parameter_count"), best,
                          history[-1]["rmse"] if history else None, row.get("error"),
                          row.get("build_seconds"), history[-1]["peak_rss_gib"] if history else None]
                formatted = ["—" if value is None else f"{value:.7g}" for value in values]
                lines.append(prefix + f" {row['status']} | " + " | ".join(formatted) + f" | {link} |")
        temporary = folder / "STATUS.md.tmp"
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(folder / "STATUS.md")
    print(f"Updated {folder / 'STATUS.md'} ({complete}/50 complete)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", type=int)
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.preview:
        print(json.dumps(plan(), indent=2))
    elif args.job_id is None:
        parser.error("--job-id is required")
    elif args.report:
        report(args.job_id)
    elif args.task_id is None or not 0 <= args.task_id < 5 * REPETITIONS:
        parser.error("--task-id must be in 0..49")
    else:
        run(args.job_id, args.task_id)
