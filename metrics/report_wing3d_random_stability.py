"""Report interleaved prrLU stability over p=11..15 at stopping RMSE 0.1."""

import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
from statistics import mean, median, stdev
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
BASELINE_JOB = 3572394


def passed(row):
    return (row["cross_stop"] == "budget" and row["validation_rmse"] <= 0.1
            and row.get("confirmation_rmse") is not None and row["confirmation_rmse"] <= 0.1
            and row["error"] <= 0.1)


def report(job, rep_count=3, previous_job=None):
    if rep_count not in (3, 10) or (rep_count == 10 and previous_job is None):
        raise ValueError("Ten-start reports require the previous three-start array ID")
    pilots = ROOT / "metrics/data/masks/pilots"
    folder = pilots / f"wing3d-random-stability-{job}"
    baseline = pilots / f"wing3d-random-threshold-{BASELINE_JOB}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".report.lock").open("a") as lock:
        records = []
        for scale in range(11, 16):
            for rep in range(1, rep_count + 1):
                if scale <= 12 and rep <= 3:
                    path = baseline / f"budget-1e1-p{scale}-rep{rep}.jsonl"
                    task = (scale - 11) * 6 + (rep - 1) * 2 + 1
                    log = f"wing3d-random-threshold.{BASELINE_JOB}_{task}.out"
                elif rep <= 3:
                    source_folder = (pilots / f"wing3d-random-stability-{previous_job}"
                                     if previous_job is not None else folder)
                    path = source_folder / f"p{scale}-rep{rep}.jsonl"
                    task = (scale - 13) * 3 + rep - 1
                    source_job = previous_job if previous_job is not None else job
                    log = f"wing3d-random-stability.{source_job}_{task}.out"
                else:
                    path = folder / f"p{scale}-rep{rep}.jsonl"
                    task = (scale - 11) * 7 + rep - 4
                    log = f"wing3d-random-stability10.{job}_{task}.out"
                row = None
                if path.is_file():
                    row = json.loads(path.read_text().splitlines()[-1])
                    config = row["config"]
                    assert (config["seed"] == 20261125 and config["initial_rank"] == 20
                            and config["rank_step"] == 2 and config.get("adaptive_rank")
                            and config["cross_budget"] == 0.1 and config["max_sweeps"] == 100
                            and config["tucker_wing_seeds"] == 0
                            and config.get("morton_boundary_probes", 0) == 0
                            and config["confirmation_size"] == 524288
                            and config["confirmation_budget"] == 0.1
                            and config["validation_size"] == 131072 and config["samples"] == 524288
                            and row["scale"] == scale and row["rep"] == rep)
                records.append((scale, rep, path, log, row))
        saved = sum(row is not None for _, _, _, _, row in records)
        new_saved = sum(row is not None and (rep > 3 if rep_count == 10 else scale >= 13)
                        for scale, rep, _, _, row in records)
        new_total = 35 if rep_count == 10 else 9
        total = 5 * rep_count
        now = datetime.now(ZoneInfo("Asia/Dubai")).strftime("%Y-%m-%d %H:%M:%S %Z")
        lines = [
            "# Interleaved prrLU stability across p=11–15 at RMSE 0.1", "",
            f"New Slurm array **{job}** · Updated **{now}** · **{new_saved}/{new_total}** new results, "
            f"**{saved}/{total}** total results saved.", "",
            (f"Starts 1–3 reuse array **{BASELINE_JOB}** for p=11,12 and array **{previous_job}** "
             "for p=13,14,15; starts 4–10 are new runs. " if rep_count == 10 else
             f"p=11,12 reuse the completed 0.1 runs from array **{BASELINE_JOB}**; p=13,14,15 "
             "are new runs. ") +
            f"{rep_count} random starts per scale; seed base 20261125. Initial rank cap "
            "20, adaptive enrichment of up to 2 pivots per bond per sweep, maximum 100 sweeps, "
            "local LU tolerance 1e-12. Original unsmoothed wing; no Gaussian initializer, "
            "wing-specific starting probes or boundary/global pivots.", "",
            "Stopping requires validation RMSE ≤0.1 on 131,072 uniform points and confirmation "
            "RMSE ≤0.1 on a separate 524,288 points. Independent final testing uses another "
            "524,288 points. A pass requires budget stopping and all three errors ≤0.1. "
            "The returned final tensor is evaluated; failed runs remain in every summary statistic. "
            "Best validation RMSE is diagnostic only, without retrospective model substitution.", "",
            "The first table measures stability across scales and random starts: all saved test "
            "errors, including failures, contribute to mean, sample standard deviation and range. "
            "Partial results cannot establish stability. Build time includes validation and stopping "
            "confirmation; final test evaluation is separate. Missing results may be pending, "
            "running or failed at the scheduler level. Linked stdout shows sweep progress. "
            "This report refreshes at each task exit.", "",
            "| p | Saved | Pass | Test RMSE mean ± SD | Test RMSE range | Mean build (s) |",
            "|---|---:|---:|---:|---|---:|",
        ]
        for scale in range(11, 16):
            selected = [row for p, _, _, _, row in records if p == scale and row is not None]
            if not selected:
                lines.append(f"| {scale} | 0/{rep_count} | — | — | — | — |")
                continue
            errors = [row["error"] for row in selected]
            sd = f"{stdev(errors):.6g}" if len(errors) > 1 else "—"
            lines.append(f"| {scale} | {len(selected)}/{rep_count} | {sum(map(passed, selected))}/{len(selected)} | "
                         f"{mean(errors):.6g} ± {sd} | {min(errors):.6g}–{max(errors):.6g} | "
                         f"{mean(row['time'] for row in selected):.2f} |")
        lines.extend([
            "", "## Construction-time distribution", "",
            "All-run statistics include failed attempts. Successful-only means condition on meeting "
            "the budget and can hide failures. Adaptive stopping changes the amount of work between "
            "runs: a larger p need not have a larger total build time if it stops in fewer sweeps "
            "or at smaller ranks. Identical CPU/thread/memory requests do not remove node and load "
            "variation. These are time-to-tolerance measurements, not timings at fixed rank and sweep count.", "",
            "| p | Build mean ± SD (s) | Build median (s) | Build range (s) | Successful-only mean (s) | Sweeps median [range] | Final rank median [range] | Mean fit queries |",
            "|---|---:|---:|---|---:|---|---|---:|",
        ])
        for scale in range(11, 16):
            selected = [row for p, _, _, _, row in records if p == scale and row is not None]
            if not selected:
                lines.append(f"| {scale} | — | — | — | — | — | — | — |")
                continue
            times = [row["time"] for row in selected]
            successful_times = [row["time"] for row in selected if passed(row)]
            sweeps = [row["cross_sweeps"] for row in selected]
            ranks = [row["rmax"] for row in selected]
            sd = f"{stdev(times):.2f}" if len(times) > 1 else "—"
            successful_mean = f"{mean(successful_times):.2f}" if successful_times else "—"
            lines.append(f"| {scale} | {mean(times):.2f} ± {sd} | {median(times):.2f} | "
                         f"{min(times):.2f}–{max(times):.2f} | {successful_mean} | "
                         f"{median(sweeps):g} [{min(sweeps)}–{max(sweeps)}] | "
                         f"{median(ranks):g} [{min(ranks)}–{max(ranks)}] | "
                         f"{mean(row['fit_queries'] for row in selected):.0f} |")
        lines.extend([
            "", "| p | Seed | Stop | Sweeps | Best validation RMSE | Final validation RMSE | Confirmation RMSE | Test RMSE | Rank | Build (s) | Test (s) | Pass | Log |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ])
        for scale, rep, path, log, row in records:
            link = f"[stdout](../../../../../cluster/masks/{log})"
            prefix = f"| {scale} | {rep} |"
            if row is None:
                lines.append(prefix + " No result yet | " + " | ".join(["—"] * 9) + f" | {link} |")
                continue
            best = min(step["rmse"] for step in row["validation_history"])
            confirmation = row.get("confirmation_rmse")
            confirmation_text = "—" if confirmation is None else f"{confirmation:.7g}"
            lines.append(prefix + f" {row['cross_stop']} | {row['cross_sweeps']} | {best:.7g} | "
                         f"{row['validation_rmse']:.7g} | {confirmation_text} | {row['error']:.7g} | "
                         f"{row['rmax']} | {row['time']:.2f} | {row['error_evaluation_seconds']:.2f} | "
                         f"{'Yes' if passed(row) else 'No'} | {link} |")
        temporary = folder / "STATUS.md.tmp"
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(folder / "STATUS.md")
    print(f"Updated {folder / 'STATUS.md'} ({saved}/{total} results)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--rep-count", type=int, choices=(3, 10), default=3)
    parser.add_argument("--previous-job-id", type=int)
    args = parser.parse_args()
    if args.rep_count == 10 and args.previous_job_id is None:
        parser.error("--rep-count 10 requires --previous-job-id")
    report(args.job_id, args.rep_count, args.previous_job_id)
