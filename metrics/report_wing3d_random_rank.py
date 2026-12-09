"""Compare higher random initial rank caps against the completed rank-20 pilot."""

import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
BASELINE_JOB = 3572394


def report(job):
    pilots = ROOT / "metrics/data/masks/pilots"
    folder = pilots / f"wing3d-random-rank-{job}"
    baseline = pilots / f"wing3d-random-threshold-{BASELINE_JOB}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        saved = len(list(folder.glob("rank-*.jsonl")))
        now = datetime.now(ZoneInfo("Asia/Dubai")).strftime("%Y-%m-%d %H:%M:%S %Z")
        lines = [
            "# Interleaved prrLU: higher random starting ranks at RMSE 0.05", "",
            f"Slurm array **{job}** · Updated **{now}** · **{saved}/12** new results saved.", "",
            f"Rank-20 baselines come from completed array **{BASELINE_JOB}**. New runs start at "
            "rank caps 40 and 80. All runs use the original unsmoothed wing, seed base 20261125, "
            "three replicate seeds, and p=11,12. The random generator selects training coordinates "
            "and pivot candidates; initial tensor cores are fitted from oracle values. "
            "Increasing the initial rank also increases the random training-probe count. "
            "No wing-specific seeds, boundary/global pivots or Gaussian initializer are used.", "",
            "Adaptive enrichment allows up to 2 new pivots per bond per sweep; maximum 100 sweeps; "
            "local LU tolerance 1e-12. Validation uses 131,072 points, independent stopping "
            "confirmation 524,288, and independent final testing 524,288. Paired runs use the same "
            "seed values and evaluation samples across initial ranks. Each scale has its own samples.", "",
            "A pass requires a budget-based stop and validation, confirmation and test RMSE all "
            "at most 0.05. The final returned tensor is reported. Best validation RMSE describes "
            "the trajectory and does not substitute for independent testing or successful stopping. "
            "Build time includes validation and stopping confirmation; final testing is separate.", "",
            "A blank confirmation means no confirmation was recorded on the last sweep. "
            "Pending rows may also indicate scheduler failure; inspect linked stdout and sibling stderr. "
            "The report refreshes at each task exit; stdout provides live sweep progress.", "",
            "| p | Seed | Initial rank cap | Stop | Sweeps | Best validation RMSE | Best sweep | Best rank | Final validation RMSE | Confirmation RMSE | Final test RMSE | Final rank | Build (min) | Test (s) | Pass | Log |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for scale in (11, 12):
            for rep in (1, 2, 3):
                for rank in (20, 40, 80):
                    if rank == 20:
                        path = baseline / f"budget-5e2-p{scale}-rep{rep}.jsonl"
                        task = (scale - 11) * 6 + (rep - 1) * 2
                        log = f"wing3d-random-threshold.{BASELINE_JOB}_{task}.out"
                    else:
                        path = folder / f"rank-{rank}-p{scale}-rep{rep}.jsonl"
                        task = (scale - 11) * 6 + (rep - 1) * 2 + int(rank == 80)
                        log = f"wing3d-random-rank.{job}_{task}.out"
                    log_link = f"[stdout](../../../../../cluster/masks/{log})"
                    prefix = f"| {scale} | {rep} | {rank} |"
                    if not path.is_file():
                        lines.append(prefix + " No result yet | " + " | ".join(["—"] * 11) + f" | {log_link} |")
                        continue
                    row = json.loads(path.read_text().splitlines()[-1])
                    config = row["config"]
                    assert (config["initial_rank"] == rank and config["seed"] == 20261125
                            and config["cross_budget"] == 0.05 and config["max_sweeps"] == 100
                            and config["tucker_wing_seeds"] == 0
                            and config.get("morton_boundary_probes", 0) == 0)
                    best = min(row["validation_history"], key=lambda step: step["rmse"])
                    confirmation = row.get("confirmation_rmse")
                    confirmation_text = "—" if confirmation is None else f"{confirmation:.7g}"
                    passed = (row["cross_stop"] == "budget" and row["validation_rmse"] <= 0.05
                              and confirmation is not None and confirmation <= 0.05 and row["error"] <= 0.05)
                    lines.append(prefix + f" {row['cross_stop']} | {row['cross_sweeps']} | {best['rmse']:.7g} | "
                                 f"{best['sweep']} | {best['max_rank']} | {row['validation_rmse']:.7g} | "
                                 f"{confirmation_text} | {row['error']:.7g} | {row['rmax']} | "
                                 f"{row['time'] / 60:.2f} | {row['error_evaluation_seconds']:.2f} | "
                                 f"{'Yes' if passed else 'No'} | {log_link} |")
        temporary = folder / "STATUS.md.tmp"
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(folder / "STATUS.md")
    print(f"Updated {folder / 'STATUS.md'} ({saved}/12 new results)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", type=int, required=True)
    report(parser.parse_args().job_id)
