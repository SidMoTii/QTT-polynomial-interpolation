"""Summarize paired random-start interleaved prrLU stopping-budget pilots."""

import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]


def report(job):
    folder = ROOT / "metrics/data/masks/pilots" / f"wing3d-random-threshold-{job}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = {}
        for path in folder.glob("budget-*.jsonl"):
            records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if records:
                rows[path.name] = records[-1]
        now = datetime.now(ZoneInfo("Asia/Dubai")).strftime("%Y-%m-%d %H:%M:%S %Z")
        lines = [
            "# Random-start interleaved prrLU: RMSE 0.05 versus 0.1", "",
            f"Slurm array **{job}** · Updated **{now}** · **{len(rows)}/12** results saved.", "",
            "Original, unsmoothed wing; no wing-specific initialization probes, Gaussian initializer, "
            "or boundary/global pivots. Initial rank cap 20; adaptive enrichment of up to 2 pivots "
            "per bond per sweep; maximum 100 sweeps. Native complete-pivot LU tolerance 1e-12.", "",
            "The paired budgets use identical random seeds (base 20261125), training streams, "
            "and evaluation samples. Each run stops when both validation (131,072 points) and "
            "confirmation (524,288 points) meet its budget, or at the sweep limit. "
            "A separate 524,288-point test evaluates the returned tensor. A pass requires all "
            "three errors within budget and a budget-based stop. The final returned tensor is "
            "reported; no earlier snapshot replaces a failed final model.", "",
            "Build time includes cross sweeps, validation and stopping confirmation. Final test "
            "evaluation is reported separately. Reference sample generation precedes the build timer. "
            "The five-day wall limit is a scheduler allowance, not the intended stopping rule.", "",
            "Rows without a result are pending or running; scheduler failures can also leave no result. "
            "Per-sweep progress is available in the linked Slurm stdout logs. This report refreshes "
            "when each task exits and can be refreshed manually with this script.", "",
            "| Budget | p | Seed | Stop | Sweeps | Best validation RMSE | Final validation RMSE | Confirmation RMSE | Test RMSE | Rank | Build (s) | Test (s) | Pass | Log |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for task in range(12):
            scale = 11 + task // 6
            rep = 1 + (task % 6) // 2
            budget, label = ((0.05, "5e2"), (0.1, "1e1"))[task % 2]
            name = f"budget-{label}-p{scale}-rep{rep}.jsonl"
            log = f"../../../../../cluster/masks/wing3d-random-threshold.{job}_{task}.out"
            row = rows.get(name)
            prefix = f"| {budget:g} | {scale} | {rep} |"
            if row is None:
                lines.append(prefix + f" No result yet | — | — | — | — | — | — | — | — | — | [stdout]({log}) |")
                continue
            confirmation = row.get("confirmation_rmse")
            passed = (row["cross_stop"] == "budget" and row["validation_rmse"] <= budget
                      and confirmation is not None and confirmation <= budget and row["error"] <= budget)
            best = min(step["rmse"] for step in row["validation_history"])
            confirmation_text = "—" if confirmation is None else f"{confirmation:.7g}"
            lines.append(prefix + f" {row['cross_stop']} | {row['cross_sweeps']} | {best:.7g} | "
                         f"{row['validation_rmse']:.7g} | {confirmation_text} | {row['error']:.7g} | "
                         f"{row['rmax']} | {row['time']:.2f} | {row['error_evaluation_seconds']:.2f} | "
                         f"{'Yes' if passed else 'No'} | [stdout]({log}) |")
        temporary = folder / "STATUS.md.tmp"
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(folder / "STATUS.md")
    print(f"Updated {folder / 'STATUS.md'} ({len(rows)}/12 results)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", type=int, required=True)
    report(parser.parse_args().job_id)
