"""Update the paired 3D wing global-pivot pilot report from Slurm logs and results."""

import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo


METRICS = Path(__file__).resolve().parent
SWEEP = re.compile(
    r"^(?:QTT-Tucker|Morton prrLU) sweep (\d+) \| cap \d+ \| rank (\d+) \| RMSE (\S+) \| calls ([\d,]+)"
    r"(?: \| global projections \d+)?(?: \| confirm RMSE (\S+))?"
    r"(?: \| elapsed ([\d.]+) s)?$", re.MULTILINE)


def display(num, spec=".6g"):
    return "—" if num is None else format(num, spec)


def read_trial(job, task, rep, scale, strategy, results):
    log = f"../../../../../cluster/masks/wing3d-global.{job}_{task}.out"
    path = results / f"{strategy}-p{scale}-rep{rep}.jsonl"
    logged = {}
    stdout = results / log
    if stdout.is_file():
        for match in SWEEP.finditer(stdout.read_text()):
            sweep, rank, rmse, queries, confirm, elapsed = match.groups()
            logged[int(sweep)] = (int(rank), float(rmse), int(queries.replace(",", "")),
                                  None if confirm is None else float(confirm),
                                  None if elapsed is None else float(elapsed))
    if not path.is_file():
        return logged, None, log
    with path.open() as result:
        for line in result:
            if line.endswith("\n"):
                return logged, json.loads(line), log
    return logged, None, log


def write_report(job, results, layout):
    now = datetime.now(ZoneInfo("Asia/Dubai")).strftime("%Y-%m-%d %H:%M:%S %Z")
    name = {"tucker": "QTT-Tucker", "interleaved": "interleaved QTT"}[layout]
    lines = [
        f"# 3D wing {name} prrLU global-pivot pilot",
        "",
        f"Slurm array **{job}** · Updated **{now}**",
        "",
        "The pilot pairs two seeds at each of p=11 and p=12. Each pair uses the same uniform training",
        "draws, validation and test coordinates. Both arms start with rank cap 20 and allow up to two",
        "additional pivots per bond per sweep, for up to 100 sweeps. Wing-global adds 512 training probes",
        "per sweep after initialization, refines high-residual candidates by testing one-bit changes, and",
        "proposes their paired projections to the local LU sweeps.",
        "",
        "The 131,072-point validation sample triggers a confirmation check at RMSE ≤ 0.01. A fit may stop",
        "when the separate 524,288-point confirmation sample reaches RMSE ≤ 0.009. Confirmation checks",
        "are spaced by at least five sweeps, with a check on the last sweep if validation qualifies.",
        "The final independent 524,288-point test uses the 0.01 budget. Build time includes validation",
        "and confirmation evaluation. Final test time is reported separately.",
        "The report refreshes when a task exits. The linked Slurm logs show each completed sweep.",
        "",
        "| p | Rep | Strategy | Sweep | Max rank | Validation RMSE | Best validation RMSE | Latest confirmation RMSE (sweep) | Test RMSE | Test RMSE SE | Test max absolute error | Test passes | Build elapsed (s) | Test (s) | Fit queries | Stop | Output |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---|---|",
    ]
    comparisons = []
    counts = {"random": [0, 0], "wing-global": [0, 0]}
    for rep in (1, 2):
        for scale in (11, 12):
            pair = []
            for arm, strategy in enumerate(counts):
                task = (rep - 1) * 4 + (scale - 11) * 2 + arm
                logged, row, log = read_trial(job, task, rep, scale, strategy, results)
                sweep = max(logged, default=None)
                rank, rmse, queries, _, elapsed = logged.get(sweep, (None,) * 5)
                best = min((step[1] for step in logged.values()), default=None)
                checks = {s: step[3] for s, step in logged.items() if step[3] is not None}
                outputs = f"[log]({log})" if (results / log).is_file() else "—"
                err = log.removesuffix(".out") + ".err"
                if (results / err).is_file() and (results / err).stat().st_size:
                    outputs += f" · [stderr]({err})"
                if row is not None:
                    counts[strategy][0] += row["accuracy_met"]
                    counts[strategy][1] += 1
                    sweep, rank = row["cross_sweeps"], row["rmax"]
                    rmse, queries = row["validation_rmse"], row["fit_queries"]
                    checks = {step["sweep"]: step["confirmation_rmse"] for step in row["validation_history"]
                              if "confirmation_rmse" in step}
                    best = min(step["rmse"] for step in row["validation_history"])
                    elapsed = row["time"]
                    outputs += f" · [JSONL]({strategy}-p{scale}-rep{rep}.jsonl)"
                confirmed_at = max(checks, default=None)
                confirmation = "—" if confirmed_at is None else f"{display(checks[confirmed_at])} ({confirmed_at})"
                row_metrics = row or {}
                test = ("yes" if row["accuracy_met"] else "no") if row else "—"
                lines.append(
                    f"| {scale} | {rep} | {strategy} | {display(sweep)} | {display(rank)} | "
                    f"{display(rmse)} | {display(best)} | {confirmation} | "
                    f"{display(row_metrics.get('error'))} | {display(row_metrics.get('serror'), '.3g')} | "
                    f"{display(row_metrics.get('linf_error'))} | {test} | {display(elapsed, '.1f')} | "
                    f"{display(row_metrics.get('error_evaluation_seconds'), '.1f')} | "
                    f"{display(queries, ',d')} | {row_metrics.get('cross_stop', '—')} | {outputs} |"
                )
                pair.append((logged, row))
            (random_log, random), (global_log, targeted) = pair
            shared = max(random_log.keys() & global_log.keys(), default=None)
            validation_change = shared_time_change = None
            if shared is not None:
                validation_change = global_log[shared][1] - random_log[shared][1]
                baseline_elapsed, targeted_elapsed = random_log[shared][4], global_log[shared][4]
                if baseline_elapsed is not None and targeted_elapsed is not None:
                    shared_time_change = targeted_elapsed - baseline_elapsed
            test_change = targeted["error"] - random["error"] if random and targeted else None
            time_change = targeted["time"] - random["time"] if random and targeted else None
            comparisons.append(f"| {scale} | {rep} | {display(shared)} | "
                               f"{display(validation_change, '+.6g')} | {display(shared_time_change, '+.1f')} | "
                               f"{display(test_change, '+.6g')} | "
                               f"{display(time_change, '+.1f')} |")
    lines.extend([
        "",
        "Independent test passes among finished fits · " + " · ".join(
            f"{strategy} **{passed}/{finished}**" for strategy, (passed, finished) in counts.items()),
        "",
        "## Paired differences (wing-global minus random)",
        "",
        "| p | Rep | Latest shared sweep | Validation RMSE difference at shared sweep | Time difference at shared sweep (s) | Final test RMSE difference | Final build time difference (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        *comparisons,
    ])
    temporary = results / "STATUS.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(results / "STATUS.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=int, help="Slurm array ID")
    parser.add_argument("--layout", choices=("tucker", "interleaved"), default="tucker")
    args = parser.parse_args()
    results = METRICS / "data" / "masks" / "pilots" / f"wing3d-global-{args.job}"
    results.mkdir(parents=True, exist_ok=True)
    with (results / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write_report(args.job, results, args.layout)
