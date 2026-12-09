"""Write a Markdown report for the full 3D wing cross and Keys TTI benchmark."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import tempfile
from time import sleep
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "metrics"
OUTPUT = METRICS / "WING3D_FULL_STATUS.md"
GLOBAL_OUTPUT = METRICS / "WING3D_GLOBAL_STATUS.md"
DUBAI = ZoneInfo("Asia/Dubai")
CROSS_METHODS = (("cross-prrlu", "Interleaved prrLU"), ("qtt-tucker-prrlu", "QTT-Tucker prrLU"))
TTI_METHODS = (("svd_int", "TT-SVD + Keys TTI"), ("qtt-tucker", "QTT-Tucker + Keys TTI"))
TASKS_PER_REPETITION = 12
REPETITIONS = 5
TASK_COUNT = TASKS_PER_REPETITION * REPETITIONS
RESULT_COUNT = 100
SWEEP = re.compile(
    r"sweep (\d+) \| cap \d+ \| rank (\d+) \| RMSE ([0-9.eE+-]+) \| calls ([\d,]+)"
    r"(?: \| global projections \d+)?(?: \| confirm RMSE ([0-9.eE+-]+))?"
    r"(?: \| elapsed ([\d.]+) s)?")
TERMINAL_STATES = {
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "SPECIAL_EXIT", "TIMEOUT",
}


def task_ids(token):
    if token.isdecimal():
        return [int(token)]
    if not (token.startswith("[") and token.endswith("]")):
        return []
    ids = []
    for part in token[1:-1].split("%", 1)[0].split(","):
        first, _, last = part.partition("-")
        if first.isdecimal() and (not last or last.isdecimal()):
            ids.extend(range(int(first), int(last or first) + 1))
    return ids


def task_plan(task, results_dir):
    rep, slot = divmod(task, TASKS_PER_REPETITION)
    rep += 1
    if slot < len(TTI_METHODS):
        method, label = TTI_METHODS[slot]
        return label, rep, range(11, 16), results_dir / f"{method}-rep{rep}.jsonl"
    method, label = CROSS_METHODS[slot % 2]
    scale = 10 + slot // 2
    return label, rep, (scale,), results_dir / f"{method}-p{scale}-rep{rep}.jsonl"


def results_dir(job_id):
    return METRICS / "data/masks/full" / f"wing3d-{job_id}"


def result_source(task, job_id, reuse, rep, scales, result_path):
    source_task = task
    log_name = "wing3d-full"
    if reuse:
        baseline, tucker_pilot, interleaved_pilot = reuse
        if len(scales) > 1:
            job_id = baseline
            result_path = results_dir(job_id) / result_path.name
        elif rep <= 2 and scales[0] <= 12:
            scale = scales[0]
            job_id = tucker_pilot if task % 2 else interleaved_pilot
            source_task = (rep - 1) * 4 + (scale - 11) * 2 + 1
            log_name = "wing3d-global"
            result_path = (METRICS / "data/masks/pilots" / f"wing3d-global-{job_id}" /
                           f"wing-global-p{scale}-rep{rep}.jsonl")
    log = ROOT / "cluster/masks" / f"{log_name}.{job_id}_{source_task}.out"
    return job_id, source_task, log, result_path


def task_states(job_id):
    states = {}
    commands = (
        ("sacct", "-n", "-X", "-P", "-j", job_id, "--format=JobID%60,State%24,Elapsed"),
        ("squeue", "-h", "-r", "-j", job_id, "-o", "%i|%T|%M"),
    )
    warnings = []
    for command in commands:
        result = subprocess.run(command, text=True, capture_output=True)
        if result.returncode:
            if command[0] != "squeue" or "Invalid job id specified" not in result.stderr:
                warnings.append(command[0])
            continue
        for line in result.stdout.splitlines():
            fields = [value.strip() for value in line.split("|")]
            if len(fields) < 3:
                continue
            job, state, elapsed = fields[:3]
            parent, _, task = job.partition("_")
            if parent == job_id and state:
                for index in task_ids(task):
                    states[index] = (state.split()[0].rstrip("+"), elapsed)
    return states, warnings


def read_results(path):
    rows = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[row["scale"]] = row
    return rows


def link(path, label):
    if not path.is_file():
        return "—"
    relative = path.relative_to(METRICS) if path.is_relative_to(METRICS) else (
        Path("..") / path.relative_to(ROOT))
    return f"[{label}]({relative.as_posix()})"


def update_report(job_id, monitor_id, reuse=()):
    states = {}
    warnings = []
    for array in (job_id, *reuse):
        states[array], errors = task_states(array)
        warnings.extend(f"{command} for {array}" for command in errors)
    totals = Counter()
    groups = {}
    rows = []
    for task in range(TASK_COUNT):
        label, rep, scales, result_path = task_plan(task, results_dir(job_id))
        source, source_task, log, result_path = result_source(task, job_id, reuse, rep, scales, result_path)
        state, elapsed = states[source].get(source_task, ("UNKNOWN", "—"))
        results = read_results(result_path)
        if state == "UNKNOWN" and all(scale in results for scale in scales):
            state = "COMPLETED"
        totals[state] += 1
        current_log = state != "PENDING" and log.is_file()
        log_link = link(log, "log") if current_log else "—"
        progress = SWEEP.findall(log.read_text(errors="replace")) if current_log and len(scales) == 1 else []
        for scale in scales:
            result = results.get(scale)
            group = groups.setdefault((label, scale), Counter())
            group["finished"] += state in TERMINAL_STATES or bool(result)
            group["saved"] += bool(result)
            group["passes"] += bool(result and result["accuracy_met"])
            group["validation_passes"] += bool(result and result["validation_target_reached"])

            sweep = rank = latest = best = calls = confirm = build = "—"
            if progress:
                sweep, rank, value, calls, _, build_value = progress[-1]
                if build_value:
                    build = f"{float(build_value):.1f}"
                latest = f"{float(value):.4g}"
                best = f"{min(float(item[2]) for item in progress):.4g}"
                checks = [(step[0], step[4]) for step in progress if step[4]]
                if checks:
                    confirm = f"{float(checks[-1][1]):.4g} ({checks[-1][0]})"
            if result:
                rank = result["rmax"]
                latest = f"{result['validation_rmse']:.4g}"
                test = f"{result['error']:.4g} {'✓' if result['accuracy_met'] else '(above budget)'}"
                build = f"{result['time']:.1f}"
                test_time = f"{result['error_evaluation_seconds']:.1f}"
            else:
                test = test_time = "—"
            result_link = link(result_path, 'JSONL') if result else "—"
            rows.append(f"| {source}_{source_task} | {label} | {scale} | {rep} | {state} | {elapsed} | {sweep} "
                        f"| {rank} | {latest} | {best} | {confirm} | {calls} | {test} | {build} | {test_time} "
                        f"| {log_link} | {result_link} |")

    completed = sum(totals[state] for state in TERMINAL_STATES)
    saved = sum(group["saved"] for group in groups.values())
    passes = sum(group["passes"] for group in groups.values())
    updated = datetime.now(DUBAI).strftime("%Y-%m-%d %H:%M:%S %Z")
    title = "# Full 3D wing benchmark · prrLU and Keys TTI"
    if reuse:
        title = "# Full 3D wing benchmark · global-pivot prrLU and Keys TTI"
    report = [
        title, "",
        f"Updated **{updated}** · Slurm array **{job_id}** · monitor **{monitor_id}**", "",
        "Coarse scale **10**, fine scales **11–15**, five repetitions per method and scale.",
        "Cross starts at rank cap **20**, with adaptive growth of up to **2 per bond per sweep** and a "
        "maximum of **100 sweeps**. Each Keys TTI task reuses its coarse setup for all five fine scales. "
        "The full array runs up to six tasks at a time, with **five days** and **100 GB** per task.", "",
        "The absolute RMSE target is **0.01**. Validation uses **131,072** uniform samples. "
        "Independent test RMSE uses **524,288** uniform samples. "
        "Budget passes below refer to the independent test.", "",
    ]
    if reuse:
        baseline, tucker_pilot, interleaved_pilot = reuse
        report.extend([
            "Both cross layouts use 512 wing-boundary probes per sweep after initialization, followed by "
            "coordinate search and paired global pivot proposals. An independent sample of 524,288 points "
            "must reach RMSE 0.009 to confirm an early stop after validation passes.", "",
            f"The new array schedules 42 fits. The eight matching global-pivot fits at p=11 and p=12 "
            f"for repetitions 1 and 2 come from pilot arrays **{tucker_pilot}** and **{interleaved_pilot}**. "
            f"The ten Keys TTI tasks come from the [original benchmark](WING3D_FULL_STATUS.md), "
            f"array **{baseline}**. Its random-probe cross fits used the 0.01 validation stopping rule.", "",
        ])
    report.extend([
        f"**{completed}/{TASK_COUNT}** tasks ended · **{saved}/{RESULT_COUNT}** test results saved · **{passes}** test passes.", "",
        "Slurm states · " + ", ".join(f"{state}: {count}" for state, count in sorted(totals.items())), "",
    ])
    if warnings:
        report.extend(["Slurm query failed for " + ", ".join(warnings) + ".", ""])
    report.extend([
        "| Method | Fine scale | Fits ended | Results saved | Validation passes | Independent test passes |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for (label, scale), group in groups.items():
        report.append(f"| {label} | {scale} | {group['finished']}/5 | {group['saved']}/5 "
                      f"| {group['validation_passes']} | {group['passes']} |")
    report.extend([
        "", "## Per-fit progress", "",
        "For running or interrupted fits, sweep, error and build progress come from the log. "
        "Final build and test times come from the saved results.", "",
        "| Slurm task | Method | Fine scale | Rep | State | Wall elapsed | Sweep | Max rank | Latest validation RMSE "
        "| Best validation RMSE | Latest confirmation RMSE (sweep) | Fit queries | Test RMSE | Build (s) | Test eval (s) | Log | Result |",
        "|---:|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        *rows, "",
    ])
    output = GLOBAL_OUTPUT if reuse else OUTPUT
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as stream:
        stream.write("\n".join(report))
        temporary = Path(stream.name)
    temporary.replace(output)
    return completed == TASK_COUNT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id")
    parser.add_argument("--monitor-id", default="pending submission")
    parser.add_argument("--reuse", nargs=3, default=(), metavar=("BASELINE", "TUCKER_PILOT", "INTERLEAVED_PILOT"),
                        help="Monitor the global-pivot benchmark and include these source arrays")
    parser.add_argument("--watch", action="store_true", help="Refresh every ten minutes until the array ends")
    args = parser.parse_args()
    if any(not array.isdecimal() for array in (args.job_id, *args.reuse)):
        parser.error("Slurm array IDs must be numeric")
    while True:
        completed = update_report(args.job_id, args.monitor_id, args.reuse)
        if completed or not args.watch:
            return
        sleep(600)


if __name__ == "__main__":
    main()
