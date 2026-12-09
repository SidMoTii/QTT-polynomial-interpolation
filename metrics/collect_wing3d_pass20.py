"""Collect and top up the Fig. 5 benchmark after each Slurm wave."""
import argparse
from collections import defaultdict
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
from zoneinfo import ZoneInfo

from monitor_wing3d_simulation import ROOT, result_source, results_dir, task_plan

TARGET = 20
BUDGET = 0.01
SCALES = range(11, 16)
CROSS = "qtt-tucker-prrlu"
TTI = ("svd_int", "qtt-tucker")
HISTORICAL = ("3569746", ("3569566", "3569666", "3569677"))
MAX_REP = 83  # The largest full repetition within Slurm's MaxArraySize=1001.
PROTOCOL = {
    "p_coarse": 10, "budget": BUDGET, "cross_budget": BUDGET,
    "initial_rank": 20, "rank_step": 2, "max_sweeps": 100, "adaptive_rank": True,
    "validation_size": 131072, "samples": 524288, "batch_size": 2048, "seed": 0,
    "coarse_eps": 1e-12, "interpolation_eps": 1e-14, "tucker_bit_order": "lsb",
    "tucker_wing_seeds": 256,
}


def write_atomic(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content)
    os.replace(temporary, path)


def write_json(path, payload):
    write_atomic(path, json.dumps(payload, allow_nan=False, indent=2) + "\n")


def historical_files():
    job, reuse = HISTORICAL
    for task in range(60):
        if task % 12 not in (0, 1, 3, 5, 7, 9, 11):
            continue
        _, rep, scales, path = task_plan(task, results_dir(job))
        source, _, _, path = result_source(task, job, reuse, rep, scales, path)
        yield source, path


def collect(state):
    sources = list(historical_files())
    for wave in state["waves"]:
        for array in wave["arrays"].values():
            sources.extend((array, path) for path in sorted(results_dir(array).glob("*.jsonl")))

    rows = {}
    diagnostics = []
    for array, path in sources:
        if not path.is_file():
            continue
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            try:
                row = json.loads(line)
                method, scale, rep = (row[field] for field in ("method", "scale", "rep"))
                if method not in (CROSS, *TTI) or scale not in SCALES:
                    raise ValueError("unexpected method or scale")
                config = row["config"]
                if not isinstance(config, dict) or any(config.get(key) != val for key, val in PROTOCOL.items()):
                    raise ValueError("benchmark configuration mismatch")
                cross_ok = (config.get("tucker_boundary_probes") == 512
                            and config.get("confirmation_size") == 524288
                            and config.get("confirmation_budget") == 0.009)
                if (row["error_metric"] != "uniform_sampled_rmse"
                        or row["error_points"] != 524288
                        or row["accuracy_budget"] != BUDGET
                        or not (cross_ok if method == CROSS else row.get("tti_kernel") == "keys")):
                    raise ValueError("benchmark configuration mismatch")
                if not math.isfinite(row["error"]) or row["error"] < 0:
                    raise ValueError("invalid held-out RMSE")
                key = (method, scale, rep)
                if key in rows:
                    raise ValueError("duplicate repetition")
            except (ValueError, TypeError, KeyError) as exc:
                diagnostics.append(f"{path.relative_to(ROOT)}:{number}: {exc}")
                continue
            rows[key] = dict(row, source_array=array, source_file=str(path.relative_to(ROOT)))

    attempts = sorted(rows.values(), key=lambda row: (row["method"], row["scale"], row["rep"]))
    groups = defaultdict(list)
    for row in attempts:
        groups[row["method"], row["scale"]].append(row)
    counts = {}
    selected = []
    for method in (CROSS, *TTI):
        counts[method] = {}
        for scale in SCALES:
            group = groups[method, scale]
            passing = [row for row in group if row["error"] <= BUDGET]
            selected.extend(passing[:TARGET])
            counts[method][str(scale)] = {
                "recorded": len(group), "passing": len(passing),
                "needed": max(0, TARGET - len(passing)),
            }
    return attempts, selected, counts, diagnostics


def retry_plan(counts, last_rep):
    cross = []
    tti = []
    for offset, scale in enumerate(SCALES):
        need = counts[CROSS][str(scale)]["needed"]
        cross.extend(12 * rep_index + 3 + 2 * offset
                     for rep_index in range(last_rep, min(last_rep + need, MAX_REP)))
    for slot, method in enumerate(TTI):
        # One Keys TTI task evaluates all five scales while reusing its coarse setup.
        need = max(group["needed"] for group in counts[method].values())
        tti.extend(12 * rep_index + slot
                   for rep_index in range(last_rep, min(last_rep + need, MAX_REP)))
    return {"cross": sorted(cross), "tti": sorted(tti)}


def scheduler(command):
    return subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def submit(options):
    output = scheduler(["sbatch", "--parsable", *options])
    job = output.split(";", 1)[0]
    if not job.isdecimal():
        raise ValueError(f"Unexpected Slurm submission result {output!r}")
    return job


def controller_options(args, campaign, wave, arrays):
    command = [
        "python3", "metrics/collect_wing3d_pass20.py", "--campaign", str(campaign),
        "--cross-array", args.cross_array, "--tti-array", args.tti_array,
        "--last-rep", str(args.last_rep), "--wave", str(wave),
    ]
    return [
        "--partition=sim", "--job-name=wing3d-pass20-collect", "--cpus-per-task=1",
        "--mem=2G", "--time=00:20:00", f"--chdir={ROOT}",
        f"--output={campaign}/collect.%j.out", f"--error={campaign}/collect.%j.err",
        "--dependency=afterany:" + ":".join(arrays.values()), "--wrap=" + shlex.join(command),
    ]


def run(args, campaign):
    state_path = campaign / "campaign.json"
    initial = {
        "last_rep": args.last_rep,
        "waves": [{"arrays": {"cross": args.cross_array, "tti": args.tti_array}}],
    }
    state = json.loads(state_path.read_text()) if state_path.is_file() else initial
    if state["waves"][0]["arrays"] != initial["waves"][0]["arrays"]:
        raise ValueError("Initial arrays differ from the campaign record")
    if args.wave is not None and args.wave != len(state["waves"]) - 1:
        print(f"Campaign already moved past wave {args.wave}")
        return 0

    attempts, selected, counts, diagnostics = collect(state)
    latest = state["waves"][-1]["arrays"]
    plan = retry_plan(counts, state["last_rep"])
    report = {
        "updated": datetime.now(ZoneInfo("Asia/Dubai")).isoformat(),
        "target": TARGET, "held_out_rmse": BUDGET, "counts": counts,
        "last_wave_arrays": latest, "last_repetition": state["last_rep"],
        "diagnostics": diagnostics,
    }

    def publish(status):
        report["status"] = status
        if not args.dry_run:
            write_json(state_path, state)
            for name, rows in (("attempted_results.jsonl", attempts), ("passing_results.jsonl", selected)):
                write_atomic(campaign / name, "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
            write_json(campaign / "status.json", report)
        print(json.dumps(report, allow_nan=False, indent=2))

    if all(not group["needed"] for by_scale in counts.values() for group in by_scale.values()):
        publish("complete")
        return 0
    if args.dry_run:
        report["candidate_retry_tasks"] = plan
        publish("dry_run")
        return 0

    try:
        active = scheduler(["squeue", "-h", "-j", ",".join(latest.values()), "-o", "%i"])
        if active:
            publish("waiting_for_arrays")
            return 0
        if diagnostics:
            publish("invalid_results")
            return 1
        if not any(row["source_array"] in latest.values() for row in attempts):
            publish("no_usable_results_in_last_wave")
            return 1
        if not any(plan.values()):
            publish("repetition_limit_reached")
            return 1

        arrays = {}
        for role, tasks in plan.items():
            if not tasks:
                continue
            limit = 6 if role == "cross" else 4
            script_args = ["cluster/masks/wing3d_full.sh"]
            if role == "cross":
                script_args.append("global-pivots")
            task_list = ",".join(map(str, tasks))
            try:
                arrays[role] = submit([
                    f"--job-name=wing3d-pass20-{role}",
                    f"--array={task_list}%{limit}", *script_args,
                ])
            except (subprocess.CalledProcessError, ValueError) as exc:
                report.setdefault("submission_errors", []).append(str(getattr(exc, "stderr", "") or exc))
            else:
                if len(arrays) == 1:
                    state["waves"].append({"arrays": arrays})
                state["last_rep"] = max(state["last_rep"], 1 + max(tasks) // 12)
                write_json(state_path, state)
        if not arrays:
            publish("retry_submission_failed")
            return 1
        wave = len(state["waves"]) - 1
        report["next_arrays"] = arrays
        report["next_controller"] = submit(controller_options(args, campaign, wave, arrays))
        state["waves"][-1]["controller"] = report["next_controller"]
        publish("retry_queued")
        return 0
    except (subprocess.CalledProcessError, ValueError) as exc:
        report["error"] = str(getattr(exc, "stderr", "") or exc)
        publish("scheduler_error")
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--cross-array", required=True)
    parser.add_argument("--tti-array", required=True)
    parser.add_argument("--last-rep", required=True, type=int)
    parser.add_argument("--dry-run", action="store_true", help="Show coverage without writing or submitting")
    parser.add_argument("--wave", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (not args.cross_array.isdecimal() or not args.tti_array.isdecimal()
            or args.cross_array == args.tti_array or not 5 <= args.last_rep <= MAX_REP):
        parser.error("Supply two distinct numeric array IDs and a valid last repetition")
    campaign = (ROOT / args.campaign).resolve()
    if args.dry_run:
        return run(args, campaign)
    campaign.mkdir(parents=True, exist_ok=True)
    with (campaign / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return run(args, campaign)


if __name__ == "__main__":
    raise SystemExit(main())
