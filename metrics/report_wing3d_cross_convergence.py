"""Track random-start interleaved prrLU at RMSE 0.01 for up to 100 sweeps."""

import argparse
import csv
from datetime import datetime
import fcntl
import json
from pathlib import Path
from statistics import mean, stdev
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
TARGET = 0.01
BASELINE_JOB = 3572394


def sources(job):
    pilots = ROOT / "metrics/data/masks/pilots"
    folder = pilots / f"wing3d-random-convergence-{job}"
    for scale in range(11, 16):
        for rep in range(1, 11):
            reused = scale <= 12 and rep <= 3
            if reused:
                path = pilots / f"wing3d-random-threshold-{BASELINE_JOB}/budget-5e2-p{scale}-rep{rep}.jsonl"
                task = (scale - 11) * 6 + (rep - 1) * 2
                log = f"wing3d-random-threshold.{BASELINE_JOB}_{task}.out"
            else:
                path = folder / f"p{scale}-rep{rep}.jsonl"
                task = ((scale - 11) * 7 + rep - 4 if scale <= 12 else
                        14 + (scale - 13) * 10 + rep - 1)
                log = f"wing3d-random-convergence.{job}_{task}.out"
            row = None
            if path.is_file():
                row = json.loads(path.read_text().splitlines()[-1])
                config = row["config"]
                assert (config["seed"] == 20261125 and config["initial_rank"] == 20
                        and config["rank_step"] == 2 and config.get("adaptive_rank")
                        and config["max_sweeps"] == 100 and config["tucker_wing_seeds"] == 0
                        and config.get("morton_boundary_probes", 0) == 0
                        and config["validation_size"] == 131072 and config["samples"] == 524288
                        and config["confirmation_size"] == 524288
                        and row["scale"] == scale and row["rep"] == rep)
                if reused:
                    assert config["cross_budget"] == 0.05 and config["confirmation_budget"] == 0.05
                    assert row["cross_stop"] == "max_sweeps" and row["cross_sweeps"] == 100
                    assert min(step["rmse"] for step in row["validation_history"]) > 0.05
                    assert all("confirmation_rmse" not in step for step in row["validation_history"])
                else:
                    assert config["cross_budget"] == TARGET and config["confirmation_budget"] == TARGET
            yield scale, rep, reused, path, log, row


def passed(row):
    return (row["cross_stop"] == "budget" and row["validation_rmse"] <= TARGET
            and row.get("confirmation_rmse") is not None and row["confirmation_rmse"] <= TARGET
            and row["error"] <= TARGET)


def mean_sd(values):
    return f"{mean(values):.6g} ± {stdev(values):.4g}" if len(values) > 1 else f"{mean(values):.6g} ± —"


def plot(records, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}",
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm", "lines.linewidth": 2.2,
        "axes.labelsize": 18, "axes.titlesize": 18,
        "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 11,
    })
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.25, top=0.88, wspace=0.23)
    for scale, color in zip(range(11, 16), plt.get_cmap("tab10").colors):
        selected = [row for p, _, _, _, _, row in records if p == scale and row is not None]
        if not selected:
            continue
        errors = []
        for row in selected:
            trajectory = [step["rmse"] for step in row["validation_history"]]
            # After successful early stopping the returned model remains unchanged.
            errors.append(trajectory + [trajectory[-1]] * (100 - len(trajectory)))
        values = np.asarray(errors)
        for axis, traces in zip(axes, (values, np.minimum.accumulate(values, axis=1))):
            sweeps = np.arange(1, 101)
            axis.plot(sweeps, traces.mean(axis=0), color=color,
                      label=rf"$p={scale}$ ($n={len(selected)}/10$)")
            axis.fill_between(sweeps, traces.min(axis=0), traces.max(axis=0),
                              color=color, alpha=0.12, linewidth=0)
    for axis, title in zip(axes, (r"$\mathbf{a.}$ Validation error", r"$\mathbf{b.}$ Best validation error so far")):
        axis.axhline(TARGET, color="black", linestyle="--", linewidth=1.5, label=r"RMSE target $10^{-2}$")
        axis.set(xlabel="Sweep", ylabel="RMSE", xlim=(1, 100), yscale="log")
        axis.set_ylim(bottom=TARGET / 2)
        axis.set_title(title)
        axis.tick_params(direction="in")
        for spine in axis.spines.values():
            spine.set_linewidth(1.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=3, frameon=False)
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        final = output / f"interleaved_convergence.{extension}"
        temporary = output / f"interleaved_convergence.tmp.{extension}"
        fig.savefig(temporary, dpi=180, facecolor="white")
        temporary.replace(final)
    plt.close(fig)


def report(job, render=True):
    folder = ROOT / "metrics/data/masks/pilots" / f"wing3d-random-convergence-{job}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = list(sources(job))
        saved = sum(row is not None for _, _, _, _, _, row in records)
        new_saved = sum(row is not None and not reused for _, _, reused, _, _, row in records)
        now = datetime.now(ZoneInfo("Asia/Dubai")).strftime("%Y-%m-%d %H:%M:%S %Z")
        lines = [
            "# Interleaved prrLU convergence study: target RMSE 0.01, limit 100 sweeps", "",
            f"Slurm array **{job}** · Updated **{now}** · **{new_saved}/44** new results, **{saved}/50** total results.", "",
            "Ten random starts per p=11–15; seed base 20261125. Initial rank cap 20, adaptive "
            "enrichment of up to 2 pivots per bond per sweep, local LU tolerance 1e-12. Original "
            "unsmoothed wing, without wing-specific starting probes or boundary/global pivots. "
            "The five-day scheduler allowance is separate from the 100-sweep iteration limit.", "",
            "Stopping requires validation RMSE ≤0.01 on 131,072 points and independent confirmation "
            "RMSE ≤0.01 on 524,288 points. Independent final testing uses 524,288 further points. "
            "A pass additionally requires test RMSE ≤0.01. No best snapshot replaces a failed final model.", "",
            f"Six trajectories (p=11,12, starts 1–3) reuse completed array **{BASELINE_JOB}**, "
            "whose original stopping budget was 0.05. Every one used 100 sweeps, never reached "
            "validation RMSE 0.05 and never evaluated stopping confirmation. In this solver the "
            "budget only controls stopping/confirmation, so their training paths and independent "
            "final errors are also applicable at 0.01. Original files and configurations are preserved; "
            "the source budget is shown below. The remaining 44 runs explicitly use budget 0.01.", "",
            "Report the outcome as failure to meet the stopping checks within 100 sweeps where observed. "
            "This is evidence about this configuration and iteration budget, not proof that the method "
            "can never converge. Summary statistics include every saved run. Missing rows may be "
            "pending, running, cancelled or failed at scheduler level; inspect their logs.", "",
            "| p | Saved | Validation ever ≤0.01 | Budget stops | All checks passed | Lowest validation RMSE observed | Final test RMSE mean ± SD | Build mean ± SD (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for scale in range(11, 16):
            selected = [row for p, _, _, _, _, row in records if p == scale and row is not None]
            if not selected:
                lines.append(f"| {scale} | 0/10 | — | — | — | — | — | — |")
                continue
            best = [min(step["rmse"] for step in row["validation_history"]) for row in selected]
            lines.append(f"| {scale} | {len(selected)}/10 | {sum(error <= TARGET for error in best)} | "
                         f"{sum(row['cross_stop'] == 'budget' for row in selected)} | {sum(map(passed, selected))} | "
                         f"{min(best):.7g} | {mean_sd([row['error'] for row in selected])} | "
                         f"{mean_sd([row['time'] for row in selected])} |")
        figure_dir = ROOT / "metrics/plots/wing/3d/convergence_1e2" / str(job)
        if render:
            try:
                plot(records, figure_dir)
            except Exception as error:
                # Numerical reports must survive missing TeX/font installations on compute nodes.
                lines.extend(["", f"Figure refresh failed: {type(error).__name__}: {error}",
                              "Numerical tables and CSV are updated independently; render on the login node."])
                print(f"Figure refresh failed; preserving numerical report: {error}", flush=True)
        if (figure_dir / "interleaved_convergence.png").exists():
            relative = f"../../../../plots/wing/3d/convergence_1e2/{job}/interleaved_convergence"
            lines.extend([
                "", f"![QTT-C convergence trajectories]({relative}.png)", "",
                "QTT-C, direct interleaved prrLU with random pivots. Lines are means and shaded "
                "regions span the minimum to maximum across saved runs. Panel b computes each "
                "run's best error so far before aggregating. Counts in the legend show completion. "
                "Errors from a successfully stopped model are held constant after stopping. "
                "The figure uses validation errors; final independent errors are in the tables.", "",
                f"[PDF figure]({relative}.pdf) · [Sweep history CSV](validation_history.csv)",
            ])
        lines.extend([
            "", "| p | Seed | Source budget | Stop | Sweeps | Best validation RMSE | Best sweep | Final validation RMSE | Confirmation RMSE | Final test RMSE | Final rank | Build (s) | Test (s) | Pass | Log |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ])
        for scale, rep, reused, path, log, row in records:
            link = f"[stdout](../../../../../cluster/masks/{log})"
            prefix = f"| {scale} | {rep} | {0.05 if reused else TARGET:g} |"
            if row is None:
                lines.append(prefix + " No result yet | " + " | ".join(["—"] * 10) + f" | {link} |")
                continue
            best = min(row["validation_history"], key=lambda step: step["rmse"])
            confirmation = row.get("confirmation_rmse")
            confirmation_text = "—" if confirmation is None else f"{confirmation:.7g}"
            lines.append(prefix + f" {row['cross_stop']} | {row['cross_sweeps']} | {best['rmse']:.7g} | "
                         f"{best['sweep']} | {row['validation_rmse']:.7g} | {confirmation_text} | "
                         f"{row['error']:.7g} | {row['rmax']} | {row['time']:.2f} | "
                         f"{row['error_evaluation_seconds']:.2f} | {'Yes' if passed(row) else 'No'} | {link} |")
        csv_temporary = folder / "validation_history.csv.tmp"
        with csv_temporary.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["p", "rep", "source_budget", "source", "sweep", "validation_rmse",
                             "best_validation_rmse_so_far", "rank", "fit_queries", "elapsed_seconds"])
            for scale, rep, reused, path, _, row in records:
                if row is None:
                    continue
                best_so_far = float("inf")
                for step in row["validation_history"]:
                    best_so_far = min(best_so_far, step["rmse"])
                    writer.writerow([scale, rep, row["config"]["cross_budget"], str(path.relative_to(ROOT)),
                                     step["sweep"], step["rmse"], best_so_far, step["max_rank"],
                                     step["unique_fit_queries"], step["elapsed_seconds"]])
        csv_temporary.replace(folder / "validation_history.csv")
        temporary = folder / "STATUS.md.tmp"
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(folder / "STATUS.md")
    print(f"Updated {folder / 'STATUS.md'} ({saved}/50 results)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    report(args.job_id, render=not args.no_plot)
