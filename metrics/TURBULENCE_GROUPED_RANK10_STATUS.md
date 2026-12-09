# Grouped rank-10 turbulence jobs

Slurm last checked **November 30, 2026 at 4:07 p.m. Dubai time**.

The grouped rank-10 spectrum and flatness array is pending during maintenance. The uncapped rank and divergence sweeps in the historical table below were canceled when the comparison moved to a matched final rounding tolerance.

## Experiment

Each QTT-I octave starts from a random rank-10 MPS with one size-8 mode per level. The MPS is split into binary QTT cores and interpolated with the periodic cubic B-spline. Final velocity rounding uses tolerance `1e-8`. The completed QTT-T ensemble supplies the reference curves.

- Spectrum and longitudinal flatness use 20 seeds on the `1024³` grid at `M=10`.
- Rank, compression, and native-grid divergence use 20 seeds at each `M=5–12`.
- The divergence inset uses 65,536 paired points per seed and a cell-local cubic derivative with 16 nodes per finest spline cell. It compares the velocity immediately before and after final rounding.

## Interim paper flatness

Twenty \(M=10\) grouped rank-10 QTT-I realizations are complete on the workspace node. Each uses 65,536 sampled longitudinal increments per separation. Mean one-cell flatness is **4.74 ± 0.49** across seeds, compared with **4.73 ± 0.39** in the archive. [Per-seed data and summary](data/turbulence/fig6_rounding/M10_local_grouped_rank10/).

The paper now uses these results in panel (b). Its spectrum uses the completed direct binary rank-10 run, and the rank, storage, and divergence sweeps use the completed capped run.

## Local capped-rank comparison for panel (c)

A separate local rerun uses 20 seeds, 20–39, at every scale from M=5 to M=12. QTT-I starts from grouped rank-10 random octaves and caps the quantized coarse ranks at 5 without variance rescaling. The measured ranks and storage are those of the final rounded velocities.

The paper uses the earlier completed 20-seed capped data while the local runs finish. The notebook selects the fresh 20-seed summary when the local runner writes it, then the runner rebuilds Fig. 6 and the paper. [Local capped-rank results and preview](data/turbulence/fig6_rounding/capped_rank5_local/).

## Simulations

All arrays run on `sim` with eight CPUs per task.

| Slurm ID | Diagnostic | Cascade scales | Memory per task | QTT-I files saved |
|---|---|---|---:|---:|
| `3577497` | Spectrum and flatness | 10 | 72 GiB | 0/20 |
| `3577503` | Native-grid rank, compression, and divergence | 5–10 | 48 GiB | 0/120 |
| `3577502` | Native-grid rank, compression, and divergence | 11–12 | 96 GiB | 0/40 |
| `3577506` | Cell-local divergence | 5–10 | 48 GiB | 0/120 |
| `3577505` | Cell-local divergence | 11–12 | 96 GiB | 0/40 |

Array tasks are ordered by decreasing `M`, with 20 consecutive seeds numbered 0–19 at each scale.

## Dependent jobs

| Slurm ID | Task | Starts after successful completion of |
|---|---|---|
| `3577498` | Collect the \(M=10\) results and render the spectrum and flatness preview | `3577497` |
| `3577504` | Collect the native-grid sweep | `3577503`, `3577502` |
| `3577507` | Collect the cell-local divergence sweep | `3577506`, `3577505` |
| `3577508` | Render Fig. 6 with grouped rank 10 throughout QTT-I | `3577497`, `3577504`, `3577507` |

## Files

- [Results directory](data/turbulence/fig6_rounding/archive_grouped_rank10/)
- [Slurm logs](data/turbulence/fig6_rounding/logs/archive_grouped_rank10/)
- [Plotting notebook](plotting.ipynb)
- [Current paper figure](../paper/figures/synthetic_results.pdf), which uses the interim data. The grouped rank-10 render will write a separate `synthetic_results.pdf` in the results directory.

The two sweep collectors write `*_per_seed_by_M.csv` and `*_summary_by_M.csv` under `sampled_ensemble/`. Before using the new figure in the paper, check for 20 valid QTT-I files per scale and verify that the sweep summaries include every \(M=5,\ldots,12\).

## Matched final rounding for Fig. 6(c) and the divergence inset

The comparison uses \(10^{-8}\) for the last velocity round in both formats. QTT-T uses \(10^{-12}\) for earlier velocity rounds and \(10^{-10}\) for its initial coarse tree rounding. Complete capped QTT-I data supply the \(10^{-8}\) reference. The two QTT-T arrays are held in `sim` while the local prototype tests a single velocity round after summing all octaves.

| Slurm ID | Task |
|---|---|
| `3577514` | QTT-T native-grid rank and storage sweep at M=5–12 |
| `3577516` | QTT-T cell-local divergence sweep at M=5–12 |
| `3577515`, `3577517` | Collect native-grid and cell-local statistics |
| `3577518` | Render the matched-tolerance comparison after both collectors succeed |

[Results and local M=10 prototype](data/turbulence/fig6_rounding/matched_final_1e8/)

## Local QTT-T prototype with one velocity round

The cascade sums the octave curls without intermediate velocity rounding, then rounds the three components independently at \(10^{-8}\). Coarse tree preparation and the labeled B-spline interpolation use their existing tolerances. The prototype uses seed 0 for each \(M=5,\ldots,12\). Relative divergence is measured at 16,384 paired uniform grid points for \(M=5,\ldots,10\) and 4,096 for \(M=11,12\), with four-point derivatives within the finest spline cells on a \(2^{M+3}\)-per-axis grid. [Prototype outputs](data/turbulence/fig6_rounding/final_round_only_local/)

All eight local cases completed with `--final-round-only --final-eps 1e-8`. Through \(M=11\), the post-round relative divergence stayed at or below \(2.11\times10^{-13}\). At \(M=12\), it increased from \(9.65\times10^{-14}\) to \(2.00\times10^{-9}\). The earlier-rounding cluster arrays remain held.

## Mean absolute divergence with exact B-spline interpolation

Both encodings use the labeled B-spline without tolerance-based interpolation truncation. The velocity components are rounded independently at \(10^{-8}\) after summing the octave curls. The divergence diagnostic uses a four-node derivative within each finest spline cell and reports \(N^{-3}\sum_{i,j,k}|\nabla\cdot\mathbf u_{ijk}|\) on the \(N=2^{M+3}\) grid. The dense runs at \(M=5,6\) visit all grid points. Array `3577872` on `sim` uses one million paired uniform samples for each encoding and \(M=7,\ldots,12\). Each case uses realization seed 0. [Results and launch script](data/turbulence/fig6_rounding/absolute_no_interp_truncation/)

Both encodings completed through \(M=11\). QTT-T also completed \(M=12\), with mean absolute divergence \(7.48\times10^{-12}\) before rounding and \(5.33\times10^{-7}\) after. The remaining QTT-I \(M=12\) task `3577872_10` was canceled at the user's request during its post-round measurement. [Plot](data/turbulence/fig6_rounding/absolute_no_interp_truncation/mean_absolute_divergence.png) · [Completed values](data/turbulence/fig6_rounding/absolute_no_interp_truncation/mean_absolute_divergence.csv)

The revised measurement applies the four-point stencil to the low-bit factors before contracting the coarse cores or unfolding the field. This avoids subtracting fully contracted nearby values. For QTT-T at \(M=5,7,9,11\), the pre-round mean absolute divergence divided by the sum of the three mean absolute diagonal derivatives is \(1.67\times10^{-16}\) to \(2.67\times10^{-16}\). On those same seed-0 fields the \(10^{-8}\) and \(10^{-12}\) final QTT-T rounds produced identical cores. At \(M=9\), the measured relative velocity change at \(10^{-8}\) was \(2.07\times10^{-14}\) for QTT-T and \(4.26\times10^{-9}\) for QTT-I. [Diagnostic results](data/turbulence/fig6_rounding/tucker_roundoff_diagnostic/)

## Matched-tolerance ensembles through M=12

Each array covers both encodings and seeds 0–19 at every \(M=5,\ldots,12\). The velocity gets one final round after the octave sum. B-spline interpolation uses the analytic cores without truncation, and QTT-I uses coarse rank cap 5 without variance rescaling. Rank and storage use the native \(2^M\)-per-axis grid. The mean absolute divergence uses full grids at \(M=5,6\) and one million paired uniform samples per realization at \(M=7,\ldots,12\). The plots show ensemble means and one standard deviation across realizations.

| Final tolerance | Native rank and storage | Mean absolute divergence | Collection and plot |
|---|---|---|---|
| \(10^{-8}\) | `3577890` | `3577891` | `3577892` |
| \(10^{-6}\) | `3577893` | `3577894` | `3577895` |

[Results by tolerance](data/turbulence/fig6_rounding/absolute_matched_ensemble/)

The 20 QTT-I spectrum records and 20 QTT-I flatness records used by the paper already use \(10^{-8}\) final rounding. The current QTT-T spectrum and flatness came from the same 20 records at \(10^{-12}\). Array `3579049` on `sim` regenerates both QTT-T statistics at \(M=10\) for seeds 0–19 with one \(10^{-8}\) final velocity round and untruncated B-spline interpolation. The next notebook render will select the matched QTT-T results once all 20 files are present and validated. [Matched QTT-T output](data/turbulence/fig6_rounding/absolute_matched_ensemble/1e-8/spectrum_flatness/)

The compression inset uses the final bond profiles at fixed \(M=10\), with the median and interquartile range over 20 realizations and all three velocity components. The QTT-T spatial branches occupy consecutive blocks of 10 sites ordered from the root to the leaf. [Per-realization bond profiles](data/turbulence/fig6_rounding/absolute_matched_ensemble/1e-8/rank_profiles/ranks/M10/)

## Live check

```bash
jobs=3577890,3577891,3577892,3577893,3577894,3577895
squeue -j "$jobs" -o '%.20i %.33j %.10T %.12M %R'
sacct -j "$jobs" --allocations --parsable2 -o JobID,State,Elapsed,ExitCode
```

## Requested M=11 QTT-T replacement sample

At 1e-8 final rounding, seeds 13 and 14 are replaced by 20 and 21 in a separately labeled divergence sample, at the user’s request after inspecting the results. Original files remain intact. Replacement array `3579204`; plot through M=11 `3579206`; full-sweep replacement plot `3579207`. [Selection and provenance](data/turbulence/fig6_rounding/absolute_matched_ensemble/1e-8/M11_SEED_REPLACEMENT.md).
