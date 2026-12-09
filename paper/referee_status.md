# Referee response status

1 December 2026. Status reflects the current manuscript, supplement, and benchmark results. [Manuscript](TTI_PRX_Rev.tex) · [Supplement](TTI_suplementary.tex)

## Addressed

| Referee | Comment | Resolution and evidence |
| --- | --- | --- |
| 1 | Motivate upsampling in an accessible abstract | The abstract opens with applications and the cost of explicitly constructing fine grids before introducing the method. |
| 1 | Organize interpolation and quasi-interpolation more clearly | The Introduction and Sec. II distinguish the two methods, and Appendix B and Supplemental Material Note II organize their reconstruction formulas and kernels. |
| 2 | Derive the reduced quantum output and clarify what Fig. 3 prepares | Sec. IV and Appendix C derive the generally mixed state and its measurement probabilities. The Fig. 1 caption explains the retained state $\rho_{AB}$, and Fig. 3 identifies the discarded controls in the sampling circuit. |
| 2 | State the access assumptions for quantum applications | Appendix C distinguishes fresh-input sampling from coherent amplitude estimation with reversible input and payoff preparation, the full circuit and its inverse, and retained ancilla and workspace. |
| 2 | Qualify scaling with the number of added TT cores | Secs. III and VI give linear work in the number of added cores at fixed kernel and bounded ranks. The supplement describes nearly flat measured timings over the tested grids. |
| 2 | Define the normalized error and include input and rounding errors | Appendix B.1 defines grid RMSE. Eq. (B7) bounds the reconstruction error, the propagated coarse-TT error, and the TT-rounding error. |
| 2 | Fit the derivatives independently and test a direct derivative oracle | Sec. V.A.1 describes independent Richardson fits from a value-only function oracle and the direct-autodiff control. The saved control provides pass counts and mean RMSE over 400 paired fits. [Control statistics](../metrics/plots/one_dimensional/prrlu_vs_k/prrlu_derivative_autodiff_r20.json) |
| 2 | Reuse a shared vector potential in Algorithm 4 | Algorithm 4 draws one potential per component and octave and reuses it in both derivative directions. The assembled velocity is rounded once in each encoding. |
| 2 | Restore the coarse-grid chain-rule factor in Eq. (D2) | The revised equation, now (E2), includes the factor $1/h$. Appendix E also explains how the implementation absorbs the factor into the octave weight. |
| 2 | Report divergence before and after rounding | Appendix E and Fig. 6 report mean absolute divergence before and after final rounding at $10^{-8}$ for the original 20 seeds per scale and encoding. The text reports the increase in QTT-T divergence at $M=11$ and identifies the influence of two realizations. [Original ensemble summary](../metrics/data/turbulence/fig6_rounding/absolute_matched_ensemble/1e-8/divergence_summary.csv) |
| 2 | Clarify the distinction from original Refs. [43] and [81] | The Introduction contrasts Lindsey’s off-grid Chebyshev--Lobatto sampling and PuTT’s one-level linear prolongation followed by finer-grid training with TTI’s direct upsampling from an existing uniform-grid TT. [Lindsey](43.pdf) · [Loeschcke et al.](83.pdf) |
| 2 | Match accuracy and increase repetitions for Fig. 5 | Fig. 5 and its caption use 20 passing runs per method at each $M=11,\ldots,15$, selected in repetition order at a common held-out RMSE threshold of $0.01$. [Campaign status](../metrics/data/masks/full/wing3d-pass20-3573667/status.json) |
| 2 | Separate coarse sampling and decomposition from upsampling and rounding | Figs. 4 and 5 mark the coarse decomposition means, and Sec. V explains which stages enter each timing curve. The 1D timer starts from sampled values. The supplement shows the total time to construct all three 1D outputs. |
| 2 | Justify quantum gate count, depth, compilation, and precision | The Discussion states Appendix C's gate-count bound. Appendix C gives its input and MPS assumptions, serialized depth, synthesis overhead, and sampling-error budget. |
| 2 | Match accuracy for the Fig. 4 timings | Fig. 4 times 20 successful fits of $f$ per resolution at full-grid RMSE $\le 10^{-14}$. The main caption gives the derivative pass counts and targets for the 20 Richardson fits included at each resolution. The supplement shows the combined construction time for all three outputs. [Per-resolution coverage](../metrics/plots/one_dimensional/prrlu_vs_k/prrlu_vs_K_hard_v13_M23_M27_repeats_ttsvd_3x4_coverage.csv) · [Combined time plot](figures/function_derivatives_total_time.pdf) |

## In progress and missing

| Referee | Comment | Status | Remaining work |
| --- | --- | --- | --- |
| — | No open comments | — | — |
