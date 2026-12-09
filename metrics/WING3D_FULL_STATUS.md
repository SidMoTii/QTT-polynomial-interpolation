# Full 3D wing benchmark · prrLU and Keys TTI

Updated **2026-12-07 13:33:36 +04** · Slurm array **3569566** · monitor **3569573**

Coarse scale **10**, fine scales **11–15**, five repetitions per method and scale.
Cross starts at rank cap **20**, with adaptive growth of up to **2 per bond per sweep** and a maximum of **100 sweeps**. Each Keys TTI task reuses its coarse setup for all five fine scales. Slurm runs up to six tasks at a time, with **five days** and **100 GB** per task.

The absolute RMSE target is **0.01**. Validation uses **131,072** uniform samples. Independent test RMSE uses **524,288** uniform samples. Budget passes below refer to the independent test.

**0/60** tasks ended · **100/100** test results saved · **56** test passes.

Slurm states · UNKNOWN: 60

Slurm query failed for sacct, squeue.

| Method | Fine scale | Fits ended | Results saved | Validation passes | Independent test passes |
|---|---:|---:|---:|---:|---:|
| TT-SVD + Keys TTI | 11 | 5/5 | 5/5 | 5 | 5 |
| TT-SVD + Keys TTI | 12 | 5/5 | 5/5 | 5 | 5 |
| TT-SVD + Keys TTI | 13 | 5/5 | 5/5 | 5 | 5 |
| TT-SVD + Keys TTI | 14 | 5/5 | 5/5 | 5 | 5 |
| TT-SVD + Keys TTI | 15 | 5/5 | 5/5 | 5 | 5 |
| QTT-Tucker + Keys TTI | 11 | 5/5 | 5/5 | 5 | 5 |
| QTT-Tucker + Keys TTI | 12 | 5/5 | 5/5 | 5 | 5 |
| QTT-Tucker + Keys TTI | 13 | 5/5 | 5/5 | 5 | 5 |
| QTT-Tucker + Keys TTI | 14 | 5/5 | 5/5 | 5 | 5 |
| QTT-Tucker + Keys TTI | 15 | 5/5 | 5/5 | 5 | 5 |
| Interleaved prrLU | 11 | 5/5 | 5/5 | 0 | 0 |
| QTT-Tucker prrLU | 11 | 5/5 | 5/5 | 5 | 1 |
| Interleaved prrLU | 12 | 5/5 | 5/5 | 0 | 0 |
| QTT-Tucker prrLU | 12 | 5/5 | 5/5 | 5 | 0 |
| Interleaved prrLU | 13 | 5/5 | 5/5 | 0 | 0 |
| QTT-Tucker prrLU | 13 | 5/5 | 5/5 | 4 | 3 |
| Interleaved prrLU | 14 | 5/5 | 5/5 | 0 | 0 |
| QTT-Tucker prrLU | 14 | 5/5 | 5/5 | 4 | 1 |
| Interleaved prrLU | 15 | 5/5 | 5/5 | 0 | 0 |
| QTT-Tucker prrLU | 15 | 5/5 | 5/5 | 3 | 1 |

## Per-fit progress

For running or interrupted fits, sweep and validation values come from the latest log. Build and test times in seconds are available when the result row is saved.

| Task | Method | Fine scale | Rep | State | Wall elapsed | Sweep | Max rank | Latest validation RMSE | Best validation RMSE | Fit queries | Test RMSE | Build (s) | Test eval (s) | Log | Result |
|---:|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | TT-SVD + Keys TTI | 11 | 1 | UNKNOWN | — | — | 2456 | 0.00495 | — | — | 0.006571 ✓ | 470.6 | 123.6 | [log](../cluster/masks/wing3d-full.3569566_0.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep1.jsonl) |
| 0 | TT-SVD + Keys TTI | 12 | 1 | UNKNOWN | — | — | 2456 | 0.007379 | — | — | 0.006807 ✓ | 470.6 | 265.8 | [log](../cluster/masks/wing3d-full.3569566_0.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep1.jsonl) |
| 0 | TT-SVD + Keys TTI | 13 | 1 | UNKNOWN | — | — | 2456 | 0.008327 | — | — | 0.007136 ✓ | 470.6 | 325.1 | [log](../cluster/masks/wing3d-full.3569566_0.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep1.jsonl) |
| 0 | TT-SVD + Keys TTI | 14 | 1 | UNKNOWN | — | — | 2456 | 0.007415 | — | — | 0.006798 ✓ | 470.6 | 330.2 | [log](../cluster/masks/wing3d-full.3569566_0.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep1.jsonl) |
| 0 | TT-SVD + Keys TTI | 15 | 1 | UNKNOWN | — | — | 2456 | 0.007701 | — | — | 0.007105 ✓ | 470.6 | 331.7 | [log](../cluster/masks/wing3d-full.3569566_0.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep1.jsonl) |
| 1 | QTT-Tucker + Keys TTI | 11 | 1 | UNKNOWN | — | — | 513 | 0.00495 | — | — | 0.006571 ✓ | 35.4 | 1.9 | [log](../cluster/masks/wing3d-full.3569566_1.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep1.jsonl) |
| 1 | QTT-Tucker + Keys TTI | 12 | 1 | UNKNOWN | — | — | 513 | 0.007379 | — | — | 0.006807 ✓ | 35.4 | 2.9 | [log](../cluster/masks/wing3d-full.3569566_1.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep1.jsonl) |
| 1 | QTT-Tucker + Keys TTI | 13 | 1 | UNKNOWN | — | — | 513 | 0.008327 | — | — | 0.007136 ✓ | 35.4 | 4.5 | [log](../cluster/masks/wing3d-full.3569566_1.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep1.jsonl) |
| 1 | QTT-Tucker + Keys TTI | 14 | 1 | UNKNOWN | — | — | 513 | 0.007415 | — | — | 0.006798 ✓ | 35.4 | 4.3 | [log](../cluster/masks/wing3d-full.3569566_1.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep1.jsonl) |
| 1 | QTT-Tucker + Keys TTI | 15 | 1 | UNKNOWN | — | — | 513 | 0.007701 | — | — | 0.007105 ✓ | 35.5 | 8.1 | [log](../cluster/masks/wing3d-full.3569566_1.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep1.jsonl) |
| 2 | Interleaved prrLU | 11 | 1 | UNKNOWN | — | 100 | 218 | 0.6414 | 0.09316 | 20,787,810 | 0.6772 (above budget) | 417.6 | 19.5 | [log](../cluster/masks/wing3d-full.3569566_2.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p11-rep1.jsonl) |
| 3 | QTT-Tucker prrLU | 11 | 1 | UNKNOWN | — | 38 | 94 | 0.009959 | 0.009959 | 6,018,430 | 0.01235 (above budget) | 318.5 | 46.2 | [log](../cluster/masks/wing3d-full.3569566_3.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p11-rep1.jsonl) |
| 4 | Interleaved prrLU | 12 | 1 | UNKNOWN | — | 100 | 218 | 1.614 | 0.07223 | 38,486,022 | 1.667 (above budget) | 644.0 | 25.8 | [log](../cluster/masks/wing3d-full.3569566_4.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p12-rep1.jsonl) |
| 5 | QTT-Tucker prrLU | 12 | 1 | UNKNOWN | — | 59 | 136 | 0.009959 | 0.009959 | 18,829,002 | 0.01122 (above budget) | 1400.7 | 153.9 | [log](../cluster/masks/wing3d-full.3569566_5.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p12-rep1.jsonl) |
| 6 | Interleaved prrLU | 13 | 1 | UNKNOWN | — | 100 | 218 | 10.72 | 0.08113 | 58,978,901 | 10.35 (above budget) | 607.0 | 15.6 | [log](../cluster/masks/wing3d-full.3569566_6.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p13-rep1.jsonl) |
| 7 | QTT-Tucker prrLU | 13 | 1 | UNKNOWN | — | 100 | 218 | 0.01139 | 0.01033 | 79,572,655 | 0.009264 ✓ | 11649.8 | 486.6 | [log](../cluster/masks/wing3d-full.3569566_7.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p13-rep1.jsonl) |
| 8 | Interleaved prrLU | 14 | 1 | UNKNOWN | — | 100 | 218 | 26.68 | 0.09708 | 81,592,973 | 25.17 (above budget) | 704.7 | 18.4 | [log](../cluster/masks/wing3d-full.3569566_8.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p14-rep1.jsonl) |
| 9 | QTT-Tucker prrLU | 14 | 1 | UNKNOWN | — | 54 | 124 | 0.009959 | 0.009959 | 17,104,751 | 0.01258 (above budget) | 1370.6 | 139.0 | [log](../cluster/masks/wing3d-full.3569566_9.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p14-rep1.jsonl) |
| 10 | Interleaved prrLU | 15 | 1 | UNKNOWN | — | 100 | 218 | 54.04 | 0.09392 | 103,310,733 | 78.34 (above budget) | 808.8 | 21.3 | [log](../cluster/masks/wing3d-full.3569566_10.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p15-rep1.jsonl) |
| 11 | QTT-Tucker prrLU | 15 | 1 | UNKNOWN | — | 100 | 213 | 0.01139 | 0.0107 | 88,954,999 | 0.01079 (above budget) | 11562.1 | 536.1 | [log](../cluster/masks/wing3d-full.3569566_11.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p15-rep1.jsonl) |
| 12 | TT-SVD + Keys TTI | 11 | 2 | UNKNOWN | — | — | 2456 | 0.006937 | — | — | 0.006528 ✓ | 533.7 | 141.5 | [log](../cluster/masks/wing3d-full.3569566_12.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep2.jsonl) |
| 12 | TT-SVD + Keys TTI | 12 | 2 | UNKNOWN | — | — | 2456 | 0.006908 | — | — | 0.006724 ✓ | 533.7 | 301.1 | [log](../cluster/masks/wing3d-full.3569566_12.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep2.jsonl) |
| 12 | TT-SVD + Keys TTI | 13 | 2 | UNKNOWN | — | — | 2456 | 0.006815 | — | — | 0.005938 ✓ | 533.8 | 363.5 | [log](../cluster/masks/wing3d-full.3569566_12.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep2.jsonl) |
| 12 | TT-SVD + Keys TTI | 14 | 2 | UNKNOWN | — | — | 2456 | 0.006866 | — | — | 0.007823 ✓ | 533.8 | 371.8 | [log](../cluster/masks/wing3d-full.3569566_12.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep2.jsonl) |
| 12 | TT-SVD + Keys TTI | 15 | 2 | UNKNOWN | — | — | 2456 | 0.006152 | — | — | 0.007657 ✓ | 533.8 | 372.0 | [log](../cluster/masks/wing3d-full.3569566_12.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep2.jsonl) |
| 13 | QTT-Tucker + Keys TTI | 11 | 2 | UNKNOWN | — | — | 513 | 0.006937 | — | — | 0.006528 ✓ | 38.1 | 1.0 | [log](../cluster/masks/wing3d-full.3569566_13.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep2.jsonl) |
| 13 | QTT-Tucker + Keys TTI | 12 | 2 | UNKNOWN | — | — | 513 | 0.006908 | — | — | 0.006724 ✓ | 38.1 | 1.6 | [log](../cluster/masks/wing3d-full.3569566_13.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep2.jsonl) |
| 13 | QTT-Tucker + Keys TTI | 13 | 2 | UNKNOWN | — | — | 513 | 0.006815 | — | — | 0.005938 ✓ | 38.1 | 2.6 | [log](../cluster/masks/wing3d-full.3569566_13.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep2.jsonl) |
| 13 | QTT-Tucker + Keys TTI | 14 | 2 | UNKNOWN | — | — | 513 | 0.006866 | — | — | 0.007823 ✓ | 38.1 | 4.5 | [log](../cluster/masks/wing3d-full.3569566_13.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep2.jsonl) |
| 13 | QTT-Tucker + Keys TTI | 15 | 2 | UNKNOWN | — | — | 513 | 0.006152 | — | — | 0.007657 ✓ | 38.1 | 8.6 | [log](../cluster/masks/wing3d-full.3569566_13.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep2.jsonl) |
| 14 | Interleaved prrLU | 11 | 2 | UNKNOWN | — | 100 | 218 | 0.7132 | 0.06438 | 20,966,146 | 0.6158 (above budget) | 393.6 | 10.3 | [log](../cluster/masks/wing3d-full.3569566_14.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p11-rep2.jsonl) |
| 15 | QTT-Tucker prrLU | 11 | 2 | UNKNOWN | — | 46 | 110 | 0.009959 | 0.009959 | 9,455,212 | 0.01164 (above budget) | 534.4 | 71.5 | [log](../cluster/masks/wing3d-full.3569566_15.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p11-rep2.jsonl) |
| 16 | Interleaved prrLU | 12 | 2 | UNKNOWN | — | 100 | 218 | 2.446 | 0.09588 | 38,223,658 | 2.685 (above budget) | 648.9 | 27.2 | [log](../cluster/masks/wing3d-full.3569566_16.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p12-rep2.jsonl) |
| 17 | QTT-Tucker prrLU | 12 | 2 | UNKNOWN | — | 53 | 124 | 0.009959 | 0.009959 | 15,079,538 | 0.01172 (above budget) | 910.5 | 106.4 | [log](../cluster/masks/wing3d-full.3569566_17.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p12-rep2.jsonl) |
| 18 | Interleaved prrLU | 13 | 2 | UNKNOWN | — | 100 | 218 | 7.457 | 0.07925 | 60,448,258 | 7.857 (above budget) | 613.7 | 16.4 | [log](../cluster/masks/wing3d-full.3569566_18.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p13-rep2.jsonl) |
| 19 | QTT-Tucker prrLU | 13 | 2 | UNKNOWN | — | 62 | 142 | 0.009959 | 0.009959 | 23,267,794 | 0.01052 (above budget) | 1841.7 | 224.1 | [log](../cluster/masks/wing3d-full.3569566_19.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p13-rep2.jsonl) |
| 20 | Interleaved prrLU | 14 | 2 | UNKNOWN | — | 100 | 218 | 14.76 | 0.08667 | 82,304,090 | 16.87 (above budget) | 732.0 | 19.0 | [log](../cluster/masks/wing3d-full.3569566_20.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p14-rep2.jsonl) |
| 21 | QTT-Tucker prrLU | 14 | 2 | UNKNOWN | — | 66 | 150 | 0.009568 | 0.009568 | 30,084,425 | 0.0122 (above budget) | 2146.4 | 196.5 | [log](../cluster/masks/wing3d-full.3569566_21.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p14-rep2.jsonl) |
| 22 | Interleaved prrLU | 15 | 2 | UNKNOWN | — | 100 | 218 | 59.69 | 0.07694 | 104,750,476 | 59.8 (above budget) | 816.8 | 21.4 | [log](../cluster/masks/wing3d-full.3569566_22.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p15-rep2.jsonl) |
| 23 | QTT-Tucker prrLU | 15 | 2 | UNKNOWN | — | 100 | 218 | 0.01172 | 0.01172 | 84,108,570 | 0.009766 ✓ | 13036.3 | 594.5 | [log](../cluster/masks/wing3d-full.3569566_23.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p15-rep2.jsonl) |
| 24 | TT-SVD + Keys TTI | 11 | 3 | UNKNOWN | — | — | 2456 | 0.008338 | — | — | 0.00606 ✓ | 488.7 | 128.2 | [log](../cluster/masks/wing3d-full.3569566_24.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep3.jsonl) |
| 24 | TT-SVD + Keys TTI | 12 | 3 | UNKNOWN | — | — | 2456 | 0.007312 | — | — | 0.007495 ✓ | 488.7 | 268.9 | [log](../cluster/masks/wing3d-full.3569566_24.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep3.jsonl) |
| 24 | TT-SVD + Keys TTI | 13 | 3 | UNKNOWN | — | — | 2456 | 0.005713 | — | — | 0.007709 ✓ | 488.7 | 339.6 | [log](../cluster/masks/wing3d-full.3569566_24.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep3.jsonl) |
| 24 | TT-SVD + Keys TTI | 14 | 3 | UNKNOWN | — | — | 2456 | 0.007703 | — | — | 0.007653 ✓ | 488.6 | 334.5 | [log](../cluster/masks/wing3d-full.3569566_24.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep3.jsonl) |
| 24 | TT-SVD + Keys TTI | 15 | 3 | UNKNOWN | — | — | 2456 | 0.007404 | — | — | 0.007502 ✓ | 488.6 | 322.5 | [log](../cluster/masks/wing3d-full.3569566_24.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep3.jsonl) |
| 25 | QTT-Tucker + Keys TTI | 11 | 3 | UNKNOWN | — | — | 513 | 0.008338 | — | — | 0.00606 ✓ | 40.2 | 1.2 | [log](../cluster/masks/wing3d-full.3569566_25.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep3.jsonl) |
| 25 | QTT-Tucker + Keys TTI | 12 | 3 | UNKNOWN | — | — | 513 | 0.007312 | — | — | 0.007495 ✓ | 40.2 | 1.8 | [log](../cluster/masks/wing3d-full.3569566_25.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep3.jsonl) |
| 25 | QTT-Tucker + Keys TTI | 13 | 3 | UNKNOWN | — | — | 513 | 0.005713 | — | — | 0.007709 ✓ | 40.2 | 2.9 | [log](../cluster/masks/wing3d-full.3569566_25.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep3.jsonl) |
| 25 | QTT-Tucker + Keys TTI | 14 | 3 | UNKNOWN | — | — | 513 | 0.007703 | — | — | 0.007653 ✓ | 40.3 | 4.8 | [log](../cluster/masks/wing3d-full.3569566_25.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep3.jsonl) |
| 25 | QTT-Tucker + Keys TTI | 15 | 3 | UNKNOWN | — | — | 513 | 0.007404 | — | — | 0.007502 ✓ | 40.2 | 8.5 | [log](../cluster/masks/wing3d-full.3569566_25.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep3.jsonl) |
| 26 | Interleaved prrLU | 11 | 3 | UNKNOWN | — | 100 | 218 | 0.7355 | 0.0881 | 20,306,954 | 0.7565 (above budget) | 436.0 | 12.2 | [log](../cluster/masks/wing3d-full.3569566_26.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p11-rep3.jsonl) |
| 27 | QTT-Tucker prrLU | 11 | 3 | UNKNOWN | — | 52 | 122 | 0.009959 | 0.009959 | 12,942,355 | 0.01043 (above budget) | 1000.9 | 138.3 | [log](../cluster/masks/wing3d-full.3569566_27.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p11-rep3.jsonl) |
| 28 | Interleaved prrLU | 12 | 3 | UNKNOWN | — | 100 | 218 | 2.618 | 0.0762 | 38,266,841 | 2.727 (above budget) | 467.1 | 12.8 | [log](../cluster/masks/wing3d-full.3569566_28.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p12-rep3.jsonl) |
| 29 | QTT-Tucker prrLU | 12 | 3 | UNKNOWN | — | 52 | 122 | 0.009959 | 0.009959 | 13,999,359 | 0.01105 (above budget) | 831.4 | 98.7 | [log](../cluster/masks/wing3d-full.3569566_29.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p12-rep3.jsonl) |
| 30 | Interleaved prrLU | 13 | 3 | UNKNOWN | — | 100 | 218 | 7.816 | 0.07686 | 60,480,726 | 8.501 (above budget) | 776.8 | 33.2 | [log](../cluster/masks/wing3d-full.3569566_30.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p13-rep3.jsonl) |
| 31 | QTT-Tucker prrLU | 13 | 3 | UNKNOWN | — | 69 | 156 | 0.009959 | 0.009959 | 29,694,014 | 0.01212 (above budget) | 2339.0 | 187.9 | [log](../cluster/masks/wing3d-full.3569566_31.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p13-rep3.jsonl) |
| 32 | Interleaved prrLU | 14 | 3 | UNKNOWN | — | 100 | 218 | 30.73 | 0.0643 | 83,257,220 | 28.42 (above budget) | 702.7 | 19.3 | [log](../cluster/masks/wing3d-full.3569566_32.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p14-rep3.jsonl) |
| 33 | QTT-Tucker prrLU | 14 | 3 | UNKNOWN | — | 100 | 218 | 0.01105 | 0.01105 | 86,194,526 | 0.009367 ✓ | 14018.5 | 801.7 | [log](../cluster/masks/wing3d-full.3569566_33.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p14-rep3.jsonl) |
| 34 | Interleaved prrLU | 15 | 3 | UNKNOWN | — | 100 | 218 | 74.57 | 0.08073 | 102,947,278 | 74.28 (above budget) | 821.4 | 20.3 | [log](../cluster/masks/wing3d-full.3569566_34.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p15-rep3.jsonl) |
| 35 | QTT-Tucker prrLU | 15 | 3 | UNKNOWN | — | 78 | 174 | 0.009959 | 0.009959 | 47,547,415 | 0.01024 (above budget) | 4406.1 | 323.6 | [log](../cluster/masks/wing3d-full.3569566_35.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p15-rep3.jsonl) |
| 36 | TT-SVD + Keys TTI | 11 | 4 | UNKNOWN | — | — | 2456 | 0.006249 | — | — | 0.006865 ✓ | 437.5 | 112.8 | [log](../cluster/masks/wing3d-full.3569566_36.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep4.jsonl) |
| 36 | TT-SVD + Keys TTI | 12 | 4 | UNKNOWN | — | — | 2456 | 0.008362 | — | — | 0.007339 ✓ | 437.5 | 251.2 | [log](../cluster/masks/wing3d-full.3569566_36.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep4.jsonl) |
| 36 | TT-SVD + Keys TTI | 13 | 4 | UNKNOWN | — | — | 2456 | 0.006667 | — | — | 0.007043 ✓ | 437.5 | 303.9 | [log](../cluster/masks/wing3d-full.3569566_36.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep4.jsonl) |
| 36 | TT-SVD + Keys TTI | 14 | 4 | UNKNOWN | — | — | 2456 | 0.007455 | — | — | 0.007093 ✓ | 437.5 | 306.8 | [log](../cluster/masks/wing3d-full.3569566_36.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep4.jsonl) |
| 36 | TT-SVD + Keys TTI | 15 | 4 | UNKNOWN | — | — | 2456 | 0.006718 | — | — | 0.007544 ✓ | 437.5 | 305.1 | [log](../cluster/masks/wing3d-full.3569566_36.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep4.jsonl) |
| 37 | QTT-Tucker + Keys TTI | 11 | 4 | UNKNOWN | — | — | 513 | 0.006249 | — | — | 0.006865 ✓ | 35.8 | 1.0 | [log](../cluster/masks/wing3d-full.3569566_37.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep4.jsonl) |
| 37 | QTT-Tucker + Keys TTI | 12 | 4 | UNKNOWN | — | — | 513 | 0.008362 | — | — | 0.007339 ✓ | 35.8 | 1.5 | [log](../cluster/masks/wing3d-full.3569566_37.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep4.jsonl) |
| 37 | QTT-Tucker + Keys TTI | 13 | 4 | UNKNOWN | — | — | 513 | 0.006667 | — | — | 0.007043 ✓ | 35.8 | 2.4 | [log](../cluster/masks/wing3d-full.3569566_37.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep4.jsonl) |
| 37 | QTT-Tucker + Keys TTI | 14 | 4 | UNKNOWN | — | — | 513 | 0.007455 | — | — | 0.007093 ✓ | 35.8 | 4.4 | [log](../cluster/masks/wing3d-full.3569566_37.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep4.jsonl) |
| 37 | QTT-Tucker + Keys TTI | 15 | 4 | UNKNOWN | — | — | 513 | 0.006718 | — | — | 0.007544 ✓ | 35.8 | 8.3 | [log](../cluster/masks/wing3d-full.3569566_37.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep4.jsonl) |
| 38 | Interleaved prrLU | 11 | 4 | UNKNOWN | — | 100 | 218 | 0.7221 | 0.088 | 20,289,875 | 0.7651 (above budget) | 420.1 | 10.0 | [log](../cluster/masks/wing3d-full.3569566_38.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p11-rep4.jsonl) |
| 39 | QTT-Tucker prrLU | 11 | 4 | UNKNOWN | — | 59 | 136 | 0.009959 | 0.009959 | 17,276,453 | 0.009056 ✓ | 1268.4 | 106.0 | [log](../cluster/masks/wing3d-full.3569566_39.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p11-rep4.jsonl) |
| 40 | Interleaved prrLU | 12 | 4 | UNKNOWN | — | 100 | 218 | 1.649 | 0.08297 | 38,779,538 | 1.724 (above budget) | 460.7 | 12.6 | [log](../cluster/masks/wing3d-full.3569566_40.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p12-rep4.jsonl) |
| 41 | QTT-Tucker prrLU | 12 | 4 | UNKNOWN | — | 72 | 162 | 0.009959 | 0.009959 | 31,403,621 | 0.01105 (above budget) | 2419.8 | 190.4 | [log](../cluster/masks/wing3d-full.3569566_41.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p12-rep4.jsonl) |
| 42 | Interleaved prrLU | 13 | 4 | UNKNOWN | — | 100 | 218 | 5.423 | 0.08053 | 60,265,740 | 6.26 (above budget) | 663.3 | 33.5 | [log](../cluster/masks/wing3d-full.3569566_42.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p13-rep4.jsonl) |
| 43 | QTT-Tucker prrLU | 13 | 4 | UNKNOWN | — | 95 | 208 | 0.009568 | 0.009568 | 68,848,026 | 0.008625 ✓ | 10042.5 | 416.4 | [log](../cluster/masks/wing3d-full.3569566_43.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p13-rep4.jsonl) |
| 44 | Interleaved prrLU | 14 | 4 | UNKNOWN | — | 100 | 218 | 38.49 | 0.09648 | 83,310,936 | 30.55 (above budget) | 779.3 | 19.9 | [log](../cluster/masks/wing3d-full.3569566_44.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p14-rep4.jsonl) |
| 45 | QTT-Tucker prrLU | 14 | 4 | UNKNOWN | — | 83 | 184 | 0.009959 | 0.009959 | 55,397,576 | 0.01015 (above budget) | 5839.0 | 382.4 | [log](../cluster/masks/wing3d-full.3569566_45.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p14-rep4.jsonl) |
| 46 | Interleaved prrLU | 15 | 4 | UNKNOWN | — | 100 | 218 | 102 | 0.092 | 103,452,155 | 106.7 (above budget) | 937.8 | 20.6 | [log](../cluster/masks/wing3d-full.3569566_46.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p15-rep4.jsonl) |
| 47 | QTT-Tucker prrLU | 15 | 4 | UNKNOWN | — | 55 | 128 | 0.009959 | 0.009959 | 18,473,017 | 0.01273 (above budget) | 1362.3 | 157.5 | [log](../cluster/masks/wing3d-full.3569566_47.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p15-rep4.jsonl) |
| 48 | TT-SVD + Keys TTI | 11 | 5 | UNKNOWN | — | — | 2456 | 0.007119 | — | — | 0.007289 ✓ | 482.2 | 129.2 | [log](../cluster/masks/wing3d-full.3569566_48.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep5.jsonl) |
| 48 | TT-SVD + Keys TTI | 12 | 5 | UNKNOWN | — | — | 2456 | 0.006885 | — | — | 0.006584 ✓ | 482.2 | 280.8 | [log](../cluster/masks/wing3d-full.3569566_48.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep5.jsonl) |
| 48 | TT-SVD + Keys TTI | 13 | 5 | UNKNOWN | — | — | 2456 | 0.007028 | — | — | 0.006832 ✓ | 482.2 | 335.5 | [log](../cluster/masks/wing3d-full.3569566_48.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep5.jsonl) |
| 48 | TT-SVD + Keys TTI | 14 | 5 | UNKNOWN | — | — | 2456 | 0.006193 | — | — | 0.00734 ✓ | 482.2 | 338.3 | [log](../cluster/masks/wing3d-full.3569566_48.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep5.jsonl) |
| 48 | TT-SVD + Keys TTI | 15 | 5 | UNKNOWN | — | — | 2456 | 0.007655 | — | — | 0.007575 ✓ | 482.2 | 338.4 | [log](../cluster/masks/wing3d-full.3569566_48.out) | [JSONL](data/masks/full/wing3d-3569566/svd_int-rep5.jsonl) |
| 49 | QTT-Tucker + Keys TTI | 11 | 5 | UNKNOWN | — | — | 513 | 0.007119 | — | — | 0.007289 ✓ | 36.9 | 1.0 | [log](../cluster/masks/wing3d-full.3569566_49.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep5.jsonl) |
| 49 | QTT-Tucker + Keys TTI | 12 | 5 | UNKNOWN | — | — | 513 | 0.006885 | — | — | 0.006584 ✓ | 36.9 | 1.6 | [log](../cluster/masks/wing3d-full.3569566_49.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep5.jsonl) |
| 49 | QTT-Tucker + Keys TTI | 13 | 5 | UNKNOWN | — | — | 513 | 0.007028 | — | — | 0.006832 ✓ | 36.9 | 2.5 | [log](../cluster/masks/wing3d-full.3569566_49.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep5.jsonl) |
| 49 | QTT-Tucker + Keys TTI | 14 | 5 | UNKNOWN | — | — | 513 | 0.006193 | — | — | 0.00734 ✓ | 36.9 | 4.4 | [log](../cluster/masks/wing3d-full.3569566_49.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep5.jsonl) |
| 49 | QTT-Tucker + Keys TTI | 15 | 5 | UNKNOWN | — | — | 513 | 0.007655 | — | — | 0.007575 ✓ | 36.9 | 15.3 | [log](../cluster/masks/wing3d-full.3569566_49.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-rep5.jsonl) |
| 50 | Interleaved prrLU | 11 | 5 | UNKNOWN | — | 100 | 218 | 0.6597 | 0.08084 | 20,329,266 | 0.6534 (above budget) | 424.8 | 22.9 | [log](../cluster/masks/wing3d-full.3569566_50.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p11-rep5.jsonl) |
| 51 | QTT-Tucker prrLU | 11 | 5 | UNKNOWN | — | 46 | 110 | 0.009959 | 0.009959 | 9,771,703 | 0.0131 (above budget) | 583.4 | 71.8 | [log](../cluster/masks/wing3d-full.3569566_51.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p11-rep5.jsonl) |
| 52 | Interleaved prrLU | 12 | 5 | UNKNOWN | — | 100 | 218 | 2.137 | 0.0791 | 38,045,904 | 2.364 (above budget) | 578.0 | 27.3 | [log](../cluster/masks/wing3d-full.3569566_52.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p12-rep5.jsonl) |
| 53 | QTT-Tucker prrLU | 12 | 5 | UNKNOWN | — | 51 | 120 | 0.009568 | 0.009568 | 13,877,711 | 0.01228 (above budget) | 760.9 | 90.9 | [log](../cluster/masks/wing3d-full.3569566_53.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p12-rep5.jsonl) |
| 54 | Interleaved prrLU | 13 | 5 | UNKNOWN | — | 100 | 218 | 9.319 | 0.07375 | 59,647,734 | 9.814 (above budget) | 728.9 | 31.9 | [log](../cluster/masks/wing3d-full.3569566_54.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p13-rep5.jsonl) |
| 55 | QTT-Tucker prrLU | 13 | 5 | UNKNOWN | — | 83 | 184 | 0.009959 | 0.009959 | 48,310,293 | 0.009863 ✓ | 5912.7 | 443.9 | [log](../cluster/masks/wing3d-full.3569566_55.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p13-rep5.jsonl) |
| 56 | Interleaved prrLU | 14 | 5 | UNKNOWN | — | 100 | 218 | 33.28 | 0.08793 | 82,162,768 | 26.81 (above budget) | 638.7 | 18.8 | [log](../cluster/masks/wing3d-full.3569566_56.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p14-rep5.jsonl) |
| 57 | QTT-Tucker prrLU | 14 | 5 | UNKNOWN | — | 79 | 176 | 0.009959 | 0.009959 | 46,890,479 | 0.01079 (above budget) | 4738.8 | 313.5 | [log](../cluster/masks/wing3d-full.3569566_57.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p14-rep5.jsonl) |
| 58 | Interleaved prrLU | 15 | 5 | UNKNOWN | — | 100 | 218 | 84.06 | 0.0895 | 104,460,558 | 78.91 (above budget) | 896.2 | 44.6 | [log](../cluster/masks/wing3d-full.3569566_58.out) | [JSONL](data/masks/full/wing3d-3569566/cross-prrlu-p15-rep5.jsonl) |
| 59 | QTT-Tucker prrLU | 15 | 5 | UNKNOWN | — | 79 | 176 | 0.009959 | 0.009959 | 45,857,023 | 0.01005 (above budget) | 4832.4 | 321.6 | [log](../cluster/masks/wing3d-full.3569566_59.out) | [JSONL](data/masks/full/wing3d-3569566/qtt-tucker-prrlu-p15-rep5.jsonl) |
