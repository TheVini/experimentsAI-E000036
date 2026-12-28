Test accuracy (%) after the last epoch, 10 seeds per arm

| Arm | Test acc. mean +- std | Params (total / swapped) | Diverged | s / run |
|---|---|---|---|---|
| real_half | 85.30 +- 0.25 | see §2.2 | 0 | 23 |
| quat | 83.94 +- 0.26 | see §2.2 | 0 | 48 |
| real_half_tern | 83.14 +- 0.32 | see §2.2 | 0 | 26 |
| quat_tern | 83.32 +- 0.39 | see §2.2 | 0 | 49 |

Confirmatory contrasts: TOST within +-1.0 pp, Holm over 2

| Contrast | Difference [95% CI] (pp) | 90% CI | TOST p | p (Holm) | Equivalent? |
|---|---|---|---|---|---|
| C1: quat_tern - real_half_tern | +0.17 [-0.16, +0.51] | [-0.10, +0.45] | 3.62e-05 | 7.24e-05 | yes |
| C2: quat_tern - real_half | -1.98 [-2.29, -1.67] | [-2.24, -1.72] | 1 | 1 | no |

H1 (C1 and C2 both equivalent): **not supported**

Exploratory (uncorrected): difference of means [95% CI] in pp, Welch

| Pair | Difference [95% CI] | d |
|---|---|---|
| real_half - quat | +1.35 [+1.11, +1.60] | +5.21 |
| real_half - real_half_tern | +2.15 [+1.88, +2.43] | +7.45 |
| real_half - quat_tern | +1.98 [+1.67, +2.29] | +6.00 |
| quat - real_half_tern | +0.80 [+0.52, +1.08] | +2.73 |
| quat - quat_tern | +0.63 [+0.31, +0.94] | +1.88 |
| real_half_tern - quat_tern | -0.17 [-0.51, +0.16] | -0.49 |

Tuning (mean validation accuracy of 3 tuning seeds): quat best 83.10, median 78.12; quat_tern best 82.94, median 76.93; real_half best 84.59, median 82.32; real_half_tern best 82.36, median 76.87
