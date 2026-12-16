# Bracket prediction

> **run_id** `predict-b13b99104323` · **data_hash** `11f1992eeb68dff0` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (60 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

Model M0[Δs] fit on seasons [2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025] (T=2025). Bootstrap: 1000 season-block replicates; probability intervals are 5th–95th percentiles (TDD §8.4). With only 11 seasons these bands are likely narrower than nominal: in the recovery simulation the percentile interval covered ~81–83% at nominal 90% (docs/decisions.md D22).

Coefficients with 90% few-cluster-corrected intervals (t(G−1)·√(G/(G−1))·SD_boot, D22): β = 0.9249 [0.4585, 1.391]; γ = 0.216 [0.08413, 0.3479].

| seed | team | P(QF) | P(SF) | P(F) | P(title) [5–95%] |
|---|---|---|---|---|---|
| 1 | georgia | 1.000 | 0.902 | 0.785 | 0.674 [0.493, 0.865] |
| 2 | utah | 1.000 | 0.547 | 0.311 | 0.074 [0.033, 0.106] |
| 3 | notre-dame | 1.000 | 0.646 | 0.320 | 0.073 [0.032, 0.104] |
| 4 | wake-forest | 1.000 | 0.685 | 0.135 | 0.071 [0.031, 0.103] |
| 7 | miami | 0.726 | 0.365 | 0.209 | 0.050 [0.026, 0.065] |
| 6 | tennessee | 0.658 | 0.255 | 0.098 | 0.016 [0.004, 0.031] |
| 9 | indiana | 0.602 | 0.071 | 0.034 | 0.016 [0.005, 0.029] |
| 5 | texas | 0.774 | 0.277 | 0.035 | 0.014 [0.003, 0.029] |
| 10 | texas-tech | 0.274 | 0.088 | 0.034 | 0.005 [0.001, 0.015] |
| 11 | iowa | 0.342 | 0.099 | 0.028 | 0.003 [0.000, 0.012] |
| 8 | byu | 0.398 | 0.027 | 0.009 | 0.003 [0.000, 0.010] |
| 12 | boise-state | 0.226 | 0.038 | 0.002 | 0.000 [0.000, 0.003] |

First-round games:

| home | away | P(home wins) [5–95%] |
|---|---|---|
| texas | boise-state | 0.774 [0.684, 0.872] |
| tennessee | iowa | 0.658 [0.599, 0.732] |
| miami | texas-tech | 0.726 [0.647, 0.818] |
| byu | indiana | 0.398 [0.334, 0.440] |

Monte Carlo cross-check (N=100000): max |z| = 1.93, PASS (TDD §8.5).
