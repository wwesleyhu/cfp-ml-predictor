# Phase A cross-validation report

> **run_id** `cv-023b93126f1b` · **data_hash** `54a5f56c09a03b34` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (44 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

> ⚠️ **Read every number below as optimistic.** The 2014–2024 index values are end-of-season SP+ that already include the playoff games being predicted (dataset warning 1; audit override above). Relative comparisons between models are more trustworthy than absolute levels.

Dev seasons: [2014, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024] · games: 35 · R1 home-field games: 4 · excluded games: none

## Decision

**Chosen model: M0[Δs]** (lowest outer-LOSO log loss: M0). Frozen hyperparameters (plain LOSO on all 9 dev seasons): `λ=1, H=8, norm=global, γ₀=1x, λ_γ=8`.


_Rule:_ lowest outer-LOSO log loss; if the 90% season-block CI of the difference to a simpler model includes 0, the simplest such model is chosen (TDD §7.4)

## Success criteria (TDD §9)

- **S1** chosen beats B1 on dev log loss: **PASS** (0.5212 vs 0.7409; Δ -0.2197 [-0.3522, -0.0220])
- **S2** calibration: **PASS**: bins inside consistency bands 5/5; calibration slope 1.03 [0.49, 1.79] (1 = calibrated, < 1 = overconfident)
- **S3** market comparison: not evaluable: no closing moneylines in data/raw/market_lines.csv (TDD O3 open) (lines for 0/35 games)

## Outer-LOSO results (9 dev seasons, every game scored once out of fold)

| model | spec | grid | log loss | Brier | acc. | Δ vs B1 [90% CI] | Δ vs B0 [90% CI] |
|---|---|---|---|---|---|---|---|
| M0 ✅ | M0[Δs] | 88 | 0.5212 | 0.1737 | 0.771 | -0.2197 [-0.3522, -0.0220] | -0.1719 [-0.2760, -0.0069] |
| M1 | M1[off_idx,def_idx] | 88 | 0.5406 | 0.1806 | 0.743 | -0.2003 [-0.3326, -0.0011] | -0.1525 [-0.2565, +0.0112] |
| M2 | M2[Δs] | 264 | 0.5357 | 0.1789 | 0.771 | -0.2052 [-0.3551, +0.0179] | -0.1574 [-0.2782, +0.0328] |
| B0 | coin flip | | 0.6931 | 0.2500 | 0.500 | | |
| B1 | seed, α in-fold | | 0.7409 | 0.2718 | 0.443 | | |
| B2 | market (de-vigged ML) | | n/a | | | coverage 0/35 | |

Δ = model − baseline in mean per-game log loss; negative favours the model. CIs: season-block bootstrap over out-of-fold losses (TDD §9). Accuracy is reported, never used for decisions.

Grid notes: norm=season dropped: some season has < 12 scored teams (no in_playoff=False teams scored; TDD §5.2, open item O2)

## Calibration of the chosen model (out-of-fold, favourite-oriented, 5 bins)

![reliability](reliability.png)

| bin (P fav) | n | mean pred | observed | 90% consistency band | within |
|---|---|---|---|---|---|
| [0.5, 0.6) | 5 | 0.533 | 0.600 | [0.200, 0.800] | yes |
| [0.6, 0.7) | 7 | 0.656 | 0.857 | [0.286, 1.000] | yes |
| [0.7, 0.8) | 8 | 0.738 | 0.625 | [0.500, 1.000] | yes |
| [0.8, 0.9) | 12 | 0.848 | 0.833 | [0.667, 1.000] | yes |
| [0.9, 1.0) | 3 | 0.919 | 1.000 | [0.667, 1.000] | yes |

## Home-field prior sensitivity (TDD §12)

Only 4 dev games have a home team, so γ is mostly its prior. Chosen spec re-run through nested LOSO with γ₀ at 0×, 1×, 2× the §6.4 default:

| γ₀ | log loss | Brier |
|---|---|---|
| 0x | 0.5291 | 0.1766 |
| 1x | 0.5212 | 0.1737 |
| 2x | 0.5148 | 0.1715 |

## Hyperparameters chosen in each outer fold

**M0** (M0[Δs]); final: `λ=1, H=8, norm=global, γ₀=1x, λ_γ=8`; selection LOSO loss 0.5178 (optimistic, it is the selection criterion)

| held-out | T | chosen | inner LOSO loss |
|---|---|---|---|
| 2014 | 2024 | λ=0.316, H=∞, norm=global, γ₀=1x, λ_γ=8 | 0.4588 |
| 2016 | 2024 | λ=1, H=4, norm=global, γ₀=1x, λ_γ=8 | 0.5284 |
| 2017 | 2024 | λ=1, H=4, norm=global, γ₀=1x, λ_γ=8 | 0.5186 |
| 2018 | 2024 | λ=1, H=4, norm=global, γ₀=1x, λ_γ=8 | 0.5043 |
| 2019 | 2024 | λ=1, H=4, norm=global, γ₀=1x, λ_γ=8 | 0.5108 |
| 2021 | 2024 | λ=0.316, H=∞, norm=global, γ₀=1x, λ_γ=8 | 0.5474 |
| 2022 | 2024 | λ=1, H=4, norm=global, γ₀=1x, λ_γ=8 | 0.5004 |
| 2023 | 2024 | λ=1, H=4, norm=global, γ₀=1x, λ_γ=8 | 0.5188 |
| 2024 | 2023 | λ=1, H=2, norm=global, γ₀=1x, λ_γ=8 | 0.5898 |

**M1** (M1[off_idx,def_idx]); final: `λ=100, H=2, norm=raw, γ₀=1x, λ_γ=8`; selection LOSO loss 0.5363 (optimistic, it is the selection criterion)

| held-out | T | chosen | inner LOSO loss |
|---|---|---|---|
| 2014 | 2024 | λ=100, H=2, norm=raw, γ₀=1x, λ_γ=8 | 0.4833 |
| 2016 | 2024 | λ=100, H=2, norm=raw, γ₀=1x, λ_γ=8 | 0.5466 |
| 2017 | 2024 | λ=100, H=4, norm=raw, γ₀=1x, λ_γ=8 | 0.5324 |
| 2018 | 2024 | λ=100, H=2, norm=raw, γ₀=1x, λ_γ=8 | 0.5221 |
| 2019 | 2024 | λ=100, H=2, norm=raw, γ₀=1x, λ_γ=8 | 0.5311 |
| 2021 | 2024 | λ=100, H=8, norm=raw, γ₀=1x, λ_γ=8 | 0.5711 |
| 2022 | 2024 | λ=100, H=2, norm=raw, γ₀=1x, λ_γ=8 | 0.5191 |
| 2023 | 2024 | λ=100, H=4, norm=raw, γ₀=1x, λ_γ=8 | 0.5437 |
| 2024 | 2023 | λ=100, H=2, norm=raw, γ₀=1x, λ_γ=8 | 0.6049 |

**M2** (M2[Δs]); final: `λ=0.001, H=4, norm=raw, C=35, γ₀=1x, λ_γ=0.08`; selection LOSO loss 0.5009 (optimistic, it is the selection criterion)

| held-out | T | chosen | inner LOSO loss |
|---|---|---|---|
| 2014 | 2024 | λ=0.001, H=2, norm=raw, C=35, γ₀=1x, λ_γ=0.08 | 0.4391 |
| 2016 | 2024 | λ=0.001, H=4, norm=raw, C=35, γ₀=1x, λ_γ=0.08 | 0.5111 |
| 2017 | 2024 | λ=0.001, H=4, norm=raw, C=35, γ₀=1x, λ_γ=0.08 | 0.4998 |
| 2018 | 2024 | λ=0.001, H=2, norm=raw, C=35, γ₀=1x, λ_γ=0.08 | 0.4764 |
| 2019 | 2024 | λ=0.001, H=2, norm=raw, C=35, γ₀=1x, λ_γ=0.08 | 0.4931 |
| 2021 | 2024 | λ=0.001, H=8, norm=raw, C=35, γ₀=1x, λ_γ=0.08 | 0.5288 |
| 2022 | 2024 | λ=0.001, H=2, norm=raw, C=35, γ₀=1x, λ_γ=0.08 | 0.4858 |
| 2023 | 2024 | λ=0.001, H=2, norm=raw, C=35, γ₀=1x, λ_γ=0.08 | 0.4902 |
| 2024 | 2023 | λ=0.1, H=2, norm=global, C=21, γ₀=1x, λ_γ=0.08 | 0.5885 |

