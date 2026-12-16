# Leakage audit

> **run_id** `audit-b8773c51a771` · **data_hash** `11f1992eeb68dff0` · **audit** `PASS_WITH_OVERRIDES` · **cfbm** `0.1.0`
>
> ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (60 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

## Leakage audit (all): **PASS_WITH_OVERRIDES**

- ⚠️ **AUDIT OVERRIDE ACTIVE: `as_of_date_after_first_game`** (60 rows). Reason: 2014-2025 index values come from end-of-season SP+ finals that include the CFP games being predicted (dataset warning 1). Accepted for Phase A so the pipeline can be built and compared against baselines; historical metrics are inflated. Re-score from end-of-regular-season SP+ to remove.

| check | type | result |
|---|---|---|
| [dev] 1. as_of_date < first CFP game date | hard | OVERRIDDEN |
| [dev] 2. components registered & available_pre_playoff | hard | PASS |
| [dev] 3. no outcome_informed component | hard | PASS |
| [dev] soft: rubric frozen before scoring | soft | WARN |
| [dev] soft: single-component AUC < threshold | soft | PASS |
| [holdout] 1. as_of_date < first CFP game date | hard | OVERRIDDEN |
| [holdout] 2. components registered & available_pre_playoff | hard | PASS |
| [holdout] 3. no outcome_informed component | hard | PASS |
| [holdout] soft: rubric frozen before scoring | soft | WARN |

**[dev] 1. as_of_date < first CFP game date**

- 2014: 4/4 teams have as_of_date 2015-01-12 >= first game 2015-01-01
- 2016: 4/4 teams have as_of_date 2017-01-09 >= first game 2016-12-31
- 2017: 4/4 teams have as_of_date 2018-01-08 >= first game 2018-01-01
- 2018: 4/4 teams have as_of_date 2019-01-07 >= first game 2018-12-29
- 2019: 4/4 teams have as_of_date 2020-01-13 >= first game 2019-12-28
- 2021: 4/4 teams have as_of_date 2022-01-10 >= first game 2021-12-31
- 2022: 4/4 teams have as_of_date 2023-01-09 >= first game 2022-12-31
- 2023: 4/4 teams have as_of_date 2024-01-08 >= first game 2024-01-01
- 2024: 12/12 teams have as_of_date 2025-01-20 >= first game 2024-12-20

**[dev] soft: rubric frozen before scoring**

- off_idx: rubric frozen 2026-12-15, after the scoring date of 56/56 scored rows
- def_idx: rubric frozen 2026-12-15, after the scoring date of 56/56 scored rows
- coach_cfp: rubric frozen 2026-12-15, after the scoring date of 56/56 scored rows
- coach_titles: rubric frozen 2026-12-15, after the scoring date of 56/56 scored rows

**[holdout] 1. as_of_date < first CFP game date**

- 2015: 4/4 teams have as_of_date 2016-01-11 >= first game 2015-12-31
- 2025: 12/12 teams have as_of_date 2026-01-19 >= first game 2025-12-19
- unscored (no composite; excluded from modelling): 2020 alabama, 2020 clemson, 2020 ohio-state, 2020 notre-dame

**[holdout] soft: rubric frozen before scoring**

- off_idx: rubric frozen 2026-12-15, after the scoring date of 16/16 scored rows
- def_idx: rubric frozen 2026-12-15, after the scoring date of 16/16 scored rows
- coach_cfp: rubric frozen 2026-12-15, after the scoring date of 16/16 scored rows
- coach_titles: rubric frozen 2026-12-15, after the scoring date of 16/16 scored rows

**Warnings (soft checks)**

- [dev] Rubric frozen after the scoring/as_of dates of historical rows: the index was designed with knowledge of those seasons' outcomes.
- [holdout] Rubric frozen after the scoring/as_of dates of historical rows: the index was designed with knowledge of those seasons' outcomes.

**Single-component in-sample AUC on dev games** (smell test, direction-agnostic: max(AUC, 1-AUC))

| component | AUC | n games |
|---|---|---|
| off_idx | 0.651 | 35 |
| def_idx | 0.784 | 35 |
| coach_cfp | 0.600 | 35 |
| coach_titles | 0.509 | 35 |
| composite | 0.840 | 35 |

**Manual protocol (not automated, TDD §4):** blind re-score of ≥3 random seasons from pre-playoff sources; see docs/leakage_protocol.md.
