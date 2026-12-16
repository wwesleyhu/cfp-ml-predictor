# Data dictionary

The source is Wesley's *CFP Offense/Defense Index Dataset 2014–2026*. It lives outside the repo on
purpose (docs/decisions.md D1). `scripts/build_data_from_md.py` builds the files below from it
once.

| folder | seasons | read by |
|---|---|---|
| `data/raw/` | dev: 2014, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, plus current: 2026 (team rows only) | every command |
| `data/holdout/` | 2015, 2020, 2025 | **only** `src/cfbm/holdout.py` (`cfbm holdout`, `fit --scope all`, `predict`, `audit --scope all`) |
| `data/processed/` | dev | `model_table.parquet`, written by `cfbm cv` (derived; not committed) |

## The index (dataset §1)

- **Input:** Bill Connelly's SP+ offense rating (points per game; higher is better) and defense
  rating (points allowed; lower is better).
- **Scaling.** Each season is scaled within its own playoff field, with 2.5 index points per
  SP+ point:
  - `off_idx = 100 − 2.5 × (best offense in field − team offense)`
  - `def_idx = 100 − 2.5 × (team defense − best defense in field)`
  - `composite` (= dataset `w_idx`) `= 0.55 × off_idx + 0.45 × def_idx`
- **Comparisons across seasons.** Index levels are only comparable within a season, but a
  *difference* between two teams in the same season is on a fixed scale: Δoff_idx = 2.5·ΔSP+
  offense. Game features are always within-season differences, so `norm=raw` and `norm=global`
  are both meaningful. `norm=season` would need a larger pool of scored teams (D23).
- **No judgment adjustments.** The 2026 `chat_adj_*` columns are not used (D2).

## `team_scores.csv` (one row per team per season)

| column | type | meaning |
|---|---|---|
| season | int | CFP season (2014 = the 2014–15 playoff) |
| team_id | str | lower-case slug, unique within a season (`ohio-state`) |
| team_name | str | display name |
| seed | int | CFP seed (1–4 or 1–12) |
| off_idx | float | offense index (above). Blank = unscored |
| def_idx | float | defense index (above). Blank = unscored |
| coach_cfp | float | the head coach's CFP appearances **before** that season (coach who actually coached the playoff games) |
| coach_titles | float | the head coach's major-college national titles **before** that season |
| composite | float | 0.55·off_idx + 0.45·def_idx (checked within 0.006 on every load) |
| as_of_date | date | when the ratings were current. 2014–2025: the title-game date (end-of-season SP+; leakage, D3). 2026: 2026-12-06 (pre-bowl). Blank for unscored rows |
| in_playoff | bool | always True so far. False is reserved for extra teams scored only for normalization (O2) |
| source | str | rating source code from the dataset: C (cfbtrack), F (Football Study Hall re-run), E (ESPN), EW (Eleven Warriors quoting ESPN), U (cfbupdate, 2026) |

**Unscored rows.** All four 2020 teams are unscored: the off/def split is unavailable (dataset
warning 2). They are kept so the bracket is complete, and their games are excluded from modelling
with a recorded reason.

**Metadata vs components.** Every column that is not metadata must be registered in
`component_registry.yaml`, or the audit fails (hard check 2).

## `games.csv` (one row per CFP game)

| column | type | meaning |
|---|---|---|
| season | int | |
| game_id | str | `{season}-{round}-{n}` |
| round | str | `R1`, `QF`, `SF`, `F` |
| date | date | game date (Wikipedia; 2019 SFs corrected to 2019-12-28, D5) |
| team_1 | str | the **better (lower) seed** |
| team_2 | str | the other team |
| home_team | str | R1 only: the higher seed's campus. Blank = neutral (A3) |
| pts_1, pts_2 | int | final score |
| bowl | str | bowl name or `campus` |
| ot | str | overtime marker if any |

**Target.** `y = 1[team_1 won]`. Features are `team_1 − team_2` differences. Each game is fit as
two mirrored rows with weight ½, so predictions are exactly symmetric (TDD §6).

**Margin (M2).** `pts_1 − pts_2`, capped at ±`margin_cap`.

## `market_lines.csv`

Columns: `game_id, ml_1, ml_2, book, source` (American odds for team_1 and team_2). The file is
currently empty (D7, O3).

## `component_registry.yaml`

Each component has: `name, role (index|context), description, source, available_pre_playoff,
rubric_frozen_on, outcome_informed, notes`. The file also records the composite formula and its
tolerance. See D2 for why K = 4 and why `talent_rk` is excluded.

## `brackets/2026.yaml`

Uses the TDD §8.1 format:
- `teams` maps seed → team_id.
- `tree` nests `F → SF → QF → [bye seed, {R1: [a, b], home: x}]`.
- `first_game_date` drives audit check 1 for the current season.

Verified against the published pairings (D6).

## Game counts

| set | seasons | games | usable |
|---|---|---|---|
| dev | 9 | 35 | 35 |
| holdout | 3 | 17 | 14 (2020 unscored) |
| production fit (`--scope all`) | 12 (11 with games) | 52 | 49 |
