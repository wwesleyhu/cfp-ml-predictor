# Leakage protocol

The leakage audit (TDD §4) has an automated part, `cfbm audit`, and a manual part that no code can
do. This file describes both and records where things stand today.

## Automated checks (`cfbm audit`, blocking)

| # | check | type | today |
|---|---|---|---|
| 1 | every scored row has `as_of_date` before the season's first CFP game | hard | **OVERRIDDEN** for 2014–2025 (D3) |
| 2 | every non-metadata column is registered with `available_pre_playoff: true` | hard (no override) | PASS |
| 3 | no component is flagged `outcome_informed: true` | hard | PASS |
| soft | rubric frozen before the scoring date | soft | WARN: the rubric was written in 2026 with past seasons known |
| soft | no single component has in-sample AUC ≥ 0.90 on dev games | soft | PASS (composite 0.84, def 0.78, off 0.65, coach_cfp 0.60, coach_titles 0.51) |

Overrides live in `config.yaml → audit.overrides` and need a written reason. When one is active,
the status is `PASS_WITH_OVERRIDES`, and the override and its reason appear in the header of every
report, model file and prediction CSV.

## The known leak (why check 1 is overridden)

Every 2014–2025 SP+ value is an end-of-season final. Those ratings already include the CFP games
the model is trying to predict, so the index "knows" part of the answer. The effects:

- Dev and holdout log loss and Brier are **optimistic**.
- The fitted slope β is probably **too steep**: end-of-season ratings separate teams in the
  direction of the playoff results. Since the 2026 inputs are pre-bowl, 2026 probabilities are
  probably **too confident**.
- Comparisons between models (M0 vs M1 vs M2, Phase B configs) are less affected, because every
  candidate sees the same leak. They are still not immune.

### How to remove it

1. For each season 2014–2025, get SP+ as of the **end of the regular season / conference
   championships** (before bowls). The dataset's ML note lists this as priority 1.
   - Archived "SP+ after championship week" articles (ESPN) are the natural source.
   - Wayback Machine snapshots of cfbtrack/cfbupdate taken before each season's first CFP game
     are another.
2. Recompute `off_idx`, `def_idx` and `composite` with the same §1 formulas, and set
   `as_of_date` to the snapshot date.
3. Rebuild the data files. Re-run `scripts/build_data_from_md.py --force` on an updated markdown,
   or edit the CSVs directly; `io.validate_team_scores` checks the formula.
4. Set `audit.overrides.as_of_date_after_first_game.enabled: false` and run `cfbm audit`. Check 1
   must now PASS on its own.
5. Re-run Phase A (`cfbm cv`). Results will change. If the holdout has already been scored, that
   result was earned under the leaky data; record that in the ledger notes rather than
   re-scoring (TDD §7.5).

## Manual blind re-score (TDD §4, not automated)

The purpose is to show that the index can be scored without knowing outcomes.

1. Pick at least 3 seasons at random with a seeded RNG, for example
   `numpy.random.default_rng(20261215).choice(dev_seasons, 3, replace=False)`. Write down the
   draw before looking at anything.
2. A scorer re-scores those seasons' teams using **only** sources dated before that season's first
   CFP game: archived pre-bowl SP+ pages, conference-championship-week articles.
   - The scorer must not look at playoff results while scoring.
   - The scorer records the source URL and its date for every number.
3. Compare the re-scored `composite` with the stored values. Differences show how much
   end-of-season information is in the stored index.
4. Put the comparison in a short note under `docs/` and link it from `decisions.md`.

This has **not** been done for v1 (time). It is the cheapest way to measure the D3 leak before
fully re-scoring.

## Holdout isolation (TDD §7.5), enforced in code

- `data/holdout/` is read only by `src/cfbm/holdout.py`. Only `cli.py` imports that module.
  Grep and AST tests enforce both (`tests/test_holdout_isolation.py`).
- The holdout ledger (`outputs/holdout_ledger.jsonl`) is single-shot: a second scoring needs
  `--i-know-this-burns-the-holdout`, and that is reported forever after.
- The source dataset markdown lists holdout outcomes and stays **outside** the repo (D1). Agents
  are told never to read outside the repo (AGENTS.md).
