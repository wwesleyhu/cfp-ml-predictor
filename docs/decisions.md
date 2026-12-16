# Design decisions (Phase A)

This file records decisions Claude Code made during Phase A (2026-12-15) where the TDD
(`docs/tdd.md`) or the dataset left something open. Each entry gives the decision, the reason,
and the evidence behind it. Code and config comments cite these entries by number
(`docs/decisions.md D<n>`).

Status values: **closed** (settled), **open** (needs Wesley), **assumption** (a working choice to
revisit).

Numbers are stable IDs cited from code and reports. Entries are grouped by topic, so they are
not in numeric order.

---

## Data

### D1. The data files are built once from the dataset markdown, and the source stays outside the repo (closed)
- `scripts/build_data_from_md.py` parses dataset §2 (teams), §3 (2026 field) and §4 (games) into
  `data/raw/` (dev seasons + 2026) and `data/holdout/` (2015, 2020, 2025). It will not overwrite
  existing files unless given `--force`.
- Integrity checks (all pass):
  - `off_idx`, `def_idx` and `w_idx` recomputed from raw SP+ with the §1 formulas, within 0.006
    (the dataset rounds to 2 dp).
  - Game-table `hi_w`/`lo_w`, `idx_pick` and `seed_pick` match the team table.
  - Per-team `cfp_wins` match the game results.
  - 3 games per 4-team season and 11 per 12-team season.
- **The source markdown stays outside the repository** (`../CFP Offense-Defense Index Dataset
  2014-2026.md`). Its §2, §4, §5 and §7 show holdout-season outcomes. Keeping it out of the repo
  is part of holdout isolation (D14). The Phase B agent must not read files outside the repo
  (AGENTS.md).
- Team ids are lower-case slugs (`ohio-state`). Game ids are `{season}-{round}-{n}`. `team_1` is
  always the better (lower) seed.

### D2. Components: K = 4, and `composite` is a fixed formula (closed; resolves O1)
- The registered components are `off_idx` and `def_idx` (role: index), and `coach_cfp` and
  `coach_titles` (role: context). See `data/raw/component_registry.yaml`.
- `composite = 0.55·off_idx + 0.45·def_idx` (dataset §1, `w_idx`). The registry records this
  formula, and `io.validate_team_scores` enforces it within 0.006 on every load.
- **`talent_rk` is excluded.** It is `NA` for most 2020+ teams and for all of 2026. The dataset
  author also says the 2020–2025 ranks are partly their own reading of a FootballScoop statement
  (dataset §9), so using it would need imputation of an unverified variable.
- **`chat_adj_*` (2026 only) is not used.** These are judgment adjustments that exist only for
  2026. Using them would score 2026 differently from the training years (dataset §3 and §9c say
  the same).

### D3. `as_of_date` is honest, so the leakage audit fails, and the failure is overridden visibly (closed, with a known cost)
- Every 2014–2025 rating is an **end-of-season** SP+ final that already includes the playoff
  games (dataset warning 1). For those rows, `as_of_date` is therefore the title-game date, and
  hard check 1 (`as_of_date < first CFP game`) fails for every historical team. 2026 rows are
  dated 2026-12-06 (dataset §3: ratings after conference championships, before bowls), so they
  pass.
- Options considered:
  - (a) Fake an earlier `as_of_date`. Rejected: it defeats the audit.
  - (b) Stop until the data is re-scored. Rejected: no model before the Dec 18 kickoff.
  - (c) Enable the TDD's config override with a written reason. **Chosen.**
- `config.yaml → audit.overrides.as_of_date_after_first_game` holds the reason. That text
  appears in the header of every report, the audit status reads `PASS_WITH_OVERRIDES`, and
  `cv_report.md` warns that all historical numbers are optimistic.
- **Cost:** absolute dev and holdout metrics are inflated. Relative model comparisons are less
  affected, because every candidate sees the same leakage.
- **Train/predict mismatch:** training features are end-of-season, while the 2026 features are
  pre-bowl. End-of-season ratings already absorb the playoff results, so the fitted slope is
  likely too steep and 2026 probabilities likely too confident.
- **Fix:** re-score 2014–2025 from end-of-regular-season SP+ (dataset ML note, priority 1), then
  disable the override. Nothing else changes.
- The rubric was frozen on 2026-12-15, after the historical seasons were played. The audit's
  soft check reports this as WARN, which is correct.

### D4. 2020 is unscored, and the holdout is not redrawn (closed)
- The 2020 off/def split does not exist in the sources (dataset warning 2), so the four 2020
  teams have blank scores. Their games are excluded from modelling with a recorded reason.
- TDD §7.5 forbids redrawing the holdout, so 2020 stays in it. The holdout therefore has
  **14 scoreable games** (2015: 3, 2025: 11), not 17.
- The production fit (`fit --scope all`) uses 11 seasons with games (2020 contributes nothing).

### D5. Game dates come from Wikipedia, with one correction (closed)
- Dates are needed for audit check 1 (first CFP game per season) and for the bracket file.
- Source: [Wikipedia, List of College Football Playoff games](https://en.wikipedia.org/wiki/List_of_College_Football_Playoff_games)
  (revision 1389989495, raw wikitext, so rowspans are resolved).
- **Correction:** the 2019 semifinals (Peach and Fiesta Bowls) were played on **Dec 28, 2019**,
  as confirmed by [collegefootballplayoff.com](https://collegefootballplayoff.com/sports/2019/12/29/semifinals-1920.aspx)
  and [SI](https://www.si.com/college/2019/12/28/college-football-playoff-history-results-matchups).
  The date in `scripts/build_data_from_md.py:GAME_DATES` is corrected.

### D6. The 2026 bracket tree and home sites were verified (closed; resolves O4)
- `data/raw/brackets/2026.yaml` follows the TDD template.
  - Semifinal 1 is QF1 [No. 1 Georgia vs (8 BYU / 9 Indiana)] against QF4 [No. 4 Wake Forest vs
    (5 Texas / 12 Boise State)].
  - Semifinal 2 is QF2 [No. 2 Utah vs (7 Miami / 10 Texas Tech)] against QF3 [No. 3 Notre Dame vs
    (6 Tennessee / 11 Iowa)].
  - First-round games are at the higher seed's campus.
- Verified against [TheLines (2026-12-08)](https://www.thelines.com/college-football/college-football-playoff-bracket-2026-first-round-matchups-schedule-locations-paths/):
  "The Peach Bowl winner will face the Rose Bowl winner in the Orange Bowl"; "the Fiesta Bowl
  winner faces the Cotton Bowl winner in the Sugar Bowl".
- Cross-checked with the [NBC schedule article](https://www.nbcdfw.com/news/sports/ncaaf/cfp-bracket-schedule-first-round-2026)
  and dataset §6.
- First game: Dec 18, 2026 (Indiana at BYU).

### D7. Market lines are not sourced (open: O3)
- `market_lines.csv` (in raw and holdout) has a header and no rows. B2 and S3 report "not
  evaluable". No free source of historical CFP closing moneylines was verified in the time
  available.
- Adding lines later needs no code change. The schema is validated, `baselines.devig` de-vigs
  proportionally, and B2 is evaluated on whichever games have lines.

### D23. Within-season normalization is ineligible (open: O2)
- `norm=season` needs at least 12 scored teams in every season (`normalization.season_min_pool`,
  TDD §5.2). Only the bracket teams are scored: 4 per season, 12 in 2024.
- The CV grid therefore drops `season` automatically and records why. This holds in
  `cv_report.md` and in every experiment run.
- Scoring extra non-playoff teams would unlock it, but the D3 leakage issue would apply to those
  scores too.

---

## Models and estimation

### D8. Home-field prior: γ₀ and λ_γ (closed)
- **γ₀.** The TDD §6.4 defaults are 0.25 (logit) and 2.5 points (M2). Research put college
  football home-field advantage at about 2.5–3 points:
  - [Action Network](https://www.actionnetwork.com/ncaaf/home-field-advantage-college-football-spread-betting)
    (books use 2.5–3);
  - [VSiN](https://vsin.com/college-football/determining-college-football-true-home-field-advantage/)
    (~2.6);
  - [Wharton Sports Business](https://wsb.wharton.upenn.edu/?p=9411) (~2.8).
  The TDD defaults are therefore kept.
- **λ_γ.** The penalty λ_γ(γ−γ₀)² is a Gaussian prior with sd τ when λ_γ = 1/(2τ²). With
  τ = γ₀ (a prior as wide as the effect itself), λ_γ = 8.0 (logit) and 0.08 (points). These
  values are in the Phase B search range [1e-2, 1e2].
- Only 4 dev games have a home team, so γ is mostly its prior. `cv_report.md` reports
  sensitivity at γ₀ × {0, 1, 2}, and `predict` reports it per first-round game.

### D9. How M2 is fitted (closed)
- M2 minimizes the exact weighted Gaussian NLL in (β, γ, σ). See `models.py` docstring.
- For fixed σ the problem is weighted ridge with no intercept, solved in closed form. For fixed
  (β, γ), σ² is the weighted residual variance. The solver alternates the two to a fixed point
  and falls back to `brentq` on the σ equation.
- `tests/test_models.py` checks the result against multi-start L-BFGS on the same loss (TDD §11
  "M2 closed form").
- `sigma_loo` drops one *game* at a time (both mirrored rows), using the Woodbury identity
  e₍g₎ = (I − H_gg)⁻¹ e_g. It is checked against brute-force refits.
- M0/M1 use L-BFGS-B with an analytic gradient, then a Newton polish step. The convergence
  check is scale-relative (|g| ≤ 1e-7·scale), because an absolute tolerance falsely failed at
  raw feature scale.

### D10. Final hyperparameters come from plain LOSO on all dev seasons (closed)
- Nested LOSO (9 outer folds × 8 inner) estimates how well the *selection procedure* performs.
  The final hyperparameters come from running that procedure once on all 9 dev seasons (plain
  LOSO), following [Cawley & Talbot (2010), JMLR 11:2079–2107](https://jmlr.csail.mit.edu/papers/v11/cawley10a.html).
- The selection loss of that final LOSO is optimistic, and reports label it as such.
- The grid is ordered most-regularized first, so `argmin` ties break toward the simpler setting.

### D11. Metrics and CIs (closed)
- Metrics are pooled per game: each of the 35 dev games is scored once, out of fold.
- Deltas get a 90% season-block bootstrap CI (B = 10,000) over the out-of-fold per-game losses.
- Every comparison against a given baseline uses the same RNG stream (keyed by the baseline
  only), so all models and `cfbm experiment` runs are compared on identical season resamples.
  As a result, `cfbm experiment` on the Phase A config reproduces the `cfbm cv` CIs exactly.
- Accuracy is reported and never used to decide anything (TDD §9).

### D12. Calibration (S2) (closed)
- The reliability diagram uses the favourite orientation (p ≥ 0.5) and 5 equal-width bins on
  [0.5, 1].
- Its bands are 90% consistency bands from Bröcker & Smith (2007),
  [doi:10.1175/WAF993.1](https://doi.org/10.1175/WAF993.1): outcomes are drawn from the model's
  own probabilities within each bin, giving the range of observed rates that is consistent with
  perfect calibration.
- "No systematic overconfidence" is checked with the logistic calibration slope and its
  season-block CI. The model counts as overconfident if the CI's upper bound is below 1.

### D17. Complexity order (closed)
- The TDD §7.4 and §15.4 tie-break needs a definition of "simpler". It is lexicographic:
  (model in the order M0 < M1 < M2, number of coefficients, `rest_bye`, `sigma_loo`). See
  `experiment.complexity_key`.

### D16. Definition of the rest/bye feature (closed; flag off by default)
- rb = 1[first game of the season for team_1] − 1[first game of the season for team_2].
- It is non-zero only when a bye team meets a first-round winner, which happens in 12-team
  quarterfinals: about 4 dev games and 8 overall. Bracket inference uses the same definition.
- Whether it helps is a Phase B question (`flags.rest_bye`).

### D22. Bootstrap intervals with only ~9–12 seasons (closed, with a documented limitation)
- The TDD §11 recovery test simulated 52 games over 12 seasons with known β and γ. In it, the
  nominal-90% **percentile** season-block bootstrap interval covered the true β only **0.81**
  (M0) and **0.82** (M2) of the time (R = 300–400 replications), below the ≥ 0.85 requirement.
- Diagnosis:
  - M0's small-sample logistic MLE is biased away from zero (+9%). A percentile interval carries
    that bias over instead of correcting it: misses were 13% low and 5.5% high.
  - For M2, the bootstrap SD understates the true sampling SD (ratio ≈ 0.91). This is the
    few-cluster problem: a pairs-cluster bootstrap with few clusters is too narrow.
- Fix for **parameter** intervals (`bootstrap.small_g_interval`): θ̂ ± t₍G−1₎ · √(G/(G−1)) ·
  SD_boot. This follows [Cameron & Miller (2015), J. Human Resources 50(2), §VI](https://escholarship.org/content/qt1jq5d0pq/qt1jq5d0pq.pdf),
  which advises "at a minimum use T(G − 1) critical values" with residuals scaled by
  √(G/(G−1)), and notes that a plain pairs-cluster bootstrap "did not eliminate test
  over-rejection" ([Cameron, Gelbach & Miller 2008](https://www.nber.org/papers/t0344)).
  Measured coverage: **0.93 (M0), 0.88 (M2)**, a pass. `tests/test_recovery.py` is that test.
- **Bracket probability bands are unchanged.** They remain the 5th–95th percentiles TDD §8.4
  specifies. They are probably narrower than nominal, and every prediction report and the model
  card say so.
- A wild-cluster bootstrap-t would be the next step if tighter coverage matters (Cameron &
  Miller §VI.C). It is out of scope for v1.

### D13. The bootstrap draws only seasons with usable games (closed)
- 2020 has no usable game, so resampling it would only shrink the effective sample at random.
  The production bootstrap draws from the 11 seasons with games.
- Each replicate refits with the production hyperparameters fixed. The time-decay anchor is
  T = max(drawn season). Normalization statistics come from the drawn seasons, duplicates
  included.

---

## Bracket inference

### D19. Quarterfinals onward are neutral, including Georgia in Atlanta (assumption A3)
- No. 1 Georgia plays its quarterfinal in the Peach Bowl (Atlanta), a de facto home game. TDD
  assumption A3 treats every game from the quarterfinals on as neutral. Changing that would add
  a home term with no training data behind it: no past CFP game outside R1 is coded as home.
- The model card lists this assumption. `gamma_sensitivity.csv` shows how much γ matters in R1.

### D21. A Monte Carlo cross-check miss is a warning (closed)
- `mc_check` flags any title probability more than 3 SE from the exact recursion. With 12 teams
  this has a family-wise false-alarm rate of about 3%, even with correct code. Across 40 seeds at
  N = 100k, z had mean ≈ 0, SD ≈ 1, and no exceedances.
- A miss in `cfbm predict --mc-check` therefore prints a warning and is recorded in the report.
  It does not fail the run. The exact recursion is the answer, and Monte Carlo is only a check.
- The test suite asserts the TDD's 3-SE agreement on a fixed seed.

---

## Process, guards and tooling

### D14. Holdout guard (closed)
- Only `src/cfbm/holdout.py` names `paths.holdout_dir`, and only `cli.py` imports it. Grep and AST
  tests enforce both (`tests/test_holdout_isolation.py`).
- Dev loaders refuse any holdout season.
- `cfbm holdout` appends to `outputs/holdout_ledger.jsonl` and refuses to run a second time
  unless given `--i-know-this-burns-the-holdout`. If that flag is used, every later report says
  the holdout is burned.
- `fit --scope all` refuses until the holdout is scored, and requires the frozen spec's hash to
  equal the one in `model_dev.json`. The only exception is the flag
  `--i-know-the-holdout-is-unscored`, which is recorded in the outputs.
- `predict` requires `model.json` with scope `all`, built from the same data hash.

### D15. Deterministic run IDs and RNG streams (closed)
- Run IDs are content hashes of the inputs that define a run (`kind-<12 hex>`). Timestamps
  appear only in ledgers.
- RNG streams are `default_rng([seed, crc32(label)…])`, one per purpose.
- Reruns are bit-identical. `tests/test_cli_flow.py` checks this, and the real-data `cfbm cv`
  was rerun and diffed.

### D18. Trial budget accounting (closed; O6 = TDD defaults)
- 60 trials. `ok`, `failed` and `rejected` runs count toward the budget, because TDD §15.2 says
  "counts every run, including failed ones". `refused` runs don't count: budget exhausted, search
  space modified, or the reserved name reused.
- `phase_a_baseline` is reserved, runs once, and is free.
- `cfbm experiment --check` validates a config without running it or writing a ledger line.
- The agent may *propose* search-space additions in `experiments/proposals.md`. Only Wesley adds
  them (`scripts/relock_search_space.py`, logged in `experiments/search_space_changes.md`).

### D20. Additions beyond the TDD interface (closed)
- `src/cfbm/pipeline.py` orchestrates the CLI commands, so `cli.py` stays thin.
- `cfbm ledger` (read-only) prints the trial ledger and the remaining budget.
- `cfbm experiment --check` is described in D18.
- `cfbm audit --scope dev|all`: the default is `all` (TDD §10.3: dev + holdout files). The agent
  has no reason to run it, because every experiment re-audits the dev data itself.

### D24. Environment: Python 3.13, uv, and the `./cfbm` launcher (closed)
- `uv` creates the venv as a hidden directory on macOS. Python 3.13 skips `.pth` files with the
  `hidden` flag, so the editable install silently disappears (`ModuleNotFoundError: cfbm`).
- Mitigations:
  - `./cfbm` re-execs under `.venv/bin/python` and puts `src/` on `sys.path`.
  - pytest uses `pythonpath = ["src"]`.
  - `scripts/setup_env.sh` clears the flag with `chflags nohidden`.
- Dependencies are pinned in `requirements.lock` (`uv pip freeze`).
