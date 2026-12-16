# TDD: CFB Playoff Win-Probability Model

| | |
|---|---|
| **Author** | Wesley Hu |
| **Status** | Draft v2 (adds holdout seasons, §7.5, and an agent experiment phase, §15) |
| **Date** | 2026-12-15 |
| **Project** | cfb playoffs ml model |

---

## 1. Overview

We want a calibrated win probability for every possible matchup in the current College Football Playoff bracket, and from those, each team's probability of reaching every round and winning the title.

The input is a hand-built **team-score index**. Wesley scored every team in every past CFP bracket (2014–2025) using a fixed set of observations and assumptions. The model learns how a difference in index scores maps to game outcomes in historical playoff games, then applies that mapping to the current bracket.

### 1.1 Goals
- G1. Learn the mapping from index-score gap to win probability (plus home field) from historical CFP games.
- G2. Produce **calibrated** P(win) for every pairwise matchup in the current bracket, with uncertainty intervals.
- G3. Produce exact per-team P(QF), P(SF), P(Final), P(Title).
- G4. Measure honestly whether the index adds signal beyond seeding and the betting market.

### 1.2 Non-goals
- Predicting point spreads for betting execution. The margin model is a way to extract more information, not a product.
- Live in-game updating.
- Automated scoring of teams. The index stays hand-built, and this system consumes it.
- Deep or high-capacity models. With about 52 labeled games they are ruled out unless they beat the baselines in CV (§7).

### 1.3 Key constraints
- **Small sample.** About 52 games: roughly 30 from the 4-team era (2014–2023) and 22 from the 12-team era (2024–2025). Every design choice favors low variance.
- **Leakage risk.** The index was built with knowledge of history. If any part of it is contaminated by outcomes, every downstream number is overconfident.
- **Format shift.** 4-team to 12-team means more games per season, first-round campus home games, and byes for the top 4 seeds.
- **Locked holdout.** Three seasons (2015, 2020, 2025; about 17 games) are kept out of all development and tuning, and are scored once at the end (§7.5). Development, CV and agent experiments use the other 9 seasons (about 35 games).

---

## 2. Terminology

| Term | Meaning |
|---|---|
| Season *t* | The CFP bracket played after the regular season of year *t* |
| Index / score vector **x** | The team's hand-built score: K components plus a composite *s* |
| Δ**x** | **x**_A − **x**_B for a game oriented as A vs B |
| μ | Latent strength gap: μ = βᵀΔ**x** + γ·h |
| h | Home indicator: +1 if A is home, −1 if B is home, 0 if neutral |
| LOSO | Leave-one-season-out cross-validation |

---

## 3. Data specification

### 3.1 Input files

All files are hand-maintained in `data/raw/`.

**`team_scores.csv`**: one row per team per season.

| Column | Type | Notes |
|---|---|---|
| season | int | e.g. 2019 |
| team_id | str | Canonical slug, e.g. `ohio-state` |
| seed | int | CFP seed (1–4 or 1–12) |
| c_1 … c_K | float | Index components |
| composite | float | Composite index score *s* |
| as_of_date | date | Latest date of any information used in this team's score |
| in_playoff | bool | True for bracket teams; False for extra teams scored only for normalization (§5.2) |

**`games.csv`**: one row per played CFP game.

| Column | Type | Notes |
|---|---|---|
| season | int | |
| game_id | str | `{season}-{round}-{n}` |
| round | enum | `R1`, `QF`, `SF`, `F` |
| date | date | |
| team_1, team_2 | str | Any order |
| home_team | str / null | Set only for R1 campus games |
| pts_1, pts_2 | int | Final score |

**`market_lines.csv`** (for the baseline): closing moneylines `ml_1` and `ml_2` per `game_id`. If a line is missing, that game is excluded from the market comparison only.

**`component_registry.yaml`**: one entry per index component, used by the leakage audit (§4).
```yaml
- name: c_1
  description: "..."
  source: "..."
  available_pre_playoff: true
  rubric_frozen_on: 2026-12-15
  outcome_informed: false   # true if its definition or weight was tuned after seeing playoff results
```

**`brackets/2026.yaml`**: the current bracket as a tree (§8.1).

### 3.2 Derived game table (model-ready)

Each played game becomes **two oriented rows**, one with team_1 as A and one with team_2 as A. Each row has sample weight 0.5, so every game counts once in total.

| Column | Definition |
|---|---|
| season, game_id, round | |
| dx_1 … dx_K, ds | Normalized component and composite differences (A − B) |
| h | +1 / 0 / −1 |
| y | 1 if A won |
| m | pts_A − pts_B, capped to [−C, C] |
| w | Time-decay weight × 0.5 |

Every feature is antisymmetric under A↔B, so the two rows of a game are exact mirrors. The tests in §11 check this.

---

## 4. Leakage audit (blocking step)

The pipeline refuses to fit if the audit fails.

**Hard checks** (each one fails the run):
1. `as_of_date` comes before that season's first CFP game date, for every playoff team.
2. Every component in `team_scores.csv` exists in `component_registry.yaml` with `available_pre_playoff: true`.
3. No component has `outcome_informed: true` unless an explicit override flag is set. If the override is used, it appears in every report header.

**Soft checks** (warnings in the report):
- The rubric changed after scoring began (`rubric_frozen_on` later than the scoring dates).
- Any single component predicts outcomes suspiciously well in-sample, for example an AUC near 1 on its own. Treat this as a smell test, not proof.

**Manual protocol** (documented, not automated): for at least 3 seasons chosen at random, re-score the bracket blind, from pre-playoff sources only, without looking at results. Compare with the stored scores. A large disagreement means the historical index carries hindsight.

---

## 5. Feature engineering

### 5.1 Differences and orientation
Δ**x** = **x**_A − **x**_B and Δs = s_A − s_B, computed after normalization.

### 5.2 Normalization (chosen by CV)

| Option | Definition | Note |
|---|---|---|
| `global` | z-score using the mean and sd over all teams and seasons | Stable, but assumes the index scale doesn't drift across years |
| `season` | z-score within a season | **Unstable in 4-team seasons (n = 4).** Only allowed if `in_playoff = False` teams are scored to bring each season's pool to at least ~12 teams |
| `raw` | No scaling | Valid only if the rubric is already on a fixed scale |

The default is `global`. The `season` option becomes eligible automatically once enough extra teams are scored for each season.

Normalization statistics are computed **inside each training fold** and then applied to the held-out season, so the held-out season never informs them.

### 5.3 Context features
- **h (home):** non-zero only for R1 campus games, which means only the 2024+ seasons (about 8 games). γ will be poorly identified, so it gets a regularized prior toward a modest positive value (§6.4).
- **Rest/bye:** off by default. Bye status is almost perfectly collinear with seed and with the score gap in QF games, and it varies in only about 8 games. It can be enabled as an experiment flag.

### 5.4 Time-decay weights
w_t = 0.5^((T − t)/H), where T is the most recent training season and H is the half-life. Weights are rescaled so Σw equals the number of games. H ∈ {2, 4, 8, ∞} is tuned by CV; H = ∞ means no decay.

---

## 6. Models

All models share one structure: the latent gap is **μ = βᵀΔ𝐱 + γ·h, with no intercept**. A zero intercept is what makes P(A beats B) + P(B beats A) = 1 hold exactly.

### 6.1 M0: composite logistic (baseline)
P(y=1) = σ(β·Δs + γ·h). This has 2 parameters.

### 6.2 M1: component logistic
P(y=1) = σ(βᵀΔ𝐱 + γ·h), where β has K entries. Ridge penalty. Use this only if K is small relative to n; as a rule of thumb, K ≤ 6 before it needs heavy shrinkage.

### 6.3 M2: margin model (probit link)
- Model: m ~ N(μ, σ²), where m is the margin capped at ±C.
- Win probability: P(y=1) = Φ(μ/σ).
- Rationale: margin carries much more information per game than W/L. This matters at n ≈ 52.
- C ∈ {21, 28, 35} is tuned by CV. Capping limits the leverage of blowouts, which say little more than a decisive win.
- Known simplification: the capped margin is treated as Gaussian. A Tobit/censored likelihood is the v2 upgrade if residual diagnostics show a pile-up at ±C.

### 6.4 Priors and regularization
- Ridge on β with strength λ, tuned by CV.
- γ gets a Gaussian penalty centered on γ₀ rather than zero:
  - M0/M1 (logit scale): γ₀ = 0.25, about a 56% win probability between otherwise even teams.
  - M2 (points): γ₀ = 2.5 points.
  - These are rough conventional home-field priors. They are configurable and documented as assumptions.

### 6.5 Escalation rule
Nothing more complex than M2 (interactions, GBMs, neural nets) is added unless it beats the best of M0–M2 in outer LOSO log loss **and** the bootstrap CI on that difference excludes 0. Otherwise the simpler model wins.

---

## 7. Objectives, optimization, model selection

### 7.1 Loss functions

**M0 / M1: weighted binary cross-entropy**

L(β, γ) = −Σᵢ wᵢ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ] + λ‖β‖² + λ_γ (γ − γ₀)²

**M2: weighted Gaussian NLL on capped margin**

L(β, γ, σ) = Σᵢ wᵢ [ log σ + (mᵢ − μᵢ)² / (2σ²) ] + λ‖β‖² + λ_γ (γ − γ₀)²

For fixed σ this is weighted ridge regression with no intercept, which has a closed-form solution. σ̂² is the weighted residual variance. Optionally, σ̂² can be computed from LOO residuals to avoid in-sample shrinkage of σ, which would make probabilities overconfident.

### 7.2 Optimization
- M0/M1 are convex and solved with L-BFGS (`scipy.optimize.minimize`) using analytic gradients.
- M2 is solved in closed form for β and γ, then σ.
- Each fit takes milliseconds, so the whole CV and bootstrap grid runs on a laptop.

### 7.3 Cross-validation
All CV runs only on the **9 development seasons**: 2014, 2016–2019 and 2021–2024. The holdout seasons from §7.5 never enter it.
- **Outer loop:** LOSO over the 9 dev seasons. This produces the development metrics used for model and hyperparameter decisions.
- **Inner loop:** LOSO over the 8 remaining dev seasons. This selects the hyperparameters {λ, H, normalization, C} per outer fold.
- Nested CV is required because hyperparameter selection on ~52 games is itself a source of overfitting.
- Hyperparameter grid:
  - λ ∈ logspace(−3, 2, 11)
  - H ∈ {2, 4, 8, ∞}
  - norm ∈ {global, season*, raw}, where *season* is included only if eligible (§5.2)
  - C ∈ {21, 28, 35} (M2 only)

### 7.4 Final model selection
1. The primary metric is outer-LOSO **log loss on W/L**, the common currency across M0, M1 and M2.
2. Pick the model with the lowest log loss.
3. **Tie-break:** if the bootstrap CI on the log-loss difference against a simpler model includes 0, pick the simpler model.
4. Freeze the chosen model specification and hyperparameters, fit on the 9 dev seasons, and score it **once** on the holdout (§7.5).
5. After the holdout is scored, refit the frozen specification on **all 12 seasons**. This refit is the production model for the current bracket, because 2025 is the most relevant season and must not be wasted. Hyperparameters stay frozen; they are not re-tuned with the holdout included.

### 7.5 Locked holdout seasons

| Season | Format | Games (approx.) | Why |
|---|---|---|---|
| **2025** | 12-team | 11 | Forward-in-time test in the deployment format (12 teams, home games, byes). Closest thing to predicting the current bracket |
| **2015** | 4-team | 3 | Seeded random draw from 2014–2018 |
| **2020** | 4-team | 3 | Seeded random draw from 2019–2023 |

**Selection rule:** the most recent season is always held out as a forward test. The two 4-team seasons were drawn with `numpy.random.default_rng(20261215)`, one from each half of the 4-team era, so the 4-team holdout covers both early and late years. The draw was committed before any modeling. It must not be redrawn because the result looks inconvenient. For example, 2020 was a COVID-shortened season; that makes it a stress test and is not a reason to swap it out.

**Why 2024 stays in dev rather than 2025:** holding out both 12-team seasons would leave zero home-field games in training, and γ would come entirely from its prior. Keeping 2024 in dev gives about 4 home games to learn from. With 2025 held out, the time-decay anchor T is 2024 during development.

**Rules:**
- The holdout lives in separate files, `data/holdout/`, and is loaded only by `cfbm holdout` (§10.3).
- `cfbm holdout` runs once against a frozen `model.json`. Each run is appended to `outputs/holdout_ledger.jsonl` with a timestamp, the model hash and the results. If the ledger already has an entry, the command refuses to run unless `--i-know-this-burns-the-holdout` is passed. If that flag is used, every report says so.
- Normalization stats for the holdout evaluation come from the dev seasons only.
- **What the holdout can and can't tell you:** about 17 games is small, and the log loss on it will have a wide CI. It's a check for gross overfitting and miscalibration, not a precise performance estimate. Report it next to the dev LOSO numbers along with the bootstrap CI (resampling games within holdout seasons, because there are only 3 seasons).
- **Failure rule:** if the holdout log loss is worse than the seed baseline B1 on the same games, the model ships anyway but with a prominent warning. You don't go back and re-tune against the holdout. If you re-tune anyway, the holdout is spent, and that's recorded in the ledger.

---

## 8. Inference: bracket engine

### 8.1 Bracket representation

The bracket is a binary tree in YAML. Leaves are teams. Internal nodes are games with an optional `home: <team_or_slot>` and a `round` label. The default 12-team template:

```yaml
season: 2026
teams: {1: team_a, 2: team_b, ..., 12: team_l}   # seed -> team_id
tree:
  F:
    SF1:
      QF1: [seed_1, {R1: [seed_8, seed_9], home: seed_8}]
      QF4: [seed_4, {R1: [seed_5, seed_12], home: seed_5}]
    SF2:
      QF2: [seed_2, {R1: [seed_7, seed_10], home: seed_7}]
      QF3: [seed_3, {R1: [seed_6, seed_11], home: seed_6}]
```

The QF→SF pairing above must be **checked against the official 2026 bracket** before running. The engine takes the tree from config and does not hard-code it.

### 8.2 Pairwise matrix
Compute P[i, j] = P(i beats j | neutral site) for every pair of the 12 teams. Apply the home adjustment per node: R1 nodes use h, later rounds use h = 0.

### 8.3 Exact recursion
For each node *v* with children L and R, let W_v(t) be the probability that team *t* wins node *v*:

W_v(t) = W_L(t) · Σ_{u ∈ R} W_R(u) · P_v(t, u),  for t ∈ L

The formula is symmetric for t ∈ R. A leaf has W = 1 for its team. Cost is O(n²) per node, so trivial at this size.

Outputs:
- P(reach QF): 1 for the bye teams, W_{R1}(t) for the others
- P(reach SF) = W_QF(t)
- P(reach Final) = W_SF(t)
- P(Title) = W_F(t)

### 8.4 Uncertainty
- **Season-block bootstrap**, B = 1000:
  1. Resample the 12 seasons with replacement.
  2. Refit the chosen model with the production hyperparameters fixed.
  3. Recompute P and W.
- Report the median and the 5th/95th percentiles for every game probability and every advancement probability.
- Point estimates come from the full-data fit. Bootstrap intervals are reported next to them, not substituted for them.
- Bootstrapping at the season level keeps within-season dependence intact, because teams and index scale are shared within a season.

### 8.5 Monte Carlo cross-check
Simulate N = 100k brackets from P. Each title probability must match the exact recursion within 3 standard errors. This exists for testing, not production.

---

## 9. Evaluation & baselines

All baselines are evaluated on the same outer-LOSO dev folds **and** on the holdout (§7.5).

| Baseline | Definition |
|---|---|
| B0 Coin flip | p = 0.5 (log loss = ln 2 ≈ 0.693) |
| B1 Seed | p = σ(α·(seed_B − seed_A)), with α fit in-fold |
| B2 Market | De-vigged closing moneyline: p_A = q_A / (q_A + q_B), q = implied probability. No fitting. Evaluated on the subset of games with lines |

**Metrics:** log loss (primary), Brier score, a reliability diagram (5 bins, given n), and accuracy (reported but never used for decisions).

**Success criteria:**
- S1. The chosen model beats B1 on dev outer-LOSO log loss. Without this, the index adds nothing beyond seeding.
- S1b. On the holdout, the chosen model is no worse than B1. Because n is about 17, this is judged by its point estimate with the CI reported, not by significance.
- S2. Calibration: binned observed vs. predicted within the bootstrap bands, with no systematic overconfidence.
- S3. The comparison to B2 is reported honestly. Matching the market is a strong result at this n. Beating it by a non-significant margin is reported as "indistinguishable".

**Statistical note:** with about 52 games, the SE of the mean log-loss difference is large. Every model-vs-baseline delta is reported with a 90% season-block bootstrap CI.

---

## 10. System architecture

### 10.1 Repo layout
```
cfb-playoff-model/
├── config.yaml
├── data/
│   ├── raw/           # dev seasons: team_scores.csv, games.csv, market_lines.csv,
│   │                  # component_registry.yaml, brackets/2026.yaml
│   ├── holdout/       # 2015, 2020, 2025 only; loaded only by `cfbm holdout`
│   └── processed/     # model_table.parquet (dev only)
├── experiments/
│   ├── search_space.yaml   # pre-registered, locked before Phase B (§15)
│   ├── ledger.jsonl        # one line per experiment run, append-only
│   └── runs/<run_id>/      # config, metrics, plots per run
├── AGENTS.md               # rules for the Antigravity agent (§15.3)
├── src/cfbm/
│   ├── io.py          # load + schema validation
│   ├── audit.py       # leakage audit (§4)
│   ├── features.py    # orientation, normalization, weights (§5)
│   ├── models.py      # M0, M1, M2 (§6–7)
│   ├── baselines.py   # B0–B2 (§9)
│   ├── cv.py          # nested LOSO, selection (§7.3–7.4)
│   ├── bracket.py     # tree parsing, exact recursion, MC check (§8)
│   ├── bootstrap.py   # season-block bootstrap (§8.4, §9)
│   ├── report.py      # tables, reliability plot, model card
│   ├── experiment.py  # config-driven run harness + ledger (§15)
│   ├── holdout.py     # one-shot holdout evaluation + ledger guard (§7.5)
│   └── cli.py         # `cfbm audit|cv|experiment|fit|holdout|predict|report`
├── tests/
└── outputs/
```

### 10.2 Core interfaces
```python
class WinProbModel(Protocol):
    def fit(self, X: np.ndarray, h: np.ndarray, y: np.ndarray,
            m: np.ndarray | None, w: np.ndarray) -> "WinProbModel": ...
    def mu(self, dX: np.ndarray, h: np.ndarray) -> np.ndarray: ...
    def predict_proba(self, dX: np.ndarray, h: np.ndarray) -> np.ndarray: ...
    @property
    def params(self) -> dict: ...

def build_model_table(scores: pd.DataFrame, games: pd.DataFrame,
                      norm: str, half_life: float, cap: int,
                      norm_stats: NormStats | None = None) -> pd.DataFrame: ...

def nested_loso(table: pd.DataFrame, model_cls: type, grid: dict) -> CVResult: ...

def pairwise_matrix(model: WinProbModel, teams: pd.DataFrame) -> np.ndarray: ...

def bracket_probs(tree: BracketNode, P: np.ndarray,
                  home_adj: Callable) -> pd.DataFrame: ...

def season_bootstrap(table, model_cls, hparams, tree, teams, B=1000,
                     seed=0) -> BootstrapResult: ...
```

### 10.3 CLI flow
```
cfbm audit                     # blocking; exits non-zero on failure (dev + holdout files)
cfbm cv                        # nested LOSO on dev seasons -> outputs/cv_report.md
cfbm experiment --config X     # one experiment run on dev seasons -> experiments/ledger.jsonl
cfbm fit --scope dev           # fit frozen spec on dev -> outputs/model_dev.json
cfbm holdout                   # ONE-SHOT: score model_dev.json on 2015/2020/2025
cfbm fit --scope all           # refit frozen spec on all 12 seasons -> outputs/model.json
cfbm predict                   # current bracket -> game_probs.csv, team_advancement.csv
cfbm report                    # model card, reliability plot, bootstrap CIs, holdout result
```

### 10.4 Outputs
- `game_probs.csv`: team_A, team_B, round_possible, p, p_lo, p_hi, μ. Covers all pairs that can actually meet.
- `team_advancement.csv`: team, seed, P_QF, P_SF, P_F, P_title, each with lo/hi bounds.
- `cv_report.md`: per-model outer log loss, Brier, deltas vs. baselines with CIs, chosen hyperparameters per fold.
- `model.json`: parameters, hyperparameters, normalization stats, data hash, audit status.
- `reliability.png`.

Every output carries a run ID, a data hash, and the audit status.

---

## 11. Testing plan

| Test | Assertion |
|---|---|
| Symmetry | For every model, P(A, B) + P(B, A) = 1 to 1e-12 |
| Orientation | The two oriented rows of each game have negated features and flipped labels |
| Fold isolation | No season appears in both train and test. Normalization stats are computed without the held-out season |
| Holdout isolation | No code path other than `holdout.py` reads `data/holdout/`; enforced by an import/grep test. `cv`, `experiment` and `fit --scope dev` fail if a holdout season appears in their input |
| Holdout ledger | A second `cfbm holdout` run without the override flag exits non-zero |
| Experiment ledger | Every `cfbm experiment` run appends exactly one ledger line. Configs outside `search_space.yaml` are rejected |
| Audit | Synthetic `as_of_date` after kickoff → audit fails. `outcome_informed: true` without override → fails |
| Gradient | Analytic gradients for M0/M1 match finite differences (rtol 1e-6) |
| M2 closed form | Matches a generic optimizer on the same loss |
| Bracket mass | At every node Σ_t W_v(t) = 1. Advancement probabilities are monotone non-increasing by round |
| Deterministic bracket | If P is 0/1 by seed, the top seed wins with probability 1 |
| Recursion vs MC | Title probabilities agree within 3 SE at N = 100k |
| Recovery | On synthetic data generated with known β and γ (n = 52, 12 seasons), the fitted values fall within bootstrap CIs in ≥ 85% of replications |
| Reproducibility | A fixed seed gives bit-identical outputs |

---

## 12. Risks & mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Hindsight leakage in index | Overconfident probabilities | Blocking audit, blind re-score protocol, override shows up in reports |
| n ≈ 52 | High variance in β; noisy model selection | Low-capacity models, nested CV, simpler-model tie-break, bootstrap CIs everywhere |
| Index scale drift across years | Global normalization is wrong | CV over normalization options; score extra teams per season to make within-season z-scores viable |
| 4→12 team format shift | Old games are less relevant; home field is new | Time decay tuned by CV; γ given a prior; rounds handled explicitly |
| γ weakly identified (~8 home games) | Home effect is noise | Prior centered on γ₀; sensitivity check with γ ∈ {0, γ₀, 2γ₀} in the report |
| Margin blowouts / garbage time | M2 distorted | Cap C tuned by CV; Tobit in v2 |
| Missing market lines | B2 not comparable | Evaluate B2 on a subset; report coverage |
| Wrong bracket tree | Wrong advancement odds | Tree comes from config, with a manual check against the official bracket before `predict` |
| Holdout shrinks dev data to about 35 games | Even noisier tuning | Holdout gets folded back in for the production refit (§7.4 step 5); low-capacity models only |
| Agent search overfits CV ("garden of forking paths") | Dev metrics are optimistic | Pre-registered search space, trial budget, simpler-model tie-break, holdout as a single-shot check (§15) |
| Agent touches holdout or edits locked files | Holdout contaminated | File separation, CLI guard, ledger, isolation tests, AGENTS.md rules, git diff review at the end of Phase B |

---

## 13. Milestones

| Phase | # | Deliverable | Owner | Exit criterion |
|---|---|---|---|---|
| A | 1 | Data files split into dev/holdout + schema validation + leakage audit | Claude Code | `cfbm audit` passes on all 12 seasons; holdout files physically separate |
| A | 2 | Feature builder + M0 + B0/B1 + nested LOSO (dev) | Claude Code | `cv_report.md` with M0 vs. baselines |
| A | 3 | M1, M2, B2 + selection logic | Claude Code | Initial model chosen per §7.4 with default grid |
| A | 4 | Bracket engine + bootstrap + MC check + holdout guard + experiment harness + AGENTS.md | Claude Code | All §11 tests green; `cfbm experiment` reproduces the Phase A result |
| B | 5 | Hyperparameter experiments | Antigravity agent | Ledger complete; best config passes the acceptance rule in §15.4; Wesley signs off |
| C | 6 | Freeze spec → `fit --scope dev` → `holdout` (once) | Wesley | Holdout result recorded in ledger |
| D | 7 | `fit --scope all` → `predict` on current bracket | Wesley / Claude Code | `game_probs.csv` and `team_advancement.csv` produced before first-round kickoff |

Phases A–D are sequential. If the timeline is tight, Phase B can be cut, and the Phase A model goes straight to C.

---

## 14. Assumptions & open items

**Assumptions:**
- A1. The index components are fixed for all seasons, so the same rubric applies to every year.
- A2. Final scores (margins) are available for all ~52 games.
- A3. Neutral site from the QF round onward.
- A4. Games are conditionally independent given the index gap (no momentum or fatigue terms in v1).

**Open items:**
- O1. Confirm K, the number of components, and whether `composite` is a fixed formula of the components or scored separately.
- O2. Decide whether to score extra non-playoff teams per season, which unlocks within-season normalization.
- O3. Source the closing moneylines for B2.
- O4. Verify the 2026 bracket tree and the home sites.
- O5. v2 candidates: Tobit margin likelihood, rest/bye feature, extending data to bowl and ranked-vs-ranked games.
- O6. Set the Phase B trial budget (default 60) and decide whether the agent may propose additions to the search space, which Wesley would approve before they run.

---

## 15. Hyperparameter experiments (Phase B: Google Antigravity)

### 15.1 Scope and handoff
Phase A (Claude Code) delivers a working pipeline with a reasonable initial model and a config-driven experiment harness. Phase B hands the repo to a Google Antigravity agent, which explores hyperparameters and model variants **only through `cfbm experiment`**, on the 9 dev seasons.

The handoff package, all produced in Phase A:
- `experiments/search_space.yaml`: the pre-registered search space (§15.2), committed and locked before Phase B starts.
- `AGENTS.md`: rules the agent must follow (§15.3). Point Antigravity at this file at the start of the session.
- `experiments/runs/phase_a_baseline/`: the Phase A result, which every experiment is compared against.
- Green test suite. The agent must keep it green.

### 15.2 Search space (pre-registered)
```yaml
budget:
  max_trials: 60                # O6; counts every run, including failed ones
models: [M0, M1, M2]
hparams:
  lambda:      {type: log, low: 1e-3, high: 1e2}
  half_life:   {type: choice, values: [2, 4, 8, .inf]}
  norm:        {type: choice, values: [global, season, raw]}   # season only if eligible (§5.2)
  margin_cap:  {type: choice, values: [21, 28, 35], models: [M2]}
  gamma0:      {type: choice, values: [0, 0.5x, 1x, 2x]}        # multiples of the §6.4 default
  lambda_gamma:{type: log, low: 1e-2, high: 1e2}
  components:  {type: subset, of: [c_1, ..., c_K], max_size: 6, models: [M1, M2]}
flags:
  rest_bye:    [false, true]
  sigma_loo:   [false, true]    # M2 sigma from LOO residuals
```
Anything outside this file, such as new features, new model families or changes to the loss, is **out of scope** for the agent. The agent can write it up as a proposal in `experiments/proposals.md`. Wesley decides whether it gets added. Adding it counts as a search-space change and is logged.

### 15.3 Agent rules (content of `AGENTS.md`)
1. Only run models through `cfbm experiment --config <file>`. Never call the fit code directly to report metrics.
2. Never read, open, list, or load anything in `data/holdout/`. Never run `cfbm holdout`, `cfbm fit --scope all`, or `cfbm predict`.
3. Never edit `search_space.yaml`, `src/cfbm/holdout.py`, `src/cfbm/audit.py`, `src/cfbm/cv.py`, the test suite, or any data file. If one of these looks wrong, stop and write it up in `experiments/proposals.md`.
4. Every run counts against `max_trials`, and the ledger is append-only. Don't delete or rerun to "fix" a bad result.
5. The selection metric is dev nested-LOSO log loss on W/L, and nothing else. Brier and calibration are reported but not optimized.
6. Finish by writing `experiments/summary.md`: the best config, its log loss with bootstrap CI, its difference vs. Phase A baseline and vs. B1, the number of trials used, and anything that looked fragile.

The guards in code (§7.5, §11) enforce rules 2–4 no matter what the agent does. AGENTS.md exists so the agent doesn't burn trials hitting those guards.

### 15.4 Acceptance rule
A Phase B config replaces the Phase A model only if both hold:
- Its dev log loss beats Phase A's by a margin whose 90% season-block bootstrap CI excludes 0.
- It isn't more complex than needed. If a simpler config in the ledger is within the CI, the simpler one wins.

Otherwise the Phase A model goes to Phase C. With about 35 dev games and up to 60 trials, the best trial's score is biased toward luck. This rule, plus the single-shot holdout, is how we correct for it.

### 15.5 Review before Phase C
Wesley reviews `summary.md`, the ledger, and `git diff` against the Phase A commit, which should show changes only under `experiments/`. Only then is the spec frozen and Phase C run.
