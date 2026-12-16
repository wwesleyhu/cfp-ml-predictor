"""Synthetic CFP data with known parameters, and a self-contained synthetic project on disk.

Used by recovery tests and by every CLI-level test that must exercise `holdout`, `fit --scope
all` and `predict` WITHOUT touching the real holdout (TDD §7.5: the real holdout is scored once,
by Wesley, in Phase C).
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit

REPO = Path(__file__).resolve().parents[1]
DEV = [2014, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024]
HOLDOUT = [2015, 2020, 2025]
CURRENT = 2026
FOUR_TEAM = list(range(2014, 2024))


def bracket_games_12():
    """(round, slot_a, slot_b, home_is_a) for the 12-team tree; slots refer to seeds or winners."""
    return [
        ("R1", 8, 9, True), ("R1", 5, 12, True), ("R1", 7, 10, True), ("R1", 6, 11, True),
    ]


def simulate_season(season: int, rng: np.random.Generator, beta: float, gamma: float,
                    sigma_pts: float = 14.0, link: str = "logit"):
    """Teams + played games for one season. Outcome model on RAW composite differences:
    logit: P(A wins) = expit(beta*ds + gamma*h); probit/margin: m ~ N(k*mu, sigma)."""
    n = 4 if season in FOUR_TEAM else 12
    off = rng.uniform(70, 100, n)
    dfn = rng.uniform(55, 100, n)
    comp = 0.55 * off + 0.45 * dfn
    order = np.argsort(-comp + rng.normal(0, 4, n))      # seeds loosely follow strength
    teams = []
    for seed, i in enumerate(order, start=1):
        teams.append({"season": season, "team_id": f"t{season}-{seed:02d}", "team_name": f"Team {seed}",
                      "seed": seed, "off_idx": round(off[i], 2), "def_idx": round(dfn[i], 2),
                      "coach_cfp": float(rng.integers(0, 6)), "coach_titles": float(rng.integers(0, 3)),
                      "composite": round(0.55 * round(off[i], 2) + 0.45 * round(dfn[i], 2), 4),
                      "as_of_date": f"{season}-12-06", "in_playoff": True, "source": "synthetic"})
    tdf = pd.DataFrame(teams)
    by_seed = tdf.set_index("seed")
    games = []
    counters: dict[str, int] = {}

    def play(rnd, sa, sb, home_a, date):
        a, b = by_seed.loc[sa], by_seed.loc[sb]
        h = 1.0 if home_a else 0.0
        ds = a.composite - b.composite
        mu = beta * ds + gamma * h
        if link == "logit":
            a_wins = rng.random() < expit(mu)
            margin = int(rng.integers(1, 28))
            m = margin if a_wins else -margin
        else:
            m = int(np.rint(rng.normal(mu, sigma_pts)))
            m = m if m != 0 else (1 if rng.random() < 0.5 else -1)
            a_wins = m > 0
        pa = 20 + max(m, 0)
        pb = 20 + max(-m, 0)
        counters[rnd] = counters.get(rnd, 0) + 1
        games.append({"season": season, "game_id": f"{season}-{rnd}-{counters[rnd]}", "round": rnd,
                      "date": date, "team_1": a.team_id, "team_2": b.team_id,
                      "home_team": a.team_id if home_a else "", "pts_1": pa, "pts_2": pb})
        return sa if a_wins else sb

    if n == 4:
        w1 = play("SF", 1, 4, False, f"{season + 1}-01-01")
        w2 = play("SF", 2, 3, False, f"{season + 1}-01-01")
        play("F", w1, w2, False, f"{season + 1}-01-12")
    else:
        r = {}
        for _, sa, sb, home in bracket_games_12():
            r[(sa, sb)] = play("R1", sa, sb, home, f"{season}-12-20")
        q1 = play("QF", 1, r[(8, 9)], False, f"{season + 1}-01-01")
        q4 = play("QF", 4, r[(5, 12)], False, f"{season + 1}-01-01")
        q2 = play("QF", 2, r[(7, 10)], False, f"{season + 1}-01-01")
        q3 = play("QF", 3, r[(6, 11)], False, f"{season + 1}-01-01")
        s1 = play("SF", q1, q4, False, f"{season + 1}-01-09")
        s2 = play("SF", q2, q3, False, f"{season + 1}-01-10")
        play("F", s1, s2, False, f"{season + 1}-01-20")
    return tdf, pd.DataFrame(games)


def simulate_all(seed: int, beta: float = 0.08, gamma: float = 0.25, link: str = "logit",
                 seasons=None, sigma_pts: float = 14.0):
    rng = np.random.default_rng(seed)
    seasons = seasons or sorted(DEV + HOLDOUT)
    T, G = [], []
    for s in seasons:
        t, g = simulate_season(s, rng, beta, gamma, sigma_pts, link)
        T.append(t)
        G.append(g)
    return pd.concat(T, ignore_index=True), pd.concat(G, ignore_index=True)


SMALL_CONFIG_PATCH = {
    "cv": {"grid": {"lambda": {"logspace": [-1, 1, 3]}, "half_life": [4, float("inf")],
                    "norm": ["global", "raw"], "margin_cap": [28]},
           "ci_level": 0.90, "ci_bootstrap_B": 400},
    "calibration": {"n_bins": 5, "band_draws": 400},
    "bootstrap": {"B": 25, "quantiles": [0.05, 0.5, 0.95]},
    "mc_check": {"N": 20000},
}


def make_project(root: Path, seed: int = 7, unscored_2020: bool = True, override: bool = False) -> Path:
    """A complete, self-contained cfbm project with synthetic data. Returns config.yaml path."""
    root.mkdir(parents=True, exist_ok=True)
    # Margin model: 0.8 points per composite point, 2.5 points of home field, sd 10.
    scores, games = simulate_all(seed, beta=0.8, gamma=2.5, link="probit", sigma_pts=10.0)
    if unscored_2020:
        m = scores.season == 2020
        scores.loc[m, ["off_idx", "def_idx", "composite"]] = np.nan
        scores.loc[m, "as_of_date"] = ""
    cur, _ = simulate_season(CURRENT, np.random.default_rng(seed + 1), 0.08, 0.25)
    cur["team_id"] = [f"c{s:02d}" for s in cur.seed]
    raw, hold = root / "data" / "raw", root / "data" / "holdout"
    (raw / "brackets").mkdir(parents=True, exist_ok=True)
    hold.mkdir(parents=True, exist_ok=True)
    pd.concat([scores[scores.season.isin(DEV)], cur]).to_csv(raw / "team_scores.csv", index=False)
    games[games.season.isin(DEV)].to_csv(raw / "games.csv", index=False)
    scores[scores.season.isin(HOLDOUT)].to_csv(hold / "team_scores.csv", index=False)
    games[games.season.isin(HOLDOUT)].to_csv(hold / "games.csv", index=False)
    for d in (raw, hold):
        pd.DataFrame(columns=["game_id", "ml_1", "ml_2", "book", "source"]).to_csv(d / "market_lines.csv", index=False)
    shutil.copy(REPO / "data" / "raw" / "component_registry.yaml", raw / "component_registry.yaml")
    bracket = yaml.safe_load((REPO / "data" / "raw" / "brackets" / "2026.yaml").read_text())
    bracket["teams"] = {int(s): f"c{int(s):02d}" for s in range(1, 13)}
    bracket.pop("schedule", None)
    (raw / "brackets" / "2026.yaml").write_text(yaml.safe_dump(bracket, sort_keys=False))
    cfg = yaml.safe_load((REPO / "config.yaml").read_text())
    cfg.update({k: v for k, v in SMALL_CONFIG_PATCH.items() if k != "cv"})
    cfg["cv"].update(SMALL_CONFIG_PATCH["cv"])
    cfg["audit"]["overrides"]["as_of_date_after_first_game"]["enabled"] = override
    (root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    exp = root / "experiments"
    (exp / "configs").mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "experiments" / "search_space.yaml", exp / "search_space.yaml")
    digest = hashlib.sha256((exp / "search_space.yaml").read_bytes()).hexdigest()
    (exp / "search_space.lock").write_text(f"sha256: {digest}\nlocked_on: 2026-12-15\n")
    return root / "config.yaml"
