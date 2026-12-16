"""Feature engineering (TDD §5): orientation, normalization, time-decay weights, rest/bye.

Two layers:
  * `build_model_table` is the TDD §10.2 pandas interface. It is used for
    data/processed/model_table.parquet and in tests.
  * `GameSet` + `design()` are the numpy fast path used inside nested CV and the bootstrap,
    where thousands of fits run. Tests assert that both layers produce identical features.

Key facts about this index (dataset §1) that shape the design:
  * off_idx/def_idx are anchored to the best team in each season's field, so team-level
    values are not comparable across seasons, but WITHIN-GAME DIFFERENCES are on a fixed scale
    (Δoff_idx = 2.5 × ΔSP+ offense). Every feature here is a within-season difference.
  * z-scoring subtracts a mean that cancels in a difference, so `global` normalization is
    Δx / sd_train and `season` normalization is Δx / sd_season. `raw` leaves Δx as is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .io import ROUND_ORDER, component_columns, scored_mask

NORMS = ("global", "season", "raw")
COMPOSITE = "composite"


# --------------------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class NormStats:
    method: str
    columns: tuple[str, ...]
    sd: dict = field(default_factory=dict)   # global: {col: sd}; season: {season: {col: sd}}
    fit_seasons: tuple[int, ...] = ()

    def scale(self, season: int, col: str) -> float:
        if self.method == "raw":
            return 1.0
        if self.method == "global":
            sd = self.sd[col]
        else:
            sd = self.sd[int(season)][col]
        return 1.0 / sd if (sd and math.isfinite(sd) and sd > 0) else 1.0

    def scale_matrix(self, seasons: np.ndarray, cols: list[str]) -> np.ndarray:
        if self.method == "raw":
            return np.ones((len(seasons), len(cols)))
        if self.method == "global":
            return np.tile([self.scale(0, c) for c in cols], (len(seasons), 1))
        return np.array([[self.scale(s, c) for c in cols] for s in seasons])

    def to_dict(self) -> dict:
        sd = self.sd if self.method != "season" else {str(k): v for k, v in self.sd.items()}
        return {"method": self.method, "columns": list(self.columns), "sd": sd,
                "fit_seasons": list(self.fit_seasons)}

    @classmethod
    def from_dict(cls, d: dict) -> "NormStats":
        sd = d["sd"]
        if d["method"] == "season":
            sd = {int(k): v for k, v in sd.items()}
        return cls(d["method"], tuple(d["columns"]), sd, tuple(d.get("fit_seasons", ())))


def season_norm_eligible(scores: pd.DataFrame, seasons, min_pool: int) -> bool:
    """TDD §5.2: within-season z-scores need a pool of >= min_pool scored teams in EVERY season
    (bracket teams plus extra in_playoff=False teams scored for normalization)."""
    s = scores[scored_mask(scores)]
    counts = s.groupby("season").size()
    return all(int(counts.get(int(x), 0)) >= min_pool for x in set(seasons))


def fit_norm_stats(scores: pd.DataFrame, seasons, method: str, columns: list[str]) -> NormStats:
    """Statistics come only from the team rows of `seasons` (a fold's TRAINING seasons, possibly
    with bootstrap duplicates). The held-out season never informs `global` stats (TDD §5.2).
    `season` stats are within-season by definition; they use only pre-playoff team scores of
    that season (no outcomes) and are computed for every season in `scores`."""
    if method not in NORMS:
        raise ValueError(f"unknown normalization {method!r}")
    seasons = [int(s) for s in seasons]
    cols = tuple(columns)
    if method == "raw":
        return NormStats("raw", cols, {}, tuple(sorted(set(seasons))))
    s = scores[scored_mask(scores)]
    if method == "global":
        pool = pd.concat([s[s.season == x] for x in seasons], ignore_index=True)
        sd = {c: float(pool[c].std(ddof=1)) for c in cols}
        return NormStats("global", cols, sd, tuple(sorted(set(seasons))))
    sd = {int(x): {c: float(g[c].std(ddof=1)) for c in cols} for x, g in s.groupby("season")}
    return NormStats("season", cols, sd, tuple(sorted(set(seasons))))


# --------------------------------------------------------------------------------------
# Time decay
# --------------------------------------------------------------------------------------
def time_decay_weights(game_seasons: np.ndarray, T: int, half_life: float) -> np.ndarray:
    """w_t = 0.5^((T - t)/H), rescaled so that sum(w) = number of games (TDD §5.4).
    H = inf means no decay."""
    game_seasons = np.asarray(game_seasons, dtype=float)
    if len(game_seasons) == 0:
        return np.zeros(0)
    if math.isinf(half_life):
        w = np.ones_like(game_seasons)
    else:
        w = 0.5 ** ((T - game_seasons) / half_life)
    return w * (len(w) / w.sum())


# --------------------------------------------------------------------------------------
# Rest / bye (experiment flag, TDD §5.3)
# --------------------------------------------------------------------------------------
def rest_bye_feature(games: pd.DataFrame) -> np.ndarray:
    """rb = [this is team_1's first game of the season] - [this is team_2's first game].
    Non-zero only when one team is coming off a first-round bye and the other played R1,
    i.e. 12-team quarterfinals. It is 0 in R1 (both teams start there) and in every 4-team
    game (both start in the SF), so it varies in about 8 games, as the TDD notes."""
    first_round: dict[tuple[int, str], int] = {}
    for r in games.itertuples(index=False):
        k = ROUND_ORDER[r.round]
        for t in (r.team_1, r.team_2):
            key = (r.season, t)
            first_round[key] = min(first_round.get(key, 99), k)
    rb = np.zeros(len(games))
    for i, r in enumerate(games.itertuples(index=False)):
        k = ROUND_ORDER[r.round]
        f1 = first_round[(r.season, r.team_1)] == k
        f2 = first_round[(r.season, r.team_2)] == k
        rb[i] = float(f1) - float(f2)
    return rb


# --------------------------------------------------------------------------------------
# GameSet: per-game arrays in team_1 orientation (fast path)
# --------------------------------------------------------------------------------------
@dataclass
class GameSet:
    games: pd.DataFrame
    columns: list[str]
    D: np.ndarray            # (n, c) raw differences team_1 - team_2 for `columns`
    h: np.ndarray            # +1 team_1 home, -1 team_2 home, 0 neutral
    rb: np.ndarray           # rest/bye feature
    margin: np.ndarray       # pts_1 - pts_2
    y: np.ndarray            # 1.0 if team_1 won
    seed_diff: np.ndarray    # seed_2 - seed_1 (positive when team_1 is the better seed)
    season: np.ndarray
    team_scores: pd.DataFrame
    excluded: pd.DataFrame
    market_p: np.ndarray     # de-vigged market P(team_1 wins), NaN where no line

    def col_index(self, cols: list[str]) -> list[int]:
        missing = [c for c in cols if c not in self.columns]
        if missing:
            raise KeyError(f"unknown feature columns {missing}; available {self.columns}")
        return [self.columns.index(c) for c in cols]

    def idx_for(self, seasons) -> np.ndarray:
        return np.flatnonzero(np.isin(self.season, list(seasons)))

    @property
    def seasons(self) -> list[int]:
        return sorted(int(s) for s in np.unique(self.season))

    def __len__(self) -> int:
        return len(self.games)


def make_gameset(scores: pd.DataFrame, games: pd.DataFrame, lines: pd.DataFrame | None = None,
                 columns: list[str] | None = None) -> GameSet:
    from .baselines import devig  # local import: baselines imports models, not features

    columns = list(columns or component_columns(scores)) + [COMPOSITE]
    columns = list(dict.fromkeys(columns))
    sm = scores[scored_mask(scores)].set_index(["season", "team_id"])
    seeds = scores.set_index(["season", "team_id"])["seed"]
    g = games.copy()
    g["_r"] = g["round"].map(ROUND_ORDER)
    g = g.sort_values(["season", "_r", "game_id"]).drop(columns="_r").reset_index(drop=True)
    # Rest/bye needs every game of the season, including ones dropped below.
    rb_all = rest_bye_feature(g)
    k1 = list(zip(g.season, g.team_1))
    k2 = list(zip(g.season, g.team_2))
    usable = np.array([(a in sm.index) and (b in sm.index) for a, b in zip(k1, k2)], dtype=bool)
    excluded = g[~usable].copy()
    excluded["reason"] = "team without index scores (unscored team-season)"
    g, rb = g[usable].reset_index(drop=True), rb_all[usable]
    k1 = list(zip(g.season, g.team_1))
    k2 = list(zip(g.season, g.team_2))
    D = sm.loc[k1, columns].to_numpy(float) - sm.loc[k2, columns].to_numpy(float) if len(g) else \
        np.zeros((0, len(columns)))
    h = np.where(g.home_team == g.team_1, 1.0, np.where(g.home_team == g.team_2, -1.0, 0.0)) \
        if len(g) else np.zeros(0)
    market_p = np.full(len(g), np.nan)
    if lines is not None and len(lines) and len(g):
        lk = lines.set_index("game_id")
        for i, gid in enumerate(g.game_id):
            if gid in lk.index:
                market_p[i] = devig(lk.at[gid, "ml_1"], lk.at[gid, "ml_2"])
    return GameSet(
        games=g,
        columns=columns,
        D=D,
        h=np.asarray(h, dtype=float),
        rb=rb.astype(float),
        margin=(g.pts_1 - g.pts_2).to_numpy(float),
        y=(g.pts_1 > g.pts_2).to_numpy(float),
        seed_diff=(seeds.loc[k2].to_numpy(float) - seeds.loc[k1].to_numpy(float)) if len(g) else np.zeros(0),
        season=g.season.to_numpy(int),
        team_scores=scores[scored_mask(scores)].reset_index(drop=True),
        excluded=excluded.reset_index(drop=True),
        market_p=market_p,
    )


@dataclass
class Design:
    """Oriented design: rows [0, n) are team_1-as-A, rows [n, 2n) their exact mirrors."""
    X: np.ndarray
    h: np.ndarray
    y: np.ndarray
    m: np.ndarray
    w: np.ndarray
    groups: np.ndarray


def features_team1(gs: GameSet, idx: np.ndarray, feature_cols: list[str], norm: NormStats,
                   rest_bye: bool) -> tuple[np.ndarray, np.ndarray]:
    ci = gs.col_index(feature_cols)
    X1 = gs.D[np.ix_(idx, ci)] * norm.scale_matrix(gs.season[idx], feature_cols)
    if rest_bye:
        X1 = np.column_stack([X1, gs.rb[idx]])
    return X1, gs.h[idx]


def design(gs: GameSet, idx: np.ndarray, feature_cols: list[str], norm: NormStats, cap: float | None,
           game_w: np.ndarray, rest_bye: bool) -> Design:
    X1, h1 = features_team1(gs, idx, feature_cols, norm, rest_bye)
    m1 = gs.margin[idx]
    if cap is not None and math.isfinite(cap):
        m1 = np.clip(m1, -cap, cap)
    y1 = gs.y[idx]
    n = len(idx)
    return Design(
        X=np.vstack([X1, -X1]),
        h=np.concatenate([h1, -h1]),
        y=np.concatenate([y1, 1.0 - y1]),
        m=np.concatenate([m1, -m1]),
        w=np.concatenate([game_w, game_w]) * 0.5,
        groups=np.concatenate([np.arange(n), np.arange(n)]),
    )


def training_weights(gs: GameSet, idx: np.ndarray, half_life: float, T: int | None = None) -> np.ndarray:
    seasons = gs.season[idx]
    T = int(seasons.max()) if T is None else T
    return time_decay_weights(seasons, T, half_life)


# --------------------------------------------------------------------------------------
# TDD §10.2 pandas interface
# --------------------------------------------------------------------------------------
def build_model_table(scores: pd.DataFrame, games: pd.DataFrame, norm: str, half_life: float,
                      cap: float | None, norm_stats: NormStats | None = None, *,
                      columns: list[str] | None = None, T: int | None = None,
                      rest_bye: bool = False, min_pool: int = 12) -> pd.DataFrame:
    """Two oriented rows per playable game (TDD §3.2). Each row has weight
    (time-decay x 0.5), so every game counts once. norm_stats default to the seasons in `games`.
    Returns the table; `table.attrs` carries `norm_stats` and `excluded_games`."""
    gs = make_gameset(scores, games, None, columns)
    feat_cols = [c for c in gs.columns]
    seasons = gs.seasons
    if norm_stats is None:
        if norm == "season" and not season_norm_eligible(scores, seasons, min_pool):
            raise ValueError("season normalization is ineligible: some season has fewer than "
                             f"{min_pool} scored teams (TDD §5.2)")
        norm_stats = fit_norm_stats(scores, seasons, norm, feat_cols)
    idx = np.arange(len(gs))
    w = training_weights(gs, idx, half_life, T)
    d = design(gs, idx, feat_cols, norm_stats, cap, w, rest_bye)
    n = len(gs)
    base = gs.games[["season", "game_id", "round"]]
    table = pd.concat([base, base], ignore_index=True)
    table.insert(3, "orientation", np.repeat([1, 2], n))
    table.insert(4, "team_A", np.concatenate([gs.games.team_1, gs.games.team_2]))
    table.insert(5, "team_B", np.concatenate([gs.games.team_2, gs.games.team_1]))
    for j, c in enumerate(feat_cols):
        table["ds" if c == COMPOSITE else f"dx_{c}"] = d.X[:, j]
    table["h"] = d.h
    table["rb"] = d.X[:, -1] if rest_bye else np.concatenate([gs.rb, -gs.rb])
    table["y"] = d.y
    table["m"] = d.m
    table["w"] = d.w
    table.attrs["norm_stats"] = norm_stats.to_dict()
    table.attrs["excluded_games"] = gs.excluded.game_id.tolist()
    return table
