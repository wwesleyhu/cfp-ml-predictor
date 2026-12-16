"""Load and schema-validate the hand-maintained input files (TDD §3.1).

Schema problems raise `SchemaError` immediately: they are data bugs, not leakage findings.
Leakage findings (as_of_date, registry flags) belong to audit.py, which reports them all at once.

This module reads only the development directory (`paths.raw_dir`). The holdout directory is
read exclusively by holdout.py, which reuses the readers below on its own paths.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import Config

ROUNDS = ("R1", "QF", "SF", "F")
ROUND_ORDER = {r: i for i, r in enumerate(ROUNDS)}

# Columns of team_scores.csv that are NOT index components. Everything else is a component
# and must be registered (audit hard check 2).
META_COLUMNS = (
    "season", "team_id", "team_name", "seed", "composite",
    "as_of_date", "in_playoff", "source", "scored_on", "notes",
)
REQUIRED_SCORE_COLUMNS = ("season", "team_id", "seed", "composite", "as_of_date", "in_playoff")
REQUIRED_GAME_COLUMNS = (
    "season", "game_id", "round", "date", "team_1", "team_2", "home_team", "pts_1", "pts_2",
)
REQUIRED_MARKET_COLUMNS = ("game_id", "ml_1", "ml_2")
GAME_ID_RE = re.compile(r"^(\d{4})-(R1|QF|SF|F)-(\d+)$")


class SchemaError(ValueError):
    pass


@dataclass
class Registry:
    components: dict[str, dict]
    composite_weights: dict[str, float] | None
    composite_tolerance: float = 0.006

    def get(self, name: str) -> dict | None:
        return self.components.get(name)


@dataclass
class DataBundle:
    """Everything one scope (dev, holdout or all) needs."""
    scores: pd.DataFrame
    games: pd.DataFrame
    lines: pd.DataFrame
    registry: Registry
    files: list[Path] = field(default_factory=list)
    scope: str = "dev"

    @property
    def components(self) -> list[str]:
        return component_columns(self.scores)


# --------------------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------------------
def _parse_bool(v) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    s = str(v).strip().lower()
    if s in {"true", "1", "yes", "t"}:
        return True
    if s in {"false", "0", "no", "f"}:
        return False
    raise SchemaError(f"bad boolean {v!r}")


def component_columns(scores: pd.DataFrame) -> list[str]:
    return [c for c in scores.columns if c not in META_COLUMNS]


def read_team_scores(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"team_id": str, "team_name": str, "source": str})
    missing = [c for c in REQUIRED_SCORE_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"{path}: missing columns {missing}")
    df["season"] = df["season"].astype(int)
    df["seed"] = df["seed"].astype(int)
    df["in_playoff"] = df["in_playoff"].map(_parse_bool)
    df["as_of_date"] = pd.to_datetime(df["as_of_date"], errors="raise")
    for c in component_columns(df) + ["composite"]:
        try:
            df[c] = pd.to_numeric(df[c], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise SchemaError(f"{path}: column {c} must be numeric ({exc})") from exc
    if df.duplicated(["season", "team_id"]).any():
        dup = df[df.duplicated(["season", "team_id"], keep=False)][["season", "team_id"]]
        raise SchemaError(f"{path}: duplicate (season, team_id): {dup.values.tolist()}")
    return df


def read_games(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"game_id": str, "round": str, "team_1": str, "team_2": str,
                                  "home_team": str})
    missing = [c for c in REQUIRED_GAME_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"{path}: missing columns {missing}")
    df["season"] = df["season"].astype(int)
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    # Neutral site = None. (Series.where(..., None) silently turns None back into NaN.)
    df["home_team"] = pd.Series(
        [v if isinstance(v, str) and v.strip() else None for v in df["home_team"]],
        index=df.index, dtype=object)
    for c in ("pts_1", "pts_2"):
        df[c] = pd.to_numeric(df[c], errors="raise").astype(int)
    return df


def read_market_lines(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=list(REQUIRED_MARKET_COLUMNS))
    df = pd.read_csv(path, dtype={"game_id": str})
    missing = [c for c in REQUIRED_MARKET_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"{path}: missing columns {missing}")
    df = df.dropna(subset=["ml_1", "ml_2"])
    for c in ("ml_1", "ml_2"):
        df[c] = pd.to_numeric(df[c], errors="raise").astype(float)
    bad = df[(df.ml_1.abs() < 100) | (df.ml_2.abs() < 100)]
    if len(bad):
        raise SchemaError(f"{path}: American moneylines must satisfy |ml| >= 100: {bad.game_id.tolist()}")
    if df.game_id.duplicated().any():
        raise SchemaError(f"{path}: duplicate game_id")
    return df.reset_index(drop=True)


def read_registry(path: Path) -> Registry:
    with Path(path).open() as fh:
        doc = yaml.safe_load(fh)
    # Accept the TDD's bare-list form and the extended mapping form with `composite`.
    entries = doc if isinstance(doc, list) else doc.get("components", [])
    comps: dict[str, dict] = {}
    for e in entries:
        for key in ("name", "available_pre_playoff", "outcome_informed"):
            if key not in e:
                raise SchemaError(f"{path}: registry entry {e.get('name')!r} missing {key!r}")
        if e["name"] in comps:
            raise SchemaError(f"{path}: duplicate registry entry {e['name']!r}")
        comps[e["name"]] = e
    weights, tol = None, 0.006
    if isinstance(doc, dict) and doc.get("composite"):
        weights = {k: float(v) for k, v in doc["composite"].get("weights", {}).items()} or None
        tol = float(doc["composite"].get("tolerance", tol))
    return Registry(components=comps, composite_weights=weights, composite_tolerance=tol)


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def scored_mask(scores: pd.DataFrame) -> pd.Series:
    """A team-season is scored iff it has a composite. Unscored rows (dataset: 2020) are kept
    for completeness, and games involving them are excluded from modelling and reported."""
    return scores["composite"].notna()


def validate_team_scores(scores: pd.DataFrame, registry: Registry, path: str = "team_scores") -> None:
    comps = component_columns(scores)
    sm = scored_mask(scores)
    s = scores[sm]
    for c in comps:
        if s[c].isna().any():
            bad = s.loc[s[c].isna(), ["season", "team_id"]].values.tolist()
            raise SchemaError(f"{path}: scored rows with missing component {c}: {bad}")
    if s["as_of_date"].isna().any():
        bad = s.loc[s["as_of_date"].isna(), ["season", "team_id"]].values.tolist()
        raise SchemaError(f"{path}: scored rows need as_of_date: {bad}")
    if ((scores["seed"] < 1) | (scores["seed"] > 12)).any():
        raise SchemaError(f"{path}: seeds must be in 1..12")
    for season, g in scores[scores.in_playoff].groupby("season"):
        if g["seed"].duplicated().any():
            raise SchemaError(f"{path}: duplicate seeds in season {season}")
    # O1: composite is a fixed formula of the index components. Verify it on every scored row.
    w = registry.composite_weights
    if w:
        missing = [c for c in w if c not in scores.columns]
        if missing:
            raise SchemaError(f"{path}: composite formula uses absent columns {missing}")
        calc = sum(weight * s[c] for c, weight in w.items())
        off = (calc - s["composite"]).abs() > registry.composite_tolerance
        if off.any():
            bad = s.loc[off, ["season", "team_id"]].values.tolist()
            raise SchemaError(f"{path}: composite != registry formula for {bad}")


def validate_games(games: pd.DataFrame, scores: pd.DataFrame, path: str = "games") -> None:
    if games["game_id"].duplicated().any():
        raise SchemaError(f"{path}: duplicate game_id")
    known = set(zip(scores.season, scores.team_id))
    for r in games.itertuples(index=False):
        m = GAME_ID_RE.match(r.game_id)
        if not m or int(m.group(1)) != r.season or m.group(2) != r.round:
            raise SchemaError(f"{path}: game_id {r.game_id!r} must be '{{season}}-{{round}}-{{n}}'")
        if r.round not in ROUNDS:
            raise SchemaError(f"{path}: {r.game_id} round {r.round!r} not in {ROUNDS}")
        if r.team_1 == r.team_2:
            raise SchemaError(f"{path}: {r.game_id} has the same team twice")
        for t in (r.team_1, r.team_2):
            if (r.season, t) not in known:
                raise SchemaError(f"{path}: {r.game_id} team {t!r} has no team_scores row")
        if r.home_team is not None:
            if r.home_team not in (r.team_1, r.team_2):
                raise SchemaError(f"{path}: {r.game_id} home_team {r.home_team!r} not a participant")
            if r.round != "R1":
                raise SchemaError(f"{path}: {r.game_id} home_team set outside R1 (TDD §3.1)")
        if r.pts_1 < 0 or r.pts_2 < 0 or r.pts_1 == r.pts_2:
            raise SchemaError(f"{path}: {r.game_id} has an invalid final score")


def validate_lines(lines: pd.DataFrame, games: pd.DataFrame, path: str = "market_lines") -> None:
    unknown = set(lines.game_id) - set(games.game_id)
    if unknown:
        raise SchemaError(f"{path}: lines for unknown games {sorted(unknown)}")


def assert_no_holdout_seasons(df: pd.DataFrame, holdout: list[int], what: str) -> None:
    """TDD §11 holdout isolation: cv / experiment / fit --scope dev must fail on holdout data."""
    leaked = sorted(set(df["season"].astype(int)) & set(holdout))
    if leaked:
        raise SchemaError(f"holdout season(s) {leaked} found in {what}; dev commands refuse to run")


def read_bundle(scores_path: Path, games_path: Path, lines_path: Path, registry: Registry,
                scope: str) -> DataBundle:
    scores = read_team_scores(scores_path)
    games = read_games(games_path)
    lines = read_market_lines(lines_path)
    validate_team_scores(scores, registry, str(scores_path))
    validate_games(games, scores, str(games_path))
    validate_lines(lines, games, str(lines_path))
    files = [scores_path, games_path, lines_path]
    return DataBundle(scores, games, lines, registry, files, scope)


def registry_path(cfg: Config) -> Path:
    return cfg.raw_dir / "component_registry.yaml"


def load_dev(cfg: Config) -> DataBundle:
    """Development data: dev seasons plus the current season's (unplayed) team rows."""
    raw = cfg.raw_dir
    reg = read_registry(registry_path(cfg))
    b = read_bundle(raw / "team_scores.csv", raw / "games.csv", raw / "market_lines.csv", reg, "dev")
    b.files.append(registry_path(cfg))
    assert_no_holdout_seasons(b.scores, cfg.holdout_seasons, "data/raw team_scores.csv")
    assert_no_holdout_seasons(b.games, cfg.holdout_seasons, "data/raw games.csv")
    unexpected = sorted(set(b.games.season) - set(cfg.dev_seasons))
    if unexpected:
        raise SchemaError(f"data/raw games.csv has non-dev seasons {unexpected}")
    return b


def combine(a: DataBundle, b: DataBundle, scope: str) -> DataBundle:
    scores = pd.concat([a.scores, b.scores], ignore_index=True)
    if scores.duplicated(["season", "team_id"]).any():
        raise SchemaError("dev and holdout team_scores overlap")
    games = pd.concat([a.games, b.games], ignore_index=True)
    lines = pd.concat([a.lines, b.lines], ignore_index=True)
    return DataBundle(scores, games, lines, a.registry, a.files + b.files, scope)
