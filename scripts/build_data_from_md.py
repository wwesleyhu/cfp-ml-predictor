#!/usr/bin/env python3
"""One-time bootstrap: convert the hand-built dataset markdown into the TDD §3.1 input files.

Source: "CFP Offense-Defense Index Dataset 2014-2026.md" (kept OUTSIDE this repo on purpose:
it prints per-season results and index accuracy for the holdout seasons, so it must not sit
where the Phase B agent works).

What this script does
---------------------
1. Parses the team table (§2), the 2026 field (§3) and the game table (§4).
2. Re-derives every index value from raw SP+ and fails if the markdown disagrees:
       off_idx = 100 - 2.5 * (best offense in field - team offense)
       def_idx = 100 - 2.5 * (team defense - best defense in field)
       w_idx   = 0.55 * off_idx + 0.45 * def_idx
3. Cross-checks the game table against the team table (w_idx, winners, idx/seed picks,
   cfp_wins per team, games per season).
4. Attaches game dates (not in the markdown) from Wikipedia, see GAME_DATES below.
5. Splits seasons into data/raw (dev + current) and data/holdout (2015, 2020, 2025), TDD §7.5.

After this runs, the CSVs are the hand-maintained source of truth (TDD §3.1). Re-running
refuses to overwrite existing files unless --force is passed.

Usage:
    python scripts/build_data_from_md.py "../CFP Offense-Defense Index Dataset 2014-2026.md" [--force]
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import pandas as pd

DEV_SEASONS = [2014, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024]
HOLDOUT_SEASONS = [2015, 2020, 2025]
CURRENT_SEASON = 2026
# §3 of the dataset: 2026 ratings are "pre-bowl, Dec 6, 2026" (after conference championships).
CURRENT_AS_OF = "2026-12-06"

ROUND_MAP = {"R1": "R1", "QF": "QF", "SF": "SF", "NCG": "F"}

# --------------------------------------------------------------------------------------
# Game dates. Source: Wikipedia, "List of College Football Playoff games", revision
# oldid=1389989495 (last edited 2026-12-06), read 2026-12-15 from the raw wikitext, where
# same-day games share a rowspan date cell.
# Correction: the list shows the 2019-season semifinals on 2019-12-27. The "2019 Peach Bowl"
# article, collegefootballplayoff.com and contemporary coverage all give Saturday 2019-12-28,
# so 2019-12-28 is used. (It does not affect the audit: as_of_date is compared with dates
# in a later month.)
# Key: (season, sorted team slugs) -> ISO date.
# --------------------------------------------------------------------------------------
_RAW_DATES = [
    (2014, "oregon", "florida-state", "2015-01-01"),
    (2014, "alabama", "ohio-state", "2015-01-01"),
    (2014, "oregon", "ohio-state", "2015-01-12"),
    (2015, "clemson", "oklahoma", "2015-12-31"),
    (2015, "alabama", "michigan-state", "2015-12-31"),
    (2015, "clemson", "alabama", "2016-01-11"),
    (2016, "alabama", "washington", "2016-12-31"),
    (2016, "clemson", "ohio-state", "2016-12-31"),
    (2016, "alabama", "clemson", "2017-01-09"),
    (2017, "oklahoma", "georgia", "2018-01-01"),
    (2017, "clemson", "alabama", "2018-01-01"),
    (2017, "georgia", "alabama", "2018-01-08"),
    (2018, "clemson", "notre-dame", "2018-12-29"),
    (2018, "alabama", "oklahoma", "2018-12-29"),
    (2018, "alabama", "clemson", "2019-01-07"),
    (2019, "lsu", "oklahoma", "2019-12-28"),
    (2019, "ohio-state", "clemson", "2019-12-28"),
    (2019, "lsu", "clemson", "2020-01-13"),
    (2020, "alabama", "notre-dame", "2021-01-01"),
    (2020, "clemson", "ohio-state", "2021-01-01"),
    (2020, "alabama", "ohio-state", "2021-01-11"),
    (2021, "alabama", "cincinnati", "2021-12-31"),
    (2021, "michigan", "georgia", "2021-12-31"),
    (2021, "alabama", "georgia", "2022-01-10"),
    (2022, "michigan", "tcu", "2022-12-31"),
    (2022, "georgia", "ohio-state", "2022-12-31"),
    (2022, "georgia", "tcu", "2023-01-09"),
    (2023, "michigan", "alabama", "2024-01-01"),
    (2023, "washington", "texas", "2024-01-01"),
    (2023, "michigan", "washington", "2024-01-08"),
    (2024, "notre-dame", "indiana", "2024-12-20"),
    (2024, "penn-state", "smu", "2024-12-21"),
    (2024, "texas", "clemson", "2024-12-21"),
    (2024, "ohio-state", "tennessee", "2024-12-21"),
    (2024, "boise-state", "penn-state", "2024-12-31"),
    (2024, "arizona-state", "texas", "2025-01-01"),
    (2024, "oregon", "ohio-state", "2025-01-01"),
    (2024, "georgia", "notre-dame", "2025-01-02"),  # Sugar Bowl, moved from Jan 1
    (2024, "penn-state", "notre-dame", "2025-01-09"),
    (2024, "texas", "ohio-state", "2025-01-10"),
    (2024, "notre-dame", "ohio-state", "2025-01-20"),
    (2025, "oklahoma", "alabama", "2025-12-19"),
    (2025, "texas-am", "miami", "2025-12-20"),
    (2025, "ole-miss", "tulane", "2025-12-20"),
    (2025, "oregon", "james-madison", "2025-12-20"),
    (2025, "ohio-state", "miami", "2025-12-31"),
    (2025, "texas-tech", "oregon", "2026-01-01"),
    (2025, "indiana", "alabama", "2026-01-01"),
    (2025, "georgia", "ole-miss", "2026-01-01"),
    (2025, "ole-miss", "miami", "2026-01-08"),
    (2025, "indiana", "oregon", "2026-01-09"),
    (2025, "indiana", "miami", "2026-01-19"),
]
GAME_DATES = {(s, tuple(sorted((a, b)))): d for s, a, b, d in _RAW_DATES}

TEAM_SCORE_COLUMNS = [
    "season", "team_id", "team_name", "seed",
    "off_idx", "def_idx", "coach_cfp", "coach_titles",
    "composite", "as_of_date", "in_playoff", "source",
]
GAME_COLUMNS = [
    "season", "game_id", "round", "date", "team_1", "team_2",
    "home_team", "pts_1", "pts_2", "bowl", "ot",
]
MARKET_COLUMNS = ["game_id", "ml_1", "ml_2", "book", "source"]


class DataError(RuntimeError):
    pass


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower().replace("&", "")).strip("-")


def parse_tables(md_text: str) -> dict[str, pd.DataFrame]:
    """Return {section heading: first markdown table under it}."""
    tables: dict[str, pd.DataFrame] = {}
    heading = None
    rows: list[list[str]] = []

    def flush():
        if heading and rows and heading not in tables:
            header, body = rows[0], rows[2:]
            tables[heading] = pd.DataFrame(body, columns=header)

    for line in md_text.splitlines():
        if line.startswith("## "):
            flush()
            heading, rows = line[3:].strip(), []
        elif line.startswith("|") and heading:
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif rows:
            flush()
            rows = []
    flush()
    return tables


def find_table(tables: dict[str, pd.DataFrame], prefix: str) -> pd.DataFrame:
    for k, v in tables.items():
        if k.startswith(prefix):
            return v
    raise DataError(f"section starting with {prefix!r} not found in markdown")


def num(x: str) -> float:
    x = x.strip().rstrip("*")
    if x in {"", "NA", "n/a", "—", "-"}:
        return math.nan
    return float(x)


def recompute_index(df: pd.DataFrame) -> None:
    """Fail if any stated off_idx/def_idx/w_idx disagrees with the formula (tol: 2-dp rounding)."""
    for season, g in df[df["scored"]].groupby("season"):
        best_off, best_def = g["sp_off"].max(), g["sp_def"].min()
        off = 100 - 2.5 * (best_off - g["sp_off"])
        dfn = 100 - 2.5 * (g["sp_def"] - best_def)
        w = 0.55 * g["off_idx"] + 0.45 * g["def_idx"]
        for name, calc, stated in [("off_idx", off, g["off_idx"]), ("def_idx", dfn, g["def_idx"]),
                                   ("w_idx", w, g["w_idx"])]:
            bad = (calc - stated).abs() > 0.006
            if bad.any():
                raise DataError(f"{season}: {name} mismatch for {list(g.loc[bad, 'team'])}: "
                                f"calc={list(calc[bad].round(3))} stated={list(stated[bad])}")


def build_teams(tables) -> pd.DataFrame:
    hist = find_table(tables, "2. Team table").copy()
    cur = find_table(tables, "3. 2026 field").copy()
    frames = []
    for t in (hist, cur):
        out = pd.DataFrame({
            "season": t["season"].astype(int),
            "seed": t["seed"].astype(int),
            "team": t["team"],
            "coach_titles": t["coach_titles"].astype(int),
            "coach_cfp": t["coach_cfp"].astype(int),
            "sp_off": t["sp_off"].map(num),
            "sp_def": t["sp_def"].map(num),
            "off_idx": t["off_idx"].map(num),
            "def_idx": t["def_idx"].map(num),
            "w_idx": t["w_idx"].map(num),
            "src": t["src"],
            "cfp_wins": t["cfp_wins"].astype(int) if "cfp_wins" in t else 0,
        })
        frames.append(out)
    teams = pd.concat(frames, ignore_index=True)
    teams["team_id"] = teams["team"].map(slug)
    teams["scored"] = teams[["off_idx", "def_idx", "w_idx"]].notna().all(axis=1)
    if teams.duplicated(["season", "team_id"]).any():
        raise DataError("duplicate (season, team_id)")
    recompute_index(teams)
    # Every unscored row must be fully unscored (dataset: 2020 only).
    partial = teams[~teams["scored"] & teams[["off_idx", "def_idx", "w_idx"]].notna().any(axis=1)]
    if len(partial):
        raise DataError(f"partially scored rows: {partial[['season', 'team']].values.tolist()}")
    return teams


def build_games(tables, teams: pd.DataFrame) -> pd.DataFrame:
    g = find_table(tables, "4. Game table").copy()
    w_lookup = teams.set_index(["season", "team_id"])["w_idx"]
    rows, counters = [], {}
    for _, r in g.iterrows():
        season = int(r["season"])
        rnd = ROUND_MAP[r["round"]]
        hi, lo = slug(r["hi_team"]), slug(r["lo_team"])
        winner = slug(r["winner"])
        if winner not in (hi, lo):
            raise DataError(f"{season} {rnd}: winner {winner} not in game {hi} v {lo}")
        a, b = (int(x) for x in re.split(r"[–-]", r["score (winner first)"]))
        if a <= b:
            raise DataError(f"{season} {rnd} {hi}-{lo}: winner-first score not winning: {a}-{b}")
        pts_hi, pts_lo = (a, b) if winner == hi else (b, a)
        # Cross-check the game table's index columns against the team table.
        for team, col in ((hi, "hi_w"), (lo, "lo_w")):
            stated, table_w = num(r[col]), w_lookup.get((season, team), math.nan)
            if not (math.isnan(stated) and math.isnan(table_w)) and abs(stated - table_w) > 1e-9:
                raise DataError(f"{season} {team}: game-table w {stated} != team-table w {table_w}")
        if r["idx_pick"] in ("✓", "✗"):
            idx_correct = (w_lookup[(season, winner)] ==
                           max(w_lookup[(season, hi)], w_lookup[(season, lo)]))
            if idx_correct != (r["idx_pick"] == "✓"):
                raise DataError(f"{season} {rnd} {hi}-{lo}: idx_pick inconsistent")
        if (winner == hi) != (r["seed_pick"] == "✓"):
            raise DataError(f"{season} {rnd} {hi}-{lo}: seed_pick inconsistent")
        key = (season, tuple(sorted((hi, lo))))
        if key not in GAME_DATES:
            raise DataError(f"no date for {key}")
        counters[(season, rnd)] = counters.get((season, rnd), 0) + 1
        rows.append({
            "season": season,
            "game_id": f"{season}-{rnd}-{counters[(season, rnd)]}",
            "round": rnd,
            "date": GAME_DATES[key],
            "team_1": hi, "team_2": lo,
            # TDD §3.1: home_team only for R1 campus games; the higher seed hosts.
            "home_team": hi if rnd == "R1" else "",
            "pts_1": pts_hi, "pts_2": pts_lo,
            "bowl": r["bowl"], "ot": r["ot"],
        })
    games = pd.DataFrame(rows)
    # Structural checks: 3 games per 4-team season, 11 per 12-team season.
    for season, n in games.groupby("season").size().items():
        expected = 11 if season >= 2024 else 3
        if n != expected:
            raise DataError(f"{season}: {n} games, expected {expected}")
    # cfp_wins in the team table must equal wins in the game table.
    wins = pd.concat([
        games.assign(w=games.team_1.where(games.pts_1 > games.pts_2, games.team_2))[["season", "w"]]
    ]).value_counts().rename("wins")
    for _, t in teams[teams.season < CURRENT_SEASON].iterrows():
        got = int(wins.get((t.season, t.team_id), 0))
        if got != t.cfp_wins:
            raise DataError(f"{t.season} {t.team_id}: cfp_wins {t.cfp_wins} but game table has {got}")
    if len(GAME_DATES) != len(games):
        raise DataError(f"{len(GAME_DATES)} dates for {len(games)} games")
    return games


def to_team_scores(teams: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    final_date = games[games["round"] == "F"].set_index("season")["date"]

    def as_of(r):
        if r.season == CURRENT_SEASON:
            return CURRENT_AS_OF
        if not r.scored:
            return ""  # unscored (2020): no index information exists
        # Sources C/F/E/EW are END-OF-SEASON SP+ finals: they include every game through the
        # national title game, so the latest information date is the title game itself.
        return final_date[r.season]

    out = pd.DataFrame({
        "season": teams.season,
        "team_id": teams.team_id,
        "team_name": teams.team,
        "seed": teams.seed,
        "off_idx": teams.off_idx,
        "def_idx": teams.def_idx,
        "coach_cfp": teams.coach_cfp.astype(float),
        "coach_titles": teams.coach_titles.astype(float),
        "composite": teams.w_idx,
        "as_of_date": teams.apply(as_of, axis=1),
        "in_playoff": True,
        "source": teams.src,
    })
    return out[TEAM_SCORE_COLUMNS].sort_values(["season", "seed"]).reset_index(drop=True)


def write(df: pd.DataFrame, path: Path, force: bool) -> None:
    if path.exists() and not force:
        raise SystemExit(f"refusing to overwrite {path} (hand-maintained); pass --force")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  wrote {path} ({len(df)} rows)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source_md", type=Path)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    tables = parse_tables(args.source_md.read_text(encoding="utf-8"))
    teams = build_teams(tables)
    games = build_games(tables, teams)
    scores = to_team_scores(teams, games)
    print("integrity checks passed: index formulas, game/team cross-checks, cfp_wins, dates")

    raw, hold = args.repo / "data" / "raw", args.repo / "data" / "holdout"
    dev_keep = DEV_SEASONS + [CURRENT_SEASON]
    write(scores[scores.season.isin(dev_keep)], raw / "team_scores.csv", args.force)
    write(games[games.season.isin(DEV_SEASONS)], raw / "games.csv", args.force)
    write(pd.DataFrame(columns=MARKET_COLUMNS), raw / "market_lines.csv", args.force)
    write(scores[scores.season.isin(HOLDOUT_SEASONS)], hold / "team_scores.csv", args.force)
    write(games[games.season.isin(HOLDOUT_SEASONS)], hold / "games.csv", args.force)
    write(pd.DataFrame(columns=MARKET_COLUMNS), hold / "market_lines.csv", args.force)

    unscored = scores[(scores.composite.isna()) & (scores.season != CURRENT_SEASON)]
    print(f"seasons: dev={DEV_SEASONS} holdout={HOLDOUT_SEASONS} current={CURRENT_SEASON}")
    print(f"dev games={games.season.isin(DEV_SEASONS).sum()}  "
          f"holdout games={games.season.isin(HOLDOUT_SEASONS).sum()}  "
          f"unscored team-seasons={len(unscored)} ({sorted(unscored.season.unique())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
