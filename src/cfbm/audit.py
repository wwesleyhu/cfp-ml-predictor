"""Leakage audit (TDD §4). Blocking: nothing is fit unless the audit status is not FAIL.

Hard checks (each fails the run):
  1. as_of_date < first CFP game date of the season, for every scored playoff team.
  2. Every component column of team_scores.csv is registered with available_pre_playoff: true.
  3. No used component has outcome_informed: true.
Checks 1 and 3 can be overridden only through config.yaml `audit.overrides.<name>` with a
non-empty reason. An overridden check yields status PASS_WITH_OVERRIDES, and the override is
printed in the header of every report (TDD §4, check 3; extended to check 1, see
docs/decisions.md D3). Check 2 has no override: an unregistered column is a bug.

Soft checks (warnings):
  - rubric_frozen_on later than the scoring dates (as_of_date is the available proxy).
  - Any single component with suspiciously high in-sample AUC on DEV games only. The holdout
    never enters this smell test.

All functions here are pure: callers pass DataFrames. That keeps holdout file access in
holdout.py even though `cfbm audit` also checks the holdout files.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .io import Registry, component_columns, scored_mask

OVERRIDE_AS_OF = "as_of_date_after_first_game"
OVERRIDE_OUTCOME = "outcome_informed"


@dataclass
class CheckResult:
    name: str
    hard: bool
    passed: bool
    overridden: bool = False
    details: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        if self.passed:
            return "PASS"
        if not self.hard:
            return "WARN"
        return "OVERRIDDEN" if self.overridden else "FAIL"


@dataclass
class AuditResult:
    scope: str
    checks: list[CheckResult]
    warnings: list[str]
    overrides_active: list[dict]
    info: dict = field(default_factory=dict)

    @property
    def status(self) -> str:
        if any(c.hard and not c.passed and not c.overridden for c in self.checks):
            return "FAIL"
        if self.overrides_active:
            return "PASS_WITH_OVERRIDES"
        return "PASS"

    @property
    def ok(self) -> bool:
        return self.status != "FAIL"

    def header_lines(self) -> list[str]:
        out = []
        for o in self.overrides_active:
            out.append(f"⚠️ **AUDIT OVERRIDE ACTIVE: `{o['name']}`** ({o['n_affected']} rows). "
                       f"Reason: {o['reason']}")
        if self.status == "FAIL":
            out.append("❌ **AUDIT FAILED**: outputs must not be used.")
        return out

    def to_dict(self) -> dict:
        return {
            "scope": self.scope,
            "status": self.status,
            "checks": [{"name": c.name, "hard": c.hard, "result": c.label, "details": c.details}
                       for c in self.checks],
            "warnings": self.warnings,
            "overrides_active": self.overrides_active,
            "info": self.info,
        }

    def to_markdown(self) -> str:
        lines = [f"## Leakage audit ({self.scope}): **{self.status}**", ""]
        lines += [f"- {h}" for h in self.header_lines()]
        lines += ["", "| check | type | result |", "|---|---|---|"]
        for c in self.checks:
            lines.append(f"| {c.name} | {'hard' if c.hard else 'soft'} | {c.label} |")
        for c in self.checks:
            if c.details:
                lines += ["", f"**{c.name}**", ""] + [f"- {d}" for d in c.details[:40]]
                if len(c.details) > 40:
                    lines.append(f"- … {len(c.details) - 40} more")
        if self.warnings:
            lines += ["", "**Warnings (soft checks)**", ""] + [f"- {w}" for w in self.warnings]
        if self.info.get("component_auc"):
            lines += ["", "**Single-component in-sample AUC on dev games** (smell test, "
                      "direction-agnostic: max(AUC, 1-AUC))", "",
                      "| component | AUC | n games |", "|---|---|---|"]
            for k, v in self.info["component_auc"].items():
                lines.append(f"| {k} | {v['auc']:.3f} | {v['n_games']} |")
        lines += ["", "**Manual protocol (not automated, TDD §4):** blind re-score of ≥3 random "
                  "seasons from pre-playoff sources; see docs/leakage_protocol.md."]
        return "\n".join(lines) + "\n"


def _first_game_dates(games: pd.DataFrame) -> dict[int, pd.Timestamp]:
    if games.empty:
        return {}
    return games.groupby("season")["date"].min().to_dict()


def pairwise_auc(diff: np.ndarray, y: np.ndarray) -> float:
    """AUC of a per-game score difference for predicting team_1 wins, using both orientations
    (Mann-Whitney with mid-ranks for ties)."""
    s = np.concatenate([diff, -diff])
    lab = np.concatenate([y, 1 - y]).astype(bool)
    r = rankdata(s)
    n_pos, n_neg = lab.sum(), (~lab).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((r[lab].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def component_aucs(scores: pd.DataFrame, games: pd.DataFrame, columns: list[str]) -> dict:
    sm = scores[scored_mask(scores)].set_index(["season", "team_id"])
    out = {}
    keys1 = list(zip(games.season, games.team_1))
    keys2 = list(zip(games.season, games.team_2))
    ok = np.array([(a in sm.index) and (b in sm.index) for a, b in zip(keys1, keys2)], dtype=bool)
    g = games[ok]
    if g.empty:
        return out
    y = (g.pts_1.values > g.pts_2.values).astype(float)
    for c in columns:
        d = sm.loc[list(zip(g.season, g.team_1)), c].values - sm.loc[list(zip(g.season, g.team_2)), c].values
        a = pairwise_auc(d, y)
        out[c] = {"auc": max(a, 1 - a), "raw_auc": a, "n_games": int(len(g))}
    return out


def run_audit(
    scores: pd.DataFrame,
    games: pd.DataFrame,
    registry: Registry,
    overrides: dict,
    *,
    scope: str,
    extra_first_game_dates: dict[int, dt.date] | None = None,
    auc_games: pd.DataFrame | None = None,
    auc_scores: pd.DataFrame | None = None,
    auc_threshold: float = 0.9,
) -> AuditResult:
    checks: list[CheckResult] = []
    warnings: list[str] = []
    active: list[dict] = []
    info: dict = {}

    def override(name: str) -> dict | None:
        o = (overrides or {}).get(name) or {}
        return o if o.get("enabled") else None

    comps = component_columns(scores)
    sm = scored_mask(scores)
    playoff_scored = scores[sm & scores["in_playoff"]]

    # ---- Hard check 1: as_of_date before the season's first CFP game ---------------------
    first = {int(k): pd.Timestamp(v) for k, v in _first_game_dates(games).items()}
    for k, v in (extra_first_game_dates or {}).items():
        first.setdefault(int(k), pd.Timestamp(v))
    c1 = CheckResult("1. as_of_date < first CFP game date", hard=True, passed=True)
    late_rows = 0
    for season, grp in playoff_scored.groupby("season"):
        if season not in first:
            c1.passed = False
            late_rows += len(grp)
            c1.details.append(f"{season}: no first-game date (no games and no bracket date); "
                              f"cannot verify {len(grp)} teams")
            continue
        late = grp[grp["as_of_date"] >= first[season]]
        if len(late):
            c1.passed = False
            late_rows += len(late)
            c1.details.append(
                f"{season}: {len(late)}/{len(grp)} teams have as_of_date "
                f"{late['as_of_date'].max().date()} >= first game {first[season].date()}")
    unscored = scores[~sm & scores["in_playoff"]]
    if len(unscored):
        c1.details.append(
            "unscored (no composite; excluded from modelling): "
            + ", ".join(f"{r.season} {r.team_id}" for r in unscored.itertuples()))
    if not c1.passed:
        o = override(OVERRIDE_AS_OF)
        if o:
            c1.overridden = True
            active.append({"name": OVERRIDE_AS_OF, "reason": " ".join(str(o["reason"]).split()),
                           "n_affected": late_rows})
    checks.append(c1)

    # ---- Hard check 2: every component registered and available pre-playoff --------------
    c2 = CheckResult("2. components registered & available_pre_playoff", hard=True, passed=True)
    for c in comps:
        e = registry.get(c)
        if e is None:
            c2.passed = False
            c2.details.append(f"{c}: not in component_registry.yaml")
        elif e.get("available_pre_playoff") is not True:
            c2.passed = False
            c2.details.append(f"{c}: available_pre_playoff is not true")
    checks.append(c2)

    # ---- Hard check 3: no outcome-informed component --------------------------------------
    c3 = CheckResult("3. no outcome_informed component", hard=True, passed=True)
    informed = [c for c in comps if (registry.get(c) or {}).get("outcome_informed") is True]
    if informed:
        c3.passed = False
        c3.details.append(f"outcome_informed: true for {informed}")
        o = override(OVERRIDE_OUTCOME)
        if o:
            c3.overridden = True
            active.append({"name": OVERRIDE_OUTCOME, "reason": " ".join(str(o["reason"]).split()),
                           "n_affected": len(informed)})
    checks.append(c3)

    # ---- Soft: rubric frozen after scoring -------------------------------------------------
    s_rubric = CheckResult("soft: rubric frozen before scoring", hard=False, passed=True)
    for c in comps:
        frozen = (registry.get(c) or {}).get("rubric_frozen_on")
        if frozen is None:
            continue
        frozen = pd.Timestamp(frozen)
        # TDD: "rubric_frozen_on later than the scoring dates". There is no scored_on column,
        # so as_of_date (the latest information in the score) is the scoring-date proxy.
        dates = scores.loc[sm, "scored_on"] if "scored_on" in scores else scores.loc[sm, "as_of_date"]
        n_after = int((pd.to_datetime(dates) < frozen).sum())
        if n_after:
            s_rubric.passed = False
            s_rubric.details.append(f"{c}: rubric frozen {frozen.date()}, after the scoring "
                                    f"date of {n_after}/{int(sm.sum())} scored rows")
    if not s_rubric.passed:
        warnings.append("Rubric frozen after the scoring/as_of dates of historical rows: the "
                        "index was designed with knowledge of those seasons' outcomes.")
    checks.append(s_rubric)

    # ---- Soft: single-component AUC smell test (dev games only) ----------------------------
    if auc_games is not None and len(auc_games):
        aucs = component_aucs(auc_scores if auc_scores is not None else scores,
                              auc_games, comps + ["composite"])
        info["component_auc"] = aucs
        s_auc = CheckResult("soft: single-component AUC < threshold", hard=False, passed=True)
        for c, v in aucs.items():
            if v["auc"] >= auc_threshold:
                s_auc.passed = False
                s_auc.details.append(f"{c}: AUC {v['auc']:.3f} >= {auc_threshold}")
        if not s_auc.passed:
            warnings.append("A single component predicts dev outcomes suspiciously well in-sample.")
        checks.append(s_auc)

    return AuditResult(scope=scope, checks=checks, warnings=warnings, overrides_active=active, info=info)


def merge_audits(results: list[AuditResult], scope: str) -> AuditResult:
    """Combine dev + holdout audits for `cfbm audit --scope all`."""
    checks, warnings, active, info = [], [], {}, {}
    for r in results:
        for c in r.checks:
            checks.append(CheckResult(f"[{r.scope}] {c.name}", c.hard, c.passed, c.overridden, c.details))
        warnings += [f"[{r.scope}] {w}" for w in r.warnings]
        for o in r.overrides_active:
            if o["name"] in active:
                active[o["name"]]["n_affected"] += o["n_affected"]
            else:
                active[o["name"]] = dict(o)
        info.update(r.info)
    return AuditResult(scope, checks, warnings, list(active.values()), info)
