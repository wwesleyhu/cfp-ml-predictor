"""TDD §11 Audit tests + integrity of the real input files."""
import numpy as np
import pandas as pd
import pytest

from cfbm.audit import pairwise_auc, run_audit
from cfbm.io import Registry, SchemaError, component_columns, validate_team_scores

from synth import simulate_all

OVR_OFF = {"as_of_date_after_first_game": {"enabled": False, "reason": ""},
           "outcome_informed": {"enabled": False, "reason": ""}}


def _registry(informed=False):
    comps = {c: {"name": c, "available_pre_playoff": True, "outcome_informed": False,
                 "rubric_frozen_on": "2014-06-01"} for c in ("off_idx", "def_idx", "coach_cfp", "coach_titles")}
    if informed:
        comps["def_idx"]["outcome_informed"] = True
    return Registry(comps, {"off_idx": 0.55, "def_idx": 0.45})


@pytest.fixture()
def synth():
    s, g = simulate_all(1, seasons=[2016, 2024])
    s["as_of_date"] = pd.to_datetime(s["as_of_date"])
    g["date"] = pd.to_datetime(g["date"])
    return s, g


def test_clean_synthetic_data_passes(synth):
    s, g = synth
    a = run_audit(s, g, _registry(), OVR_OFF, scope="dev", auc_games=g)
    assert a.status == "PASS" and a.ok


def test_as_of_after_kickoff_fails(synth):
    s, g = synth
    s.loc[(s.season == 2024) & (s.seed == 3), "as_of_date"] = pd.Timestamp("2025-01-15")
    a = run_audit(s, g, _registry(), OVR_OFF, scope="dev")
    assert a.status == "FAIL" and not a.ok
    ovr = {**OVR_OFF, "as_of_date_after_first_game": {"enabled": True, "reason": "test"}}
    a2 = run_audit(s, g, _registry(), ovr, scope="dev")
    assert a2.status == "PASS_WITH_OVERRIDES"
    assert any("as_of_date_after_first_game" in line for line in a2.header_lines())


def test_outcome_informed_without_override_fails(synth):
    s, g = synth
    a = run_audit(s, g, _registry(informed=True), OVR_OFF, scope="dev")
    assert a.status == "FAIL"
    ovr = {**OVR_OFF, "outcome_informed": {"enabled": True, "reason": "test"}}
    a2 = run_audit(s, g, _registry(informed=True), ovr, scope="dev")
    assert a2.status == "PASS_WITH_OVERRIDES" and a2.header_lines()


def test_unregistered_or_unavailable_component_fails(synth):
    s, g = synth
    s["mystery"] = 1.0
    assert run_audit(s, g, _registry(), OVR_OFF, scope="dev").status == "FAIL"
    s = s.drop(columns="mystery")
    reg = _registry()
    reg.components["coach_cfp"]["available_pre_playoff"] = False
    assert run_audit(s, g, reg, OVR_OFF, scope="dev").status == "FAIL"


def test_season_without_first_game_date_cannot_verify(synth):
    s, g = synth
    extra = s[s.season == 2024].copy()
    extra["season"] = 2026
    s2 = pd.concat([s, extra])
    assert run_audit(s2, g, _registry(), OVR_OFF, scope="dev").status == "FAIL"
    ok = run_audit(s2, g, _registry(), OVR_OFF, scope="dev",
                   extra_first_game_dates={2026: pd.Timestamp("2027-12-31")})
    assert ok.status == "PASS"


def test_auc_smell_test_flags_perfect_component(synth):
    s, g = synth
    s["off_idx"] = 0.0
    winners = np.where(g.pts_1 > g.pts_2, g.team_1, g.team_2)
    wins = pd.Series(winners).value_counts()
    s["off_idx"] = s.team_id.map(wins).fillna(0).astype(float) * 10   # leak: number of playoff wins
    s["composite"] = 0.55 * s.off_idx + 0.45 * s.def_idx
    a = run_audit(s, g, _registry(), OVR_OFF, scope="dev", auc_games=g)
    assert a.info["component_auc"]["off_idx"]["auc"] >= 0.9
    assert a.warnings


def test_pairwise_auc_basic():
    assert pairwise_auc(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0])) == 1.0
    assert pairwise_auc(np.array([1.0, 2.0]), np.array([0.0, 0.0])) == 0.0


# ---------------------------------------------------------------------------------------
# Real input files (dev side only: holdout contents are not inspected by the test suite)
# ---------------------------------------------------------------------------------------
def test_real_dev_files_schema(cfg, dev_bundle):
    s, g = dev_bundle.scores, dev_bundle.games
    assert sorted(g.season.unique()) == cfg.dev_seasons
    assert len(g) == 35
    assert component_columns(s) == ["off_idx", "def_idx", "coach_cfp", "coach_titles"]
    assert set(s.season.unique()) == set(cfg.dev_seasons) | {cfg.current_season}
    validate_team_scores(s, dev_bundle.registry)
    # home field only in 2024 R1, higher seed at home
    home = g[g.home_team.notna()]
    assert len(home) == 4 and set(home["round"]) == {"R1"} and (home.home_team == home.team_1).all()


def test_composite_formula_enforced(dev_bundle):
    s = dev_bundle.scores.copy()
    s.loc[0, "composite"] += 0.5
    with pytest.raises(SchemaError):
        validate_team_scores(s, dev_bundle.registry)


def test_dev_files_hold_no_holdout_season(cfg, dev_bundle):
    assert not set(dev_bundle.scores.season) & set(cfg.holdout_seasons)
    assert not set(dev_bundle.games.season) & set(cfg.holdout_seasons)


def test_current_season_rows_match_bracket(cfg, dev_bundle):
    from cfbm.bracket import load_bracket
    b = load_bracket(cfg.bracket_path)
    cur = dev_bundle.scores[dev_bundle.scores.season == cfg.current_season].set_index("team_id")
    assert sorted(cur.index) == sorted(b.teams)
    for t in b.teams:
        assert int(cur.at[t, "seed"]) == b.seeds[t]
        assert cur.at[t, "as_of_date"] < pd.Timestamp(b.first_game_date)
