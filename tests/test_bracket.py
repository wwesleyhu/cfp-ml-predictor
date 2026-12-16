"""TDD §11: Bracket mass, Deterministic bracket, Recursion vs MC; plus parsing of the real 2026 tree."""
import math

import numpy as np
import pandas as pd
import pytest

from cfbm.bracket import (ADV_COLUMNS, BracketError, BracketPredictor, advancement, exact_win_probs,
                          load_bracket, mc_check, pair_table, parse_bracket)
from cfbm.features import NormStats
from cfbm.models import LogisticModel, ModelSpec

TEMPLATE = {
    "season": 2030, "teams": {i: f"team_{chr(96 + i)}" for i in range(1, 13)},
    "tree": {"F": {
        "SF1": {"QF1": ["seed_1", {"R1": ["seed_8", "seed_9"], "home": "seed_8"}],
                "QF4": ["seed_4", {"R1": ["seed_5", "seed_12"], "home": "seed_5"}]},
        "SF2": {"QF2": ["seed_2", {"R1": ["seed_7", "seed_10"], "home": "seed_7"}],
                "QF3": ["seed_3", {"R1": ["seed_6", "seed_11"], "home": "seed_6"}]}}},
}


def random_prob(n, seed):
    rng = np.random.default_rng(seed)
    A = rng.uniform(0.05, 0.95, (n, n))
    P = np.triu(A, 1)
    P = P + np.tril(1 - P.T, -1)
    np.fill_diagonal(P, 0.5)
    return P


@pytest.fixture(scope="module")
def real_bracket(cfg):
    return load_bracket(cfg.bracket_path)


def test_real_2026_bracket_structure(real_bracket):
    b = real_bracket
    assert b.season == 2026 and len(b.teams) == 12 and b.teams[0] == "georgia"
    rounds = [n.round for n in b.internal_nodes()]
    assert rounds.count("R1") == 4 and rounds.count("QF") == 4 and rounds.count("SF") == 2 and rounds.count("F") == 1
    # verified pairings: 1/8-9 & 4/5-12 share a semifinal; 2/7-10 & 3/6-11 the other
    assert b.meeting_node("georgia", "wake-forest").name == "SF1"
    assert b.meeting_node("utah", "notre-dame").name == "SF2"
    assert b.meeting_node("byu", "indiana").round == "R1"
    homes = {n.home for n in b.internal_nodes() if n.round == "R1"}
    assert homes == {"byu", "texas", "miami", "tennessee"}
    assert str(b.first_game_date) == "2026-12-18"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bracket_mass_and_monotone(real_bracket, seed):
    P = random_prob(12, seed)
    W = exact_win_probs(real_bracket, lambda node: P)
    for node in real_bracket.root.postorder():
        assert W[node.name].sum() == pytest.approx(1.0, abs=1e-12)
        outside = np.ones(12, bool)
        outside[[real_bracket.index[t] for t in node.teams()]] = False
        assert np.all(W[node.name][outside] == 0)
    adv = advancement(real_bracket, W)
    a = adv[ADV_COLUMNS].to_numpy()
    assert np.all(np.diff(a, axis=1) <= 1e-12)
    byes = adv[adv.seed <= 4]
    assert np.allclose(byes.P_QF, 1.0)
    assert adv.P_QF.sum() == pytest.approx(8.0) and adv.P_SF.sum() == pytest.approx(4.0)
    assert adv.P_F.sum() == pytest.approx(2.0) and adv.P_title.sum() == pytest.approx(1.0)


def test_deterministic_bracket_top_seed_wins(real_bracket):
    seeds = np.array([real_bracket.seeds[t] for t in real_bracket.teams])
    P = (seeds[:, None] < seeds[None, :]).astype(float)   # better seed always wins
    np.fill_diagonal(P, 0.5)
    adv = advancement(real_bracket, exact_win_probs(real_bracket, lambda n: P))
    assert adv.loc[adv.seed == 1, "P_title"].item() == 1.0
    assert adv.loc[adv.seed != 1, "P_title"].sum() == 0.0
    assert set(adv.loc[adv.P_SF == 1.0, "seed"]) == {1, 2, 3, 4}


def test_recursion_vs_monte_carlo(real_bracket):
    P = random_prob(12, 42)
    res = mc_check(real_bracket, lambda n: P, 100_000, 123)
    assert res["passed"], res


def test_parse_template_and_errors():
    b = parse_bracket(TEMPLATE)
    assert [n.name for n in b.internal_nodes()][:2] == ["QF1/R1", "QF1"]
    bad = {**TEMPLATE, "tree": {"F": {"SF1": ["seed_1", "seed_1"], "SF2": ["seed_2", "seed_3"]}}}
    with pytest.raises(BracketError):
        parse_bracket(bad)
    bad_home = {"season": 1, "teams": {1: "a", 2: "b", 3: "c", 4: "d"},
                "tree": {"F": {"SF1": ["seed_1", "seed_4"], "SF2": ["seed_2", "seed_3"]}, "home": "seed_1"}}
    with pytest.raises(BracketError):
        parse_bracket(bad_home)   # home field outside R1 is not allowed


def test_pair_table_covers_all_pairs_once():
    b = parse_bracket(TEMPLATE)
    pairs = pair_table(b)
    assert len(pairs) == 66
    assert all(b.seeds[a] < b.seeds[c] for a, c, _ in pairs)
    assert {n.round for _, _, n in pairs} == {"R1", "QF", "SF", "F"}


def _predictor(bracket, rest_bye=False, gamma=0.4):
    vals = pd.DataFrame({"composite": np.linspace(100, 70, 12)}, index=bracket.teams)
    model = LogisticModel(0.1, 8, 0.25)
    model.beta = np.array([0.6] + ([0.3] if rest_bye else []))
    model.gamma = gamma
    norm = NormStats("global", ("composite",), {"composite": 10.0}, ())
    return BracketPredictor(model, ModelSpec("M0", rest_bye=rest_bye), norm, vals, bracket)


def test_home_field_only_at_r1_and_symmetric():
    b = parse_bracket(TEMPLATE)
    pr = _predictor(b)
    r1 = b.meeting_node("team_h", "team_i")             # seeds 8 v 9, team_h at home
    neutral = pr.neutral_matrix()
    i, j = b.index["team_h"], b.index["team_i"]
    assert pr.prob(r1)[i, j] > neutral[i, j]
    for node in b.internal_nodes():
        P = pr.prob(node)
        np.testing.assert_allclose(P + P.T, 1.0, atol=1e-12)
        if node.round != "R1":
            np.testing.assert_allclose(P, neutral, atol=1e-15)


def test_rest_bye_context_only_at_bye_teams_first_game():
    b = parse_bracket(TEMPLATE)
    pr = _predictor(b, rest_bye=True)
    qf1 = b.meeting_node("team_a", "team_h")            # seed 1 (bye) v R1 winner
    i, j = b.index["team_a"], b.index["team_h"]
    X, _ = pr._context(qf1)
    rb = X[:, -1].reshape(12, 12)
    assert rb[i, j] == 1.0 and rb[j, i] == -1.0
    sf = b.meeting_node("team_a", "team_d")
    X2, _ = pr._context(sf)
    assert np.all(X2[:, -1] == 0)
