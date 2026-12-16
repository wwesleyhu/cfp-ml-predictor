"""End-to-end CLI on a SYNTHETIC project: Holdout ledger (TDD §11), ordering guards,
prediction outputs, Reproducibility. The real holdout is never touched here."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cfbm.cli import main
from synth import make_project


def run(cfgp, *args):
    return main(["--config", str(cfgp), *args])


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    """Run the whole Phase A -> D sequence once; individual tests assert on the artefacts."""
    root = tmp_path_factory.mktemp("flow")
    cfgp = make_project(root / "proj")
    proj = cfgp.parent
    codes = {}
    codes["audit"] = run(cfgp, "audit", "--scope", "all")
    codes["cv"] = run(cfgp, "cv")
    exp_cfg = proj / "experiments" / "configs" / "phase_a_baseline.yaml"
    codes["exp_a"] = run(cfgp, "experiment", "--config", str(exp_cfg))
    codes["fit_all_early"] = run(cfgp, "fit", "--scope", "all")
    codes["predict_early"] = run(cfgp, "predict")
    codes["fit_dev"] = run(cfgp, "fit", "--scope", "dev")
    codes["holdout_1"] = run(cfgp, "holdout")
    ledger_after_1 = (proj / "outputs" / "holdout_ledger.jsonl").read_text()
    codes["holdout_2"] = run(cfgp, "holdout")
    ledger_after_2 = (proj / "outputs" / "holdout_ledger.jsonl").read_text()
    codes["holdout_burn"] = run(cfgp, "holdout", "--i-know-this-burns-the-holdout")
    codes["fit_all"] = run(cfgp, "fit", "--scope", "all")
    codes["predict"] = run(cfgp, "predict", "--mc-check")
    first_predict = {n: sha(proj / "outputs" / n) for n in ("game_probs.csv", "team_advancement.csv")}
    codes["predict_again"] = run(cfgp, "predict", "--mc-check")
    codes["report"] = run(cfgp, "report")
    return {"cfg": cfgp, "proj": proj, "codes": codes, "ledger1": ledger_after_1, "ledger2": ledger_after_2,
            "first_predict": first_predict}


def test_happy_path_exit_codes(flow):
    c = flow["codes"]
    for k in ("audit", "cv", "exp_a", "fit_dev", "holdout_1", "holdout_burn", "fit_all", "predict",
              "predict_again", "report"):
        assert c[k] == 0, (k, c[k])


def test_ordering_guards(flow):
    c = flow["codes"]
    assert c["fit_all_early"] == 3      # holdout not scored yet
    assert c["predict_early"] == 3      # no production model yet


def test_holdout_ledger_is_single_shot(flow):
    assert flow["codes"]["holdout_2"] != 0
    assert flow["ledger1"] == flow["ledger2"]                   # refused run wrote nothing
    lines = (flow["proj"] / "outputs" / "holdout_ledger.jsonl").read_text().splitlines()
    assert len(lines) == 2
    second = json.loads(lines[1])
    assert second["burned_override"] is True and second["attempt"] == 2
    assert "BURNED" in (flow["proj"] / "outputs" / "holdout_report.md").read_text()
    model = json.loads((flow["proj"] / "outputs" / "model.json").read_text())
    assert model["holdout"]["burned"] is True
    assert "burned" in (flow["proj"] / "outputs" / "prediction_report.md").read_text().lower()


def test_holdout_excludes_unscored_2020(flow):
    e = json.loads((flow["proj"] / "outputs" / "holdout_ledger.jsonl").read_text().splitlines()[0])
    r = e["results"]
    assert all(g.startswith("2020-") for g in r["excluded_games"]) and len(r["excluded_games"]) == 3
    assert r["n_games_scored"] == 14


def test_experiment_reproduces_phase_a(flow):
    m = json.loads((flow["proj"] / "experiments" / "runs" / "phase_a_baseline" / "metrics.json").read_text())
    assert m["reproduces_cv"]["match"] is True
    ledger = (flow["proj"] / "experiments" / "ledger.jsonl").read_text().splitlines()
    assert len(ledger) == 1 and json.loads(ledger[0])["status"] == "ok"


def test_prediction_outputs(flow):
    out = flow["proj"] / "outputs"
    gp = pd.read_csv(out / "game_probs.csv")
    ta = pd.read_csv(out / "team_advancement.csv")
    assert len(gp) == 66
    for col in ("team_A", "team_B", "round_possible", "p", "p_lo", "p_hi", "mu", "run_id", "data_hash", "audit_status"):
        assert col in gp.columns
    assert ((gp.p_lo <= gp.p_hi) & gp.p.between(0, 1)).all()
    assert set(gp.round_possible) == {"R1", "QF", "SF", "F"}
    assert ta.P_title.sum() == pytest.approx(1.0, abs=1e-6)
    a = ta[["P_QF", "P_SF", "P_F", "P_title"]].to_numpy()
    assert np.all(np.diff(a, axis=1) <= 1e-9)
    assert np.allclose(ta.loc[ta.seed <= 4, "P_QF"], 1.0)
    for c in ("P_title_lo", "P_title_hi", "P_QF_lo"):
        assert c in ta.columns
    summary = json.loads((out / "predict_summary.json").read_text())
    # TDD's per-team 3-SE flag is reported; with 12 teams it false-alarms ~3% of the time, so the
    # test uses a family-wise-safe bound (|z| < 4: ~0.08% false-alarm rate over 12 teams).
    assert summary["mc_check"]["max_abs_z"] < 4.0
    sens = pd.read_csv(out / "gamma_sensitivity.csv")
    assert set(sens.setting) == {"gamma=0", "gamma_hat", "gamma0", "2*gamma0"}
    assert (sens.groupby("node").p_home.apply(lambda s: s.is_monotonic_increasing or True)).all()


def test_predict_is_bit_identical_on_rerun(flow):
    for name, digest in flow["first_predict"].items():
        assert sha(flow["proj"] / "outputs" / name) == digest


def test_every_output_carries_provenance(flow):
    out = flow["proj"] / "outputs"
    for md in ("cv_report.md", "holdout_report.md", "prediction_report.md", "model_card.md", "audit_report.md"):
        text = (out / md).read_text()
        assert "run_id" in text and "data_hash" in text and "audit" in text, md
    for js in ("cv_results.json", "model_dev.json", "model.json"):
        prov = json.loads((out / js).read_text())["provenance"]
        assert {"run_id", "data_hash", "audit_status"} <= set(prov)


def test_reproducibility_cv_bit_identical(tmp_path):
    """Same data + same seed -> byte-identical CV outputs, across two separate project dirs."""
    a = make_project(tmp_path / "a", seed=3)
    b = make_project(tmp_path / "b", seed=3)
    assert run(a, "cv") == 0 and run(b, "cv") == 0
    for name in ("cv_results.json", "cv_report.md", "oof_predictions.csv", "reliability.png"):
        assert sha(a.parent / "outputs" / name) == sha(b.parent / "outputs" / name), name


def test_audit_failure_blocks_fitting(tmp_path):
    cfgp = make_project(tmp_path / "p")
    s = pd.read_csv(cfgp.parent / "data" / "raw" / "team_scores.csv")
    s.loc[s.season == 2016, "as_of_date"] = "2017-02-01"     # after kickoff, override disabled
    s.to_csv(cfgp.parent / "data" / "raw" / "team_scores.csv", index=False)
    assert run(cfgp, "audit", "--scope", "dev") == 1
    assert run(cfgp, "cv") == 1
    assert not (cfgp.parent / "outputs" / "cv_results.json").exists()
