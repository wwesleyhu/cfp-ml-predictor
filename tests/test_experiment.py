"""TDD §11 Experiment ledger + search-space lock + Phase A artefact consistency."""
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from cfbm.cli import main
from synth import make_project

REPO = Path(__file__).resolve().parents[1]
# Pinned hash of the pre-registered search space (TDD §15.2). Changing search_space.yaml is
# Wesley's decision only; scripts/relock_search_space.py prints the value to paste here.
SEARCH_SPACE_SHA256 = "3456bfd75c5d008b8caec3a86f19b6c35f9d13f9d6dfd25c879ce7f2a486e18f"


def run(cfgp, *args):
    return main(["--config", str(cfgp), *args])


def ledger(proj):
    p = proj / "experiments" / "ledger.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def write_cfg(proj, name, doc):
    p = proj / "experiments" / "configs" / f"{name}.yaml"
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    return p


def test_search_space_is_locked_and_pinned():
    space = REPO / "experiments" / "search_space.yaml"
    digest = hashlib.sha256(space.read_bytes()).hexdigest()
    assert digest == SEARCH_SPACE_SHA256
    lock = yaml.safe_load((REPO / "experiments" / "search_space.lock").read_text())
    assert lock["sha256"] == digest


@pytest.fixture()
def proj(tmp_path):
    return make_project(tmp_path / "p").parent


GOOD = {"run_name": "m0-small", "model": "M0",
        "hparams": {"lambda": [0.1, 1.0], "half_life": [4, float("inf")], "norm": "global",
                    "gamma0": "1x", "lambda_gamma": 8.0}}


def test_each_run_appends_exactly_one_line(proj):
    cfgp = proj / "config.yaml"
    assert run(cfgp, "experiment", "--config", str(write_cfg(proj, "good", GOOD))) == 0
    assert len(ledger(proj)) == 1 and ledger(proj)[0]["status"] == "ok"
    run_dir = proj / "experiments" / "runs" / ledger(proj)[0]["run_id"]
    for f in ("config.yaml", "spec.json", "metrics.json", "oof.csv", "report.md"):
        assert (run_dir / f).exists()
    bad = dict(GOOD, hparams={**GOOD["hparams"], "lambda": 1e4})
    assert run(cfgp, "experiment", "--config", str(write_cfg(proj, "bad", bad))) == 2
    assert len(ledger(proj)) == 2 and ledger(proj)[1]["status"] == "rejected"
    assert ledger(proj)[1]["trial"] == 2          # rejected runs count toward the budget


@pytest.mark.parametrize("bad", [
    {"model": "M3"},
    {"model": "M0", "components": ["off_idx"]},                       # components not for M0
    {"model": "M1"},                                                    # M1 needs components
    {"model": "M1", "components": ["off_idx", "talent_rk"]},           # unregistered component
    {"model": "M0", "hparams": {"margin_cap": 28}},                    # margin_cap is M2-only
    {"model": "M0", "hparams": {"half_life": 3}},                      # not a pre-registered choice
    {"model": "M0", "hparams": {"gamma0": "3x"}},
    {"model": "M0", "hparams": {"lambda_gamma": 1e-3}},
    {"model": "M0", "hparams": {"tree_depth": 3}},                     # new hyperparameter: out of scope
    {"model": "M0", "flags": {"sigma_loo": True}},                     # M2-only flag
    {"model": "M0", "new_feature": "x"},                                # new top-level key
])
def test_out_of_space_configs_rejected(proj, bad):
    cfgp = proj / "config.yaml"
    assert run(cfgp, "experiment", "--config", str(write_cfg(proj, "x", bad))) == 2
    assert ledger(proj)[-1]["status"] == "rejected"


def test_check_mode_writes_nothing(proj):
    cfgp = proj / "config.yaml"
    assert run(cfgp, "experiment", "--config", str(write_cfg(proj, "g", GOOD)), "--check") == 0
    assert run(cfgp, "experiment", "--config", str(write_cfg(proj, "b", {"model": "M9"})), "--check") == 2
    assert ledger(proj) == []


def test_budget_and_lock_refusals(proj):
    cfgp = proj / "config.yaml"
    space = proj / "experiments" / "search_space.yaml"
    doc = yaml.safe_load(space.read_text())
    doc["budget"]["max_trials"] = 2
    space.write_text(yaml.safe_dump(doc))
    # modified without relocking -> refused, not counted
    assert run(cfgp, "experiment", "--config", str(write_cfg(proj, "g", GOOD))) == 3
    assert ledger(proj)[-1]["status"] == "refused"
    digest = hashlib.sha256(space.read_bytes()).hexdigest()
    (proj / "experiments" / "search_space.lock").write_text(f"sha256: {digest}\n")
    bad = write_cfg(proj, "b", {"model": "M9"})
    assert run(cfgp, "experiment", "--config", str(bad)) == 2
    assert run(cfgp, "experiment", "--config", str(bad)) == 2
    assert run(cfgp, "experiment", "--config", str(write_cfg(proj, "g", GOOD))) == 3   # budget exhausted
    statuses = [e["status"] for e in ledger(proj)]
    assert statuses == ["refused", "rejected", "rejected", "refused"]


def test_phase_a_baseline_runs_once_and_is_free(proj):
    cfgp = proj / "config.yaml"
    assert run(cfgp, "cv") == 0
    pa = proj / "experiments" / "configs" / "phase_a_baseline.yaml"
    assert run(cfgp, "experiment", "--config", str(pa)) == 0
    assert run(cfgp, "experiment", "--config", str(pa)) == 3
    e = ledger(proj)
    assert e[0]["trial"] is None and e[0]["run_id"] == "phase_a_baseline"
    assert run(cfgp, "experiment", "--config", str(write_cfg(proj, "good", GOOD))) == 0
    assert ledger(proj)[-1]["trial"] == 1                     # baseline did not consume a trial
    assert ledger(proj)[-1]["delta_vs_phase_a"] is not None


def test_compare_is_read_only_and_antisymmetric(proj):
    """`cfbm compare` (TDD §15.4 helper): paired CI between two ledger runs, no ledger line."""
    from cfbm.config import load_config
    from cfbm.experiment import compare_runs
    cfgp = proj / "config.yaml"
    m1 = {"run_name": "m1-small", "model": "M1", "components": ["off_idx", "def_idx"],
          "hparams": {"lambda": [1.0, 10.0], "half_life": 4, "norm": "global"}}
    assert run(cfgp, "experiment", "--config", str(write_cfg(proj, "good", GOOD))) == 0
    assert run(cfgp, "experiment", "--config", str(write_cfg(proj, "m1", m1))) == 0
    ids = [e["run_id"] for e in ledger(proj)]
    before = (proj / "experiments" / "ledger.jsonl").read_bytes()
    assert run(cfgp, "compare", ids[0], ids[1]) == 0
    assert (proj / "experiments" / "ledger.jsonl").read_bytes() == before
    cfg = load_config(cfgp)
    ab, ba = compare_runs(cfg, ids[0], ids[1]), compare_runs(cfg, ids[1], ids[0])
    assert ab["delta"]["mean"] == pytest.approx(-ba["delta"]["mean"], abs=1e-12)
    assert ab["delta"]["lo"] == pytest.approx(-ba["delta"]["hi"], abs=1e-12)
    assert ab["delta"]["excludes_zero"] == ba["delta"]["excludes_zero"]
    if not ab["delta"]["excludes_zero"]:
        assert ids[0] in ab["verdict"]            # M0 is simpler than M1
    assert run(cfgp, "compare", ids[0], "no-such-run") == 1


# ---------------------------------------------------------------------------------------
# The committed Phase A artefacts in this repo are internally consistent.
# ---------------------------------------------------------------------------------------
def test_committed_phase_a_artifacts_consistent():
    cvp = REPO / "outputs" / "cv_results.json"
    run_dir = REPO / "experiments" / "runs" / "phase_a_baseline"
    if not (cvp.exists() and run_dir.exists()):
        pytest.skip("Phase A artefacts not generated yet")
    cv = json.loads(cvp.read_text())
    m = json.loads((run_dir / "metrics.json").read_text())
    spec = json.loads((run_dir / "spec.json").read_text())
    assert m["reproduces_cv"]["match"] is True
    assert spec["spec"] == cv["chosen"]["spec"]
    assert spec["hparams"] == cv["chosen"]["final_hparams"]
    # Same model, same RNG streams -> the comparison CIs are identical in both reports.
    chosen = cv["chosen"]["model"]
    for key, base in (("vs_b1", "B1"), ("vs_b0", "B0")):
        assert m[key] == cv["models"][chosen]["vs"][base], key
    led = [json.loads(l) for l in (REPO / "experiments" / "ledger.jsonl").read_text().splitlines()]
    assert led[0]["run_id"] == "phase_a_baseline" and led[0]["status"] == "ok"
