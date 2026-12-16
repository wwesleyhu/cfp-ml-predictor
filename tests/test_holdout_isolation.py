"""TDD §11 Holdout isolation: no code path other than holdout.py reads data/holdout/."""
import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "cfbm"
ALLOWED_IMPORTERS = {"cli.py"}          # dispatches holdout / fit --scope all / predict / report


def _modules():
    return sorted(p for p in SRC.glob("*.py"))


@pytest.mark.parametrize("path", _modules(), ids=lambda p: p.name)
def test_only_holdout_py_names_the_holdout_directory(path):
    if path.name == "holdout.py":
        return
    text = path.read_text()
    for needle in ("holdout_dir", "data/holdout", "data\\holdout"):
        assert needle not in text, f"{path.name} references {needle!r}"


def _imports_holdout(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.endswith("holdout") or (mod in ("", "cfbm") and any(a.name == "holdout" for a in node.names)):
                return True
        if isinstance(node, ast.Import) and any(a.name.endswith(".holdout") for a in node.names):
            return True
    return False


@pytest.mark.parametrize("path", _modules(), ids=lambda p: p.name)
def test_only_cli_imports_holdout(path):
    if path.name in ALLOWED_IMPORTERS or path.name == "holdout.py":
        return
    assert not _imports_holdout(ast.parse(path.read_text())), f"{path.name} imports cfbm.holdout"


def test_dev_paths_refuse_holdout_seasons(tmp_path):
    """cv / experiment / fit --scope dev all go through io.load_dev, which refuses holdout seasons."""
    from synth import make_project
    import pandas as pd
    from cfbm.config import load_config
    from cfbm.io import SchemaError, load_dev
    cfgp = make_project(tmp_path / "p")
    cfg = load_config(cfgp)
    raw = cfg.raw_dir
    hold = cfg.path_of("holdout_dir")     # the test itself may read it to build the bad fixture
    g = pd.concat([pd.read_csv(raw / "games.csv"), pd.read_csv(hold / "games.csv").head(1)])
    g.to_csv(raw / "games.csv", index=False)
    with pytest.raises(SchemaError):
        load_dev(cfg)


def test_cli_dev_commands_fail_on_leaked_holdout(tmp_path):
    from synth import make_project
    import pandas as pd
    from cfbm.cli import main
    from cfbm.config import load_config
    cfgp = make_project(tmp_path / "p")
    cfg = load_config(cfgp)
    s = pd.concat([pd.read_csv(cfg.raw_dir / "team_scores.csv"),
                   pd.read_csv(cfg.path_of("holdout_dir") / "team_scores.csv")])
    s.to_csv(cfg.raw_dir / "team_scores.csv", index=False)
    assert main(["--config", str(cfgp), "cv"]) != 0
    assert main(["--config", str(cfgp), "fit", "--scope", "dev"]) != 0
