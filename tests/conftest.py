from __future__ import annotations

from pathlib import Path

import pytest

from cfbm.config import load_config

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo() -> Path:
    return REPO


@pytest.fixture(scope="session")
def cfg():
    return load_config(REPO / "config.yaml")


@pytest.fixture(scope="session")
def dev_bundle(cfg):
    from cfbm.io import load_dev
    return load_dev(cfg)


@pytest.fixture()
def project(tmp_path):
    """A fresh synthetic project (clean audit, unscored 2020 like the real data)."""
    from synth import make_project
    return make_project(tmp_path / "proj")
