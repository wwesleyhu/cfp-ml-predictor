"""Configuration loading.

Paths in config.yaml are resolved relative to the config file, so tests can point the CLI at a
self-contained temporary project with `cfbm --config <tmp>/config.yaml ...`.

Path keys are resolved generically through `Config.path(key)`: this module never names the
holdout directory, which keeps the holdout-isolation grep test (TDD §11) meaningful.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


class ConfigError(ValueError):
    pass


def parse_gamma0_mult(value: Any) -> float:
    """Search-space notation for gamma0 multipliers: 0, '0.5x', '1x', '2x' (TDD §15.2)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    s = str(value).strip().lower()
    if s.endswith("x"):
        s = s[:-1]
    try:
        return float(s)
    except ValueError as exc:
        raise ConfigError(f"bad gamma0 multiplier {value!r}; use 0, 0.5x, 1x or 2x") from exc


def expand_values(spec: Any) -> list:
    """A grid entry is a scalar, a list, or {logspace: [lo_exp, hi_exp, n]}."""
    if isinstance(spec, dict):
        if set(spec) != {"logspace"}:
            raise ConfigError(f"unknown grid spec {spec!r}")
        lo, hi, n = spec["logspace"]
        return [float(v) for v in np.logspace(float(lo), float(hi), int(n))]
    if isinstance(spec, (list, tuple)):
        return list(spec)
    return [spec]


@dataclass
class Config:
    path: Path
    data: dict

    @property
    def root(self) -> Path:
        return self.path.parent

    def path_of(self, key: str) -> Path:
        try:
            rel = self.data["paths"][key]
        except KeyError as exc:
            raise ConfigError(f"config.paths.{key} missing") from exc
        return (self.root / rel).resolve()

    # Convenience accessors -------------------------------------------------------------
    @property
    def seed(self) -> int:
        return int(self.data["seed"])

    @property
    def dev_seasons(self) -> list[int]:
        return [int(s) for s in self.data["seasons"]["dev"]]

    @property
    def holdout_seasons(self) -> list[int]:
        return [int(s) for s in self.data["seasons"]["holdout"]]

    @property
    def current_season(self) -> int:
        return int(self.data["seasons"]["current"])

    @property
    def raw_dir(self) -> Path:
        return self.path_of("raw_dir")

    @property
    def outputs_dir(self) -> Path:
        return self.path_of("outputs_dir")

    @property
    def experiments_dir(self) -> Path:
        return self.path_of("experiments_dir")

    @property
    def processed_dir(self) -> Path:
        return self.path_of("processed_dir")

    @property
    def bracket_path(self) -> Path:
        return self.path_of("bracket")

    @property
    def frozen_spec_path(self) -> Path:
        return self.path_of("frozen_spec")

    @property
    def audit_overrides(self) -> dict:
        ov = copy.deepcopy(self.data.get("audit", {}).get("overrides", {}))
        for name, o in ov.items():
            if o.get("enabled") and not str(o.get("reason", "")).strip():
                raise ConfigError(f"audit override {name!r} is enabled without a reason")
        return ov

    @property
    def auc_threshold(self) -> float:
        return float(self.data.get("audit", {}).get("auc_warn_threshold", 0.9))

    @property
    def season_min_pool(self) -> int:
        return int(self.data.get("normalization", {}).get("season_min_pool", 12))

    @property
    def models(self) -> dict:
        return self.data["models"]

    @property
    def cv(self) -> dict:
        return self.data["cv"]

    def default_grid(self) -> dict[str, list]:
        g = self.data["cv"]["grid"]
        return {
            "lambda": [float(v) for v in expand_values(g["lambda"])],
            "half_life": [float(v) for v in expand_values(g["half_life"])],
            "norm": [str(v) for v in expand_values(g["norm"])],
            "margin_cap": [float(v) for v in expand_values(g["margin_cap"])],
        }


def load_config(path: str | Path = "config.yaml") -> Config:
    p = Path(path).resolve()
    if not p.exists():
        raise ConfigError(f"config not found: {p}")
    with p.open() as fh:
        data = yaml.safe_load(fh)
    for key in ("seasons", "paths", "models", "cv"):
        if key not in data:
            raise ConfigError(f"config missing section {key!r}")
    overlap = set(data["seasons"]["dev"]) & set(data["seasons"]["holdout"])
    if overlap:
        raise ConfigError(f"seasons in both dev and holdout: {sorted(overlap)}")
    hl = expand_values(data["cv"]["grid"]["half_life"])
    if any((not isinstance(h, (int, float))) or (h <= 0 and not math.isinf(h)) for h in hl):
        raise ConfigError("half_life values must be positive numbers or .inf")
    return Config(path=p, data=data)
