"""Provenance: data hashes, deterministic run IDs, JSON helpers.

TDD §10.4: every output carries a run ID, a data hash and the audit status.
TDD §11 (Reproducibility): a fixed seed gives bit-identical outputs. Therefore run IDs are a
hash of the run's inputs (never a timestamp), and timestamps are written only to the
append-only ledgers, never to outputs.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import __version__


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and non-finite floats into plain JSON values."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        if math.isnan(f):
            return None
        return f
    if isinstance(obj, Path):
        return str(obj)
    return obj


def from_json_float(v: Any) -> float:
    if v == "inf":
        return math.inf
    if v == "-inf":
        return -math.inf
    if v is None:
        return math.nan
    return float(v)


def canonical_json(obj: Any) -> str:
    return json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=2, sort_keys=True) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def repo_relative(path, root: Path) -> str:
    """Path as recorded in output files: relative to the repo, so no machine-specific folders leak."""
    p = Path(path)
    return p.relative_to(root).as_posix() if p.is_relative_to(root) else p.name


def hash_files(paths: Iterable[Path], root: Path | None = None) -> str:
    """Hash of (relative name, bytes) for each file, order-independent. Missing files hash as absent."""
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        name = str(p.relative_to(root)) if root and p.is_relative_to(root) else p.name
        h.update(name.encode())
        h.update(b"\0")
        h.update(p.read_bytes() if p.exists() else b"<missing>")
        h.update(b"\0")
    return h.hexdigest()[:16]


def make_run_id(kind: str, payload: Any) -> str:
    return f"{kind}-{sha256_bytes(canonical_json(payload).encode())[:12]}"


def provenance_block(run_id: str, data_hash: str, audit: "Any") -> dict:
    return {
        "run_id": run_id,
        "data_hash": data_hash,
        "audit_status": audit.status,
        "audit_overrides": [o["name"] for o in audit.overrides_active],
        "code_version": __version__,
    }


def provenance_header_md(prov: dict, audit: "Any") -> str:
    lines = [
        f"> **run_id** `{prov['run_id']}` · **data_hash** `{prov['data_hash']}` · "
        f"**audit** `{prov['audit_status']}` · **cfbm** `{prov['code_version']}`",
    ]
    for line in audit.header_lines():
        lines.append(f">\n> {line}")
    return "\n".join(lines) + "\n"
