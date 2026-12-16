#!/usr/bin/env python3
"""Re-lock experiments/search_space.yaml after an APPROVED change (Wesley only; TDD §15.2).

Writes the new sha256 to experiments/search_space.lock and appends the change to
experiments/search_space_changes.md. The pinned hash in tests/test_experiment.py must be
updated in the same commit, or the test suite goes red, by design.

Usage: python scripts/relock_search_space.py --reason "approved proposal #3: add ..."
"""
import argparse
import datetime as dt
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "experiments" / "search_space.yaml"
LOCK = ROOT / "experiments" / "search_space.lock"
LOG = ROOT / "experiments" / "search_space_changes.md"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason", required=True)
    ap.add_argument("--by", default="Wesley")
    a = ap.parse_args()
    digest = hashlib.sha256(SPACE.read_bytes()).hexdigest()
    old = LOCK.read_text().split("sha256:")[1].split()[0] if LOCK.exists() else "none"
    today = dt.date.today().isoformat()
    LOCK.write_text(f"sha256: {digest}\nlocked_on: {today}\n")
    with LOG.open("a") as fh:
        fh.write(f"- {today} by {a.by}: {old[:16]} -> {digest[:16]}. {a.reason}\n")
    print(f"locked {digest}\nupdate SEARCH_SPACE_SHA256 in tests/test_experiment.py to this value")


if __name__ == "__main__":
    main()
