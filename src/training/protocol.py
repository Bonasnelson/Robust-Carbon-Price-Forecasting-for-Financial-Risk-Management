"""Experimental protocol guards (Phase 5, Agent 4).

1. Test-period isolation: in "dev" mode nothing dated on or after DEV_END may be used, either for
   training or for evaluation. `assert_dev_only` is called by every runner on every index it touches.
2. Freeze: before the final test, the frozen configs are hashed into configs/experiments/FROZEN.lock
   (`python -m src.training.protocol freeze`). The final-test runner calls `verify_frozen()` and
   refuses to run if the lock is missing or any frozen config changed since.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DEV_END = pd.Timestamp("2023-01-01")   # D-008: test period = [2023-01-01, end]
TEST_YEARS = [2023, 2024, 2025, 2026]
DEV_TEST_YEARS = [2019, 2020, 2021, 2022]
FROZEN_DIR = Path("configs/experiments/final")
LOCK = Path("configs/experiments/FROZEN.lock")


class ProtocolError(RuntimeError):
    pass


def assert_dev_only(dates, what: str = "data") -> None:
    dates = pd.DatetimeIndex(dates)
    if len(dates) and dates.max() >= DEV_END:
        raise ProtocolError(f"{what} reaches {dates.max().date()} >= {DEV_END.date()} in dev mode (test-period leak)")


def _hash_configs(folder: Path) -> dict:
    files = sorted(p for p in folder.glob("*.yaml"))
    if not files:
        raise ProtocolError(f"no frozen configs in {folder}")
    return {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def freeze(folder: Path = FROZEN_DIR, lock: Path = LOCK) -> dict:
    if lock.exists():
        raise ProtocolError(f"{lock} already exists: the methodology is frozen; it cannot be frozen twice")
    content = {"frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "configs": _hash_configs(folder)}
    lock.write_text(json.dumps(content, indent=1))
    return content


def verify_frozen(folder: Path = FROZEN_DIR, lock: Path = LOCK) -> dict:
    if not lock.exists():
        raise ProtocolError("FROZEN.lock missing: freeze the final configs before running the test period")
    content = json.loads(lock.read_text())
    now = _hash_configs(folder)
    if now != content["configs"]:
        changed = sorted(set(now.items()) ^ set(content["configs"].items()))
        raise ProtocolError(f"frozen configs changed since the freeze: {changed}")
    return content


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["freeze", "verify"])
    a = p.parse_args()
    print(json.dumps(freeze() if a.action == "freeze" else verify_frozen(), indent=1))
