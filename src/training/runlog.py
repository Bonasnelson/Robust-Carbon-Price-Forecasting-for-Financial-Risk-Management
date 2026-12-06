"""Append-only experiment logging.

Each run is written to experiments/runs/<exp_id>/<run_name>/ with:
  config.json, metrics.json, preds.parquet, meta.json (git commit, dirty flag, manifest hash,
  timestamps, durations). An existing run directory is never overwritten: a numeric suffix is added.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.manifest import manifest_hash

RUNS = Path("experiments/runs")


def git_state() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "src", "configs"], text=True).strip())
    except Exception:
        commit, dirty = "unknown", True
    return {"git_commit": commit, "git_dirty_src_or_configs": dirty}


def new_run_dir(exp_id: str, run_name: str) -> Path:
    base = RUNS / exp_id / run_name
    path, k = base, 1
    while path.exists():
        path = base.with_name(f"{run_name}__{k}")
        k += 1
    path.mkdir(parents=True)
    return path


def save_run(exp_id: str, run_name: str, config: dict, metrics: dict, preds: pd.DataFrame, timings: dict) -> Path:
    path = new_run_dir(exp_id, run_name)
    meta = {"exp_id": exp_id, "run_name": run_name,
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data_manifest_sha256": manifest_hash(), **git_state(), **timings}
    (path / "config.json").write_text(json.dumps(config, indent=1, default=str))
    (path / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    (path / "meta.json").write_text(json.dumps(meta, indent=1))
    preds.to_parquet(path / "preds.parquet")
    return path
