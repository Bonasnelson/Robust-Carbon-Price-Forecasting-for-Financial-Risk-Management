"""Record raw data files (SHA-256, size, source, download time) in data/processed/manifest.json.

Raw data is not committed to git (licensing and size); the manifest is. A run log stores the
manifest hash, so every result can be traced to the exact input bytes.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

MANIFEST = Path("data/processed/manifest.json")


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record(path: str | Path, source: str, note: str = "") -> None:
    path = Path(path)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    m = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    m[path.as_posix()] = {
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "source": source,
        "note": note,
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    MANIFEST.write_text(json.dumps(dict(sorted(m.items())), indent=1))


def manifest_hash() -> str:
    return sha256(MANIFEST) if MANIFEST.exists() else "none"
