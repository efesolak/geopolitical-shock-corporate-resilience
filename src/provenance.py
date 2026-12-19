"""
GeoFin Resilience Engine v3.3 — Data Provenance & Reproducibility Manifest Generator
Records SHA-256 checksums, file sizes, row counts, observation periods, and UTC timestamps
for every raw, processed, and analytical output artifact without mutating source files.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

import config


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 64 KB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_data_manifest(save: bool = True) -> dict[str, Any]:
    """Scan data/raw, data/processed, and outputs to build an auditable provenance manifest."""
    artifacts: list[dict[str, Any]] = []
    scan_dirs = [
        ("raw", config.DATA_RAW),
        ("processed", config.DATA_PROCESSED),
        ("outputs", config.OUTPUTS_DIR),
    ]
    for stage, folder in scan_dirs:
        if not folder.exists():
            continue
        for f in sorted(folder.iterdir()):
            if not f.is_file() or f.name == "data_manifest.json":
                continue
            entry: dict[str, Any] = {
                "stage": stage,
                "path": str(f.relative_to(config.BASE_DIR)).replace("\\", "/"),
                "size_bytes": int(f.stat().st_size),
                "sha256": sha256_file(f),
                "modified_utc": datetime.fromtimestamp(f.stat().st_mtime, tz=timezone.utc).isoformat(),
            }
            if f.suffix.lower() == ".csv":
                try:
                    df = pd.read_csv(f)
                    entry["rows"] = int(len(df))
                    entry["columns"] = int(len(df.columns))
                    if "quarter" in df.columns and df["quarter"].notna().any():
                        entry["min_quarter"] = str(df["quarter"].dropna().min())
                        entry["max_quarter"] = str(df["quarter"].dropna().max())
                except Exception:
                    pass
            artifacts.append(entry)

    manifest = {
        "schema_version": "1.0",
        "project_version": "v3.3",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "max_completed_quarter": getattr(config, "MAX_COMPLETED_QUARTER", "2026Q3"),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    if save:
        config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        (config.OUTPUTS_DIR / "data_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
    return manifest
