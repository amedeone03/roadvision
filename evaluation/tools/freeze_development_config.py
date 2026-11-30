#!/usr/bin/env python3
"""Record the development evaluation configuration before any metric is computed."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "evaluation" / "development_eval_config.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def version_of(distribution: str) -> str:
    try:
        from importlib.metadata import version
        return version(distribution)
    except Exception:
        return "not-installed"


def main() -> int:
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
    weights = ROOT / "yolo11n.pt"
    document = {
        "status": "configuration_recorded_metrics_not_run",
        "freeze_id": "independent-0.1.0-freeze-1",
        "subset_manifest_sha256": sha256(ROOT / "evaluation" / "development_subset_manifest.csv"),
        "git_revision": revision,
        "worktree_dirty": bool(dirty),
        "detector": {
            "weights": "yolo11n.pt",
            "weights_sha256": sha256(weights) if weights.is_file() else "missing",
            "confidence": 0.25,
            "classes": [0, 1, 2, 3, 5, 7],
            "device": "mps",
        },
        "tracker": {
            "config": "configs/bytetrack_threshold.yaml",
            "config_sha256": sha256(ROOT / "configs" / "bytetrack_threshold.yaml"),
            "track_high_thresh": 0.25,
            "track_low_thresh": 0.10,
            "new_track_thresh": 0.40,
            "track_buffer": 30,
            "match_thresh": 0.80,
        },
        "association": {"lateral_margin": 0.05},
        "operating_confidence": 0.25,
        "held_out_test": "not used",
        "python": platform.python_version(),
        "packages": {
            "torch": version_of("torch"),
            "ultralytics": version_of("ultralytics"),
            "opencv-python": version_of("opencv-python"),
        },
    }
    OUTPUT.write_text(json.dumps(document, indent=2) + "\n")
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
