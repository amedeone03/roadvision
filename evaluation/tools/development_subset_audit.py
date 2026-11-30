"""Check the 39-frame development subset against the frozen extraction lists.

The manifest is an input. This module does not choose different frames.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "evaluation" / "development_subset_manifest.csv"
FREEZE_PATH = ROOT / "evaluation" / "freeze" / "independent_dataset_freeze.json"
TASK_FRAMES_PATH = ROOT / "evaluation" / "annotation_task_frames.csv"


def load_manifest(path: Path = MANIFEST_PATH) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def audit_subset(
    rows: list[dict[str, str]],
    *,
    freeze: dict,
    extraction_rows: list[dict[str, str]],
    task_frames: list[dict[str, str]],
    files_present: dict[str, bool],
    check_extraction: bool = True,
    check_files: bool = True,
) -> list[str]:
    """Return human-readable problems. An empty list means the subset matches the freeze.

    ``check_extraction`` and ``check_files`` stay on for a real audit. Tests of the
    tracked manifest can turn them off because the extracted frames are not in Git.
    """

    issues = []
    if freeze.get("freeze_id") != "independent-0.1.0-freeze-1" or freeze.get("status") != "frozen":
        issues.append("the dataset freeze is not independent-0.1.0-freeze-1")
    if len(rows) != 39:
        issues.append(f"manifest has {len(rows)} rows")
    detection = [row for row in rows if row["role"] == "detection"]
    tracking = [row for row in rows if row["role"] == "tracking"]
    if len(detection) != 24 or len(tracking) != 15:
        issues.append(f"roles are {len(detection)} detection and {len(tracking)} tracking")
    splits = {item["video_id"]: item["split"] for item in freeze.get("sequences", [])}
    extraction = {
        (row["video_id"], row["role"], str(int(row["source_frame"]))): row
        for row in extraction_rows
    }
    listed = {
        (row["video_id"], row["role"], str(int(row["source_frame"]))): row
        for row in task_frames
    }
    seen = set()
    per_video = {}
    for row in rows:
        video_id = row["video_id"]
        per_video[video_id] = per_video.get(video_id, 0) + 1
        if splits.get(video_id) == "test" or row["split"] == "test":
            issues.append(f"{video_id} is a test frame")
        if splits.get(video_id) != row["split"]:
            issues.append(f"{video_id} split {row['split']} does not match the freeze")
        key = (video_id, row["role"], str(int(row["source_frame"])))
        if key in seen:
            issues.append(f"duplicate subset frame {key}")
        seen.add(key)
        name = Path(row["relative_path"]).name
        if f"_source_{int(row['source_frame']):06d}.png" not in name:
            issues.append(f"{key} path does not contain its source frame")
        if check_extraction:
            extracted = extraction.get(key)
            if extracted is None:
                issues.append(f"{key} is not in an extraction manifest")
            else:
                if str(int(extracted["width"])) != str(int(row["width"])) or str(int(extracted["height"])) != str(int(row["height"])):
                    issues.append(f"{key} size does not match the extraction manifest")
                if Path(extracted["filename"]).name != name:
                    issues.append(f"{key} filename does not match the extraction manifest")
        if key not in listed:
            issues.append(f"{key} is not in the frozen frame list")
        elif listed[key]["split"] != row["split"]:
            issues.append(f"{key} split does not match the frozen frame list")
        if check_files and not files_present.get(row["relative_path"], False):
            issues.append(f"missing image {row['relative_path']}")
    if any(video.startswith("rv-seq-0") and video in {"rv-seq-01", "rv-seq-02"} for video in per_video):
        issues.append("a held-out test sequence is in the subset")
    expected_counts = {"rv-seq-03": 6, "rv-seq-04": 6, "rv-seq-05": 21, "rv-seq-06": 6}
    if per_video != expected_counts:
        issues.append(f"per-sequence counts are {per_video}")
    tracking_frames = [int(row["source_frame"]) for row in tracking]
    if tracking_frames != list(range(400, 415)):
        issues.append("tracking frames are not source frames 400 through 414")
    if any(row["video_id"] != "rv-seq-05" or row["split"] != "train" for row in tracking):
        issues.append("tracking rows are not the rv-seq-05 train window")
    return issues


def required_local_media(root: Path = ROOT) -> list[Path]:
    """Extraction manifests and subset images. These files are intentionally outside Git."""

    freeze = json.loads((root / "evaluation" / "freeze" / "independent_dataset_freeze.json").read_text())
    rows = load_manifest(root / "evaluation" / "development_subset_manifest.csv")
    paths = [
        root / "data" / "evaluation" / "prepared" / item["video_id"] / "extraction_manifest.csv"
        for item in freeze.get("sequences", [])
    ]
    paths.extend(root / row["relative_path"] for row in rows)
    return paths


def local_media_absent(root: Path = ROOT) -> bool:
    """True only when every required extracted frame and extraction manifest is missing."""

    return not any(path.is_file() for path in required_local_media(root))


def audit_tracked_subset(root: Path = ROOT) -> list[str]:
    """Check the committed manifest, freeze, and frame list. Do not require local images."""

    freeze = json.loads((root / "evaluation" / "freeze" / "independent_dataset_freeze.json").read_text())
    rows = load_manifest(root / "evaluation" / "development_subset_manifest.csv")
    task_frames = list(csv.DictReader((root / "evaluation" / "annotation_task_frames.csv").open()))
    return audit_subset(
        rows,
        freeze=freeze,
        extraction_rows=[],
        task_frames=task_frames,
        files_present={},
        check_extraction=False,
        check_files=False,
    )


def audit_repository(root: Path = ROOT) -> list[str]:
    freeze = json.loads((root / "evaluation" / "freeze" / "independent_dataset_freeze.json").read_text())
    rows = load_manifest(root / "evaluation" / "development_subset_manifest.csv")
    extraction = []
    for video_id in ("rv-seq-01", "rv-seq-02", "rv-seq-03", "rv-seq-04", "rv-seq-05", "rv-seq-06"):
        path = root / "data" / "evaluation" / "prepared" / video_id / "extraction_manifest.csv"
        if path.is_file():
            extraction.extend(csv.DictReader(path.open()))
    task_frames = list(csv.DictReader((root / "evaluation" / "annotation_task_frames.csv").open()))
    present = {row["relative_path"]: (root / row["relative_path"]).is_file() for row in rows}
    issues = audit_subset(rows, freeze=freeze, extraction_rows=extraction, task_frames=task_frames, files_present=present)
    from annotation_qc import freeze_issues

    issues.extend(freeze_issues(root / "evaluation" / "freeze" / "independent_dataset_freeze.json"))
    return issues


def manifest_sha256(path: Path = MANIFEST_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
