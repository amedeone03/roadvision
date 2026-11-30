"""Check the independent-dataset acquisition catalog.

A row may name a sequence before its file exists. ``acquired`` means
the width, height, frame count, frame rate, and checksum were measured
from that file. This module does not download recordings and does not
run RoadVision.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path


CATALOG_FIELDS = (
    "candidate_id",
    "proposed_video_id",
    "proposed_split",
    "recording_group",
    "dataset",
    "sequence_id",
    "source_url",
    "license_name",
    "license_url",
    "redistribution",
    "access",
    "acquisition_status",
    "width",
    "height",
    "fps",
    "frame_count",
    "sha256",
    "local_path",
    "notes",
)
STATUSES = {"acquired", "manual_required"}
SPLITS = {"train", "validation", "test"}
MEASURED = ("width", "height", "fps", "frame_count", "sha256")


class CatalogError(Exception):
    """The catalog is not a usable acquisition record."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("\n".join(errors))


def load_catalog(path: Path) -> list[dict[str, str]]:
    """Return catalog rows, or raise ``CatalogError``."""

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or tuple(reader.fieldnames) != CATALOG_FIELDS:
            raise CatalogError([f"{path}: catalog columns do not match the acquisition schema"])
        rows = list(reader)
    errors = catalog_errors(rows, str(path))
    if errors:
        raise CatalogError(errors)
    return rows


def catalog_errors(rows: list[dict[str, str]], where: str = "catalog") -> list[str]:
    """Return human-readable problems. An empty list means the rows are usable."""

    errors: list[str] = []
    if not rows:
        errors.append(f"{where}: the catalog has no candidates")
    groups: dict[str, str] = {}
    seen: set[str] = set()
    for index, row in enumerate(rows, start=2):
        label = f"{where}:{index}"
        status = row.get("acquisition_status", "").strip()
        split = row.get("proposed_split", "").strip()
        group = row.get("recording_group", "").strip()
        video_id = row.get("proposed_video_id", "").strip()
        if status not in STATUSES:
            errors.append(f"{label}: acquisition_status {status!r} is not acquired or manual_required")
        if split not in SPLITS:
            errors.append(f"{label}: proposed_split {split!r} is not train, validation, or test")
        if not group:
            errors.append(f"{label}: recording_group is empty")
        elif group in groups and groups[group] != split:
            errors.append(
                f"{label}: recording_group {group} is already in split {groups[group]}"
            )
        else:
            groups[group] = split
        if not video_id:
            errors.append(f"{label}: proposed_video_id is empty")
        elif video_id in seen:
            errors.append(f"{label}: proposed_video_id {video_id} repeats")
        else:
            seen.add(video_id)
        if status == "acquired":
            errors.extend(_acquired_errors(label, row))
        elif row.get("sha256", "").strip() not in ("", "unknown"):
            errors.append(f"{label}: a file that was not acquired cannot carry a checksum")
    return errors


def present_file_errors(rows: list[dict[str, str]], root: Path) -> list[str]:
    """Check acquired files that are actually on disk.

    A missing file is not a failure. Ordinary tests do not download
    recordings. A file that is present and does not match the recorded
    checksum is a failure.
    """

    errors: list[str] = []
    for row in rows:
        if row["acquisition_status"] != "acquired":
            continue
        relative = row["local_path"].strip()
        path = root / relative
        if not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row["sha256"].strip().lower():
            errors.append(f"{row['proposed_video_id']}: {relative} does not match the catalog checksum")
    return errors


def _acquired_errors(label: str, row: dict[str, str]) -> list[str]:
    errors: list[str] = []
    if row.get("license_name", "").strip().lower() in ("", "unknown"):
        errors.append(f"{label}: an acquired file needs a named license")
    if not row.get("source_url", "").strip():
        errors.append(f"{label}: an acquired file needs a source URL")
    if not row.get("local_path", "").strip():
        errors.append(f"{label}: an acquired file needs a local_path")
    for name in ("width", "height", "frame_count"):
        value = row.get(name, "").strip()
        if not value.isdigit() or int(value) < 1:
            errors.append(f"{label}: {name} must be a measured positive integer")
    try:
        if float(row.get("fps", "")) <= 0:
            raise ValueError
    except ValueError:
        errors.append(f"{label}: fps must be a measured positive number")
    digest = row.get("sha256", "").strip().lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        errors.append(f"{label}: sha256 must be the measured SHA-256 of the source file")
    return errors
