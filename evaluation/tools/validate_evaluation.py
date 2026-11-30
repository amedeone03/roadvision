"""Check evaluation manifests and annotations without a dataset.

The historical Phase 7 files are not inputs. This tool checks the
independent-benchmark tables described in ``evaluation/README.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = ROOT / "schemas" / "labels.json"
VIDEO_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")

MANIFEST_FIELDS = (
    "dataset_version",
    "video_id",
    "recording_group",
    "split",
    "source",
    "width",
    "height",
    "fps",
    "frame_count",
    "sampling_seed",
    "scene_tags",
    "detection_frame_target",
    "tracking_start_frame",
    "tracking_end_frame",
)
ANNOTATION_FIELDS = (
    "dataset_version",
    "video_id",
    "frame_index",
    "annotation_id",
    "kind",
    "class_name",
    "x1",
    "y1",
    "x2",
    "y2",
    "occlusion",
    "truncation",
    "difficulty",
    "lane_membership",
    "approach_label",
    "track_id",
    "label_origin",
    "annotator_id",
    "adjudication_id",
)


class EvaluationSchemaError(Exception):
    """One or more manifest or annotation rows failed validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("\n".join(errors))


def load_labels(path: Path = LABELS_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_table(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise EvaluationSchemaError([f"{path}: the table has no header"])
        missing = [name for name in required if name not in reader.fieldnames]
        if missing:
            raise EvaluationSchemaError(
                [f"{path}: missing columns: {', '.join(missing)}"]
            )
        return list(reader)


def validate_manifest(path: Path, labels: dict | None = None) -> list[dict[str, str]]:
    """Return manifest rows, or raise ``EvaluationSchemaError``."""

    labels = labels if labels is not None else load_labels()
    rows = read_table(path, MANIFEST_FIELDS)
    errors: list[str] = []
    if not rows:
        errors.append(f"{path}: the manifest has no sequences")
    seen: dict[str, str] = {}
    groups: dict[str, str] = {}
    for index, row in enumerate(rows, start=2):
        where = f"{path}:{index}"
        _sequence_errors(where, row, labels, seen, groups, errors)
    if errors:
        raise EvaluationSchemaError(errors)
    return rows


def validate_annotations(
    path: Path,
    manifest_rows: list[dict[str, str]],
    labels: dict | None = None,
) -> list[dict[str, str]]:
    """Return annotation rows, or raise ``EvaluationSchemaError``."""

    labels = labels if labels is not None else load_labels()
    rows = read_table(path, ANNOTATION_FIELDS)
    sequences = {row["video_id"]: row for row in manifest_rows}
    errors: list[str] = []
    seen_ids: set[tuple[str, str]] = set()
    seen_tracks: set[tuple[str, str, str]] = set()
    for index, row in enumerate(rows, start=2):
        where = f"{path}:{index}"
        _annotation_errors(where, row, labels, sequences, seen_ids, seen_tracks, errors)
    if errors:
        raise EvaluationSchemaError(errors)
    return rows


def evaluation_interval(row: dict[str, str]) -> tuple[int, int] | None:
    """Return an inclusive source-frame interval, or None for the whole file.

    The columns are optional. A manifest that omits them samples
    frames 1 through ``frame_count``.
    """

    start_text = row.get("evaluation_start_frame", "").strip()
    end_text = row.get("evaluation_end_frame", "").strip()
    if not start_text and not end_text:
        return None
    if not start_text or not end_text:
        raise ValueError("an evaluation interval needs both a start and an end")
    return int(start_text), int(end_text)


def stratified_frame_indices(
    frame_count: int,
    *,
    seed: int,
    bins: int = 6,
    per_bin: int = 10,
    exclude: tuple[int, ...] = (),
    interval: tuple[int, int] | None = None,
) -> list[int]:
    """Pick 1-based frames spread across the timeline.

    ``seed`` feeds :class:`random.Random`. It is not a NumPy seed.
    The same seed and exclusions always return the same frames.
    ``interval`` is an inclusive source-frame range. The six bins
    divide that range. Frame numbers stay the original source indexes.
    Omitting it divides frames 1 through ``frame_count``.
    """

    if frame_count < 1:
        raise ValueError("frame_count must be positive")
    if bins < 1 or per_bin < 1:
        raise ValueError("bins and per_bin must be positive")
    if interval is None:
        first, last = 1, frame_count
    else:
        first, last = interval
        if first < 1 or last > frame_count or first > last:
            raise ValueError(
                f"evaluation interval {first}-{last} is outside 1..{frame_count}"
            )
    length = last - first + 1
    excluded = set(exclude)
    selected: list[int] = []
    generator = random.Random(seed)
    for bin_index in range(bins):
        start = first + length * bin_index // bins
        end = first - 1 + length * (bin_index + 1) // bins
        candidates = [frame for frame in range(start, end + 1) if frame not in excluded]
        if len(candidates) < per_bin:
            raise ValueError(
                f"timeline bin {bin_index + 1} has {len(candidates)} "
                f"eligible frames, which is fewer than {per_bin}"
            )
        generator.shuffle(candidates)
        selected.extend(sorted(candidates[:per_bin]))
    if len(selected) != len(set(selected)):
        raise ValueError("the sampler produced a duplicate frame")
    return selected


def _sequence_errors(where, row, labels, seen, groups, errors) -> None:
    version = labels["dataset_version"]
    if row["dataset_version"] != version:
        errors.append(f"{where}: dataset_version must be {version}")
    video_id = row["video_id"]
    if not VIDEO_ID.fullmatch(video_id):
        errors.append(f"{where}: video_id {video_id!r} is not a stable lowercase id")
    elif video_id in seen:
        errors.append(f"{where}: video_id {video_id} repeats row {seen[video_id]}")
    else:
        seen[video_id] = where
    split = row["split"]
    if split not in labels["splits"]:
        errors.append(f"{where}: split {split!r} is not one of {list(labels['splits'])}")
    if row["source"] not in labels["sources"]:
        errors.append(
            f"{where}: source {row['source']!r} is not one of {list(labels['sources'])}"
        )
    group = row["recording_group"].strip()
    if not group:
        errors.append(f"{where}: recording_group is empty")
    elif group in groups and groups[group] != split:
        errors.append(
            f"{where}: recording_group {group} is already in split {groups[group]}"
        )
    else:
        groups[group] = split
    width = _positive_int(where, "width", row["width"], errors)
    height = _positive_int(where, "height", row["height"], errors)
    frame_count = _positive_int(where, "frame_count", row["frame_count"], errors)
    _positive_int(where, "sampling_seed", row["sampling_seed"], errors)
    _positive_float(where, "fps", row["fps"], errors)
    target = _nonnegative_int(where, "detection_frame_target", row["detection_frame_target"], errors)
    start = _nonnegative_int(where, "tracking_start_frame", row["tracking_start_frame"], errors)
    end = _nonnegative_int(where, "tracking_end_frame", row["tracking_end_frame"], errors)
    if not row["scene_tags"].strip():
        errors.append(f"{where}: scene_tags is empty")
    if None not in (target, frame_count) and target > frame_count:
        errors.append(f"{where}: detection_frame_target exceeds frame_count")
    if None not in (start, end, frame_count):
        if (start == 0) != (end == 0):
            errors.append(f"{where}: a tracking segment needs both a start and an end")
        elif start > 0 and (start > end or end > frame_count):
            errors.append(
                f"{where}: tracking frames {start}-{end} are outside 1..{frame_count}"
            )
    _evaluation_interval_errors(where, row, frame_count, start, end, errors)


def _evaluation_interval_errors(where, row, frame_count, tracking_start, tracking_end, errors) -> None:
    try:
        interval = evaluation_interval(row)
    except ValueError as exc:
        errors.append(f"{where}: {exc}")
        return
    if interval is None or frame_count is None:
        return
    first, last = interval
    if first < 1 or last > frame_count or first > last:
        errors.append(
            f"{where}: evaluation frames {first}-{last} are outside 1..{frame_count}"
        )
        return
    if tracking_start and tracking_end and (
        tracking_start < first or tracking_end > last
    ):
        errors.append(
            f"{where}: tracking frames {tracking_start}-{tracking_end} "
            f"are outside the evaluation interval {first}-{last}"
        )


def _annotation_errors(where, row, labels, sequences, seen_ids, seen_tracks, errors) -> None:
    version = labels["dataset_version"]
    if row["dataset_version"] != version:
        errors.append(f"{where}: dataset_version must be {version}")
    video_id = row["video_id"]
    sequence = sequences.get(video_id)
    if sequence is None:
        errors.append(f"{where}: video_id {video_id} is not in the manifest")
        return
    frame = _positive_int(where, "frame_index", row["frame_index"], errors)
    frame_count = int(sequence["frame_count"])
    if frame is not None and frame > frame_count:
        errors.append(f"{where}: frame_index {frame} is past frame_count {frame_count}")
    annotation_id = row["annotation_id"].strip()
    if not annotation_id:
        errors.append(f"{where}: annotation_id is empty")
    elif (video_id, annotation_id) in seen_ids:
        errors.append(f"{where}: annotation_id {annotation_id} is duplicated")
    else:
        seen_ids.add((video_id, annotation_id))
    kind = row["kind"]
    if kind not in labels["kinds"]:
        errors.append(f"{where}: kind {kind!r} is not one of {list(labels['kinds'])}")
        return
    origin = row["label_origin"]
    if origin not in labels["label_origins"]:
        errors.append(
            f"{where}: label_origin {origin!r} is not one of {list(labels['label_origins'])}"
        )
    if sequence["split"] == "test" and origin not in labels["evaluation_origins"]:
        errors.append(
            f"{where}: test annotations must be manual or adjudicated, not {origin}"
        )
    if not row["annotator_id"].strip():
        errors.append(f"{where}: annotator_id is empty")
    adjudication = row["adjudication_id"].strip()
    if origin == "adjudicated" and not adjudication:
        errors.append(f"{where}: an adjudicated label needs adjudication_id")
    if origin != "adjudicated" and adjudication:
        errors.append(f"{where}: adjudication_id is set on a label that was not adjudicated")
    box = _box(where, row, int(sequence["width"]), int(sequence["height"]), errors)
    if kind == "ignore_region":
        for name in ("class_name", "occlusion", "truncation", "difficulty", "lane_membership", "approach_label", "track_id"):
            if row[name].strip():
                errors.append(f"{where}: ignore_region cannot set {name}")
        return
    if row["class_name"] not in labels["classes"]:
        errors.append(
            f"{where}: class_name {row['class_name']!r} is outside the YOLO road-user classes"
        )
    for name, allowed in (
        ("occlusion", labels["occlusion"]),
        ("truncation", labels["truncation"]),
        ("difficulty", labels["difficulty"]),
        ("lane_membership", labels["lane_membership"]),
    ):
        if row[name] not in allowed:
            errors.append(f"{where}: {name} {row[name]!r} is not one of {list(allowed)}")
    approach = row["approach_label"].strip()
    if approach and approach not in labels["approach_labels"]:
        errors.append(
            f"{where}: approach_label {approach!r} is not one of {list(labels['approach_labels'])} or blank"
        )
    track_id = row["track_id"].strip()
    start = int(sequence["tracking_start_frame"])
    end = int(sequence["tracking_end_frame"])
    inside_segment = frame is not None and start > 0 and start <= frame <= end
    if inside_segment and not track_id:
        errors.append(f"{where}: an object inside the tracking segment needs track_id")
    if track_id and frame is not None:
        key = (video_id, str(frame), track_id)
        if key in seen_tracks:
            errors.append(f"{where}: track_id {track_id} repeats on frame {frame}")
        else:
            seen_tracks.add(key)
    if box is None:
        return


def _box(where, row, width, height, errors):
    values = []
    for name in ("x1", "y1", "x2", "y2"):
        try:
            values.append(float(row[name]))
        except ValueError:
            errors.append(f"{where}: {name} {row[name]!r} is not a number")
            return None
    x1, y1, x2, y2 = values
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        errors.append(
            f"{where}: box {(x1, y1, x2, y2)} is outside the {width}x{height} frame"
        )
        return None
    return values


def _positive_int(where, name, value, errors):
    try:
        number = int(value)
    except ValueError:
        errors.append(f"{where}: {name} {value!r} is not an integer")
        return None
    if number < 1:
        errors.append(f"{where}: {name} must be >= 1")
        return None
    return number


def _nonnegative_int(where, name, value, errors):
    try:
        number = int(value)
    except ValueError:
        errors.append(f"{where}: {name} {value!r} is not an integer")
        return None
    if number < 0:
        errors.append(f"{where}: {name} must be >= 0")
        return None
    return number


def _positive_float(where, name, value, errors) -> None:
    try:
        number = float(value)
    except ValueError:
        errors.append(f"{where}: {name} {value!r} is not a number")
        return
    if number <= 0:
        errors.append(f"{where}: {name} must be positive")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("annotations", type=Path, nargs="?")
    args = parser.parse_args(argv)
    try:
        rows = validate_manifest(args.manifest)
        if args.annotations is not None:
            validate_annotations(args.annotations, rows)
    except EvaluationSchemaError as exc:
        for message in exc.errors:
            print(message, file=sys.stderr)
        return 1
    print(f"Validated {args.manifest}")
    if args.annotations is not None:
        print(f"Validated {args.annotations}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
