"""Freeze the independent evaluation dataset without running RoadVision.

The freeze record stores the retained splits, source checksums, sampled
frame indexes, and tracking windows. Paths are relative to the
repository root. The tool does not move a recording to a different
split and does not draw boxes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


FREEZE_ID = "independent-0.1.0-freeze-1"
FROZEN_ON = "2026-11-28"
DATASET_VERSION = "0.1.0"
SCHEMA_VERSION = "0.1.0"
SAMPLING_SEED = 20261122
EXPECTED_SPLITS = {"train": 2, "validation": 2, "test": 2}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TASK_FIELDS = (
    "task_id",
    "order",
    "video_id",
    "split",
    "role",
    "cvat_mode",
    "frame_count",
    "source_start_frame",
    "source_end_frame",
    "upload_path",
    "pictures_path",
    "automatic_detectors",
    "blind",
)
FRAME_FIELDS = (
    "task_id",
    "video_id",
    "split",
    "role",
    "upload_order",
    "cvat_frame",
    "source_frame",
    "relative_path",
    "width",
    "height",
)
LIMITATIONS = (
    {
        "id": "shared-corridor",
        "video_ids": ["rv-seq-01", "rv-seq-05"],
        "text": (
            "rv-seq-01 and rv-seq-05 are different recording sessions that "
            "share the commaai road-camera platform and the California "
            "highway 280 corridor."
        ),
    },
    {
        "id": "reencoded-urban",
        "video_ids": ["rv-seq-02"],
        "text": (
            "rv-seq-02 is a Theora re-encode of an earlier mp4. The burned-in "
            "clock, the Commons date, and the daylight scene do not agree."
        ),
    },
    {
        "id": "sparse-rural",
        "video_ids": ["rv-seq-04"],
        "text": (
            "rv-seq-04 has sparse traffic and an unmarked road. Ego-lane "
            "membership will often be UNDETERMINABLE."
        ),
    },
    {
        "id": "snow-not-rain",
        "video_ids": ["rv-seq-03"],
        "text": "rv-seq-03 shows snow on the road shoulders. It is not a rain recording.",
    },
    {
        "id": "nominal-frame-rate",
        "video_ids": ["rv-seq-01"],
        "text": (
            "rv-seq-01 uses the comma2k19 nominal 20 Hz rate. The elementary "
            "stream has no timestamps, and a 25 fps reading of that file is "
            "the raw-HEVC fallback rather than the camera clock."
        ),
    },
    {
        "id": "identifiable-people",
        "video_ids": [
            "rv-seq-01", "rv-seq-02", "rv-seq-03", "rv-seq-04", "rv-seq-05", "rv-seq-06",
        ],
        "text": (
            "Some source recordings show identifiable vehicles or people. "
            "The recordings, extracted frames, and annotation exports stay "
            "out of Git."
        ),
    },
    {
        "id": "attribution",
        "video_ids": ["rv-seq-03", "rv-seq-04"],
        "text": (
            "rv-seq-03 is CC BY-SA 4.0, own work by Sillerkiil. rv-seq-04 is "
            "CC BY-SA 4.0, own work by Quahadi. A redistributed derivative "
            "needs attribution and share-alike. rv-seq-02 is CC0, own work "
            "by Fernost. rv-seq-06 is CC0, own work by Choi Kwang-mo. The "
            "comma2k19 files stay under that dataset's MIT statement only "
            "to the extent the statement covers the video bytes."
        ),
    },
    {
        "id": "scope",
        "video_ids": [
            "rv-seq-01", "rv-seq-02", "rv-seq-03", "rv-seq-04", "rv-seq-05", "rv-seq-06",
        ],
        "text": (
            "These six recordings are the retained evaluation set for this "
            "benchmark. They are specific drives, not a sample of every "
            "driving condition."
        ),
    },
)
TASK_ORDER = (
    ("rv-seq-05", "detection"),
    ("rv-seq-06", "detection"),
    ("rv-seq-05", "tracking"),
    ("rv-seq-06", "tracking"),
    ("rv-seq-03", "detection"),
    ("rv-seq-04", "detection"),
    ("rv-seq-03", "tracking"),
    ("rv-seq-01", "detection"),
    ("rv-seq-02", "detection"),
    ("rv-seq-02", "tracking"),
)


class FreezeError(Exception):
    """The dataset does not match the freeze record."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("\n".join(errors))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_path(path: Path, root: Path) -> str:
    """Return a repository-relative POSIX path."""

    absolute = path.expanduser().resolve()
    try:
        relative = absolute.relative_to(root.resolve())
    except ValueError as exc:
        raise FreezeError([f"{path} is outside the repository"]) from exc
    text = relative.as_posix()
    if text.startswith("/") or text.startswith("../") or "/Users/" in text:
        raise FreezeError([f"{text} is not a portable path"])
    return text


def structural_errors(record: dict) -> list[str]:
    """Check the freeze record without reading recordings."""

    errors: list[str] = []
    if record.get("freeze_id") != FREEZE_ID:
        errors.append(f"freeze_id must be {FREEZE_ID}")
    if record.get("dataset_version") != DATASET_VERSION:
        errors.append(f"dataset_version must be {DATASET_VERSION}")
    if record.get("annotation_schema_version") != SCHEMA_VERSION:
        errors.append(f"annotation_schema_version must be {SCHEMA_VERSION}")
    if record.get("sampling_seed") != SAMPLING_SEED:
        errors.append(f"sampling_seed must be {SAMPLING_SEED}")
    if record.get("status") != "frozen":
        errors.append("status must be frozen")
    sequences = record.get("sequences")
    if not isinstance(sequences, list):
        return errors + ["sequences must be a list"]
    if [item.get("video_id") for item in sequences] != [
        "rv-seq-01", "rv-seq-02", "rv-seq-03", "rv-seq-04", "rv-seq-05", "rv-seq-06",
    ]:
        errors.append("the six recording ids are missing or reordered")
    groups = {}
    split_counts: dict[str, int] = {}
    detection_total = 0
    tracking_windows = 0
    for item in sequences:
        video_id = str(item.get("video_id", ""))
        group = str(item.get("recording_group", ""))
        split = str(item.get("split", ""))
        if not group:
            errors.append(f"{video_id}: recording_group is empty")
        elif group in groups:
            errors.append(
                f"{video_id}: recording_group {group} repeats "
                f"and is already in split {groups[group]}"
            )
        else:
            groups[group] = split
        split_counts[split] = split_counts.get(split, 0) + 1
        frames = item.get("detection_source_frames")
        if not isinstance(frames, list) or len(frames) != 60 or len(set(frames)) != 60:
            errors.append(f"{video_id}: detection samples must be 60 unique source frames")
        else:
            detection_total += 60
            start = int(item.get("evaluation_start_frame", 0))
            end = int(item.get("evaluation_end_frame", 0))
            if any(frame < start or frame > end for frame in frames):
                errors.append(f"{video_id}: a detection frame is outside the source interval")
        track_start = int(item.get("tracking_start_frame", -1))
        track_end = int(item.get("tracking_end_frame", -1))
        if track_start == 0 and track_end == 0:
            if item.get("tracking_length") != 0:
                errors.append(f"{video_id}: a detection-only row has a tracking length")
        elif track_end - track_start + 1 != 90 or item.get("tracking_length") != 90:
            errors.append(f"{video_id}: tracking window must be 90 source frames")
        else:
            tracking_windows += 1
            window = set(range(track_start, track_end + 1))
            if isinstance(frames, list) and window.intersection(frames):
                errors.append(f"{video_id}: detection samples overlap the tracking window")
            if track_start < int(item.get("evaluation_start_frame", 1)):
                errors.append(f"{video_id}: tracking window starts before the sampled interval")
        digest = str(item.get("source_sha256", ""))
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            errors.append(f"{video_id}: source_sha256 is missing")
        for key in ("source_path", "prepared_container_path"):
            value = str(item.get(key, ""))
            if value and (value.startswith("/") or "/Users/" in value or "\\" in value):
                errors.append(f"{video_id}: {key} is not portable")
    if len(groups) != 6:
        errors.append("recording groups are not six unique captures")
    if split_counts != EXPECTED_SPLITS:
        errors.append(f"split counts are {split_counts}")
    if detection_total != 360:
        errors.append(f"detection workload is {detection_total}")
    if tracking_windows != 4:
        errors.append(f"tracking windows are {tracking_windows}")
    if record.get("limitations") != [dict(item) for item in LIMITATIONS]:
        errors.append("the recorded limitations do not match the freeze text")
    fingerprints = record.get("integrity", {})
    for name in (
        "independent_manifest_sha256",
        "acquisition_catalog_sha256",
        "labels_schema_sha256",
    ):
        digest = str(fingerprints.get(name, ""))
        if len(digest) != 64:
            errors.append(f"integrity.{name} is missing")
    private = _private_text(record)
    if private:
        errors.append("the freeze record contains a local machine path")
    return errors


def build_freeze(root: Path, *, decode_images: bool = False) -> tuple[dict, list[str]]:
    """Build a freeze record from the manifests and prepared frames."""

    root = root.resolve()
    schema = _load_schema()
    catalog_tool = _load_catalog()
    errors: list[str] = []
    manifest_path = root / "evaluation" / "independent_manifest.csv"
    catalog_path = root / "evaluation" / "acquisition_catalog.csv"
    labels_path = root / "evaluation" / "schemas" / "labels.json"
    try:
        manifest = schema.validate_manifest(manifest_path)
    except schema.EvaluationSchemaError as exc:
        return {}, list(exc.errors)
    try:
        catalog = catalog_tool.load_catalog(catalog_path)
    except catalog_tool.CatalogError as exc:
        return {}, list(exc.errors)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    if labels.get("dataset_version") != SCHEMA_VERSION:
        errors.append("labels.json dataset_version is not 0.1.0")
    if int(labels.get("sampling_seed", 0)) != SAMPLING_SEED:
        errors.append("labels.json sampling_seed is not 20261122")
    by_catalog = {row["proposed_video_id"]: row for row in catalog}
    sequences = []
    for row in sorted(manifest, key=lambda item: item["video_id"]):
        video_id = row["video_id"]
        catalog_row = by_catalog.get(video_id)
        if catalog_row is None or catalog_row["acquisition_status"] != "acquired":
            errors.append(f"{video_id}: the catalog has no acquired row")
            continue
        if catalog_row["proposed_split"] != row["split"]:
            errors.append(f"{video_id}: catalog split differs from the manifest")
        if catalog_row["recording_group"] != row["recording_group"]:
            errors.append(f"{video_id}: catalog group differs from the manifest")
        sequence, sequence_errors = _sequence_record(
            root, row, catalog_row, labels, decode_images=decode_images
        )
        errors.extend(sequence_errors)
        if sequence:
            sequences.append(sequence)
    record = {
        "freeze_id": FREEZE_ID,
        "frozen_on": FROZEN_ON,
        "status": "frozen",
        "dataset_version": DATASET_VERSION,
        "annotation_schema_version": SCHEMA_VERSION,
        "sampling_seed": SAMPLING_SEED,
        "sampling": {
            "bins": int(labels.get("sampling_bins", 6)),
            "per_bin": int(labels.get("sampling_per_bin", 10)),
            "rng": "random.Random",
        },
        "integrity": {
            "independent_manifest_sha256": file_sha256(manifest_path),
            "acquisition_catalog_sha256": file_sha256(catalog_path),
            "labels_schema_sha256": file_sha256(labels_path),
            "extraction_manifest_sha256": {
                item["video_id"]: item["extraction_manifest_sha256"]
                for item in sequences
                if item.get("extraction_manifest_sha256")
            },
        },
        "limitations": [dict(item) for item in LIMITATIONS],
        "sequences": sequences,
        "workloads": {
            "detection_frames": sum(len(item.get("detection_source_frames", [])) for item in sequences),
            "tracking_windows": sum(1 for item in sequences if item.get("tracking_length") == 90),
            "tracking_frames": sum(int(item.get("tracking_length", 0)) for item in sequences),
        },
    }
    errors.extend(structural_errors(record))
    return record, errors


def check_freeze(root: Path, record: dict, *, decode_images: bool = False) -> list[str]:
    """Rebuild the freeze from disk and compare it with ``record``."""

    errors = structural_errors(record)
    rebuilt, build_errors = build_freeze(root, decode_images=decode_images)
    errors.extend(build_errors)
    if rebuilt and rebuilt != record:
        errors.append("the stored freeze record does not match a rebuild from the manifests")
    errors.extend(_task_errors(root, record))
    return errors


def write_task_tables(root: Path, record: dict) -> tuple[Path, Path]:
    """Write the CVAT task list and the per-frame upload map."""

    tasks_path = root / "evaluation" / "annotation_tasks.csv"
    frames_path = root / "evaluation" / "annotation_task_frames.csv"
    by_id = {item["video_id"]: item for item in record["sequences"]}
    tasks = []
    frames = []
    order = 1
    for video_id, role in TASK_ORDER:
        item = by_id[video_id]
        if role == "tracking" and item["tracking_length"] == 0:
            continue
        task_id = f"{'det' if role == 'detection' else 'trk'}-{video_id}"
        blind = "yes" if item["split"] == "test" else "no"
        if role == "detection":
            selected = sorted(item["detection_source_frames"])
            start, end = selected[0], selected[-1]
            upload = f"data/evaluation/prepared/{video_id}/detection_frames"
            pictures = upload
            mode = "annotation"
            count = 60
        else:
            start = item["tracking_start_frame"]
            end = item["tracking_end_frame"]
            selected = list(range(start, end + 1))
            upload = (
                f"data/evaluation/prepared/{video_id}/tracking/annotation_upload/"
                f"{video_id}_source_{start:06d}-{end:06d}_lossless.mp4"
            )
            pictures = f"data/evaluation/prepared/{video_id}/tracking/frames"
            mode = "interpolation"
            count = 90
        tasks.append({
            "task_id": task_id,
            "order": str(order),
            "video_id": video_id,
            "split": item["split"],
            "role": role,
            "cvat_mode": mode,
            "frame_count": str(count),
            "source_start_frame": str(start),
            "source_end_frame": str(end),
            "upload_path": upload,
            "pictures_path": pictures,
            "automatic_detectors": "off",
            "blind": blind,
        })
        for index, source_frame in enumerate(selected):
            if role == "detection":
                relative = (
                    f"data/evaluation/prepared/{video_id}/detection_frames/"
                    f"{video_id}_source_{source_frame:06d}.png"
                )
            else:
                relative = (
                    f"data/evaluation/prepared/{video_id}/tracking/frames/"
                    f"{video_id}_source_{source_frame:06d}.png"
                )
            frames.append({
                "task_id": task_id,
                "video_id": video_id,
                "split": item["split"],
                "role": role,
                "upload_order": str(index),
                "cvat_frame": str(index),
                "source_frame": str(source_frame),
                "relative_path": relative,
                "width": str(item["width"]),
                "height": str(item["height"]),
            })
        order += 1
    _write_csv(tasks_path, TASK_FIELDS, tasks)
    _write_csv(frames_path, FRAME_FIELDS, frames)
    return tasks_path, frames_path


def write_tracking_packages(root: Path, record: dict) -> list[dict]:
    """Encode lossless tracking uploads. The PNGs stay the pictures to judge."""

    pilot = _load_tracking_pilot()
    written = []
    for item in record["sequences"]:
        if item["tracking_length"] != 90:
            continue
        video_id = item["video_id"]
        start = item["tracking_start_frame"]
        end = item["tracking_end_frame"]
        tracking = root / "data" / "evaluation" / "prepared" / video_id / "tracking"
        frames_dir = tracking / "frames"
        rows = []
        for source_frame in range(start, end + 1):
            filename = f"{video_id}_source_{source_frame:06d}.png"
            rows.append({
                "cvat_frame": str(source_frame - start),
                "source_frame": str(source_frame),
                "video_id": video_id,
                "width": str(item["width"]),
                "height": str(item["height"]),
                "filename": filename,
                "source_sha256": item["source_sha256"],
            })
            if not (frames_dir / filename).is_file():
                raise FreezeError([f"{video_id}: missing tracking frame {filename}"])
        _write_csv(tracking / "frame_map.csv", pilot.MAP_FIELDS, rows)
        destination = (
            tracking / "annotation_upload" /
            f"{video_id}_source_{start:06d}-{end:06d}_lossless.mp4"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        fps = _fps_token(item["fps"])
        measured = pilot.write_tracking_video(tracking, destination, fps=fps)
        package = {
            "video_id": video_id,
            "path": portable_path(destination, root),
            "sha256": file_sha256(destination),
            "frames": measured["frames"],
            "max_abs_diff": measured["max_abs_diff"],
            "fps": fps,
            "width": measured["width"],
            "height": measured["height"],
        }
        (destination.parent / "package.json").write_text(
            json.dumps(package, indent=2) + "\n",
            encoding="utf-8",
        )
        written.append(package)
    return written


def _sequence_record(root, row, catalog_row, labels, *, decode_images: bool) -> tuple[dict, list[str]]:
    schema = _load_schema()
    video_id = row["video_id"]
    errors: list[str] = []
    source = root / catalog_row["local_path"]
    if not source.is_file():
        errors.append(f"{video_id}: source file is missing")
        source_sha = ""
    else:
        source_sha = file_sha256(source)
        if source_sha != catalog_row["sha256"].strip().lower():
            errors.append(f"{video_id}: source checksum does not match the catalog")
    prepared = root / "data" / "evaluation" / "prepared" / video_id
    extraction_path = prepared / "extraction_manifest.csv"
    metadata_path = prepared / "source_metadata.json"
    if not extraction_path.is_file() or not metadata_path.is_file():
        errors.append(f"{video_id}: prepared extraction metadata is missing")
        return {}, errors
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with extraction_path.open(newline="", encoding="utf-8") as handle:
        extracted = list(csv.DictReader(handle))
    detection = [item for item in extracted if item["role"] == "detection"]
    tracking = [item for item in extracted if item["role"] == "tracking"]
    detection_frames = [int(item["source_frame"]) for item in detection]
    tracking_frames = [int(item["source_frame"]) for item in tracking]
    try:
        interval = schema.evaluation_interval(row)
    except ValueError as exc:
        errors.append(f"{video_id}: {exc}")
        interval = None
    exclude = tuple(range(int(row["tracking_start_frame"]), int(row["tracking_end_frame"]) + 1))
    if int(row["tracking_start_frame"]) == 0:
        exclude = ()
    try:
        expected = schema.stratified_frame_indices(
            int(row["frame_count"]),
            seed=int(row["sampling_seed"]),
            bins=int(labels["sampling_bins"]),
            per_bin=int(labels["sampling_per_bin"]),
            exclude=exclude,
            interval=interval,
        )
    except ValueError as exc:
        errors.append(f"{video_id}: {exc}")
        expected = []
    if detection_frames != expected:
        errors.append(f"{video_id}: extracted detection frames differ from seed {SAMPLING_SEED}")
    stored = metadata.get("sampling", {}).get("detection_source_frames")
    if stored != expected:
        errors.append(f"{video_id}: sampling metadata differs from the sampler")
    if int(row["sampling_seed"]) != SAMPLING_SEED:
        errors.append(f"{video_id}: sampling seed is not {SAMPLING_SEED}")
    start = int(row["tracking_start_frame"])
    end = int(row["tracking_end_frame"])
    if start == 0:
        if tracking_frames:
            errors.append(f"{video_id}: detection-only extraction contains tracking frames")
    elif tracking_frames != list(range(start, end + 1)):
        errors.append(f"{video_id}: tracking frames are not the contiguous manifest window")
    if set(detection_frames).intersection(tracking_frames):
        errors.append(f"{video_id}: detection samples overlap the tracking window")
    extraction_digest = {item["source_sha256"] for item in extracted}
    if extraction_digest != {metadata.get("source_sha256")}:
        errors.append(f"{video_id}: extraction checksums disagree with source_metadata.json")
    prepared_container = ""
    prepared_sha = metadata.get("source_sha256", "")
    if prepared_sha and prepared_sha != source_sha:
        raw_prepared = metadata.get("source_path", "")
        if not raw_prepared:
            errors.append(f"{video_id}: prepared checksum differs and no source path is recorded")
        else:
            prepared_path = Path(raw_prepared)
            if not prepared_path.is_file():
                errors.append(f"{video_id}: prepared container is missing")
            else:
                if file_sha256(prepared_path) != prepared_sha:
                    errors.append(f"{video_id}: prepared container checksum does not match")
                prepared_container = portable_path(prepared_path, root)
    first, last = interval if interval is not None else (1, int(row["frame_count"]))
    timeline = metadata.get("sampling", {})
    if "timeline_first_source_frame" in timeline:
        if (timeline["timeline_first_source_frame"], timeline["timeline_last_source_frame"]) != (first, last):
            errors.append(f"{video_id}: stored timeline differs from the manifest interval")
    errors.extend(_image_errors(
        prepared, video_id, detection, tracking, int(row["width"]), int(row["height"]),
        decode_images=decode_images,
    ))
    if metadata.get("split") != row["split"] or metadata.get("recording_group") != row["recording_group"]:
        errors.append(f"{video_id}: prepared metadata split or group differs from the manifest")
    record = {
        "video_id": video_id,
        "recording_group": row["recording_group"],
        "split": row["split"],
        "source": row["source"],
        "license_name": catalog_row["license_name"],
        "license_url": catalog_row["license_url"],
        "source_url": catalog_row["source_url"],
        "source_path": catalog_row["local_path"].replace("\\", "/"),
        "source_sha256": catalog_row["sha256"].strip().lower(),
        "width": int(row["width"]),
        "height": int(row["height"]),
        "fps": row["fps"],
        "frame_count": int(row["frame_count"]),
        "evaluation_start_frame": first,
        "evaluation_end_frame": last,
        "detection_source_frames": expected,
        "tracking_start_frame": start,
        "tracking_end_frame": end,
        "tracking_length": 0 if start == 0 else end - start + 1,
        "sampling_seed": SAMPLING_SEED,
        "extraction_manifest_sha256": file_sha256(extraction_path),
    }
    if prepared_container:
        record["prepared_container_path"] = prepared_container
        record["prepared_container_sha256"] = prepared_sha
    return record, errors


def _image_errors(prepared, video_id, detection, tracking, width, height, *, decode_images: bool) -> list[str]:
    errors = []
    rows = detection + tracking
    seen = set()
    for item in rows:
        relative = item["filename"]
        path = prepared / relative
        source_frame = int(item["source_frame"])
        expected_name = f"{video_id}_source_{source_frame:06d}.png"
        if Path(relative).name != expected_name:
            errors.append(f"{video_id}: {relative} does not keep the source-frame name")
        if path.as_posix() in seen:
            errors.append(f"{video_id}: {relative} repeats")
        seen.add(path.as_posix())
        if not path.is_file():
            errors.append(f"{video_id}: missing prepared image {relative}")
            continue
        header = path.read_bytes()[:24]
        if len(header) < 24 or header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR":
            errors.append(f"{video_id}: {relative} is not a PNG")
            continue
        image_width = int.from_bytes(header[16:20], "big")
        image_height = int.from_bytes(header[20:24], "big")
        if image_width != width or image_height != height:
            errors.append(
                f"{video_id}: {relative} is {image_width}x{image_height}, "
                f"manifest says {width}x{height}"
            )
        if int(item["width"]) != width or int(item["height"]) != height:
            errors.append(f"{video_id}: extraction size for frame {source_frame} disagrees")
        if decode_images:
            image = _load_cv2().imread(str(path), _load_cv2().IMREAD_COLOR)
            if image is None or image.shape[1] != width or image.shape[0] != height:
                errors.append(f"{video_id}: {relative} does not decode")
    expected_count = 60 + (90 if tracking else 0)
    if len(rows) != expected_count:
        errors.append(f"{video_id}: prepared rows are {len(rows)}, expected {expected_count}")
    return errors


def _task_errors(root: Path, record: dict) -> list[str]:
    tasks_path = root / "evaluation" / "annotation_tasks.csv"
    frames_path = root / "evaluation" / "annotation_task_frames.csv"
    if not tasks_path.is_file() or not frames_path.is_file():
        return ["annotation task tables are missing"]
    with tasks_path.open(newline="", encoding="utf-8") as handle:
        tasks = list(csv.DictReader(handle))
    with frames_path.open(newline="", encoding="utf-8") as handle:
        frames = list(csv.DictReader(handle))
    if [row["task_id"] for row in tasks] != [f"{'det' if role == 'detection' else 'trk'}-{video_id}" for video_id, role in TASK_ORDER]:
        return ["annotation task order does not match the freeze plan"]
    errors = []
    by_id = {item["video_id"]: item for item in record.get("sequences", [])}
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in frames:
        grouped.setdefault(row["task_id"], []).append(row)
        if "/Users/" in row["relative_path"] or row["relative_path"].startswith("/"):
            errors.append(f"{row['task_id']}: frame path is not portable")
    for task in tasks:
        rows = grouped.get(task["task_id"], [])
        item = by_id.get(task["video_id"])
        if item is None:
            errors.append(f"{task['task_id']}: video is not in the freeze record")
            continue
        if task["split"] != item["split"]:
            errors.append(f"{task['task_id']}: split differs from the freeze record")
        if (task["blind"] == "yes") != (item["split"] == "test"):
            errors.append(f"{task['task_id']}: blind flag does not follow the test split")
        if task["automatic_detectors"] != "off":
            errors.append(f"{task['task_id']}: automatic detectors are not off")
        indexes = [int(row["source_frame"]) for row in rows]
        if task["role"] == "detection":
            if indexes != sorted(item["detection_source_frames"]):
                errors.append(f"{task['task_id']}: detection upload order differs from the frozen frames")
        elif indexes != list(range(item["tracking_start_frame"], item["tracking_end_frame"] + 1)):
            errors.append(f"{task['task_id']}: tracking upload order is not the frozen window")
        if [int(row["cvat_frame"]) for row in rows] != list(range(len(rows))):
            errors.append(f"{task['task_id']}: CVAT frames are not 0..n-1")
    return errors


def _private_text(value) -> bool:
    if isinstance(value, dict):
        return any(_private_text(item) for item in value.values())
    if isinstance(value, list):
        return any(_private_text(item) for item in value)
    if isinstance(value, str):
        return value.startswith("/") or "/Users/" in value or "\\" in value
    return False


def _fps_token(value: str) -> str:
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return value


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _load_schema():
    return _load("validate_evaluation_for_freeze", "evaluation/tools/validate_evaluation.py")


def _load_catalog():
    return _load("acquisition_catalog_for_freeze", "evaluation/tools/acquisition_catalog.py")


def _load_tracking_pilot():
    return _load("prepare_tracking_pilot_for_freeze", "evaluation/tools/prepare_tracking_pilot.py")


def _load_cv2():
    import cv2
    return cv2


def _load(name: str, relative: str):
    import importlib.util
    path = Path(__file__).resolve().parents[2] / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--write", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--decode-images", action="store_true")
    parser.add_argument("--annotation-packages", action="store_true")
    args = parser.parse_args(argv)
    root = args.root
    if args.check is not None:
        record = json.loads(args.check.read_text(encoding="utf-8"))
        errors = check_freeze(root, record, decode_images=args.decode_images)
        if errors:
            print("\n".join(errors), file=sys.stderr)
            return 1
        print(f"Freeze record matches {args.check}")
        return 0
    record, errors = build_freeze(root, decode_images=args.decode_images)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    if args.annotation_packages:
        for package in write_tracking_packages(root, record):
            print(
                f"{package['path']} sha256={package['sha256']} "
                f"frames={package['frames']} max_abs_diff={package['max_abs_diff']}"
            )
    if args.write is not None:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        tasks, frames = write_task_tables(root, record)
        print(args.write)
        print(tasks)
        print(frames)
    else:
        print(json.dumps(record["workloads"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
