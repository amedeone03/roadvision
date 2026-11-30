"""Convert a CVAT 1.1 export into the evaluation annotation table.

Image tasks and video tasks use different XML. This tool reads each
structure on its own and joins every shape to ``extraction_manifest.csv``.
An interpolated or model-proposed box keeps that origin. A shape that
cannot be mapped or labeled is written to the warnings table instead
of being dropped or completed.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


TOOLS = Path(__file__).resolve().parent
SCHEMA_PATH = TOOLS / "validate_evaluation.py"
WARNING_FIELDS = (
    "reason",
    "video_id",
    "source_frame",
    "cvat_frame",
    "track_id",
    "label",
    "detail",
)
ASSISTED_SOURCES = {"auto", "semi-auto", "file"}


class ImportCvatError(Exception):
    """The export could not be converted into the evaluation schema."""


def _schema():
    existing = sys.modules.get("validate_evaluation")
    if existing is not None and getattr(existing, "__file__", None) == str(SCHEMA_PATH):
        return existing
    spec = importlib.util.spec_from_file_location("validate_evaluation", SCHEMA_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["validate_evaluation"] = module
    spec.loader.exec_module(module)
    return module


def import_cvat(
    export_path: Path,
    extraction_path: Path,
    dataset_path: Path,
    output_path: Path,
    warnings_path: Path,
    *,
    task: str,
    annotator_id: str,
) -> dict:
    """Convert ``export_path`` and return the written row counts."""

    if task not in ("detection", "tracking"):
        raise ImportCvatError("task must be detection or tracking")
    if not annotator_id.strip():
        raise ImportCvatError("annotator_id is required so provenance has an identity")
    schema = _schema()
    try:
        sequences = schema.validate_manifest(dataset_path)
    except schema.EvaluationSchemaError as exc:
        raise ImportCvatError("\n".join(exc.errors)) from exc
    extraction = _read_extraction(extraction_path)
    video_ids = {row["video_id"] for row in extraction if row["role"] == task}
    if len(video_ids) != 1:
        raise ImportCvatError(
            f"The extraction manifest must contain exactly one {task} video, "
            f"found {sorted(video_ids)}"
        )
    video_id = next(iter(video_ids))
    sequence = next((row for row in sequences if row["video_id"] == video_id), None)
    if sequence is None:
        raise ImportCvatError(f"{video_id} is not in the dataset manifest")
    by_cvat, by_name = _index_extraction(extraction, video_id, task)
    try:
        root = ET.parse(export_path).getroot()
    except ET.ParseError as exc:
        raise ImportCvatError(f"{export_path} is not valid XML: {exc}") from exc
    version = _text(_find(root, "version"))
    if version and version != "1.1":
        raise ImportCvatError(
            f"Unsupported CVAT export version {version!r}. Use CVAT 1.1."
        )
    images = _children(root, "image")
    tracks = _children(root, "track")
    if images and tracks:
        raise ImportCvatError(
            "The export mixes image boxes and tracks. "
            "Export the detection task and the tracking task separately."
        )
    if images:
        annotations, warnings = _convert_images(
            images, by_cvat, by_name, sequence, schema.load_labels(), annotator_id.strip()
        )
    elif tracks:
        annotations, warnings = _convert_tracks(
            tracks, by_cvat, sequence, schema.load_labels(), annotator_id.strip()
        )
    else:
        annotations, warnings = [], []
    _write_table(warnings_path, WARNING_FIELDS, warnings)
    temporary = output_path.with_suffix(output_path.suffix + ".partial")
    _write_table(temporary, schema.ANNOTATION_FIELDS, annotations)
    try:
        schema.validate_annotations(temporary, sequences)
    except schema.EvaluationSchemaError as exc:
        temporary.unlink(missing_ok=True)
        raise ImportCvatError(
            "Converted rows do not match the evaluation schema:\n" + "\n".join(exc.errors)
        ) from exc
    temporary.replace(output_path)
    return {
        "video_id": video_id,
        "split": sequence["split"],
        "annotations": len(annotations),
        "warnings": len(warnings),
    }


def _convert_images(images, by_cvat, by_name, sequence, labels, annotator_id):
    annotations = []
    warnings = []
    for image in images:
        name = Path(image.get("name") or "").name
        cvat_frame = image.get("id")
        mapped = by_name.get(name)
        if mapped is None:
            for shape in _shapes(image):
                warnings.append(_warning(
                    "mapping_error", sequence, "", cvat_frame or "", "",
                    shape.get("label") or "",
                    f"image {name or '(unnamed)'} is not in the extraction manifest",
                ))
            continue
        if cvat_frame is not None and str(mapped["cvat_frame"]) != str(cvat_frame):
            for shape in _shapes(image):
                warnings.append(_warning(
                    "mapping_conflict", sequence, mapped["source_frame"], cvat_frame, "",
                    shape.get("label") or "",
                    f"image id {cvat_frame} does not match extraction cvat_frame {mapped['cvat_frame']}",
                ))
            continue
        if not _dimensions_match(image, mapped):
            for shape in _shapes(image):
                warnings.append(_warning(
                    "dimension_mismatch", sequence, mapped["source_frame"], mapped["cvat_frame"], "",
                    shape.get("label") or "",
                    "image size does not match the extraction manifest",
                ))
            continue
        for index, shape in enumerate(_shapes(image)):
            _consume_shape(
                shape,
                sequence,
                labels,
                annotator_id,
                source_frame=mapped["source_frame"],
                cvat_frame=mapped["cvat_frame"],
                track_id=(_attributes(shape).get("track_id") or "").strip(),
                keyframe=shape.get("keyframe") or "1",
                source=shape.get("source") or "manual",
                label=(shape.get("label") or "").strip(),
                shape_index=index,
                annotations=annotations,
                warnings=warnings,
            )
    return annotations, warnings


def _convert_tracks(tracks, by_cvat, sequence, labels, annotator_id):
    annotations = []
    warnings = []
    declared_labels = {}
    for track in tracks:
        track_id = track.get("id") or ""
        label = track.get("label") or ""
        source = track.get("source") or "manual"
        shapes = _shapes(track)
        if track_id and track_id in declared_labels:
            previous = declared_labels[track_id]
            detail = (
                f"track {track_id} is declared again as {label}"
                if previous == label
                else f"track {track_id} is declared as {previous} and {label}"
            )
            for shape in shapes:
                warnings.append(_warning(
                    "duplicate_track", sequence, "", shape.get("frame") or "", track_id, label,
                    detail,
                ))
            continue
        if track_id:
            declared_labels[track_id] = label
        if not track_id:
            for shape in shapes:
                warnings.append(_warning(
                    "missing_track_id", sequence, "", shape.get("frame") or "", "", label,
                    "a track box has no CVAT track id",
                ))
            continue
        for shape in shapes:
            frame = shape.get("frame")
            if frame is None or not str(frame).isdigit() or str(int(frame)) not in by_cvat:
                warnings.append(_warning(
                    "mapping_error", sequence, "", frame or "", track_id, label,
                    f"CVAT frame {frame} is not in the tracking extraction map",
                ))
                continue
            mapped = by_cvat[str(int(frame))]
            _consume_shape(
                shape,
                sequence,
                labels,
                annotator_id,
                source_frame=mapped["source_frame"],
                cvat_frame=mapped["cvat_frame"],
                track_id=str(track_id),
                keyframe=shape.get("keyframe") or "1",
                source=shape.get("source") or source,
                label=label,
                shape_index=0,
                annotations=annotations,
                warnings=warnings,
            )
    return annotations, warnings


def _consume_shape(
    shape, sequence, labels, annotator_id, *, source_frame, cvat_frame,
    track_id, keyframe, source, label, shape_index, annotations, warnings,
):
    kind_name = _local(shape.tag)
    if kind_name != "box":
        warnings.append(_warning(
            "unsupported_shape", sequence, source_frame, cvat_frame, track_id, label,
            f"{kind_name} is not a bounding box",
        ))
        return
    if shape.get("outside") == "1":
        warnings.append(_warning(
            "outside", sequence, source_frame, cvat_frame, track_id, label,
            "outside=1 is a track state, not a positive box",
        ))
        return
    values = _attributes(shape)
    origin, origin_reason = _origin(keyframe, source, values, sequence["split"])
    if origin_reason:
        warnings.append(_warning(
            origin_reason, sequence, source_frame, cvat_frame, track_id, label, origin_reason,
        ))
        return
    normalized = label.casefold()
    ignore = normalized == "ignore"
    if not ignore and normalized not in labels["classes"]:
        warnings.append(_warning(
            "unknown_class", sequence, source_frame, cvat_frame, track_id, label,
            f"{label or '(blank)'} is outside the six road-user classes",
        ))
        return
    box = _coordinates(shape, int(sequence["width"]), int(sequence["height"]))
    if isinstance(box, str):
        warnings.append(_warning(
            box, sequence, source_frame, cvat_frame, track_id, label, box,
        ))
        return
    if ignore:
        row = _blank_row(sequence, source_frame, annotator_id, origin)
        row["kind"] = "ignore_region"
        row["x1"], row["y1"], row["x2"], row["y2"] = box
        row["annotation_id"] = (
            f"{sequence['video_id']}-f{int(source_frame):06d}-ignore-{track_id or shape_index}"
        )
        annotations.append(row)
        return
    lane = values.get("lane_membership", "").strip()
    if lane not in labels["lane_membership"]:
        warnings.append(_warning(
            "missing_lane" if not lane else "invalid_lane",
            sequence, source_frame, cvat_frame, track_id, label,
            "lane_membership must be IN_LANE, OUT_LANE, or UNDETERMINABLE",
        ))
        return
    occlusion, occlusion_reason = _occlusion(shape, values, labels)
    if occlusion_reason:
        warnings.append(_warning(
            occlusion_reason, sequence, source_frame, cvat_frame, track_id, label,
            occlusion_reason,
        ))
        return
    missing = _missing_choice(values, labels)
    if missing:
        warnings.append(_warning(
            "missing_attribute", sequence, source_frame, cvat_frame, track_id, label, missing,
        ))
        return
    approach = values.get("approach_label", "").strip()
    if approach and approach not in labels["approach_labels"]:
        warnings.append(_warning(
            "invalid_approach", sequence, source_frame, cvat_frame, track_id, label,
            approach,
        ))
        return
    adjudication = values.get("adjudication_id", "").strip()
    if origin == "adjudicated" and not adjudication:
        warnings.append(_warning(
            "missing_adjudication", sequence, source_frame, cvat_frame, track_id, label,
            "an adjudicated box needs adjudication_id",
        ))
        return
    if origin != "adjudicated" and adjudication:
        warnings.append(_warning(
            "provenance_conflict", sequence, source_frame, cvat_frame, track_id, label,
            "adjudication_id is set on a box that is not adjudicated",
        ))
        return
    identity = track_id or values.get("track_id", "").strip()
    if not track_id and not identity:
        start = int(sequence["tracking_start_frame"])
        end = int(sequence["tracking_end_frame"])
        frame = int(source_frame)
        if start and start <= frame <= end:
            warnings.append(_warning(
                "missing_track_id", sequence, source_frame, cvat_frame, "", label,
                "an object inside the tracking window needs the CVAT track id",
            ))
            return
    key = (source_frame, identity)
    if identity and any(item["frame_index"] == str(int(source_frame)) and item["track_id"] == identity for item in annotations):
        warnings.append(_warning(
            "duplicate_track", sequence, source_frame, cvat_frame, identity, label,
            f"track {identity} already has a box on this frame",
        ))
        return
    row = _blank_row(sequence, source_frame, annotator_id, origin)
    row.update({
        "kind": "object",
        "class_name": normalized,
        "x1": box[0],
        "y1": box[1],
        "x2": box[2],
        "y2": box[3],
        "occlusion": occlusion,
        "truncation": values["truncation"].strip(),
        "difficulty": values["difficulty"].strip(),
        "lane_membership": lane,
        "approach_label": approach,
        "track_id": identity,
        "adjudication_id": adjudication,
        "annotation_id": (
            f"{sequence['video_id']}-f{int(source_frame):06d}-t{identity}"
            if identity else
            f"{sequence['video_id']}-f{int(source_frame):06d}-s{shape_index}"
        ),
    })
    annotations.append(row)
    del key


def _origin(keyframe, source, values, split):
    declared = values.get("label_origin", "").strip()
    assisted = source.casefold() in ASSISTED_SOURCES
    interpolated = str(keyframe) == "0"
    if declared == "adjudicated":
        if interpolated or assisted:
            return None, "provenance_conflict"
        origin = "adjudicated"
    elif declared == "manual" and (interpolated or assisted):
        return None, "provenance_conflict"
    elif declared in ("manual", "interpolated_pending", "model_assisted_pending"):
        origin = declared
    elif declared:
        return None, "invalid_origin"
    elif assisted:
        origin = "model_assisted_pending"
    elif interpolated:
        origin = "interpolated_pending"
    else:
        origin = "manual"
    if split == "test" and origin not in ("manual", "adjudicated"):
        return None, "pending_on_test"
    return origin, None


def _occlusion(shape, values, labels):
    declared = values.get("occlusion", "").strip()
    flag = shape.get("occluded")
    if declared:
        if declared not in labels["occlusion"]:
            return None, "invalid_occlusion"
        if flag == "0" and declared != "none":
            return None, "ambiguous_occlusion"
        return declared, None
    if flag in (None, "0"):
        return "none", None
    if flag == "1":
        return None, "ambiguous_occlusion"
    return None, "invalid_occlusion"


def _missing_choice(values, labels):
    truncation = values.get("truncation", "").strip()
    difficulty = values.get("difficulty", "").strip()
    if truncation not in labels["truncation"]:
        return "truncation"
    if difficulty not in labels["difficulty"]:
        return "difficulty"
    return ""


def _coordinates(shape, width, height):
    try:
        x1 = float(shape.get("xtl"))
        y1 = float(shape.get("ytl"))
        x2 = float(shape.get("xbr"))
        y2 = float(shape.get("ybr"))
    except (TypeError, ValueError):
        return "invalid_box"
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return "box_outside"
    return tuple(_format_coord(value) for value in (x1, y1, x2, y2))


def _format_coord(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _blank_row(sequence, source_frame, annotator_id, origin):
    return {
        "dataset_version": sequence["dataset_version"],
        "video_id": sequence["video_id"],
        "frame_index": str(int(source_frame)),
        "annotation_id": "",
        "kind": "",
        "class_name": "",
        "x1": "",
        "y1": "",
        "x2": "",
        "y2": "",
        "occlusion": "",
        "truncation": "",
        "difficulty": "",
        "lane_membership": "",
        "approach_label": "",
        "track_id": "",
        "label_origin": origin,
        "annotator_id": annotator_id,
        "adjudication_id": "",
    }


def _warning(reason, sequence, source_frame, cvat_frame, track_id, label, detail):
    return {
        "reason": reason,
        "video_id": sequence["video_id"],
        "source_frame": "" if source_frame == "" else str(int(source_frame)) if str(source_frame).isdigit() else str(source_frame),
        "cvat_frame": "" if cvat_frame is None else str(cvat_frame),
        "track_id": track_id,
        "label": label,
        "detail": detail,
    }


def _read_extraction(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise ImportCvatError(f"Extraction manifest does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = ("video_id", "role", "source_frame", "cvat_frame", "filename", "width", "height")
        if reader.fieldnames is None or any(name not in reader.fieldnames for name in required):
            raise ImportCvatError(f"{path}: the extraction manifest is missing mapping columns")
        return list(reader)


def _index_extraction(rows, video_id, role):
    by_cvat = {}
    by_name = {}
    for row in rows:
        if row["video_id"] != video_id or row["role"] != role:
            continue
        by_cvat[str(int(row["cvat_frame"]))] = row
        by_name[Path(row["filename"]).name] = row
    if not by_cvat:
        raise ImportCvatError(f"No {role} rows for {video_id} in the extraction manifest")
    return by_cvat, by_name


def _dimensions_match(image, mapped) -> bool:
    if image.get("width") is None or image.get("height") is None:
        return True
    return int(float(image.get("width"))) == int(mapped["width"]) and int(float(image.get("height"))) == int(mapped["height"])


def _attributes(element) -> dict[str, str]:
    values = {}
    for child in element:
        if _local(child.tag) != "attribute":
            continue
        values[child.get("name") or ""] = (child.text or "").strip()
    return values


def _shapes(element):
    return [child for child in element if _local(child.tag) in ("box", "polygon", "polyline", "points")]


def _children(element, name):
    return [child for child in element if _local(child.tag) == name]


def _find(element, name):
    for child in element.iter():
        if _local(child.tag) == name:
            return child
    return None


def _text(element) -> str:
    if element is None or element.text is None:
        return ""
    return element.text.strip()


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _write_table(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("detection", "tracking"), required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--extraction", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--annotator-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warnings", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = import_cvat(
            args.export,
            args.extraction,
            args.dataset,
            args.output,
            args.warnings,
            task=args.task,
            annotator_id=args.annotator_id,
        )
    except ImportCvatError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(
        f"Imported {result['annotations']} labels for {result['video_id']} "
        f"({result['split']}) and recorded {result['warnings']} warnings"
    )
    if result["split"] == "historical":
        print("This split is a workflow pilot, not an independent evaluation set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
