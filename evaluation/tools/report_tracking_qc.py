"""Quality-control report for a tracking annotation import.

Structural errors are rows the importer quarantined because the export
cannot be mapped or labeled. Outside states are recorded track ends,
not boxes. Interpolated rows, identity gaps, and possible track splits
are annotation-quality concerns. This tool does not change boxes and
does not invent a human export.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


STRUCTURAL_REASONS = (
    "mapping_error",
    "mapping_conflict",
    "dimension_mismatch",
    "missing_track_id",
    "duplicate_track",
    "unsupported_shape",
    "unknown_class",
    "invalid_box",
    "box_outside",
    "missing_lane",
    "invalid_lane",
    "ambiguous_occlusion",
    "invalid_occlusion",
    "missing_attribute",
    "invalid_approach",
    "missing_adjudication",
    "provenance_conflict",
    "invalid_origin",
    "pending_on_test",
)
TRACK_STATE_REASONS = ("outside",)


class TrackingReportError(Exception):
    """The quality-control inputs could not be read."""


def report_tracking_qc(
    output_path: Path,
    *,
    export_path: Path | None = None,
    annotations_path: Path | None = None,
    warnings_path: Path | None = None,
    mapping_path: Path | None = None,
) -> dict:
    """Write a report. A missing human export does not create labels."""

    if export_path is not None and not export_path.is_file():
        report = {
            "status": "human_annotation_required",
            "export": str(export_path),
            "accepted_boxes": 0,
            "quarantined_boxes": 0,
            "annotated_source_frames": 0,
            "unique_tracks": 0,
            "structural_errors": [],
            "quality_concerns": [],
        }
        _write(output_path, _missing_export_text(export_path))
        return report
    if annotations_path is None or warnings_path is None or mapping_path is None:
        raise TrackingReportError(
            "annotations, warnings, and a frame map are required once an export exists"
        )
    annotations = _read_csv(annotations_path)
    warnings = _read_csv(warnings_path)
    mapping = _read_csv(mapping_path)
    report = _assess(annotations, warnings, mapping)
    report["status"] = "imported"
    report["export"] = "" if export_path is None else str(export_path)
    _write(output_path, _imported_text(report))
    return report


def _assess(annotations, warnings, mapping) -> dict:
    sources = {}
    for row in mapping:
        if "source_frame" not in row or "cvat_frame" not in row:
            raise TrackingReportError("the frame map needs source_frame and cvat_frame")
        sources[int(row["source_frame"])] = row
    structural = [row for row in warnings if row.get("reason") in STRUCTURAL_REASONS]
    states = [row for row in warnings if row.get("reason") in TRACK_STATE_REASONS]
    unknown = [
        row for row in warnings
        if row.get("reason") not in STRUCTURAL_REASONS and row.get("reason") not in TRACK_STATE_REASONS
    ]
    structural.extend(unknown)
    frames = sorted({int(row["frame_index"]) for row in annotations})
    tracks = sorted({row["track_id"] for row in annotations if row.get("track_id")})
    pending = [
        row for row in annotations
        if row.get("label_origin") in ("interpolated_pending", "model_assisted_pending")
    ]
    structural_items = [_warning_item(row) for row in structural]
    structural_items.extend(_bound_problems(annotations, mapping))
    concerns = []
    concerns.extend(_identity_gaps(annotations, states, sources))
    concerns.extend(_fragmentation(annotations))
    for row in pending:
        concerns.append({
            "kind": "pending_provenance",
            "track_id": row.get("track_id", ""),
            "source_frame": row.get("frame_index", ""),
            "detail": f"{row['label_origin']} is not verified ground truth",
        })
    return {
        "accepted_boxes": len(annotations),
        "quarantined_boxes": len(structural),
        "outside_states": len(states),
        "annotated_source_frames": len(frames),
        "annotated_frames": frames,
        "unique_tracks": len(tracks),
        "interpolated_boxes": sum(row.get("label_origin") == "interpolated_pending" for row in annotations),
        "model_assisted_boxes": sum(row.get("label_origin") == "model_assisted_pending" for row in annotations),
        "pending_boxes": len(pending),
        "structural_errors": structural_items,
        "quality_concerns": concerns,
    }


def _identity_gaps(annotations, states, sources) -> list[dict]:
    occupied = {}
    for row in annotations:
        occupied.setdefault(row["track_id"], set()).add(int(row["frame_index"]))
    for row in states:
        if not str(row.get("source_frame", "")).isdigit():
            continue
        occupied.setdefault(row.get("track_id", ""), set()).add(int(row["source_frame"]))
    concerns = []
    known = set(sources)
    for track_id, frames in sorted(occupied.items()):
        if not track_id or len(frames) < 2:
            continue
        missing = [
            frame for frame in range(min(frames), max(frames) + 1)
            if frame not in frames and frame in known
        ]
        if missing:
            concerns.append({
                "kind": "identity_gap",
                "track_id": track_id,
                "source_frame": str(missing[0]),
                "detail": f"track {track_id} has no box or outside state on source frames {missing}",
            })
    return concerns


def _fragmentation(annotations) -> list[dict]:
    spans = {}
    for row in annotations:
        track_id = row.get("track_id") or ""
        if not track_id:
            continue
        frame = int(row["frame_index"])
        span = spans.setdefault(track_id, {"class_name": row.get("class_name", ""), "frames": set()})
        span["frames"].add(frame)
    by_class = {}
    for track_id, span in spans.items():
        by_class.setdefault(span["class_name"], []).append(
            (min(span["frames"]), max(span["frames"]), track_id)
        )
    concerns = []
    for class_name, items in by_class.items():
        items.sort()
        for earlier, later in zip(items, items[1:]):
            if later[0] == earlier[1] + 1:
                concerns.append({
                    "kind": "possible_fragmentation",
                    "track_id": f"{earlier[2]},{later[2]}",
                    "source_frame": str(later[0]),
                    "detail": (
                        f"{class_name} track {earlier[2]} ends at source {earlier[1]} "
                        f"and track {later[2]} starts at source {later[0]}"
                    ),
                })
    return concerns


def _bound_problems(annotations, mapping) -> list[dict]:
    size = {}
    for row in mapping:
        if row.get("width") and row.get("height"):
            size[int(row["source_frame"])] = (float(row["width"]), float(row["height"]))
    concerns = []
    for row in annotations:
        frame = int(row["frame_index"])
        if frame not in size or not row.get("x1"):
            continue
        width, height = size[frame]
        x1, y1, x2, y2 = (float(row[name]) for name in ("x1", "y1", "x2", "y2"))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            concerns.append({
                "kind": "box_outside",
                "track_id": row.get("track_id", ""),
                "source_frame": row["frame_index"],
                "detail": f"accepted box {(x1, y1, x2, y2)} is outside {int(width)}x{int(height)}",
            })
    return concerns


def _warning_item(row) -> dict:
    return {
        "kind": row.get("reason", ""),
        "track_id": row.get("track_id", ""),
        "source_frame": row.get("source_frame", ""),
        "cvat_frame": row.get("cvat_frame", ""),
        "detail": row.get("detail", ""),
    }


def _missing_export_text(export_path: Path) -> str:
    return "\n".join((
        "# Tracking annotation quality control",
        "",
        "Status: human annotation required.",
        "",
        f"No CVAT tracking export was found at `{export_path}`.",
        "Human annotation remains necessary. This report does not contain ground truth.",
        "The historical pilot validates the workflow. It is not an independent accuracy set.",
        "",
    ))


def _imported_text(report: dict) -> str:
    lines = [
        "# Tracking annotation quality control",
        "",
        "Status: imported annotations were checked. No box was changed.",
        "",
        f"- Accepted boxes: {report['accepted_boxes']}",
        f"- Quarantined boxes: {report['quarantined_boxes']}",
        f"- Outside states: {report['outside_states']}",
        f"- Annotated source frames: {report['annotated_source_frames']}",
        f"- Unique track identities: {report['unique_tracks']}",
        f"- Interpolated pending boxes: {report['interpolated_boxes']}",
        f"- Model-assisted pending boxes: {report['model_assisted_boxes']}",
        "",
        "## Structural errors",
        "",
    ]
    lines.extend(_items(report["structural_errors"], "No structural errors."))
    lines.extend(["", "## Annotation-quality concerns", ""])
    lines.extend(_items(
        report["quality_concerns"],
        "No identity gaps, pending boxes, or possible fragmentation.",
    ))
    lines.append("")
    lines.append(
        "Interpolated and model-assisted rows stay pending until someone "
        "verifies them on the original PNG with the proposal hidden."
    )
    lines.append("")
    return "\n".join(lines)


def _items(rows: list[dict], empty: str) -> list[str]:
    if not rows:
        return [empty]
    rendered = []
    for row in rows:
        location = row.get("source_frame") or row.get("cvat_frame") or ""
        where = f" source {location}" if location else ""
        track = f" track {row['track_id']}" if row.get("track_id") else ""
        rendered.append(f"- {row['kind']}{track}{where}: {row['detail']}")
    return rendered


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise TrackingReportError(f"does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--warnings", type=Path)
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = report_tracking_qc(
            args.output,
            export_path=args.export,
            annotations_path=args.annotations,
            warnings_path=args.warnings,
            mapping_path=args.mapping,
        )
    except TrackingReportError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(
        f"{report['status']}: {report['accepted_boxes']} accepted, "
        f"{report['quarantined_boxes']} quarantined, "
        f"{report['unique_tracks']} tracks"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
