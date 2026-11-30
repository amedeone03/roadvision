#!/usr/bin/env python3
"""Export both passes and write the disagreement report.

Person B's jobs are read first. Person A's jobs are read only after every
Person B frame is complete, so an unfinished pass does not produce a file
that contains Person A's boxes. Agreements are not marked adjudicated.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

from adjudicate_subset import frame_blockers  # noqa: E402
from person_b_review import (  # noqa: E402
    REPORT_PATH,
    compact_report,
    comparison_summary,
    save_json,
    shapes_to_rows,
)

REGISTRY = ROOT / "evaluation" / "development_subset_tasks.csv"
FRAME_MAP = ROOT / "evaluation" / "development_subset_frame_map.csv"
MANIFEST = ROOT / "evaluation" / "development_subset_manifest.csv"
EXPORT_DIR = ROOT / "data" / "evaluation" / "prepared" / "development_subset" / "person_b_comparison"
AUTOMATED_REPORT = ROOT / "evaluation" / "development_subset_automated_comparison.json"
ENV_PATH = Path("/Users/ameboz/.cvat-local/admin.env")
EXPECTED = {
    11: "dev39-a-detection",
    12: "dev39-b-detection",
    13: "dev39-a-tracking",
    14: "dev39-b-tracking",
}


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Compare Person A with Person B.")
    parser.add_argument("--automated", action="store_true", help="Compare the automated second pass. Does not adjudicate.")
    args = parser.parse_args(argv)
    if args.automated:
        return automated()
    cvat = _client()
    registry = {int(row["task_id"]): row for row in csv.DictReader(REGISTRY.open())}
    person_b = [registry[12], registry[14]]
    blockers = {}
    live_b = {}
    for task in person_b:
        task_id = int(task["task_id"])
        _expect(cvat, task_id)
        labels, names, tag_id = _labels(cvat, task_id)
        status, annotations = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200:
            raise SystemExit(f"task {task_id} HTTP {status}")
        live_b[task_id] = (annotations, labels, names, tag_id)
        open_frames = _blockers(task, annotations, names, tag_id)
        if open_frames:
            blockers[task["task_name"]] = open_frames
    if blockers:
        for name, frames in blockers.items():
            print(f"{name} is still open on {len(frames)} frames. No comparison was written.")
        print("Finish jobs 12 and 14, then run this command again.")
        return 2
    for task_id, (annotations, _labels_map, _names, _tag) in live_b.items():
        foreign = [shape["id"] for shape in annotations.get("shapes") or [] if shape.get("source") != "manual"]
        if foreign:
            print(f"task {task_id} has shapes that were not drawn manually: {foreign[:5]}")
            print("No comparison was written.")
            return 2
    frames = _frames()
    rows = {}
    exports = {}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    for task_id in (11, 13):
        _expect(cvat, task_id)
        labels, names, _tag = _labels(cvat, task_id)
        status, annotations = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200:
            raise SystemExit(f"task {task_id} HTTP {status}")
        exports[task_id] = annotations
        role = registry[task_id]["role"]
        rows[task_id] = shapes_to_rows(annotations.get("shapes") or [], labels, names, frames[("a", role)])
    for task_id, (annotations, labels, names, _tag) in live_b.items():
        exports[task_id] = annotations
        role = registry[task_id]["role"]
        rows[task_id] = shapes_to_rows(annotations.get("shapes") or [], labels, names, frames[("b", role)])
    for task_id, annotations in exports.items():
        (EXPORT_DIR / f"task{task_id}_{stamp}.json").write_text(json.dumps(annotations) + "\n")
    report = compact_report(rows[11] + rows[13], rows[12] + rows[14])
    report["created"] = stamp
    report["exports"] = str(EXPORT_DIR)
    save_json(REPORT_PATH, report)
    print(f"disagreements {len(report['disagreements'])}")
    print(f"agreements awaiting approval {len(report['agreements'])}")
    print(REPORT_PATH)
    print("Next: .venv/bin/python evaluation/tools/person_b_resolution_server.py")
    return 0


def automated() -> int:
    """Read both passes after the automated import. Human gates are not used."""

    cvat = _client()
    registry = {int(row["task_id"]): row for row in csv.DictReader(REGISTRY.open())}
    frames = _frames()
    rows = {}
    for task_id, person in ((11, "a"), (13, "a"), (12, "b"), (14, "b")):
        _expect(cvat, task_id)
        labels, names, _tag = _labels(cvat, task_id)
        status, annotations = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200:
            raise SystemExit(f"task {task_id} HTTP {status}")
        if person == "b" and (annotations.get("tags") or annotations.get("tracks")):
            raise SystemExit(f"task {task_id} has tags or tracks; automated comparison was not written")
        if person == "b" and any(shape.get("source") != "auto" for shape in annotations.get("shapes") or []):
            raise SystemExit(f"task {task_id} is not an automated pass; no comparison was written")
        role = registry[task_id]["role"]
        origin = "automated_second_pass" if person == "b" else None
        rows[task_id] = shapes_to_rows(
            annotations.get("shapes") or [],
            labels,
            names,
            frames[(person, role)],
            label_origin=origin,
        )
    report = compact_report(rows[11] + rows[13], rows[12] + rows[14])
    report["mode"] = "automated_second_pass"
    report["summary"] = comparison_summary(report)
    report["adjudicated"] = False
    report["note"] = "Agreement between Person A and the automated pass is not independent verification."
    save_json(AUTOMATED_REPORT, report)
    summary = report["summary"]
    print(summary["banner"])
    print(f"agreements {summary['agreements']} disagreements {summary['disagreements']}")
    print(
        "missing {missing_in_second_pass} extra {extra_in_second_pass} "
        "geometry {geometry} class {class} lane {lane_membership} "
        "occlusion {occlusion} truncation {truncation} difficulty {difficulty} track {track_id}".format(**summary)
    )
    print(AUTOMATED_REPORT)
    return 0


def _blockers(task: dict, annotations: dict, names: dict[int, str], tag_id: int | None) -> dict:
    shapes = []
    for shape in annotations.get("shapes") or []:
        shapes.append({
            "id": shape["id"],
            "frame": shape["frame"],
            "points": shape["points"],
            "occluded": shape.get("occluded"),
            "attributes": [{"name": names.get(item["spec_id"], ""), "value": item["value"]} for item in shape["attributes"]],
        })
    exhaustive = {tag["frame"] for tag in annotations.get("tags") or [] if tag_id is None or tag["label_id"] == tag_id}
    return frame_blockers(int(task["frames"]), shapes, exhaustive)


def _frames() -> dict[tuple[str, str], dict[int, dict]]:
    sizes = {
        (row["role"], int(row["source_frame"])): row
        for row in csv.DictReader(MANIFEST.open())
    }
    frames: dict[tuple[str, str], dict[int, dict]] = {}
    for row in csv.DictReader(FRAME_MAP.open()):
        size = sizes[(row["role"], int(row["source_frame"]))]
        frames.setdefault((row["person"], row["role"]), {})[int(row["subset_frame"])] = {
            **row,
            "width": size["width"],
            "height": size["height"],
        }
    return frames


def _labels(cvat, task_id: int) -> tuple[dict[int, str], dict[int, str], int | None]:
    status, page = cvat.request("GET", f"/api/labels?task_id={task_id}&page_size=20")
    if status != 200:
        raise SystemExit(f"task {task_id} labels HTTP {status}")
    labels = {}
    names = {}
    tag_id = None
    for label in page["results"]:
        labels[label["id"]] = label["name"]
        if label["name"] == "exhaustive_scan":
            tag_id = label["id"]
        for attribute in label.get("attributes", []):
            names[attribute["id"]] = attribute["name"]
    return labels, names, tag_id


def _expect(cvat, task_id: int) -> None:
    status, task = cvat.request("GET", f"/api/tasks/{task_id}")
    if status != 200 or task.get("name") != EXPECTED[task_id]:
        raise SystemExit(f"refusing task {task_id}")


def _client():
    spec = importlib.util.spec_from_file_location("cvat_local", "/Users/ameboz/cvat/roadvision_import_tasks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.load_env(ENV_PATH)
    return module.Cvat(env["CVAT_URL"], env["CVAT_USERNAME"], env["CVAT_PASSWORD"])


if __name__ == "__main__":
    raise SystemExit(main())
