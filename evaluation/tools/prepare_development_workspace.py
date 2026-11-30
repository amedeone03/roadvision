#!/usr/bin/env python3
"""Create the isolated 39-frame CVAT workspace.

Tasks 1–10 are not read for writing and are not updated. Person B's tasks
are created empty. Drafts imported for Person A stay model-assisted.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from development_subset_audit import load_manifest  # noqa: E402

CVAT_MODULE = Path("/Users/ameboz/cvat/roadvision_import_tasks.py")
ENV_PATH = Path("/Users/ameboz/.cvat-local/admin.env")
LABELS_PATH = ROOT / "evaluation" / "cvat_labels.json"
REGISTRY_PATH = ROOT / "evaluation" / "development_subset_tasks.csv"
MAP_PATH = ROOT / "evaluation" / "development_subset_frame_map.csv"
PROVENANCE_PATH = ROOT / "data" / "evaluation" / "prepared" / "development_subset" / "draft_provenance.json"
TASKS = {
    ("a", "detection"): "dev39-a-detection",
    ("b", "detection"): "dev39-b-detection",
    ("a", "tracking"): "dev39-a-tracking",
    ("b", "tracking"): "dev39-b-tracking",
}


def load_cvat():
    spec = importlib.util.spec_from_file_location("cvat_local", CVAT_MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.load_env(ENV_PATH)
    return module, module.Cvat(env["CVAT_URL"], env["CVAT_USERNAME"], env["CVAT_PASSWORD"])


def labels() -> list[dict]:
    values = json.loads(LABELS_PATH.read_text())
    values.append({"name": "exhaustive_scan", "type": "tag", "color": "#888888", "attributes": []})
    return values


def detection_server_files(rows: list[dict[str, str]]) -> list[str]:
    files = []
    for row in rows:
        if row["role"] != "detection":
            continue
        relative = row["relative_path"]
        prefix = "data/evaluation/prepared/"
        if not relative.startswith(prefix):
            raise SystemExit(f"frame is outside the CVAT share: {relative}")
        files.append(relative[len(prefix):])
    return files


def tracking_server_files(rows: list[dict[str, str]]) -> list[str]:
    files = []
    tracking = [row for row in rows if row["role"] == "tracking"]
    if [int(row["source_frame"]) for row in tracking] != list(range(400, 415)):
        raise SystemExit("tracking subset is not source frames 400 through 414")
    prefix = "data/evaluation/prepared/"
    for row in tracking:
        if not row["relative_path"].startswith(prefix):
            raise SystemExit(f"frame is outside the CVAT share: {row['relative_path']}")
        files.append(row["relative_path"][len(prefix):])
    return files


def ensure_task(module, cvat, name: str, frame_count: int, files: list[str]) -> dict:
    existing = module.find_task(cvat, name)
    if existing is None:
        status, created = cvat.request(
            "POST",
            "/api/tasks",
            {
                "name": name,
                "labels": labels(),
                "segment_size": frame_count,
                "overlap": 0,
                "source_storage": {"location": "local"},
                "target_storage": {"location": "local"},
            },
        )
        if status != 201:
            raise SystemExit(f"{name} create failed HTTP {status}")
        existing = created
    if not existing.get("size"):
        module.attach_data(cvat, existing["id"], name, files)
        existing = module.find_task(cvat, name)
    status, fresh = cvat.request("GET", f"/api/tasks/{existing['id']}")
    if status != 200 or fresh.get("size") != frame_count:
        raise SystemExit(f"{name} size is {None if status != 200 else fresh.get('size')}, expected {frame_count}")
    jobs = cvat.get_all(f"/api/jobs?task_id={existing['id']}")
    if len(jobs) != 1:
        raise SystemExit(f"{name} has {len(jobs)} jobs")
    return {"task": fresh, "job": jobs[0]}


def label_ids(cvat, task_id: int) -> dict[str, dict]:
    status, page = cvat.request("GET", f"/api/labels?task_id={task_id}&page_size=20")
    if status != 200:
        raise SystemExit(f"labels HTTP {status}")
    return {label["name"]: label for label in page["results"]}


def draft_shapes(rows: list[dict[str, str]], label_map: dict[str, dict]) -> tuple[list[dict], dict]:
    """Model-assisted rectangles for the 24 detection frames. Nothing is marked manual."""

    by_source = {
        (row["video_id"], int(row["source_frame"])): index
        for index, row in enumerate(row for row in rows if row["role"] == "detection")
    }
    shapes = []
    notes = {"copied_from_task_1": 0, "from_pending_csv": 0, "frames_without_a_draft": []}
    task1_frames = {
        int(row["source_frame"]): int(row["cvat_frame"])
        for row in csv.DictReader((ROOT / "evaluation" / "annotation_task_frames.csv").open())
        if row["task_id"] == "det-rv-seq-05"
    }
    module, cvat = load_cvat()
    del module
    status, task1_labels = cvat.request("GET", "/api/labels?task_id=1&page_size=20")
    if status != 200:
        raise SystemExit("could not read task 1 labels")
    label_names = {}
    attribute_names = {}
    for label in task1_labels["results"]:
        label_names[label["id"]] = label["name"]
        for attribute in label.get("attributes", []):
            attribute_names[attribute["id"]] = attribute["name"]
    status, task1 = cvat.request("GET", "/api/tasks/1/annotations")
    if status != 200:
        raise SystemExit("could not read task 1 annotations")
    for shape in task1["shapes"]:
        source_frame = next((source for source, frame in task1_frames.items() if frame == shape["frame"]), None)
        if source_frame is None or ("rv-seq-05", source_frame) not in by_source:
            continue
        name = label_names[shape["label_id"]]
        if name not in label_map:
            continue
        attributes = []
        for item in shape["attributes"]:
            attribute_name = attribute_names.get(item["spec_id"])
            spec = next((spec for spec in label_map[name].get("attributes", []) if spec["name"] == attribute_name), None)
            if spec is not None:
                attributes.append({"spec_id": spec["id"], "value": item["value"]})
        shapes.append(_rectangle(by_source[("rv-seq-05", source_frame)], label_map[name]["id"], shape["points"], attributes, shape.get("source") or "auto", shape.get("occluded", False), shape.get("score")))
        notes["copied_from_task_1"] += 1
    for video_id in ("rv-seq-03", "rv-seq-04", "rv-seq-06"):
        path = ROOT / "data" / "evaluation" / "prepared" / video_id / "detection_drafts" / "proposals_pending.csv"
        if not path.is_file():
            continue
        for proposal in csv.DictReader(path.open()):
            key = (proposal["video_id"], int(proposal["source_frame"]))
            if key not in by_source or proposal["class_name"] not in label_map:
                continue
            label = label_map[proposal["class_name"]]
            attributes = [
                {"spec_id": spec["id"], "value": "__undefined__"}
                for spec in label.get("attributes", [])
            ]
            points = [float(proposal[name]) for name in ("x1", "y1", "x2", "y2")]
            shapes.append(_rectangle(by_source[key], label["id"], points, attributes, "auto", False, float(proposal["score"])))
            notes["from_pending_csv"] += 1
    drafted = {shape["frame"] for shape in shapes}
    for index in range(24):
        if index not in drafted:
            notes["frames_without_a_draft"].append(index)
    return shapes, notes


def tracking_shapes(rows: list[dict[str, str]], label_map: dict[str, dict]) -> tuple[list[dict], dict]:
    """One rectangle per detected box. Group id is the draft track. Gaps are absent, not interpolated."""

    path = ROOT / "data" / "evaluation" / "prepared" / "rv-seq-05" / "tracking_drafts" / "tracks_pending.csv"
    clip_frame = {int(row["source_frame"]): index for index, row in enumerate(row for row in rows if row["role"] == "tracking")}
    grouped: dict[str, list[dict]] = {}
    shapes = []
    for row in csv.DictReader(path.open()):
        source = int(row["source_frame"])
        if source not in clip_frame or row["class_name"] not in label_map:
            continue
        grouped.setdefault(row["track_id"], []).append(row)
        label = label_map[row["class_name"]]
        shape = _rectangle(
            clip_frame[source],
            label["id"],
            [float(row[name]) for name in ("x1", "y1", "x2", "y2")],
            [{"spec_id": spec["id"], "value": "__undefined__"} for spec in label.get("attributes", [])],
            "auto",
            False,
            float(row["score"]),
        )
        shape["group"] = int(row["track_id"])
        shapes.append(shape)
    uncertain = [int(track_id) for track_id, items in grouped.items() if len(items) == 1]
    return shapes, {
        "tracks": len(grouped),
        "visible_boxes": len(shapes),
        "single_frame_tracks": uncertain,
        "interpolated_boxes": 0,
    }


def _rectangle(frame, label_id, points, attributes, source, occluded, score) -> dict:
    shape = {
        "type": "rectangle",
        "occluded": bool(occluded),
        "outside": False,
        "z_order": 0,
        "rotation": 0.0,
        "points": [float(value) for value in points],
        "frame": frame,
        "label_id": label_id,
        "group": 0,
        "source": source if source in {"auto", "semi-auto"} else "auto",
        "attributes": attributes,
    }
    if score is not None:
        shape["score"] = float(score)
    return shape


def import_annotations(cvat, task_id: int, payload: dict) -> None:
    status, current = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
    if status != 200:
        raise SystemExit(f"task {task_id} annotation read failed")
    if current.get("shapes") or current.get("tracks"):
        return
    status, body = cvat.request(
        "PATCH",
        f"/api/tasks/{task_id}/annotations?action=create",
        {"version": current.get("version", 0), "tags": [], "shapes": payload.get("shapes", []), "tracks": payload.get("tracks", [])},
    )
    if status != 200:
        raise SystemExit(f"task {task_id} draft import failed HTTP {status}: {body}")


def write_map(rows: list[dict[str, str]]) -> None:
    detection = [row for row in rows if row["role"] == "detection"]
    tracking = [row for row in rows if row["role"] == "tracking"]
    mapped = []
    for index, row in enumerate(detection):
        mapped.append({**_map_row(row), "subset_frame": index})
    for index, row in enumerate(tracking):
        mapped.append({**_map_row(row), "subset_frame": index})
    with MAP_PATH.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("person", "role", "subset_frame", "video_id", "split", "source_frame", "original_cvat_frame", "relative_path"), lineterminator="\n")
        writer.writeheader()
        for row in mapped:
            writer.writerow({**row, "person": "a"})
            writer.writerow({**row, "person": "b"})


def _map_row(row: dict[str, str]) -> dict[str, str]:
    return {
        "role": row["role"],
        "video_id": row["video_id"],
        "split": row["split"],
        "source_frame": row["source_frame"],
        "original_cvat_frame": row["cvat_frame"],
        "relative_path": row["relative_path"],
    }


def main() -> int:
    rows = load_manifest()
    detection_files = detection_server_files(rows)
    tracking_files = tracking_server_files(rows)
    module, cvat = load_cvat()
    created = {}
    for key, name in TASKS.items():
        files = detection_files if key[1] == "detection" else tracking_files
        created[name] = ensure_task(module, cvat, name, 24 if key[1] == "detection" else 15, files)
    person_a_detection = created["dev39-a-detection"]["task"]["id"]
    person_a_tracking = created["dev39-a-tracking"]["task"]["id"]
    shapes, detection_notes = draft_shapes(rows, label_ids(cvat, person_a_detection))
    track_shapes, tracking_notes = tracking_shapes(rows, label_ids(cvat, person_a_tracking))
    import_annotations(cvat, person_a_detection, {"shapes": shapes})
    import_annotations(cvat, person_a_tracking, {"shapes": track_shapes})
    PROVENANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE_PATH.write_text(json.dumps({
        "label_origin": "model_assisted_pending",
        "adjudicated": False,
        "person_b_tasks_imported": False,
        "detection": detection_notes,
        "tracking": tracking_notes,
    }, indent=2) + "\n")
    write_map(rows)
    fields = ("role", "person", "task_name", "task_id", "job_id", "url", "frames", "drafts")
    with REGISTRY_PATH.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for name, record in created.items():
            person = "a" if "-a-" in name else "b"
            role = "detection" if name.endswith("detection") else "tracking"
            task_id = record["task"]["id"]
            status, annotations = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
            drafts = 0 if status != 200 else len(annotations.get("shapes") or []) + len(annotations.get("tracks") or [])
            writer.writerow({
                "role": role,
                "person": person,
                "task_name": name,
                "task_id": task_id,
                "job_id": record["job"]["id"],
                "url": f"http://localhost:8080/tasks/{task_id}/jobs/{record['job']['id']}",
                "frames": record["task"]["size"],
                "drafts": drafts,
            })
    print(REGISTRY_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
