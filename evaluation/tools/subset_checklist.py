#!/usr/bin/env python3
"""Print development-subset frames that are not finished.

A frame is finished only when every box has its four attributes, the occlusion
checkbox agrees, and the frame carries an exhaustive_scan tag. The default
person is A. Person B's check reads jobs 12 and 14 only.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

from adjudicate_subset import frame_blockers  # noqa: E402

REGISTRY = ROOT / "evaluation" / "development_subset_tasks.csv"
FRAME_MAP = ROOT / "evaluation" / "development_subset_frame_map.csv"
ENV_PATH = Path("/Users/ameboz/.cvat-local/admin.env")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show unfinished development-subset frames.")
    parser.add_argument("--person", choices=("a", "b"), default="a")
    args = parser.parse_args(argv)
    spec = importlib.util.spec_from_file_location("cvat_local", "/Users/ameboz/cvat/roadvision_import_tasks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.load_env(ENV_PATH)
    cvat = module.Cvat(env["CVAT_URL"], env["CVAT_USERNAME"], env["CVAT_PASSWORD"])
    frames = {
        (row["role"], int(row["subset_frame"])): row
        for row in csv.DictReader(FRAME_MAP.open())
        if row["person"] == args.person
    }
    tasks = [row for row in csv.DictReader(REGISTRY.open()) if row["person"] == args.person]
    open_frames = 0
    for task in tasks:
        status, labels = cvat.request("GET", f"/api/labels?task_id={task['task_id']}&page_size=20")
        if status != 200:
            raise SystemExit(f"{task['task_name']} labels HTTP {status}")
        names = {}
        tag_id = None
        for label in labels["results"]:
            if label["name"] == "exhaustive_scan":
                tag_id = label["id"]
            for attribute in label.get("attributes", []):
                names[attribute["id"]] = attribute["name"]
        status, annotations = cvat.request("GET", f"/api/tasks/{task['task_id']}/annotations")
        if status != 200:
            raise SystemExit(f"{task['task_name']} annotations HTTP {status}")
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
        blockers = frame_blockers(int(task["frames"]), shapes, exhaustive)
        open_frames += len(blockers)
        missing_attributes = sum("missing" in reason for reasons in blockers.values() for reason in reasons)
        missing_scans = sum("exhaustive" in reason for reasons in blockers.values() for reason in reasons)
        print(f"{task['task_name']} open {len(blockers)} of {task['frames']}: {missing_attributes} attribute gaps, {missing_scans} frames without an exhaustive tag")
        shown = blockers.items() if args.person == "b" else list(blockers.items())[:5]
        for frame, reasons in shown:
            mapped = frames[(task["role"], frame)]
            print(f"  frame {frame} {mapped['video_id']} source {mapped['source_frame']}: {'; '.join(reasons[:2])}")
        if args.person == "a" and len(blockers) > 5:
            print(f"  … {len(blockers) - 5} more")
    if open_frames:
        return 1
    if args.person == "b":
        from compare_development_subset import main as compare_main
        return compare_main([])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
