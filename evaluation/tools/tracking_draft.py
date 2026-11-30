"""Draft tracks and structural checks. A draft is not ground truth."""

from __future__ import annotations


def link_tracks(detections: list[dict], *, iou_threshold: float = 0.50) -> list[dict]:
    """Give persistent ids by greedy overlap with the previous frame.

    ``detections`` need frame, box, and class_name. The result copies each
    detection and adds track_id, interpolated=False, and label_origin.
    """

    from metrics import box_iou

    ordered = sorted(detections, key=lambda item: (item["frame"], item["class_name"]))
    active: dict[int, dict] = {}
    next_id = 1
    linked = []
    current_frame = None
    fresh = {}
    for item in ordered:
        if item["frame"] != current_frame:
            active = fresh
            fresh = {}
            current_frame = item["frame"]
        best_id = None
        best_overlap = iou_threshold
        for track_id, previous in active.items():
            if previous["class_name"] != item["class_name"] or track_id in fresh:
                continue
            overlap = box_iou(previous["box"], item["box"])
            if overlap >= best_overlap:
                best_overlap = overlap
                best_id = track_id
        track_id = next_id if best_id is None else best_id
        if best_id is None:
            next_id += 1
        copy = dict(item)
        copy["track_id"] = track_id
        copy["interpolated"] = False
        copy["label_origin"] = "model_assisted_pending"
        fresh[track_id] = copy
        linked.append(copy)
    return linked


def track_structure_issues(rows: list[dict]) -> list[str]:
    """Report missing ids, duplicate boxes in one frame, and broken outside ranges."""

    issues = []
    seen = set()
    by_track: dict[str, list[dict]] = {}
    for row in rows:
        track_id = row.get("track_id")
        if track_id in (None, ""):
            issues.append(f"frame {row.get('frame')}: missing track id")
            continue
        key = (row.get("frame"), track_id)
        if key in seen:
            issues.append(f"frame {row.get('frame')}: duplicate track {track_id}")
        seen.add(key)
        by_track.setdefault(str(track_id), []).append(row)
    for track_id, track in by_track.items():
        ordered = sorted(track, key=lambda item: item["frame"])
        frames = [item["frame"] for item in ordered]
        if frames != sorted(set(frames)):
            issues.append(f"track {track_id}: duplicate frame in a track")
        for earlier, later in zip(ordered, ordered[1:]):
            if later["frame"] - earlier["frame"] > 1 and not later.get("interpolated"):
                issues.append(
                    f"track {track_id}: gap {earlier['frame']} to {later['frame']} has no interpolation provenance"
                )
        if any(item.get("outside") and item.get("occlusion") not in (None, "", "none") for item in ordered):
            issues.append(f"track {track_id}: outside and occluded at the same time")
    return issues
