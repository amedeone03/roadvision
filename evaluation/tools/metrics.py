"""Detection, tracking, and lane metrics for the independent protocol.

These functions score rows the caller has already decided are evaluable.
They do not decide whether an annotation file is ground truth.

The formulas follow the published definitions, with the limits stated here.
They are not a drop-in replacement for a leaderboard scorer.

Detection counts and AP follow COCO's score-ordered, class-aware, one-to-one
match and the 101-point interpolated precision (Lin et al.; COCO API).
A match requires IoU greater than or equal to the threshold. pycocotools
uses a strict greater-than, so an overlap of exactly 0.50 is counted here
and dropped there. There is no small/medium/large split and no cap of 100
detections per image. A class with no ground-truth boxes is absent from
mAP rather than scored as zero. Unmatched predictions of that class still
count as false positives at the operating point.

IDF1 follows Ristani et al. 2016: per-frame matches are summed for each
identity pair, then one global assignment maximizes the identity true
positives. Identity switches and fragmentations follow CLEAR MOT: a switch
is a change of matched identity between consecutive matched frames, and a
fragment is a later return after a miss. Matching for those tracking
numbers is Hungarian on IoU, not the score-ordered detection match.

HOTA follows Luiten et al. 2020 at one sequence: DetA is the detection
Jaccard, and AssA averages ``TPA / (TPA + FPA + FNA)`` over true positives,
where false negatives and false positives of those identities are included.
The reported mean uses the 19 thresholds from 0.05 through 0.95. It is not
TrackEval's dataset-level, class-averaged HOTA.

Lane coverage and selective accuracy are defined only by this protocol.
"""

from __future__ import annotations

IOU_50 = 0.50
COCO_IOU = tuple(round(0.50 + 0.05 * step, 2) for step in range(10))
HOTA_IOU = tuple(round(0.05 * step, 2) for step in range(1, 20))
OPERATING_CONFIDENCE = 0.25


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if intersection == 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return 0.0 if union <= 0.0 else intersection / union


def _hungarian_min(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Return a minimum-cost assignment for a square matrix.

    This is the Jonker-Volgenant algorithm. Rows and columns are padded
    by the caller when the two sets differ in size.
    """

    size = len(cost)
    infinity = float("inf")
    potential_row = [0.0] * (size + 1)
    potential_col = [0.0] * (size + 1)
    pair_col = [0] * (size + 1)
    way = [0] * (size + 1)
    for row in range(1, size + 1):
        pair_col[0] = row
        column = 0
        minimum = [infinity] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[column] = True
            current_row = pair_col[column]
            delta = infinity
            next_column = 0
            for candidate in range(1, size + 1):
                if used[candidate]:
                    continue
                value = cost[current_row - 1][candidate - 1] - potential_row[current_row] - potential_col[candidate]
                if value < minimum[candidate]:
                    minimum[candidate] = value
                    way[candidate] = column
                if minimum[candidate] < delta:
                    delta = minimum[candidate]
                    next_column = candidate
            for candidate in range(size + 1):
                if used[candidate]:
                    potential_row[pair_col[candidate]] += delta
                    potential_col[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if pair_col[column] == 0:
                break
        while True:
            previous = way[column]
            pair_col[column] = pair_col[previous]
            column = previous
            if column == 0:
                break
    return [(pair_col[column] - 1, column - 1) for column in range(1, size + 1) if pair_col[column] != 0]


def _maximize(weights: dict[tuple[int, int], float]) -> list[tuple[int, int]]:
    rows = sorted({row for row, _column in weights})
    columns = sorted({column for _row, column in weights})
    if not rows or not columns:
        return []
    size = max(len(rows), len(columns))
    peak = max(weights.values()) if weights else 0.0
    cost = [[peak for _ in range(size)] for _ in range(size)]
    for row_index, row in enumerate(rows):
        for column_index, column in enumerate(columns):
            cost[row_index][column_index] = peak - weights.get((row, column), 0.0)
    chosen = []
    for row_index, column_index in _hungarian_min(cost):
        if row_index >= len(rows) or column_index >= len(columns):
            continue
        pair = (rows[row_index], columns[column_index])
        if weights.get(pair, 0.0) > 0.0:
            chosen.append(pair)
    return chosen


def _match_by_score(gt: list[dict], pred: list[dict], iou_threshold: float) -> list[tuple[int, int]]:
    """COCO-style match: highest score first, then the best remaining ground-truth box."""

    order = sorted(range(len(pred)), key=lambda index: (-pred[index].get("score", 0.0), index))
    used_gt: set[int] = set()
    matches = []
    for pred_index in order:
        best_gt = None
        best_overlap = iou_threshold
        for gt_index, gt_box in enumerate(gt):
            if gt_index in used_gt or gt_box["class_name"] != pred[pred_index]["class_name"]:
                continue
            overlap = box_iou(gt_box["box"], pred[pred_index]["box"])
            if overlap >= best_overlap:
                best_overlap = overlap
                best_gt = gt_index
        if best_gt is not None:
            used_gt.add(best_gt)
            matches.append((best_gt, pred_index))
    return matches


def _match_by_iou(gt: list[dict], pred: list[dict], iou_threshold: float) -> list[tuple[int, int]]:
    """One-to-one match that maximizes total IoU. Different classes cannot match."""

    weights = {}
    for gt_index, gt_box in enumerate(gt):
        for pred_index, pred_box in enumerate(pred):
            if gt_box["class_name"] != pred_box["class_name"]:
                continue
            overlap = box_iou(gt_box["box"], pred_box["box"])
            if overlap >= iou_threshold:
                weights[(gt_index, pred_index)] = overlap
    return _maximize(weights)


def _ignored(pred_box: dict, ignore_regions: list[dict], iou_threshold: float) -> bool:
    return any(box_iou(pred_box["box"], region["box"]) >= iou_threshold for region in ignore_regions)


def count_detections(
    ground_truth: list[dict],
    predictions: list[dict],
    *,
    iou_threshold: float = IOU_50,
) -> dict[str, int]:
    """Count class-aware matches. Ignore regions remove unmatched predictions."""

    frames = {item["frame"] for item in ground_truth} | {item["frame"] for item in predictions}
    true_positive = false_positive = false_negative = 0
    for frame in frames:
        gt = [item for item in ground_truth if item["frame"] == frame and item.get("kind", "object") == "object"]
        ignore = [item for item in ground_truth if item["frame"] == frame and item.get("kind") == "ignore_region"]
        pred = [item for item in predictions if item["frame"] == frame]
        matches = _match_by_score(gt, pred, iou_threshold)
        used_pred = {pred_index for _gt_index, pred_index in matches}
        true_positive += len(matches)
        false_negative += len(gt) - len({gt_index for gt_index, _pred_index in matches})
        for index, pred_box in enumerate(pred):
            if index in used_pred:
                continue
            if _ignored(pred_box, ignore, iou_threshold):
                continue
            false_positive += 1
    return {"tp": true_positive, "fp": false_positive, "fn": false_negative}


def precision_recall_f1(counts: dict[str, int]) -> dict[str, float | None]:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = None if tp + fp == 0 else tp / (tp + fp)
    recall = None if tp + fn == 0 else tp / (tp + fn)
    if precision is None or recall is None or precision + recall == 0:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def _interpolated_ap(recalls: list[float], precisions: list[float]) -> float:
    if not recalls:
        return 0.0
    points = sorted(zip(recalls, precisions))
    envelope = []
    best = 0.0
    for recall, precision in reversed(points):
        best = max(best, precision)
        envelope.append((recall, best))
    envelope.reverse()
    total = 0.0
    for step in range(101):
        target = step / 100
        total += max((precision for recall, precision in envelope if recall >= target), default=0.0)
    return total / 101


def average_precision(
    ground_truth: list[dict],
    predictions: list[dict],
    *,
    class_name: str,
    iou_threshold: float = IOU_50,
) -> float:
    """COCO-style 101-point AP for one class. Predictions need a score."""

    gt = [item for item in ground_truth if item.get("kind", "object") == "object" and item["class_name"] == class_name]
    pred = [item for item in predictions if item["class_name"] == class_name]
    if not gt:
        return None
    ordered = sorted(pred, key=lambda item: item.get("score", 0.0), reverse=True)
    matched: set[tuple[int, int]] = set()
    tp_flags = []
    for pred_box in ordered:
        frame_gt = [item for item in gt if item["frame"] == pred_box["frame"]]
        ignore = [
            item for item in ground_truth
            if item["frame"] == pred_box["frame"] and item.get("kind") == "ignore_region"
        ]
        best_index = None
        best_overlap = iou_threshold
        for index, gt_box in enumerate(frame_gt):
            key = (pred_box["frame"], index)
            if key in matched:
                continue
            overlap = box_iou(gt_box["box"], pred_box["box"])
            if overlap >= best_overlap:
                best_overlap = overlap
                best_index = index
        if best_index is None:
            if _ignored(pred_box, ignore, iou_threshold):
                continue
            tp_flags.append(False)
            continue
        matched.add((pred_box["frame"], best_index))
        tp_flags.append(True)
    hits = 0
    recalls = []
    precisions = []
    for index, flag in enumerate(tp_flags, start=1):
        hits += int(flag)
        recalls.append(hits / len(gt))
        precisions.append(hits / index)
    return _interpolated_ap(recalls, precisions)


def mean_average_precision(
    ground_truth: list[dict],
    predictions: list[dict],
    *,
    iou_thresholds: tuple[float, ...] = (IOU_50,),
) -> dict[str, float]:
    classes = sorted({item["class_name"] for item in ground_truth if item.get("kind", "object") == "object"})
    if not classes:
        return {"map": 0.0}
    per_class = {}
    for class_name in classes:
        scores = [
            average_precision(ground_truth, predictions, class_name=class_name, iou_threshold=threshold)
            for threshold in iou_thresholds
        ]
        present = [score for score in scores if score is not None]
        if present:
            per_class[class_name] = sum(present) / len(present)
    present_classes = [name for name in per_class if name != "map"]
    per_class["map"] = 0.0 if not present_classes else sum(per_class[name] for name in present_classes) / len(present_classes)
    return per_class


def _frames(ground_truth: list[dict], predictions: list[dict]) -> list[int]:
    return sorted({item["frame"] for item in ground_truth} | {item["frame"] for item in predictions})


def _matched_identities(ground_truth: list[dict], predictions: list[dict], iou_threshold: float) -> dict[int, list[tuple[str, str]]]:
    by_frame = {}
    for frame in _frames(ground_truth, predictions):
        gt = [item for item in ground_truth if item["frame"] == frame]
        pred = [item for item in predictions if item["frame"] == frame]
        pairs = []
        for gt_index, pred_index in _match_by_iou(gt, pred, iou_threshold):
            pairs.append((str(gt[gt_index]["track_id"]), str(pred[pred_index]["track_id"])))
        by_frame[frame] = pairs
    return by_frame


def _assign_identities(overlap: dict[tuple[str, str], int]) -> dict[str, str]:
    """Global one-to-one identity assignment maximizing overlap frames."""

    weights = {(left, right): float(count) for (left, right), count in overlap.items()}
    return {gt_id: pred_id for gt_id, pred_id in _maximize(weights)}


def tracking_counts(
    ground_truth: list[dict],
    predictions: list[dict],
    *,
    iou_threshold: float = IOU_50,
) -> dict[str, float]:
    """IDF1, identity switches, fragmentations, and HOTA at one IoU threshold.

    HOTA here is ``sqrt(DetA * AssA)`` at this threshold. ``mean_hota``
    averages it from 0.05 through 0.95, which is not the COCO threshold set.
    """

    by_frame = _matched_identities(ground_truth, predictions, iou_threshold)
    overlap: dict[tuple[str, str], int] = {}
    matched_gt_frames: dict[str, dict[int, str]] = {}
    for frame, pairs in by_frame.items():
        for gt_id, pred_id in pairs:
            overlap[(gt_id, pred_id)] = overlap.get((gt_id, pred_id), 0) + 1
            matched_gt_frames.setdefault(gt_id, {})[frame] = pred_id
    assignment = _assign_identities(overlap)
    id_tp = sum(overlap.get((gt_id, pred_id), 0) for gt_id, pred_id in assignment.items())
    gt_total = len(ground_truth)
    pred_total = len(predictions)
    id_fn = gt_total - id_tp
    id_fp = pred_total - id_tp
    denominator = 2 * id_tp + id_fp + id_fn
    idf1 = 0.0 if denominator == 0 else (2 * id_tp) / denominator
    switches = 0
    fragments = 0
    gt_frames: dict[str, list[int]] = {}
    for item in ground_truth:
        gt_frames.setdefault(str(item["track_id"]), []).append(item["frame"])
    for gt_id, frames in gt_frames.items():
        previous_id = None
        seen_match = False
        in_gap = False
        for frame in sorted(frames):
            match_id = matched_gt_frames.get(gt_id, {}).get(frame)
            if match_id is None:
                if seen_match:
                    in_gap = True
                previous_id = None
                continue
            if previous_id is not None and match_id != previous_id:
                switches += 1
            if in_gap:
                fragments += 1
                in_gap = False
            seen_match = True
            previous_id = match_id
    true_positive = sum(len(pairs) for pairs in by_frame.values())
    false_negative = gt_total - true_positive
    false_positive = pred_total - true_positive
    det_denominator = true_positive + false_positive + false_negative
    det_a = 0.0 if det_denominator == 0 else true_positive / det_denominator
    gt_count: dict[str, int] = {}
    pred_count: dict[str, int] = {}
    for item in ground_truth:
        gt_count[str(item["track_id"])] = gt_count.get(str(item["track_id"]), 0) + 1
    for item in predictions:
        pred_count[str(item["track_id"])] = pred_count.get(str(item["track_id"]), 0) + 1
    associations = []
    for pairs in by_frame.values():
        for gt_id, pred_id in pairs:
            same = overlap.get((gt_id, pred_id), 0)
            false_negatives = gt_count[gt_id] - same
            false_positives = pred_count[pred_id] - same
            associations.append(same / (same + false_negatives + false_positives))
    if not associations and false_positive == 0 and false_negative == 0:
        ass_a = 1.0
    elif not associations:
        ass_a = 0.0
    else:
        ass_a = sum(associations) / len(associations)
    hota = (det_a * ass_a) ** 0.5
    detection = {"tp": true_positive, "fp": false_positive, "fn": false_negative}
    return {
        "idf1": idf1,
        "identity_switches": switches,
        "fragmentations": fragments,
        "hota": hota,
        "det_a": det_a,
        "ass_a": ass_a,
        **detection,
    }


def mean_hota(ground_truth: list[dict], predictions: list[dict]) -> float:
    """Mean HOTA over IoU 0.05, 0.10, ..., 0.95. This is not the COCO IoU set."""

    scores = [tracking_counts(ground_truth, predictions, iou_threshold=threshold)["hota"] for threshold in HOTA_IOU]
    return sum(scores) / len(scores)


def lane_association(pairs: list[tuple[str, str]]) -> dict[str, float | dict]:
    """Score matched boxes. Predictions use UNKNOWN; annotators use UNDETERMINABLE.

    The UNDETERMINABLE ground-truth row is reported and is not an error.
    Strict accuracy treats UNKNOWN as wrong. Selective accuracy uses only
    definite predictions.
    """

    definite_gt = [(gt, pred) for gt, pred in pairs if gt in {"IN_LANE", "OUT_LANE"}]
    definite_pred = [(gt, pred) for gt, pred in definite_gt if pred in {"IN_LANE", "OUT_LANE"}]
    strict_hits = sum(gt == pred for gt, pred in definite_gt)
    selective_hits = sum(gt == pred for gt, pred in definite_pred)
    matrix = {
        gt: {pred: 0 for pred in ("IN_LANE", "OUT_LANE", "UNKNOWN")}
        for gt in ("IN_LANE", "OUT_LANE", "UNDETERMINABLE")
    }
    for gt, pred in pairs:
        column = pred if pred in {"IN_LANE", "OUT_LANE"} else "UNKNOWN"
        if gt in matrix:
            matrix[gt][column] += 1
    return {
        "strict_accuracy": None if not definite_gt else strict_hits / len(definite_gt),
        "definite_coverage": None if not definite_gt else len(definite_pred) / len(definite_gt),
        "selective_accuracy": None if not definite_pred else selective_hits / len(definite_pred),
        "confusion": matrix,
    }
