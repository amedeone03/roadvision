#!/usr/bin/env python3
"""Check RoadVision's Argoverse-HD scores against TrackEval on the same boxes.

TrackEval is not an application dependency. Run this from an environment
that has ``trackeval==1.3.0``:

    python evaluation/tools/crosscheck_trackeval.py --synthetic
    python evaluation/tools/crosscheck_trackeval.py \\
        --labels LABELS --results runs/argoverse_hd/baseline

TrackEval has no Argoverse-HD reader. Its KITTI reader has the same rules for
ignored regions and small boxes, so the boxes are written in KITTI's format
and TrackEval filters, matches, and scores them itself. Labels at or below
the height limit are written as vans, which KITTI treats as neutral.

Counts must be equal and scores must agree within ``TOLERANCE``, for every
drive and for the pooled total. Fragments are not checked, because the two
definitions differ (see ``metrics.py``).

``--synthetic`` scores random made-up tracks. It tests the arithmetic and
says nothing about RoadVision's accuracy.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from argoverse_hd import GROUPS, SIZE_RULES, combine, load_run, score_drive, summarize  # noqa: E402

TOLERANCE = 1e-9
COUNTS = {
    "tp": ("CLEAR", "CLR_TP"),
    "fp": ("CLEAR", "CLR_FP"),
    "fn": ("CLEAR", "CLR_FN"),
    "identity_switches": ("CLEAR", "IDSW"),
    "id_tp": ("Identity", "IDTP"),
    "ground_truth_boxes": ("Count", "GT_Dets"),
    "predicted_boxes": ("Count", "Dets"),
    "ground_truth_tracks": ("Count", "GT_IDs"),
}
SCORES = {
    "hota": ("HOTA", "HOTA"),
    "det_a": ("HOTA", "DetA"),
    "ass_a": ("HOTA", "AssA"),
    "idf1": ("Identity", "IDF1"),
    "mota": ("CLEAR", "MOTA"),
    "precision": ("CLEAR", "CLR_Pr"),
    "recall": ("CLEAR", "CLR_Re"),
}


def _kitti_line(row: dict, kind: str, track: int, score: float | None = None) -> str:
    sides = " ".join(repr(value) for value in row["box"])
    tail = "" if score is None else f" {score}"
    return f"{row['frame']} {track} {kind} 0 0 -10 {sides} -1 -1 -1 -1000 -1000 -1000 -10{tail}\n"


def write_kitti(folder: Path, drives: dict, frames: dict[str, int], group: str, min_height: float) -> None:
    truth, results = folder / "gt" / "label_02", folder / "trackers" / "roadvision" / "data"
    truth.mkdir(parents=True)
    results.mkdir(parents=True)
    for name, (labels, predictions) in drives.items():
        numbers: dict[str, int] = {}
        lines = []
        for row in labels:
            if row["class_name"] not in GROUPS[group]:
                continue
            if row["ignored"]:
                lines.append(_kitti_line(row, "DontCare", -1))
                continue
            kind = "Car" if row["box"][3] - row["box"][1] > min_height else "Van"
            lines.append(_kitti_line(row, kind, numbers.setdefault(row["track_id"], len(numbers))))
        (truth / f"{name}.txt").write_text("".join(lines))
        (results / f"{name}.txt").write_text("".join(
            _kitti_line(row, "Car", int(row["track_id"]), row["score"])
            for row in predictions if row["class_name"] in GROUPS[group]
        ))
    (folder / "gt" / "evaluate_tracking.seqmap.training").write_text(
        "".join(f"{name} empty 000000 {count:06d}\n" for name, count in sorted(frames.items()))
    )


def trackeval_scores(folder: Path, min_height: float) -> dict:
    import trackeval

    with contextlib.redirect_stdout(io.StringIO()):
        evaluator = trackeval.Evaluator({
            "PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
            "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
            "LOG_ON_ERROR": None,
        })
        dataset = trackeval.datasets.Kitti2DBox({
            "GT_FOLDER": str(folder / "gt"), "TRACKERS_FOLDER": str(folder / "trackers"),
            "OUTPUT_FOLDER": str(folder / "out"), "TRACKERS_TO_EVAL": ["roadvision"],
            "CLASSES_TO_EVAL": ["car"], "PRINT_CONFIG": False,
        })
        dataset.min_height = min_height
        metrics = [
            trackeval.metrics.HOTA(),
            trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
            trackeval.metrics.Identity({"PRINT_CONFIG": False}),
        ]
        output, _messages = evaluator.evaluate([dataset], metrics)
    return output["Kitti2DBox"]["roadvision"]


def check(drives: dict, frames: dict[str, int], group: str, rule: str) -> tuple[int, float, list[str]]:
    """Return the number of values checked, the largest score gap, and failures."""

    min_height = SIZE_RULES[rule]
    ours = {name: score_drive(*rows, group, min_height) for name, rows in drives.items()}
    ours["COMBINED_SEQ"] = combine(list(ours.values()))
    with tempfile.TemporaryDirectory() as folder:
        write_kitti(Path(folder), drives, frames, group, min_height)
        reference = trackeval_scores(Path(folder), min_height)
    checked, largest, failures = 0, 0.0, []
    for name, counts in ours.items():
        scores = summarize(counts)
        for field, (family, key) in {**COUNTS, **SCORES}.items():
            if scores[field] is None:
                continue
            value = reference[name]["car"][family][key]
            value = float(value.mean()) if hasattr(value, "mean") else float(value)
            gap = abs(scores[field] - value)
            checked += 1
            if field in SCORES:
                largest = max(largest, gap)
            if gap > (TOLERANCE if field in SCORES else 0):
                failures.append(f"{rule} {group} {name} {field}: RoadVision {scores[field]}, TrackEval {value}")
    return checked, largest, failures


def synthetic_drives(seed: int) -> tuple[dict, dict[str, int]]:
    """Random objects with noisy, broken, and switched tracks around them."""

    source = random.Random(seed)
    drives, frame_counts = {}, {}
    for index in range(3):
        frames = source.randint(30, 60)
        labels, predictions = [], []
        next_id = 1000

        def predict(frame, name, box, score):
            predictions.append({
                "frame": frame, "track_id": str(next_id), "class_name": name, "box": tuple(box), "score": score,
            })

        for track in range(source.randint(8, 16)):
            name = source.choice(["car", "car", "car", "truck", "bus", "person", "person"])
            x, y = source.uniform(0, 500), source.uniform(100, 200)
            width, height = source.uniform(20, 160), source.uniform(18, 120)
            start = source.randint(0, frames // 2)
            for frame in range(start, source.randint(start + 1, frames)):
                x += source.uniform(-6, 6)
                size = height + source.uniform(-4, 4)
                box = (x, y, x + width, y + size)
                labels.append({
                    "frame": frame, "track_id": f"t{track}", "class_name": name, "box": box,
                    "ignored": source.random() < 0.04,
                })
                if source.random() < 0.06:
                    next_id += 1
                if source.random() < 0.85:
                    guess = source.choice(["car", "truck"]) if source.random() < 0.1 else name
                    noise = [source.gauss(0, 0.09 * side) for side in (width, size, width, size)]
                    predict(frame, guess, [side + jitter for side, jitter in zip(box, noise)], 0.5)
            next_id += 1
        for frame in range(frames):
            labels.append({
                "frame": frame, "track_id": "crowd", "class_name": "person",
                "box": (520.0, 100.0, 700.0, 220.0), "ignored": True,
            })
            for _ in range(source.randint(0, 2)):
                next_id += 1
                x, y, size = source.uniform(0, 650), source.uniform(100, 200), source.uniform(15, 60)
                predict(frame, source.choice(["car", "person"]), (x, y, x + size, y + size), 0.3)
        name = f"{index:04d}"
        drives[name] = (labels, predictions)
        frame_counts[name] = frames
    return drives, frame_counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare RoadVision's tracking scores with TrackEval.")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--synthetic", action="store_true", help="use random made-up tracks")
    parser.add_argument("--rounds", type=int, default=20, help="synthetic datasets to try")
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    arguments = parser.parse_args()
    if arguments.synthetic == bool(arguments.labels or arguments.results):
        parser.error("use either --synthetic or both --labels and --results")
    if not arguments.synthetic and not (arguments.labels and arguments.results):
        parser.error("--labels and --results go together")
    if arguments.synthetic:
        inputs = (synthetic_drives(seed) for seed in range(arguments.rounds))
    else:
        run, drives = load_run(arguments.labels, arguments.results)
        inputs = [(drives, run["drives"])]
    outcomes = [
        check(drives, frames, group, rule)
        for drives, frames in inputs for group in arguments.groups for rule in SIZE_RULES
    ]
    failures = [line for _checked, _largest, lines in outcomes for line in lines]
    checked = sum(item[0] for item in outcomes)
    print(f"values checked: {checked}")
    print(f"largest score difference: {max(item[1] for item in outcomes):.2e}")
    print(f"disagreements: {len(failures)}")
    for line in failures[:20]:
        print(line)
    return 1 if failures or not checked else 0


if __name__ == "__main__":
    raise SystemExit(main())
