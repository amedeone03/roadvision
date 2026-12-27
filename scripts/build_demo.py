#!/usr/bin/env python3
"""Rebuild the saved results shown by the public demo.

Cuts the demo clip out of the Wikimedia Commons recording, blurs number plates,
runs the default pipeline on it, and writes the files the demo page reads to
demo/results/. See docs/DEMO.md for the download link.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.artifacts import events_document, summarize_metadata  # noqa: E402

REGIONS = ROOT / "demo" / "blur_regions.json"
RESULTS = ROOT / "demo" / "results"
WORK = ROOT / "runs" / "demo"
JOB_ID = "demo"
TABLES = ("observations.csv", "events.csv", "metadata.json")


def blur(frame: np.ndarray, boxes: list, polygons: list) -> np.ndarray:
    """Replace the regions with a 64x36 version of the frame, with soft edges."""

    height, width = frame.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.array(polygon)], 255)
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    weight = cv2.GaussianBlur(cv2.dilate(mask, np.ones((5, 5))), (7, 7), 0)[..., None] / 255
    return (frame * (1 - weight) + coarse * weight).clip(0, 255).astype(np.uint8)


def cut_clip(source: Path, destination: Path) -> None:
    """Write the frames listed in blur_regions.json, blurred, as a 24 fps clip."""

    regions = json.loads(REGIONS.read_text(encoding="utf-8"))
    frames = {int(number): boxes for number, boxes in regions["frames"].items()}
    capture = cv2.VideoCapture(str(source))
    size = f"{int(capture.get(3))}x{int(capture.get(4))}"
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", size]
        + ["-r", "24", "-i", "-", "-c:v", "libx264", "-crf", "14", "-preset", "veryfast"]
        + ["-pix_fmt", "yuv420p", str(destination)],
        stdin=subprocess.PIPE,
    )
    for number in range(1, max(frames) + 1):
        ok, frame = capture.read()
        if not ok:
            raise SystemExit(f"{source} ends before frame {number}")
        if number in frames:
            encoder.stdin.write(blur(frame, frames[number], regions["every_frame"]).tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise SystemExit("ffmpeg could not write the clip")


def write_json(name: str, document: dict) -> None:
    (RESULTS / name).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def write_results(run: Path) -> None:
    """Copy one run and add the three documents the API would have returned."""

    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        shutil.copyfile(run / name, RESULTS / name)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(run / "annotated.mp4"), "-c:v", "libx264"]
        + ["-preset", "slow", "-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        + ["-an", str(RESULTS / "playback.mp4")],
        check=True,
    )
    metadata = run / "metadata.json"
    finished = datetime.fromtimestamp(metadata.stat().st_mtime, UTC).isoformat()
    summary = summarize_metadata(json.loads(metadata.read_text(encoding="utf-8")))
    write_json("summary.json", {**summary, "job_id": JOB_ID, "playback_available": True})
    write_json(
        "events.json",
        events_document(JOB_ID, summary, run / "events.csv", run / "observations.csv"),
    )
    write_json(
        "job.json",
        {
            "job_id": JOB_ID,
            "video_id": JOB_ID,
            "status": "completed",
            "created_at": finished,
            "started_at": None,
            "finished_at": finished,
            "error": None,
            "artifacts": ["annotated.mp4", "playback.mp4", *TABLES],
            "playback_available": True,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the recording from Wikimedia Commons")
    parser.add_argument("--device", default="cpu", help="cpu, mps or cuda (default: cpu)")
    args = parser.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    clip, run = WORK / "wonju-drive.mp4", WORK / "out"
    cut_clip(args.source, clip)
    subprocess.run(
        [sys.executable, "-m", "roadvision", "run", "--input", str(clip.relative_to(ROOT))]
        + ["--output", str(run.relative_to(ROOT)), "--device", args.device]
        + ["--video-codec", "h264"],
        cwd=ROOT,
        check=True,
    )
    write_results(run)
    print(f"Demo results written to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
