#!/usr/bin/env python3
"""Local review page for det-rv-seq-05 frames 5–59.

Launch from the repository root:

    .venv/bin/python evaluation/tools/annotation_review_server.py

The page binds to 127.0.0.1 and does not write to CVAT.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from annotation_review import (  # noqa: E402
    FRAME_HI,
    FRAME_LO,
    REVIEW_DIR,
    TASK_NAME,
    approve_frame_proposals,
    build_catalog,
    frame_status,
    frame_view,
    load_document,
    load_frame_map,
    save_document,
    set_attribute,
    set_exhaustiveness,
    set_miss,
    set_miss_attribute,
)

PAGE = Path(__file__).with_name("annotation_review_page.html")
ROOT = Path(__file__).resolve().parents[2]


class ReviewState:
    def __init__(self, catalog: dict, decisions_path: Path, annotation_source: str) -> None:
        self.lock = threading.Lock()
        self.catalog = catalog
        self.decisions_path = decisions_path
        self.document = load_document(decisions_path)
        self.annotation_source = annotation_source
        self.image_root = (ROOT / "data/evaluation/prepared/rv-seq-05/detection_frames").resolve()

    def summary(self) -> dict:
        frames = []
        for frame in range(FRAME_LO, FRAME_HI + 1):
            shapes = [shape for shape in self.catalog["shapes"] if shape["cvat_frame"] == frame]
            misses = [miss for miss in self.catalog["misses"] if miss["cvat_frame"] == frame]
            if not shapes and not misses:
                continue
            frames.append(frame_status(self.catalog, self.document, frame))
        return {
            "task_name": TASK_NAME,
            "annotation_source": self.annotation_source,
            "frames": frames,
            "decisions": sum(len(entry["fields"]) for entry in self.document["shapes"].values()),
            "miss_decisions": len(self.document["misses"]),
            "label_origin": "model_assisted_pending",
            "adjudicated": False,
        }


def make_handler(state: ReviewState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict) -> None:
            self._send(status, (json.dumps(payload) + "\n").encode(), "application/json")

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/summary":
                with state.lock:
                    self._json(200, state.summary())
                return
            if parsed.path.startswith("/api/frame/"):
                frame = int(parsed.path.rsplit("/", 1)[1])
                with state.lock:
                    try:
                        payload = frame_view(state.catalog, state.document, frame)
                    except ValueError as exc:
                        self._json(404, {"error": str(exc)})
                        return
                self._json(200, payload)
                return
            if parsed.path == "/image":
                frame = int(parse_qs(parsed.query).get("frame", ["-1"])[0])
                with state.lock:
                    matches = [shape for shape in state.catalog["shapes"] if shape["cvat_frame"] == frame]
                    if not matches:
                        matches = [miss for miss in state.catalog["misses"] if miss["cvat_frame"] == frame]
                if not matches:
                    self._json(404, {"error": "frame is outside 5–59"})
                    return
                raw = Path(matches[0]["relative_path"])
                image = raw.resolve() if raw.is_absolute() else (ROOT / raw).resolve()
                allowed = state.image_root
                if not image.is_relative_to(allowed) or not image.is_file():
                    self._json(403, {"error": "image path is not a prepared frame"})
                    return
                self._send(200, image.read_bytes(), "image/png")
                return
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            parsed = urlparse(self.path)
            with state.lock:
                try:
                    if parsed.path == "/api/decision":
                        set_attribute(
                            state.document,
                            state.catalog,
                            int(payload["shape_id"]),
                            str(payload["attribute"]),
                            str(payload.get("value") or ""),
                            str(payload["status"]),
                        )
                    elif parsed.path == "/api/miss":
                        kwargs = {}
                        if "box_verified" in payload:
                            kwargs["box_verified"] = bool(payload["box_verified"])
                        if "geometry_needs_correction" in payload:
                            kwargs["geometry_needs_correction"] = bool(payload["geometry_needs_correction"])
                        set_miss(
                            state.document,
                            state.catalog,
                            str(payload["miss_id"]),
                            None if "decision" not in payload else payload.get("decision"),
                            **kwargs,
                        )
                    elif parsed.path == "/api/miss-attribute":
                        set_miss_attribute(
                            state.document,
                            state.catalog,
                            str(payload["miss_id"]),
                            str(payload["attribute"]),
                            str(payload["value"]),
                        )
                    elif parsed.path == "/api/batch":
                        approve_frame_proposals(
                            state.document,
                            state.catalog,
                            int(payload["frame"]),
                            list(payload.get("attributes") or []),
                            payload.get("confirm") is True,
                        )
                    elif parsed.path == "/api/exhaustiveness":
                        from datetime import datetime, timezone
                        if not isinstance(payload.get("confirmed"), bool):
                            raise ValueError("confirmation must be explicit")
                        set_exhaustiveness(
                            state.document,
                            state.catalog,
                            int(payload["frame"]),
                            payload["confirmed"],
                            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if payload["confirmed"] else "",
                        )
                    else:
                        self._json(404, {"error": "not found"})
                        return
                    save_document(state.decisions_path, state.document)
                except (KeyError, ValueError) as exc:
                    self._json(400, {"error": str(exc)})
                    return
            self._json(200, {"saved": True, "adjudicated": False})

    return Handler


def latest_snapshot() -> Path:
    backups = REVIEW_DIR.parent / "backups"
    review = sorted(backups.glob("task1_annotations_after_review_sync_*.json"))
    if review:
        return review[-1]
    matches = sorted(backups.glob("task1_annotations_after_metadata359_*.json"))
    if not matches:
        raise FileNotFoundError("no post-metadata annotation snapshot")
    return matches[-1]


def load_live_annotations() -> dict | None:
    import importlib.util

    helper = Path("/Users/ameboz/cvat/roadvision_import_tasks.py")
    if not helper.is_file():
        return None
    spec = importlib.util.spec_from_file_location("cvat_local", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.load_env(Path("/Users/ameboz/.cvat-local/admin.env"))
    client = module.Cvat(env["CVAT_URL"], env["CVAT_USERNAME"], env["CVAT_PASSWORD"])
    status, task = client.request("GET", "/api/tasks/1", timeout=10)
    if status != 200 or task.get("name") != TASK_NAME:
        return None
    status, annotations = client.request("GET", "/api/tasks/1/annotations", timeout=30)
    if status != 200 or len(annotations.get("shapes", [])) != 484:
        return None
    return annotations


def serve(state: ReviewState, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(state))
    server.daemon_threads = True
    return server


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Serve the det-rv-seq-05 frame review page.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--decisions", type=Path, default=REVIEW_DIR / "human_decisions.json")
    parser.add_argument("--snapshot", action="store_true", help="Use the saved annotation snapshot instead of live CVAT.")
    args = parser.parse_args()
    if args.snapshot:
        annotations = json.loads(latest_snapshot().read_text())
        source = f"snapshot {latest_snapshot().name}"
    else:
        annotations = load_live_annotations()
        if annotations is None:
            annotations = json.loads(latest_snapshot().read_text())
            source = f"snapshot {latest_snapshot().name}"
        else:
            source = "live CVAT task 1"
    catalog = build_catalog(annotations, REVIEW_DIR, load_frame_map())
    state = ReviewState(catalog, args.decisions, source)
    server = serve(state, args.host, args.port)
    print(f"Review page http://{args.host}:{args.port}", flush=True)
    print(f"Annotations: {source}", flush=True)
    print(f"Decisions: {args.decisions}", flush=True)
    print("CVAT is not modified from this page.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
