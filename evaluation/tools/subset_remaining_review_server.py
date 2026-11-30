#!/usr/bin/env python3
"""Serve the remaining Person A sheets. Does not write to CVAT.

    .venv/bin/python evaluation/tools/subset_remaining_review_server.py
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from subset_remaining_review import (  # noqa: E402
    DECISIONS_PATH,
    REVIEW_DIR,
    approve_group,
    load_document,
    save_document,
    set_decision,
    set_exhaustiveness,
)

PAGE = Path(__file__).with_name("subset_remaining_review_page.html")


class State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.path = DECISIONS_PATH
        stored = json.loads(self.path.read_text()) if self.path.exists() else {"items": []}
        self.document = load_document(self.path, stored.get("items", []))
        self.frames = json.loads((REVIEW_DIR / "frames.json").read_text())

    def save(self) -> None:
        save_document(self.path, self.document)


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                return
            if self.path == "/api/state":
                with state.lock:
                    body = json.dumps({"document": state.document, "frames": state.frames}).encode()
                self._send(200, body, "application/json")
                return
            if self.path.startswith("/media/"):
                target = (REVIEW_DIR / self.path.removeprefix("/media/")).resolve()
                if not str(target).startswith(str(REVIEW_DIR.resolve())) or not target.is_file():
                    self._send(404, b"missing", "text/plain")
                    return
                kind = "image/jpeg" if target.suffix == ".jpg" else "application/octet-stream"
                self._send(200, target.read_bytes(), kind)
                return
            self._send(404, b"missing", "text/plain")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            try:
                with state.lock:
                    if self.path == "/api/decision":
                        set_decision(state.document, payload["item_id"], payload.get("value", ""))
                    elif self.path == "/api/batch":
                        approve_group(state.document, payload.get("item_ids", []), confirm=payload.get("confirm") is True)
                    elif self.path == "/api/exhaustive":
                        set_exhaustiveness(
                            state.document,
                            int(payload["task_id"]),
                            int(payload["subset_frame"]),
                            int(payload["source_frame"]),
                            confirmed=payload.get("confirmed") is True,
                        )
                    else:
                        self._send(404, b"missing", "text/plain")
                        return
                    state.save()
            except (KeyError, ValueError) as exc:
                self._send(400, str(exc).encode(), "text/plain")
                return
            self._send(200, b"{}", "application/json")

    return Handler


def main() -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 8767), make_handler(State()))
    print("http://127.0.0.1:8767", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
