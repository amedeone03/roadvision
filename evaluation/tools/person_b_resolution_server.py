#!/usr/bin/env python3
"""Record Person B's adjudication. Does not write CVAT and does not score.

    .venv/bin/python evaluation/tools/person_b_resolution_server.py
"""

from __future__ import annotations

import csv
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from development_subset_audit import load_manifest  # noqa: E402
from person_b_review import (  # noqa: E402
    ADJUDICATED_PATH,
    APPROVALS_PATH,
    OBJECT_FIELDS,
    REPORT_PATH,
    RESOLUTION_PATH,
    approve_agreements,
    empty_resolution,
    finalize_tables,
    load_json,
    save_json,
    set_adjudicator,
    set_resolution,
)

ROOT = Path(__file__).resolve().parents[2]
PAGE = Path(__file__).with_name("person_b_resolution_page.html")
PREPARED = ROOT / "data" / "evaluation" / "prepared"
ACCEPTANCE = ROOT / "evaluation" / "development_subset_person_a_acceptance.json"
HOST = "127.0.0.1"
PORT = 8768


class State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        report = load_json(REPORT_PATH)
        forbidden = ()
        if ACCEPTANCE.exists():
            forbidden = (json.loads(ACCEPTANCE.read_text()).get("annotator_id", ""),)
        document = empty_resolution(report, forbidden_ids=forbidden)
        if RESOLUTION_PATH.exists():
            previous = load_json(RESOLUTION_PATH)
            saved = {item["item_id"]: item for item in previous.get("items", [])}
            for item in document["items"]:
                old = saved.get(item["item_id"])
                if not old or not old.get("decision"):
                    continue
                item["decision"] = old["decision"]
                item["redraw"] = old.get("redraw")
                item["adjudicator_id"] = old.get("adjudicator_id", "")
                item["decision_timestamp"] = old.get("decision_timestamp", "")
            document["adjudicator_id"] = previous.get("adjudicator_id", "")
            document["agreements_approved"] = previous.get("agreements_approved") is True
            document["agreements_approved_at"] = previous.get("agreements_approved_at", "")
        self.document = document
        save_json(RESOLUTION_PATH, self.document)

    def save(self) -> None:
        save_json(RESOLUTION_PATH, self.document)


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
                    body = json.dumps(state.document).encode()
                self._send(200, body, "application/json")
                return
            if self.path.startswith("/media/"):
                target = (ROOT / self.path.removeprefix("/media/")).resolve()
                if not str(target).startswith(str(PREPARED.resolve())) or not target.is_file():
                    self._send(404, b"missing", "text/plain")
                    return
                self._send(200, target.read_bytes(), "image/png")
                return
            self._send(404, b"missing", "text/plain")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            try:
                with state.lock:
                    if self.path == "/api/adjudicator":
                        set_adjudicator(state.document, payload.get("adjudicator_id", ""))
                    elif self.path == "/api/decision":
                        set_resolution(
                            state.document,
                            payload["item_id"],
                            payload.get("decision", ""),
                            payload.get("redraw"),
                        )
                    elif self.path == "/api/agreements":
                        approve_agreements(
                            state.document,
                            confirm=payload.get("confirm") is True,
                            adjudicator_id=payload.get("adjudicator_id", ""),
                        )
                    elif self.path == "/api/finalize":
                        if payload.get("confirm") is not True:
                            raise ValueError("finalizing needs confirm true")
                        objects, approvals = finalize_tables(state.document, load_manifest())
                        _write_csv(ADJUDICATED_PATH, OBJECT_FIELDS, objects)
                        _write_csv(APPROVALS_PATH, ("video_id", "frame_index", "exhaustive", "approved", "adjudicator_id", "split"), approvals)
                    else:
                        self._send(404, b"missing", "text/plain")
                        return
                    state.save()
                self._send(200, b"{\"ok\":true}", "application/json")
            except (ValueError, KeyError) as exc:
                self._send(400, str(exc).encode(), "text/plain")

    return Handler


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if not REPORT_PATH.exists():
        raise SystemExit(f"missing {REPORT_PATH}. Finish Person B's pass before opening adjudication.")
    state = State()
    server = ThreadingHTTPServer((HOST, PORT), make_handler(state))
    print(f"http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
