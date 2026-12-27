"""Build the Compose images and test them the way a user would.

    python docker/smoke_test.py

Needs Docker with Compose 2.24 or later, and nothing else outside the standard
library. It runs a separate Compose project with throwaway credentials and its own
volumes, so an existing RoadVision stack, its data and .env are left alone. The
volumes are deleted at the end; the images are kept to make the next run faster.

1. Log in, upload a clip, run a job, and play the result through Nginx.
2. Stop the worker container during inference: the job must be marked failed by the
   worker itself, before runuser force-kills it 2 seconds after SIGTERM.
3. Corrupt the model file: the next worker must reject it and download a valid one.
4. Make packaging fail, then retry it: the job must complete without new inference.
"""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "roadvision-smoke"
# Real road footage, so that a working detector must find vehicles in it.
SOURCE_CLIP = ROOT / "demo" / "results" / "playback.mp4"
# Vehicles are close to the camera from here on.
SOURCE_START_SECONDS = 10
SOURCE_FRAMES = 48
SHORT_CLIP = {"seconds": 4, "fps": 10}
# Long enough that inference is still running when the worker is stopped.
LONG_CLIP = {"seconds": 120, "fps": 30}
USERNAME = "smoke"
ANALYSIS_FILES = ("annotated.mp4", "observations.csv", "events.csv", "metadata.json")
# Must match SHUTDOWN_ERROR in backend/worker.py. A worker that was killed first leaves
# the job running, and the next worker reports a different error.
SHUTDOWN_ERROR = "worker stopped before completion"


class SmokeFailure(Exception):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeFailure(message)


def step(message: str) -> None:
    print(f"\n==> {message}", flush=True)


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


class Stack:
    """The Compose project under test."""

    def __init__(self, work_dir: Path, port: int) -> None:
        self.env_file = work_dir / "api.env"
        self.env_file.touch(mode=0o600)
        no_interpolation = work_dir / "empty.env"
        no_interpolation.touch()
        self.command = [
            "docker", "compose",
            "--project-name", PROJECT,
            "--project-directory", str(ROOT),
            # Without this, Compose would read settings from the real .env.
            "--env-file", str(no_interpolation),
            "-f", str(ROOT / "docker-compose.yml"),
            "-f", str(ROOT / "docker" / "compose.smoke.yml"),
        ]  # fmt: skip
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("ROADVISION_")}
        self.env["ROADVISION_SMOKE_ENV_FILE"] = str(self.env_file)
        self.env["ROADVISION_PORT"] = str(port)
        self.env["ROADVISION_TRUSTED_ORIGINS"] = f"http://127.0.0.1:{port}"

    def compose(self, *args: str, check_exit: bool = True) -> None:
        subprocess.run([*self.command, *args], env=self.env, check=check_exit)

    def output(self, *args: str) -> str:
        completed = subprocess.run(
            [*self.command, *args], env=self.env, check=True, stdout=subprocess.PIPE, text=True
        )
        return completed.stdout.strip()

    def in_worker(self, *command: str) -> str:
        return self.output("exec", "-T", "worker", *command)

    def in_new_worker(self, *command: str) -> int:
        """Run a command in a separate worker container; return its exit status."""

        run = ["run", "--rm", "-T", "--no-deps", "--entrypoint", command[0], "worker"]
        return subprocess.run([*self.command, *run, *command[1:]], env=self.env).returncode

    def write_credentials(self, password: str) -> None:
        password_hash = self.output(
            "run", "--rm", "-T", "--no-deps", "--entrypoint", "python", "api",
            "-m", "backend.hash_password", "--password", password,
        )  # fmt: skip
        check(password_hash.startswith("$argon2id$"), "hash_password did not print a hash")
        # Single quotes, as .env.example tells users to write it.
        self.env_file.write_text(
            f"ROADVISION_ADMIN_USERNAME={USERNAME}\n"
            f"ROADVISION_ADMIN_PASSWORD_HASH='{password_hash}'\n"
            f"ROADVISION_SESSION_SECRET={secrets.token_urlsafe(48)}\n",
            encoding="utf-8",
        )

    def start_worker(self, *, ffmpeg: str) -> None:
        self.env["ROADVISION_SMOKE_FFMPEG_BIN"] = ffmpeg
        self.compose("up", "--detach", "--no-build", "--no-deps", "worker")

    def make_clip(self, destination: Path, *, seconds: int, fps: int) -> None:
        """Loop the source footage, using the FFmpeg inside the worker image."""

        remote = f"/tmp/{destination.name}"
        self.compose("cp", str(SOURCE_CLIP), "worker:/tmp/source.mp4")
        self.in_worker(
            "ffmpeg", "-v", "error", "-y", "-ss", str(SOURCE_START_SECONDS), "-i", "/tmp/source.mp4",
            "-vf", f"scale=640:-2,loop=loop=-1:size={SOURCE_FRAMES},fps={fps}",
            "-t", str(seconds),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
            remote,
        )  # fmt: skip
        self.compose("cp", f"worker:{remote}", str(destination))

    def inference_running(self, job_id: str) -> bool:
        """True once the detector is loaded: the pipeline opens this file after that."""

        script = "import pathlib, sys; print(pathlib.Path(sys.argv[1]).exists())"
        path = f"/data/jobs/{job_id}/observations.csv"
        return self.in_worker("python", "-c", script, path) == "True"

    def analysis_state(self, job_id: str) -> list:
        """Size and modification time of each analysis file."""

        script = (
            "import json, os, sys; "
            "stats = [os.stat(path) for path in sys.argv[1:]]; "
            "print(json.dumps([[s.st_size, s.st_mtime_ns] for s in stats]))"
        )
        paths = [f"/data/jobs/{job_id}/{name}" for name in ANALYSIS_FILES]
        return json.loads(self.in_worker("python", "-c", script, *paths))


class Client:
    """Calls the API through Nginx, like the browser does."""

    def __init__(self, port: int) -> None:
        self.origin = f"http://127.0.0.1:{port}"
        self.csrf = ""
        jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor(jar)
        )

    def request(self, method: str, path: str, *, body: bytes | None = None, headers=None):
        """Return (status, headers, body). HTTP errors are returned, not raised."""

        request = urllib.request.Request(
            self.origin + path,
            data=body,
            method=method,
            headers={"Origin": self.origin, "X-CSRF-Token": self.csrf, **(headers or {})},
        )
        try:
            with self.opener.open(request, timeout=60) as response:
                return response.status, response.headers, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers, error.read()

    def json(self, method: str, path: str, payload=None, *, expect: int = 200) -> dict:
        body = None if payload is None else json.dumps(payload).encode()
        status, _headers, data = self.request(
            method, path, body=body, headers={"Content-Type": "application/json"}
        )
        check(status == expect, f"{method} {path} returned {status}, not {expect}: {data[:300]!r}")
        return json.loads(data)

    def login(self, password: str) -> None:
        self.csrf = self.json("GET", "/api/auth/csrf")["csrf_token"]
        credentials = {"username": USERNAME, "password": password}
        self.csrf = self.json("POST", "/api/auth/login", credentials)["csrf_token"]

    def upload(self, clip: Path) -> str:
        boundary = uuid.uuid4().hex
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{clip.name}"\r\n'
            "Content-Type: video/mp4\r\n\r\n"
        ).encode() + clip.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        status, _headers, data = self.request(
            "POST",
            "/api/videos",
            body=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        check(status == 201, f"upload returned {status}: {data[:300]!r}")
        return json.loads(data)["video_id"]

    def start_job(self, clip: Path) -> str:
        video_id = self.upload(clip)
        return self.json("POST", "/api/jobs", {"video_id": video_id}, expect=202)["job_id"]

    def job(self, job_id: str) -> dict:
        return self.json("GET", f"/api/jobs/{job_id}")

    def wait_until_finished(self, job_id: str, *, timeout: float = 600) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.job(job_id)
            if job["status"] in ("completed", "failed"):
                return job
            time.sleep(1)
        raise SmokeFailure(f"job was still {job['status']} after {timeout:.0f} seconds")


def check_playback(client: Client, job_id: str) -> None:
    path = f"/api/jobs/{job_id}/artifacts/playback.mp4"
    status, headers, video = client.request("GET", path)
    check(status == 200, f"playback returned {status}")
    check(headers["Content-Type"] == "video/mp4", f"playback is {headers['Content-Type']}")
    check(video[4:8] == b"ftyp", "playback is not an MP4 file")

    # Browsers seek with range requests.
    start = len(video) // 2
    end = start + 99
    status, headers, part = client.request("GET", path, headers={"Range": f"bytes={start}-{end}"})
    check(status == 206, f"range request returned {status}, not 206")
    expected = f"bytes {start}-{end}/{len(video)}"
    check(headers["Content-Range"] == expected, f"Content-Range is {headers['Content-Range']}")
    check(part == video[start : end + 1], "range request returned the wrong bytes")


def test_login_to_playback(client: Client, password: str, clip: Path) -> None:
    status, _headers, page = client.request("GET", "/")
    check(status == 200 and b'id="root"' in page, "Nginx does not serve the React app")
    status, _headers, _body = client.request("GET", "/api/jobs")
    check(status == 401, f"job list without a login returned {status}, not 401")

    client.login(password)
    job_id = client.start_job(clip)
    job = client.wait_until_finished(job_id)
    check(job["status"] == "completed", f"job failed: {job['error']}")
    check(job["playback_available"], "completed job has no playback video")

    summary = client.json("GET", f"/api/jobs/{job_id}/summary")
    frames = SHORT_CLIP["seconds"] * SHORT_CLIP["fps"]
    check(summary["frames_processed"] == frames, f"expected {frames} frames: {summary}")
    check(summary["observation_count"] > 0, "the detector found no vehicles")
    check_playback(client, job_id)
    print(f"{frames} frames, {summary['observation_count']} vehicle observations, playback works")


def test_stop_during_inference(client: Client, stack: Stack, clip: Path) -> None:
    job_id = client.start_job(clip)
    deadline = time.monotonic() + 180
    while not stack.inference_running(job_id):
        check(time.monotonic() < deadline, "inference did not start within 180 seconds")
        time.sleep(0.5)
    status = client.job(job_id)["status"]
    check(status == "running", f"job was {status} before the worker was stopped")

    started = time.monotonic()
    stack.compose("stop", "worker")
    elapsed = time.monotonic() - started

    # No worker is running now, so only the stopped one can have written this.
    job = client.job(job_id)
    check(
        job["status"] == "failed" and job["error"] == SHUTDOWN_ERROR,
        f"stopped job is {job['status']} with error {job['error']!r}",
    )
    health = stack.in_new_worker("python", "-m", "backend.worker_health")
    check(health == 1, f"health check returned {health} without a running worker")
    print(f"worker stopped in {elapsed:.1f}s and marked its job as failed")


def test_corrupt_model(stack: Stack) -> None:
    status = stack.in_new_worker("sh", "-c", "echo corrupt > /models/yolo11s.pt")
    check(status == 0, "could not corrupt the model file")
    stack.start_worker(ffmpeg="false")
    deadline = time.monotonic() + 120
    while "RoadVision worker ready" not in stack.output("logs", "--no-color", "worker"):
        check(time.monotonic() < deadline, "the worker did not recover from a corrupt model")
        time.sleep(1)
    stack.in_worker("test", "-f", "/models/yolo11s.pt.rejected")
    print("worker rejected the corrupt model and downloaded a valid one")


def test_packaging_retry(client: Client, stack: Stack, clip: Path) -> None:
    """Expects a worker whose FFmpeg always fails."""

    job_id = client.start_job(clip)
    job = client.wait_until_finished(job_id)
    check(job["status"] == "failed", f"job is {job['status']} although packaging cannot work")
    check("browser packaging failed" in job["error"], f"unexpected error: {job['error']}")
    check(job["results_available"] and job["can_repackage"], f"job cannot be retried: {job}")
    before = stack.analysis_state(job_id)

    stack.start_worker(ffmpeg="ffmpeg")
    client.json("POST", f"/api/jobs/{job_id}/repackage", expect=202)
    job = client.wait_until_finished(job_id)
    check(job["status"] == "completed", f"packaging retry failed: {job['error']}")
    check(stack.analysis_state(job_id) == before, "the retry rewrote the analysis files")
    check_playback(client, job_id)
    print("retry completed the job and left the analysis files unchanged")


def run(stack: Stack, work_dir: Path, port: int) -> None:
    step("Building the images")
    stack.compose("build")

    step("Starting the stack")
    password = secrets.token_urlsafe(24)
    stack.write_credentials(password)
    stack.compose("up", "--detach", "--no-build", "--wait", "--wait-timeout", "300")
    short_clip = work_dir / "short.mp4"
    long_clip = work_dir / "long.mp4"
    stack.make_clip(short_clip, **SHORT_CLIP)
    stack.make_clip(long_clip, **LONG_CLIP)
    client = Client(port)

    step("From login to playback")
    test_login_to_playback(client, password, short_clip)
    step("Stopping the worker during inference")
    test_stop_during_inference(client, stack, long_clip)
    step("Rejecting a corrupt model file")
    test_corrupt_model(stack)
    step("Retrying failed packaging")
    test_packaging_retry(client, stack, short_clip)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and test the RoadVision containers.")
    parser.add_argument("--port", type=int, help="local port for the test stack (default: a free one)")
    port = parser.parse_args().port or free_port()

    with tempfile.TemporaryDirectory(prefix="roadvision-smoke-") as directory:
        work_dir = Path(directory)
        stack = Stack(work_dir, port)
        try:
            run(stack, work_dir, port)
        except (SmokeFailure, subprocess.CalledProcessError, OSError) as error:
            step("Container logs")
            stack.compose("logs", "--no-color", "--tail", "100", check_exit=False)
            print(f"\nFAILED: {error}", file=sys.stderr)
            return 1
        finally:
            step("Removing the test containers and volumes")
            stack.compose("down", "--volumes", "--remove-orphans", check_exit=False)
    print("\nPASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
