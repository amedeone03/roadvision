"""Repeatable speed benchmark for the RoadVision pipeline and worker.

    python scripts/benchmark_pipeline.py clip --source <downloaded video>
    python scripts/benchmark_pipeline.py run --output runs/benchmark/result.json
    python scripts/benchmark_pipeline.py report runs/benchmark/result.json

``run`` repeats every configuration in ``configs/benchmark.yaml`` and saves one
raw JSON file after each run. ``report`` builds the Markdown tables from that
file alone. This measures speed. It says nothing about detection accuracy.

Definitions, in seconds unless stated:

- ``process``: wall clock of the whole analysis process, seen from outside.
- ``steady``: sum of the per-frame clocks after the first frame.
- ``startup``: ``process - steady``. Imports, model loading, the slow first
  frame, and the short finalization at the end.
- ``steady_fps``: frames after the first, divided by ``steady``.
- ``pipeline_fps``: the rate in ``metadata.json``. Its clock starts inside the
  process, so it leaves out part of the startup.
- ``queue``: from inserting the job to the worker claiming it. The worker is
  idle, so this is its polling delay, not time spent behind other jobs.
- ``end_to_end``: from inserting the job to seeing it completed. Upload and
  browser polling are not included.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA_VERSION = "1"
MINIMUM_RUNS = 5
DEFAULT_PLAN = ROOT / "configs" / "benchmark.yaml"
PACKAGES = ("torch", "ultralytics", "onnxruntime", "opencv-python",
            "opencv-python-headless", "numpy")
PLAN_KEYS = {"runs", "cooldown_seconds", "min_idle_percent", "videos", "configurations"}
CONFIGURATION_KEYS = {"name", "kind", "video", "device", "backend", "model", "image_size", "python",
                      "checkout", "commit", "environment"}

# The public clip: 600 frames of rv-seq-06, a CC0 file on Wikimedia Commons.
CLIP_SOURCE_SHA256 = "b4db87354dacb055f84b701048ecf0829678bb95f53197f9a5055ff54d0fe4ff"
CLIP_FIRST_FRAME = 901
CLIP_FRAMES = 600

METRICS = {
    "pipeline": (
        ("process_seconds", "Whole process, s", 2),
        ("startup_seconds", "Startup, s", 2),
        ("steady_fps", "Steady rate, FPS", 2),
        ("pipeline_fps", "Pipeline rate, FPS", 2),
        ("frame_p95_ms", "Frame p95, ms", 1),
    ),
    "job": (
        ("end_to_end_seconds", "Queued to completed, s", 2),
        ("queue_seconds", "Queue, s", 2),
        ("analysis_seconds", "Analysis, s", 2),
        ("packaging_seconds", "Packaging, s", 2),
        ("pipeline_fps", "Pipeline rate, FPS", 2),
    ),
}
# The metric used to compare configurations, and whether higher is faster.
PRIMARY = {"pipeline": ("steady_fps", True), "job": ("end_to_end_seconds", False)}


class BenchmarkError(RuntimeError):
    """The benchmark could not start or one run failed."""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Measure and save the raw JSON.")
    run.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    run.add_argument("--output", type=Path, required=True, help="Raw JSON file to create.")
    run.add_argument("--only", action="append", metavar="NAME", help="Repeatable.")
    run.add_argument("--runs", type=int, help="Overrides the plan.")
    run.add_argument("--label", default="", help="Machine name for the report.")
    run.add_argument("--commit", help="Commit to record where Git is missing.")

    report = commands.add_parser("report", help="Build Markdown from the raw JSON.")
    report.add_argument("result", type=Path)
    report.add_argument("--output", type=Path, help="Default: standard output.")

    clip = commands.add_parser("clip", help="Cut the public clip from its source.")
    clip.add_argument("--source", type=Path, required=True)
    clip.add_argument("--output", type=Path, default=ROOT / "runs/benchmark/public-clip.mp4")

    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return command_run(args)
        if args.command == "clip":
            return command_clip(args)
        text = render_report(json.loads(args.result.read_text(encoding="utf-8")))
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
        return 0
    except (BenchmarkError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


# --- Measuring -------------------------------------------------------------


def command_run(args: argparse.Namespace) -> int:
    plan = load_plan(args.plan, only=args.only)
    runs = args.runs if args.runs is not None else plan["runs"]
    if runs < 1:
        raise BenchmarkError("runs must be at least 1")
    if args.output.exists():
        raise BenchmarkError(f"{args.output} already exists; raw results are never overwritten")
    check_inputs(plan)

    document = {
        "schema_version": SCHEMA_VERSION,
        "label": args.label,
        "started_at": _now(),
        "finished_at": None,
        "planned_runs": runs,
        "cooldown_seconds": plan["cooldown_seconds"],
        "min_idle_percent": plan["min_idle_percent"],
        "code": describe_code(args.commit),
        "machine": describe_machine(),
        "videos": {name: describe_video(video) for name, video in plan["videos"].items()},
        "configurations": [describe_configuration(item) for item in plan["configurations"]],
        "runs": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    first = True
    for repetition in range(1, runs + 1):
        for configuration in plan["configurations"]:
            if not first:
                time.sleep(plan["cooldown_seconds"])
            first = False
            record = {
                "configuration": configuration["name"],
                "repetition": repetition,
                "started_at": _now(),
                "conditions": describe_conditions(),
            }
            video = _path(plan["videos"][configuration["video"]]["path"])
            try:
                with tempfile.TemporaryDirectory(prefix="roadvision-benchmark-") as folder:
                    if configuration["kind"] == "job":
                        # Spread the inserts evenly over the worker's polling period.
                        phase = (repetition - 0.5) / runs
                        measured = measure_job(configuration, video, Path(folder), phase)
                    else:
                        measured = measure_pipeline(configuration, video, Path(folder))
                record.update(status="ok", **measured)
            except (BenchmarkError, OSError, ValueError, KeyError,
                    subprocess.SubprocessError) as exc:
                failed += 1
                record.update(status="failed", error=_scrub(str(exc))[-500:])
            document["runs"].append(record)
            save(args.output, document)
            print(_progress(record, runs), flush=True)
    document["finished_at"] = _now()
    save(args.output, document)
    print(f"Wrote {args.output}")
    return 1 if failed else 0


def load_plan(path: Path, *, only: list[str] | None = None) -> dict:
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or set(plan) != PLAN_KEYS:
        raise BenchmarkError(f"{path} must have exactly these keys: {sorted(PLAN_KEYS)}")
    configurations = plan["configurations"]
    names = [item.get("name") for item in configurations]
    if len(set(names)) != len(names):
        raise BenchmarkError("configuration names must be unique")
    for item in configurations:
        unknown = set(item) - CONFIGURATION_KEYS
        if unknown:
            raise BenchmarkError(f"{item.get('name')}: unknown keys {sorted(unknown)}")
        if item.get("kind") not in METRICS:
            raise BenchmarkError(f"{item.get('name')}: kind must be pipeline or job")
        if item.get("video") not in plan["videos"]:
            raise BenchmarkError(f"{item.get('name')}: unknown video {item.get('video')!r}")
        if not item.get("device"):
            raise BenchmarkError(f"{item.get('name')}: device is required")
        if item["kind"] == "job" and {"backend", "model", "image_size", "python"} & set(item):
            raise BenchmarkError(f"{item['name']}: the worker only supports a device setting")
    if only:
        missing = set(only) - set(names)
        if missing:
            raise BenchmarkError(f"unknown configurations: {sorted(missing)}")
        plan["configurations"] = [item for item in configurations if item["name"] in only]
    used = {item["video"] for item in plan["configurations"]}
    plan["videos"] = {name: value for name, value in plan["videos"].items() if name in used}
    return plan


def check_inputs(plan: dict) -> None:
    """Stop before the first run when a file is missing."""

    needed = [_path(video["path"]) for video in plan["videos"].values()]
    for item in plan["configurations"]:
        needed.append(_model_path(item))
        if item.get("checkout"):
            # The measured code loads its own copy of the default model.
            needed.append(_checkout(item) / _model_path(item).name)
        if item.get("python"):
            needed.append(_path(item["python"]))
    missing = sorted({str(path) for path in needed if not path.is_file()})
    if missing:
        raise BenchmarkError("missing files: " + ", ".join(missing))


def measure_pipeline(configuration: dict, video: Path, folder: Path) -> dict:
    output = folder / "output"
    command = [
        str(_path(configuration["python"])) if configuration.get("python") else sys.executable,
        "-m", "roadvision", "run",
        "--input", str(video),
        "--output", str(output),
        "--device", configuration["device"],
        "--profile",
    ]
    if configuration.get("backend"):
        command += ["--backend", configuration["backend"]]
    if configuration.get("model"):
        command += ["--model", str(_path(configuration["model"]))]
    if configuration.get("image_size"):
        command += ["--image-size", str(configuration["image_size"])]
    started = time.perf_counter()
    completed = subprocess.run(
        command, cwd=_checkout(configuration), capture_output=True, text=True, check=False,
        env={**os.environ, **_environment(configuration)},
    )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise BenchmarkError(completed.stderr.strip()[-400:] or "roadvision failed")
    summary = json.loads((output / "profiling_summary.json").read_text(encoding="utf-8"))
    return {
        "metrics": pipeline_metrics(summary, elapsed),
        "stage_mean_ms": {
            name.removesuffix("_ms"): stage["mean_ms"]
            for name, stage in summary["stages"].items()
        },
        "outputs": describe_outputs(output),
    }


def pipeline_metrics(summary: dict, process_seconds: float) -> dict:
    frames = summary["stages"]["frame_total_ms"]
    if not frames["count"]:
        raise BenchmarkError("the video needs at least two frames")
    steady = frames["total_ms"] / 1000.0
    return {
        "process_seconds": round(process_seconds, 4),
        "startup_seconds": round(process_seconds - steady, 4),
        "steady_seconds": round(steady, 4),
        "steady_fps": round(frames["count"] / steady, 4),
        "pipeline_fps": round(summary["run"]["pipeline_frames_per_second"], 4),
        "frame_median_ms": round(frames["median_ms"], 4),
        "frame_p95_ms": round(frames["p95_ms"], 4),
    }


def measure_job(configuration: dict, video: Path, folder: Path, phase: float) -> dict:
    """Run one job through the real worker loop with its own database and folders."""

    from backend import settings
    from backend.db import connect, get_job, init_db, insert_job
    from backend.uploads import STORED_FILENAME
    from backend.worker import TIMINGS_FILE

    job_id = str(uuid.uuid4())
    upload = folder / "uploads" / job_id
    upload.mkdir(parents=True)
    (upload / STORED_FILENAME).symlink_to(video)
    database = folder / "api" / "jobs.sqlite"
    log_path = folder / "worker-process.log"
    env = {
        **os.environ,
        "ROADVISION_UPLOAD_DIR": str(folder / "uploads"),
        "ROADVISION_API_DATA_DIR": str(folder / "api"),
        "ROADVISION_JOB_OUTPUT_DIR": str(folder / "jobs"),
        "ROADVISION_WORKER_DEVICE": configuration["device"],
        "PYTHONUNBUFFERED": "1",
        **_environment(configuration),
    }
    with log_path.open("w", encoding="utf-8") as log:
        worker = subprocess.Popen(
            [sys.executable, "-m", "backend.worker"],
            cwd=_checkout(configuration), env=env, stdout=log, stderr=subprocess.STDOUT,
        )
    try:
        _wait_until(lambda: "worker ready" in log_path.read_text(), worker, 60.0, 0.01)
        time.sleep(settings.WORKER_POLL_SECONDS * phase)
        with connect(database) as connection:
            init_db(connection)
            started = time.perf_counter()
            queued_at = time.time()
            insert_job(connection, job_id=job_id, video_id=job_id, output_dir=job_id)
            _wait_until(
                lambda: get_job(connection, job_id)["status"] in {"completed", "failed"},
                worker,
                settings.WORKER_JOB_TIMEOUT_SECONDS + settings.PACKAGING_TIMEOUT_SECONDS,
                0.05,
            )
            elapsed = time.perf_counter() - started
            job = get_job(connection, job_id)
        if job["status"] != "completed":
            raise BenchmarkError(f"job failed: {job['error']}")
        output = folder / "jobs" / job_id
        timings = json.loads((output / TIMINGS_FILE).read_text(encoding="utf-8"))
        metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
        return {
            "metrics": {
                "end_to_end_seconds": round(elapsed, 4),
                "queue_seconds": round(timings["claimed_at"] - queued_at, 4),
                "analysis_seconds": round(timings["analysis_seconds"], 4),
                "packaging_seconds": round(timings["packaging_seconds"], 4),
                "pipeline_fps": round(metadata["timing"]["frames_per_second"], 4),
            },
            "outputs": describe_outputs(output),
        }
    finally:
        worker.terminate()
        try:
            worker.wait(timeout=15)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()


def _wait_until(done, worker: subprocess.Popen, timeout: float, interval: float) -> None:
    deadline = time.monotonic() + timeout
    while not done():
        if worker.poll() is not None:
            raise BenchmarkError(f"the worker stopped with code {worker.returncode}")
        if time.monotonic() > deadline:
            raise BenchmarkError("timed out waiting for the worker")
        time.sleep(interval)


def describe_outputs(output: Path) -> dict:
    """Hash the results, so a later speed-up can prove that they did not change."""

    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    return {
        "frames": metadata["video"]["frames_processed"],
        "observations": metadata["counts"]["observations"],
        "episodes": metadata["counts"]["episodes"],
        "observations_sha256": sha256(output / "observations.csv"),
        "events_sha256": sha256(output / "events.csv"),
    }


# --- Provenance ------------------------------------------------------------


def describe_code(commit: str | None) -> dict:
    head = commit or _output(["git", "rev-parse", "HEAD"])
    if not head:
        raise BenchmarkError("cannot read the Git commit; pass --commit")
    status = _output(["git", "status", "--porcelain", "--untracked-files=no"])
    return {"commit": head, "uncommitted_changes": None if status is None else bool(status)}


def describe_checkout(configuration: dict) -> dict:
    """The version that ran, for a configuration that names another checkout."""

    if not configuration.get("checkout"):
        return {}
    folder = _checkout(configuration)
    head = _output(["git", "rev-parse", "HEAD"], folder) or configuration.get("commit")
    if not head:
        raise BenchmarkError(f"{configuration['name']}: cannot read the Git commit; set commit")
    status = _output(["git", "status", "--porcelain", "--untracked-files=no"], folder)
    return {"code": {"commit": head,
                     "uncommitted_changes": None if status is None else bool(status)}}


def describe_configuration(configuration: dict) -> dict:
    from roadvision.config import RoadVisionConfig

    defaults = RoadVisionConfig()
    model = _model_path(configuration)
    tracker = _path(defaults.tracker.config_path)
    python = str(_path(configuration["python"])) if configuration.get("python") else sys.executable
    return {
        **{key: configuration[key] for key in ("name", "kind", "video", "device")},
        "backend": configuration.get("backend", defaults.detector.backend),
        **({"image_size": configuration["image_size"]} if configuration.get("image_size") else {}),
        "confidence": defaults.detector.confidence,
        "classes": list(defaults.detector.classes),
        "model": {"file": model.name, "sha256": sha256(model)},
        "tracker": {"file": tracker.name, "sha256": sha256(tracker)},
        "software": _software(python),
        **describe_checkout(configuration),
        **({"environment": _environment(configuration)}
           if configuration.get("environment") else {}),
    }


def _software(python: str) -> dict:
    code = (
        "import json, platform, sys\n"
        "from importlib import metadata\n"
        "found = {'python': platform.python_version()}\n"
        "for name in sys.argv[1:]:\n"
        "    try: found[name] = metadata.version(name)\n"
        "    except metadata.PackageNotFoundError: pass\n"
        "print(json.dumps(found))"
    )
    return json.loads(_output([python, "-c", code, *PACKAGES]) or "{}")


def describe_video(video: dict) -> dict:
    import cv2

    path = _path(video["path"])
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise BenchmarkError(f"cannot open {path}")
        return {
            "description": video.get("description", ""),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": round(capture.get(cv2.CAP_PROP_FPS), 5),
            "container_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
    finally:
        capture.release()


def describe_machine() -> dict:
    """Hardware and system versions. No host name, user name or path."""

    if sys.platform == "darwin":
        chip = _output(["sysctl", "-n", "machdep.cpu.brand_string"])
        memory = int(_output(["sysctl", "-n", "hw.memsize"]) or 0)
    else:
        try:
            match = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())
        except OSError:
            match = None
        chip = match.group(1) if match else platform.processor()
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    ffmpeg = _output(["ffmpeg", "-version"])
    return {
        "chip": chip,
        "logical_cpus": os.cpu_count(),
        "memory_gib": round(memory / 1024**3, 1),
        "system": platform.platform(),
        "ffmpeg": ffmpeg.split()[2] if ffmpeg else None,
    }


def describe_conditions() -> dict:
    return {
        "idle_cpu_percent": idle_cpu_percent(),
        "power": power_source(),
        "load_1m": round(os.getloadavg()[0], 2),
    }


def idle_cpu_percent() -> float | None:
    """Idle share of all CPUs over about one second."""

    if sys.platform == "darwin":
        text = _output(["top", "-l", "2", "-n", "0", "-s", "1"]) or ""
        found = re.findall(r"([\d.]+)% idle", text)
        return float(found[-1]) if found else None
    try:
        before = _cpu_times()
        time.sleep(1.0)
        after = _cpu_times()
    except (OSError, ValueError):
        return None
    delta = [end - start for start, end in zip(before, after)]
    return round(100.0 * (delta[3] + delta[4]) / max(1, sum(delta)), 1)


def _cpu_times() -> list[int]:
    # user nice system idle iowait irq softirq steal
    return [int(value) for value in Path("/proc/stat").read_text().split("\n")[0].split()[1:9]]


def power_source() -> str | None:
    if sys.platform != "darwin":
        return None
    text = _output(["pmset", "-g", "batt"]) or ""
    match = re.search(r"drawing from '([^']+)'", text)
    return match.group(1) if match else None


# --- Public clip -----------------------------------------------------------


def command_clip(args: argparse.Namespace) -> int:
    found = sha256(args.source)
    if found != CLIP_SOURCE_SHA256:
        raise BenchmarkError(f"the source checksum is {found}, expected {CLIP_SOURCE_SHA256}")
    if args.output.exists():
        raise BenchmarkError(f"{args.output} already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    first = CLIP_FIRST_FRAME - 1
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(args.source),
            "-vf", f"trim=start_frame={first}:end_frame={first + CLIP_FRAMES},"
                   "setpts=PTS-STARTPTS",
            "-an", "-map_metadata", "-1", "-c:v", "libx264", "-preset", "medium",
            "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "1",
            "-fflags", "+bitexact", "-flags:v", "+bitexact", str(args.output),
        ],
        check=True,
    )
    print(f"Wrote {args.output}\nsha256 {sha256(args.output)}")
    return 0


# --- Report ----------------------------------------------------------------


def summarize(document: dict) -> list[dict]:
    """Median and spread per configuration, from successful runs only."""

    rows = []
    for configuration in document["configurations"]:
        runs = [run for run in document["runs"]
                if run["configuration"] == configuration["name"]]
        good = [run for run in runs if run["status"] == "ok"]
        results = {(run["outputs"]["observations_sha256"], run["outputs"]["events_sha256"])
                   for run in good}
        metrics = {}
        if good:
            for name, _, _ in METRICS[configuration["kind"]]:
                metrics[name] = spread([run["metrics"][name] for run in good])
        rows.append({
            "configuration": configuration,
            "runs": len(good),
            "failed": len(runs) - len(good),
            "metrics": metrics,
            "stages": _stage_medians(good),
            "results": results,
            "result_versions": len(results),
        })
    return rows


def spread(values: list[float]) -> dict:
    median = statistics.median(values)
    return {
        "median": median,
        "min": min(values),
        "max": max(values),
        "relative_range": (max(values) - min(values)) / median if median else 0.0,
    }


def _stage_medians(runs: list[dict]) -> dict:
    stages = [run["stage_mean_ms"] for run in runs if "stage_mean_ms" in run]
    return {name: statistics.median(run[name] for run in stages)
            for name in (stages[0] if stages else {})}


def compare(first: dict, second: dict) -> dict | None:
    """How much faster ``second`` is, for the same kind and the same video."""

    left, right = first["configuration"], second["configuration"]
    if (left["kind"], left["video"]) != (right["kind"], right["video"]):
        return None
    if min(first["runs"], second["runs"]) < MINIMUM_RUNS:
        return None
    metric, higher_is_faster = PRIMARY[left["kind"]]
    a, b = first["metrics"][metric], second["metrics"][metric]
    ratio = b["median"] / a["median"] if higher_is_faster else a["median"] / b["median"]
    return {
        "metric": metric,
        "ratio": ratio,
        "ranges_overlap": a["min"] <= b["max"] and b["min"] <= a["max"],
        "same_results": first["results"] == second["results"],
    }


def render_report(document: dict) -> str:
    rows = summarize(document)
    machine, code = document["machine"], document["code"]
    lines = [
        "<!-- Generated by scripts/benchmark_pipeline.py report. Do not edit. -->",
        "",
        f"# Benchmark results{': ' + document['label'] if document['label'] else ''}",
        "",
        "Speed only. These figures say nothing about detection accuracy.",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Measured | {document['started_at']} to {document['finished_at'] or 'unfinished'} |",
        f"| Commit | `{code['commit']}`{_dirty(code)} |",
        f"| Machine | {machine['chip'] or 'Unknown processor'}, {machine['logical_cpus']} CPUs, "
        f"{machine['memory_gib']} GiB |",
        f"| System | {machine['system']}, FFmpeg {machine['ffmpeg']} |",
        f"| Power | {_joined(run['conditions']['power'] for run in document['runs'])} |",
        f"| Pause between runs | {document['cooldown_seconds']} s |",
        "",
    ]
    lines += _warnings(document, rows)
    for kind, title in (("pipeline", "Pipeline"), ("job", "Worker job")):
        chosen = [row for row in rows if row["configuration"]["kind"] == kind]
        if chosen:
            lines += _metric_table(title, kind, chosen)
    staged = [row for row in rows if row["stages"]]
    if staged:
        lines += _stage_table(staged)
    lines += _comparisons(rows)
    lines += _inputs(document)
    return "\n".join(lines) + "\n"


def _warnings(document: dict, rows: list[dict]) -> list[str]:
    notes = []
    if not document["finished_at"]:
        notes.append("The benchmark did not finish.")
    for row in rows:
        name = row["configuration"]["name"]
        if row["failed"]:
            notes.append(f"`{name}`: failed runs left out of the figures: {row['failed']}.")
        if row["runs"] < MINIMUM_RUNS:
            notes.append(f"`{name}`: successful runs: {row['runs']}. "
                         f"At least {MINIMUM_RUNS} are needed to quote a figure.")
        if row["result_versions"] > 1:
            notes.append(f"`{name}`: the runs produced {row['result_versions']} different "
                         "versions of the observations or events.")
    limit = document["min_idle_percent"]
    idle = [run["conditions"]["idle_cpu_percent"] for run in document["runs"]]
    busy = sum(value is not None and value < limit for value in idle)
    if busy:
        notes.append(f"{busy} of {len(idle)} runs started with less than {limit}% idle CPU.")
    if any(value is None for value in idle):
        notes.append("Idle CPU could not be measured for every run.")
    if not notes:
        return []
    return ["**Read this first:**", "", *(f"- {note}" for note in notes), ""]


def _metric_table(title: str, kind: str, rows: list[dict]) -> list[str]:
    columns = METRICS[kind]
    lines = [
        f"## {title}",
        "",
        "Median, with the lowest and highest run in brackets.",
        "",
        "| Configuration | Video | Runs | " + " | ".join(label for _, label, _ in columns) + " |",
        "|---|---|---:|" + "---:|" * len(columns),
    ]
    for row in rows:
        cells = []
        for name, _, digits in columns:
            value = row["metrics"].get(name)
            cells.append("n/a" if value is None else
                         f"{value['median']:.{digits}f} "
                         f"({value['min']:.{digits}f}–{value['max']:.{digits}f})")
        configuration = row["configuration"]
        lines.append(f"| `{configuration['name']}` | {configuration['video']} | {row['runs']} | "
                     + " | ".join(cells) + " |")
    return [*lines, ""]


def _stage_table(rows: list[dict]) -> list[str]:
    names = [name for name in rows[0]["stages"] if name != "frame_total"]
    names.sort(key=lambda name: -rows[0]["stages"][name])
    lines = [
        "## Stages",
        "",
        "Mean milliseconds per frame after the first frame, median over the runs.",
        "",
        "| Stage | " + " | ".join(f"`{row['configuration']['name']}`" for row in rows) + " |",
        "|---|" + "---:|" * len(rows),
    ]
    for name in [*names, "frame_total"]:
        label = "Whole frame" if name == "frame_total" else name.replace("_", " ").capitalize()
        lines.append(f"| {label} | "
                     + " | ".join(f"{row['stages'][name]:.2f}" for row in rows) + " |")
    return [*lines, ""]


def _comparisons(rows: list[dict]) -> list[str]:
    lines = []
    for index, first in enumerate(rows):
        for second in rows[index + 1:]:
            result = compare(first, second)
            if result is None:
                continue
            verdict = ("the ranges overlap, so this is not a clear difference"
                       if result["ranges_overlap"] else "the ranges do not overlap")
            if first["configuration"].get("code") or second["configuration"].get("code"):
                verdict += ("; both wrote identical observations and events"
                            if result["same_results"]
                            else "; their observations or events differ")
            lines.append(
                f"- `{second['configuration']['name']}` runs at {result['ratio']:.2f} times the "
                f"speed of `{first['configuration']['name']}` "
                f"({result['metric'].replace('_', ' ')}); {verdict}."
            )
    return ["## Comparison", "", *lines, ""] if lines else []


def _inputs(document: dict) -> list[str]:
    lines = ["## Inputs", "", "| Video | Content | SHA-256 |", "|---|---|---|"]
    for name, video in document["videos"].items():
        lines.append(
            f"| {name} | {video['description']}; {video['width']}×{video['height']}, "
            f"{video['container_frames']} frames, {video['fps']:g} FPS | `{video['sha256']}` |"
        )
    lines += ["", "| Configuration | Backend | Device | Model | Model SHA-256 | Software |",
              "|---|---|---|---|---|---|"]
    for item in document["configurations"]:
        software = ", ".join(f"{name} {value}" for name, value in item["software"].items())
        size = f" at {item['image_size']} px" if item.get("image_size") else ""
        lines.append(f"| `{item['name']}` | {item['backend']} | {item['device']} | "
                     f"{item['model']['file']}{size} | `{item['model']['sha256']}` | {software} |")
    versions = [item for item in document["configurations"]
                if item.get("code") or item.get("environment")]
    if versions:
        lines += ["", "| Configuration | Code | Environment |", "|---|---|---|"]
        for item in versions:
            code = item.get("code") or document["code"]
            environment = ", ".join(f"`{name}={value}`" for name, value
                                    in item.get("environment", {}).items()) or "default"
            lines.append(f"| `{item['name']}` | `{code['commit']}`{_dirty(code)} | {environment} |")
    return lines


def _dirty(code: dict) -> str:
    if code["uncommitted_changes"] is None:
        return " (state of the checkout unknown)"
    return " with uncommitted changes" if code["uncommitted_changes"] else ""


def _joined(values) -> str:
    return ", ".join(sorted({value or "not recorded" for value in values})) or "not recorded"


# --- Helpers ---------------------------------------------------------------


def save(path: Path, document: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _path(value: str) -> Path:
    # Not resolved: resolving a virtual environment's python leaves the environment.
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _model_path(configuration: dict) -> Path:
    from roadvision.config import RoadVisionConfig

    return _path(configuration.get("model") or RoadVisionConfig().detector.model_path)


def _checkout(configuration: dict) -> Path:
    return _path(configuration["checkout"]) if configuration.get("checkout") else ROOT


def _environment(configuration: dict) -> dict[str, str]:
    return {name: str(value) for name, value in (configuration.get("environment") or {}).items()}


def _output(command: list[str], folder: Path = ROOT) -> str | None:
    if shutil.which(command[0]) is None:
        return None
    completed = subprocess.run(command, cwd=folder, capture_output=True, text=True, check=False)
    return completed.stdout.strip() if completed.returncode == 0 else None


def _scrub(text: str) -> str:
    """Keep local paths out of a file that may be published."""

    return text.replace(str(ROOT), "<repo>").replace(str(Path.home()), "<home>")


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _progress(record: dict, runs: int) -> str:
    prefix = f"[{record['repetition']}/{runs}] {record['configuration']}: "
    if record["status"] != "ok":
        return prefix + f"FAILED {record['error']}"
    metrics = record["metrics"]
    idle = record["conditions"]["idle_cpu_percent"]
    return prefix + ", ".join(f"{name} {value}" for name, value in metrics.items()) + f", idle {idle}%"


if __name__ == "__main__":
    raise SystemExit(main())
