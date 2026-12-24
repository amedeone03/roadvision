"""The benchmark plan, its aggregation, and the report. No model is loaded."""

import copy
import json
from pathlib import Path

import pytest
import yaml

from scripts import benchmark_pipeline as benchmark

ROOT = Path(__file__).resolve().parents[1]


def _configuration(name, kind="pipeline", video="clip"):
    return {
        "name": name, "kind": kind, "video": video, "device": "cpu",
        "backend": "pytorch", "confidence": 0.25, "classes": [2],
        "model": {"file": "m.pt", "sha256": "a"},
        "tracker": {"file": "t.yaml", "sha256": "b"},
        "software": {"python": "3.12"},
    }


def _run(name, steady_fps, *, idle=95.0, observations="same"):
    return {
        "configuration": name, "repetition": 1, "started_at": "now", "status": "ok",
        "conditions": {"idle_cpu_percent": idle, "power": "AC Power", "load_1m": 1.0},
        "metrics": {
            "process_seconds": 10.0, "startup_seconds": 2.0, "steady_seconds": 8.0,
            "steady_fps": steady_fps, "pipeline_fps": 20.0,
            "frame_median_ms": 30.0, "frame_p95_ms": 40.0,
        },
        "stage_mean_ms": {"decode": 1.0, "inference_tracking": 9.0, "frame_total": 10.0},
        "outputs": {"frames": 10, "observations": 1, "episodes": 0,
                    "observations_sha256": observations, "events_sha256": "e"},
    }


def _document(speeds):
    return {
        "schema_version": "1", "label": "", "started_at": "a", "finished_at": "b",
        "planned_runs": 5, "cooldown_seconds": 1, "min_idle_percent": 85,
        "code": {"commit": "c0ffee", "uncommitted_changes": False},
        "machine": {"chip": "x", "logical_cpus": 2, "memory_gib": 8.0,
                    "system": "s", "ffmpeg": "9"},
        "videos": {"clip": {"description": "d", "sha256": "v", "bytes": 1, "width": 2,
                            "height": 2, "fps": 24.0, "container_frames": 10}},
        "configurations": [_configuration(name) for name in speeds],
        "runs": [_run(name, value) for name, values in speeds.items() for value in values],
    }


def test_shipped_plan_is_valid():
    plan = benchmark.load_plan(ROOT / "configs" / "benchmark.yaml")
    assert plan["runs"] >= benchmark.MINIMUM_RUNS
    assert {item["kind"] for item in plan["configurations"]} == {"pipeline", "job"}


def test_only_keeps_the_videos_it_needs():
    plan = benchmark.load_plan(ROOT / "configs" / "benchmark.yaml", only=["cpu"])
    assert [item["name"] for item in plan["configurations"]] == ["cpu"]
    assert list(plan["videos"]) == ["public-clip"]
    with pytest.raises(benchmark.BenchmarkError, match="unknown configurations"):
        benchmark.load_plan(ROOT / "configs" / "benchmark.yaml", only=["gpu"])


def test_worker_configuration_rejects_a_setting_it_would_ignore(tmp_path):
    document = yaml.safe_load((ROOT / "configs" / "benchmark.yaml").read_text(encoding="utf-8"))
    job = next(item for item in document["configurations"] if item["kind"] == "job")
    job["backend"] = "onnx-coreml"
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(benchmark.BenchmarkError, match="only supports a device"):
        benchmark.load_plan(plan)


def test_startup_and_steady_rate_are_separated():
    summary = {
        "stages": {"frame_total_ms": {"count": 100, "total_ms": 4000.0,
                                      "median_ms": 39.0, "p95_ms": 50.0}},
        "run": {"pipeline_frames_per_second": 18.0},
    }
    metrics = benchmark.pipeline_metrics(summary, 6.5)
    assert metrics["startup_seconds"] == pytest.approx(2.5)
    assert metrics["steady_fps"] == pytest.approx(25.0)
    assert metrics["pipeline_fps"] == 18.0


def test_summary_uses_the_median_and_keeps_failed_runs_visible():
    document = _document({"a": [10.0, 11.0, 30.0, 12.0, 9.0]})
    document["runs"].append({"configuration": "a", "repetition": 6, "status": "failed",
                             "error": "boom",
                             "conditions": {"idle_cpu_percent": 95.0, "power": None,
                                            "load_1m": 1.0}})
    row = benchmark.summarize(document)[0]
    assert (row["runs"], row["failed"]) == (5, 1)
    assert row["metrics"]["steady_fps"]["median"] == 11.0
    assert (row["metrics"]["steady_fps"]["min"], row["metrics"]["steady_fps"]["max"]) == (9.0, 30.0)
    assert "failed runs left out of the figures: 1" in benchmark.render_report(document)


@pytest.mark.parametrize(("faster", "overlap"), [([20.0] * 5, False), ([9.0, 20.0, 20, 20, 20], True)])
def test_comparison_reports_whether_the_ranges_overlap(faster, overlap):
    first, second = benchmark.summarize(_document({"a": [10.0] * 4 + [11.0], "b": faster}))
    result = benchmark.compare(first, second)
    assert result["ratio"] == pytest.approx(2.0)
    assert result["ranges_overlap"] is overlap


def test_comparing_two_versions_names_them_and_checks_their_results():
    document = _document({"before": [20.0] * 5, "after": [30.0] * 5})
    for item, commit in zip(document["configurations"], ("aaa", "bbb")):
        item["code"] = {"commit": commit, "uncommitted_changes": False}
    document["configurations"][1]["environment"] = {"OMP_NUM_THREADS": "1"}
    text = benchmark.render_report(document)
    assert "both wrote identical observations and events" in text
    assert "| `before` | `aaa` | default |" in text
    assert "| `after` | `bbb` | `OMP_NUM_THREADS=1` |" in text

    document["runs"][-1]["outputs"]["observations_sha256"] = "changed"
    assert "their observations or events differ" in benchmark.render_report(document)


def test_checkout_runs_the_code_and_environment_it_names(tmp_path, monkeypatch):
    seen = {}

    def run(command, *, cwd, env, **kwargs):
        seen.update(cwd=cwd, threads=env["OMP_NUM_THREADS"])
        raise benchmark.BenchmarkError("stop here")

    monkeypatch.setattr(benchmark.subprocess, "run", run)
    configuration = {"name": "old", "kind": "pipeline", "video": "clip", "device": "cpu",
                     "checkout": str(tmp_path), "environment": {"OMP_NUM_THREADS": 1}}
    with pytest.raises(benchmark.BenchmarkError, match="stop here"):
        benchmark.measure_pipeline(configuration, tmp_path / "in.mp4", tmp_path)
    assert seen == {"cwd": tmp_path, "threads": "1"}


def test_checkout_without_git_needs_a_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "_output", lambda command, folder=None: None)
    configuration = {"name": "old", "checkout": str(tmp_path)}
    with pytest.raises(benchmark.BenchmarkError, match="set commit"):
        benchmark.describe_checkout(configuration)
    code = benchmark.describe_checkout({**configuration, "commit": "abc"})["code"]
    assert code == {"commit": "abc", "uncommitted_changes": None}


def test_too_few_runs_are_not_compared():
    first, second = benchmark.summarize(_document({"a": [10.0] * 4, "b": [20.0] * 5}))
    assert benchmark.compare(first, second) is None


def test_different_videos_are_not_compared():
    document = _document({"a": [10.0] * 5, "b": [20.0] * 5})
    document["configurations"][1]["video"] = "other"
    first, second = benchmark.summarize(document)
    assert benchmark.compare(first, second) is None


def test_report_flags_weak_evidence():
    document = _document({"a": [10.0] * 3})
    document["runs"][0]["conditions"]["idle_cpu_percent"] = 40.0
    document["runs"][1]["outputs"]["observations_sha256"] = "different"
    document["finished_at"] = None
    report = benchmark.render_report(document)
    assert "did not finish" in report
    assert "successful runs: 3" in report
    assert "2 different versions" in report
    assert "1 of 3 runs started with less than 85% idle CPU" in report


def test_clean_report_has_no_warnings_and_regenerates_identically(tmp_path):
    document = _document({"a": [10.0] * 5, "b": [20.0] * 5})
    result = tmp_path / "result.json"
    benchmark.save(result, document)
    outputs = []
    for name in ("one.md", "two.md"):
        assert benchmark.main(["report", str(result), "--output", str(tmp_path / name)]) == 0
        outputs.append((tmp_path / name).read_text(encoding="utf-8"))
    assert outputs[0] == outputs[1]
    assert "Read this first" not in outputs[0]
    assert "2.00 times the speed" in outputs[0]


def test_raw_results_are_never_overwritten(tmp_path, capsys):
    result = tmp_path / "result.json"
    result.write_text("{}", encoding="utf-8")
    assert benchmark.main(["run", "--output", str(result)]) == 1
    assert "never overwritten" in capsys.readouterr().err
    assert result.read_text(encoding="utf-8") == "{}"


def test_run_saves_after_every_run_and_records_failures(tmp_path, monkeypatch):
    template = _document({"cpu": [10.0]})
    monkeypatch.setattr(benchmark, "check_inputs", lambda plan: None)
    monkeypatch.setattr(benchmark, "describe_video", lambda video: template["videos"]["clip"])
    monkeypatch.setattr(benchmark, "describe_configuration", lambda item: _configuration("cpu"))
    monkeypatch.setattr(benchmark, "describe_machine", lambda: template["machine"])
    monkeypatch.setattr(benchmark, "describe_conditions",
                        lambda: template["runs"][0]["conditions"])
    monkeypatch.setattr(benchmark.time, "sleep", lambda seconds: None)
    result = tmp_path / "result.json"
    saved = []

    def measure(configuration, video, folder):
        saved.append(len(json.loads(result.read_text())["runs"]) if result.exists() else 0)
        if len(saved) == 2:
            raise benchmark.BenchmarkError(f"{benchmark.ROOT}/secret failed")
        run = copy.deepcopy(template["runs"][0])
        return {key: run[key] for key in ("metrics", "stage_mean_ms", "outputs")}

    monkeypatch.setattr(benchmark, "measure_pipeline", measure)
    code = benchmark.main(["run", "--only", "cpu", "--runs", "3", "--commit", "abc",
                           "--output", str(result)])
    document = json.loads(result.read_text(encoding="utf-8"))
    assert code == 1
    assert saved == [0, 1, 2]
    assert [run["status"] for run in document["runs"]] == ["ok", "failed", "ok"]
    assert document["runs"][1]["error"] == "<repo>/secret failed"
    assert document["finished_at"]


@pytest.mark.parametrize("raw", sorted((ROOT / "docs" / "benchmarks").glob("*.json")),
                         ids=lambda path: path.stem)
def test_published_report_matches_its_raw_data(raw):
    document = json.loads(raw.read_text(encoding="utf-8"))
    published = raw.with_suffix(".md").read_text(encoding="utf-8")
    assert benchmark.render_report(document) == published
    assert all(row["runs"] >= benchmark.MINIMUM_RUNS for row in benchmark.summarize(document))
    assert "/Users/" not in raw.read_text(encoding="utf-8")
