"""The FFmpeg writer behind the worker's annotated video."""

import json
import shutil
import subprocess
import time
from dataclasses import replace

import cv2
import numpy as np
import pytest

from backend import video_packaging, worker
from roadvision import cli, h264, pipeline
from roadvision.config import ConfigError, RoadVisionConfig, validate_config
from tests.test_pipeline import FakeCapture, _config, _frames, _install_detector

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="FFmpeg is not installed",
)


def _probe(path):
    completed = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_entries",
         "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(completed.stdout)["streams"][0]


def _h264_config(tmp_path, video):
    config = _config(tmp_path, video)
    return replace(config, output=replace(config.output, video_codec="h264"))


@needs_ffmpeg
def test_writer_keeps_every_frame_the_rate_and_the_colors(tmp_path):
    path = tmp_path / "out.mp4"
    # Odd sizes lose their last row and column, as with OpenCV's writer.
    frame = np.zeros((121, 161, 3), np.uint8)
    frame[:] = (30, 60, 200)
    writer = h264.H264Writer(path, 30000 / 1001, (161, 121))
    assert writer.isOpened()
    for _ in range(50):
        writer.write(frame)
    writer.finish()
    writer.release()

    stream = _probe(path)
    assert (stream["codec_name"], stream["pix_fmt"]) == ("h264", "yuv420p")
    assert (stream["width"], stream["height"]) == (160, 120)
    assert stream["r_frame_rate"] == "30000/1001"
    assert stream["nb_read_frames"] == "50"
    ok, decoded = cv2.VideoCapture(str(path)).read()
    assert ok
    assert np.abs(decoded.reshape(-1, 3).mean(axis=0) - (30, 60, 200)).max() < 6


@needs_ffmpeg
def test_failed_encode_is_reported(tmp_path):
    writer = h264.H264Writer(tmp_path / "missing" / "out.mp4", 10.0, (160, 120))
    with pytest.raises(h264.VideoEncodeError):
        for frame in _frames(200):
            writer.write(frame)
        writer.finish()
    writer.release()


def test_missing_ffmpeg_does_not_open(tmp_path, monkeypatch):
    monkeypatch.setenv("ROADVISION_FFMPEG_BIN", str(tmp_path / "no-ffmpeg"))
    writer = h264.H264Writer(tmp_path / "out.mp4", 10.0, (160, 120))
    assert writer.isOpened() is False
    writer.release()


@needs_ffmpeg
def test_codec_changes_the_video_but_not_the_data(tmp_path, monkeypatch):
    video = tmp_path / "in.mp4"
    video.write_bytes(b"placeholder")
    monkeypatch.setattr(
        pipeline.cv2, "VideoCapture", lambda _path: FakeCapture(_frames(6))
    )
    _install_detector(monkeypatch, {})
    mp4v = pipeline.run_video(_config(tmp_path, video, folder="mp4v"))
    config = _h264_config(tmp_path, video)
    result = pipeline.run_video(config)

    assert result.observations_csv.read_bytes() == mp4v.observations_csv.read_bytes()
    assert result.events_csv.read_bytes() == mp4v.events_csv.read_bytes()
    stream = _probe(result.annotated_video)
    assert (stream["codec_name"], stream["nb_read_frames"]) == ("h264", "6")
    metadata = json.loads(result.metadata_json.read_text())
    assert metadata["configuration"]["output"]["video_codec"] == "h264"


@needs_ffmpeg
def test_failed_run_does_not_leave_ffmpeg_running(tmp_path, monkeypatch):
    video = tmp_path / "in.mp4"
    video.write_bytes(b"placeholder")
    started = []
    real_popen = subprocess.Popen

    def recording_popen(*args, **kwargs):
        started.append(real_popen(*args, **kwargs))
        return started[-1]

    class Boom:
        def __init__(self, config):
            pass

        def track(self, frame):
            raise RuntimeError("detector failed")

    monkeypatch.setattr(pipeline.cv2, "VideoCapture", lambda _path: FakeCapture(_frames(2)))
    monkeypatch.setattr(h264.subprocess, "Popen", recording_popen)
    monkeypatch.setattr(pipeline, "YoloByteTrack", Boom)
    with pytest.raises(RuntimeError, match="detector failed"):
        pipeline.run_video(_h264_config(tmp_path, video))

    assert len(started) == 1
    deadline = time.monotonic() + 5
    while started[0].poll() is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert started[0].returncode is not None


def test_unknown_codec_is_rejected():
    config = RoadVisionConfig()
    with pytest.raises(ConfigError, match="video_codec"):
        validate_config(replace(config, output=replace(config.output, video_codec="vp9")))


def test_encode_failure_is_an_ordinary_cli_error(monkeypatch, capsys):
    def fail(config):
        assert config.output.video_codec == "h264"
        raise h264.VideoEncodeError("FFmpeg exited with code 1")

    monkeypatch.setattr(cli, "run_video", fail)
    assert cli.main(["run", "--video-codec", "h264"]) == 1
    assert "error: FFmpeg exited with code 1" in capsys.readouterr().err


@pytest.mark.parametrize("available", [True, False])
def test_worker_asks_for_h264_only_when_ffmpeg_works(tmp_path, monkeypatch, available):
    monkeypatch.setattr(worker, "can_encode_h264", lambda: available)
    command = worker.build_roadvision_command(tmp_path / "in.mp4", tmp_path / "out")
    assert ("--video-codec" in command) is available


@pytest.mark.parametrize(("detector", "model", "size"), [
    ("small-960", "yolo11s.pt", "960"), ("nano-640", "yolo11n.pt", "640"),
])
def test_worker_passes_the_selected_detector(tmp_path, monkeypatch, detector, model, size):
    monkeypatch.setattr(worker.settings, "DETECTOR", detector)
    command = worker.build_roadvision_command(tmp_path / "in.mp4", tmp_path / "out")
    assert command[command.index("--model") + 1] == model
    assert command[command.index("--image-size") + 1] == size


def test_the_default_detector_is_the_pipeline_default():
    detector = RoadVisionConfig().detector
    assert video_packaging.settings.DETECTORS["small-960"] == (detector.model_path, detector.image_size)


@needs_ffmpeg
def test_a_broken_ffmpeg_is_noticed_before_the_analysis(monkeypatch):
    assert video_packaging.can_encode_h264() is True
    # "false" exists and starts, but always fails.
    monkeypatch.setattr(video_packaging.settings, "FFMPEG_BIN", "false")
    assert video_packaging.ffmpeg_available() is True
    assert video_packaging.can_encode_h264() is False


def test_both_encoders_use_the_same_settings(tmp_path):
    command = video_packaging.build_ffmpeg_command(tmp_path / "a.mp4", tmp_path / "b.mp4")
    start = command.index("-c:v")
    assert tuple(command[start:start + len(h264.ENCODER_ARGUMENTS)]) == h264.ENCODER_ARGUMENTS
