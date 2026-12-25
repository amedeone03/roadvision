"""Browser packaging checks. No YOLO inference and no real FFmpeg by default."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend import settings
from backend import video_packaging as packaging
from backend.db import PLAYBACK_ARTIFACT
from backend.video_packaging import PackagingError


@pytest.fixture
def packaging_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "FFMPEG_BIN", "ffmpeg")
    monkeypatch.setattr(settings, "FFPROBE_BIN", "ffprobe")
    monkeypatch.setattr(settings, "PACKAGING_TIMEOUT_SECONDS", 30)
    output = tmp_path / "job"
    output.mkdir()
    annotated = output / "annotated.mp4"
    annotated.write_bytes(b"fake-annotated-bytes")
    return output


def _probe_result(command):
    """These tests start from an mp4v annotated.mp4; anything else is H.264."""

    codec = "mpeg4" if command[-1].endswith("annotated.mp4") else "h264"

    class Result:
        returncode = 0
        stdout = json.dumps({"streams": [{"codec_name": codec, "pix_fmt": "yuv420p"}]})
        stderr = ""

    return Result()


def test_ffmpeg_command_arguments(packaging_env):
    source = packaging_env / "annotated.mp4"
    destination = packaging_env / "playback.mp4"
    command = packaging.build_ffmpeg_command(source, destination)
    assert command[0] == "ffmpeg"
    assert "-y" in command
    assert command[command.index("-c:v") + 1] == "libx264"
    assert command[command.index("-pix_fmt") + 1] == "yuv420p"
    assert command[command.index("-preset") + 1] == "veryfast"
    assert command[command.index("-crf") + 1] == "23"
    assert "+faststart" in command
    assert "-an" in command
    assert command[command.index("-f") + 1] == "mp4"
    assert str(source) in command
    assert str(destination) in command
    assert "shell=True" not in " ".join(command)


def test_successful_conversion_preserves_annotated(packaging_env, monkeypatch):
    annotated = packaging_env / "annotated.mp4"
    original = annotated.read_bytes()
    calls: list[list[str]] = []

    def fake_run(command, capture_output, text, timeout, check):
        calls.append(command)
        if command[0] == "ffmpeg":
            out = Path(command[-1])
            out.write_bytes(b"encoded-h264")
            class Result:
                returncode = 0
                stdout = ""
                stderr = ""
            return Result()
        return _probe_result(command)

    monkeypatch.setattr(packaging.shutil, "which", lambda _: "/usr/bin/tool")
    monkeypatch.setattr(packaging.subprocess, "run", fake_run)

    result = packaging.package_for_browser(packaging_env)
    assert result == packaging_env / PLAYBACK_ARTIFACT
    assert result.is_file()
    assert annotated.read_bytes() == original
    assert any(call[0] == "ffmpeg" for call in calls)
    assert any(call[0] == "ffprobe" for call in calls)


def test_failed_conversion_cleans_up_temporary_files(packaging_env, monkeypatch):
    monkeypatch.setattr(packaging.shutil, "which", lambda _: "/usr/bin/tool")

    def fake_run(command, capture_output, text, timeout, check):
        if command[0] == "ffmpeg":
            Path(command[-1]).write_bytes(b"partial")
            class Result:
                returncode = 1
                stdout = ""
                stderr = "encoder exploded"
            return Result()
        return _probe_result(command)

    monkeypatch.setattr(packaging.subprocess, "run", fake_run)

    with pytest.raises(PackagingError, match="ffmpeg failed"):
        packaging.package_for_browser(packaging_env)

    assert not (packaging_env / PLAYBACK_ARTIFACT).exists()
    assert not (packaging_env / "playback.packaging.mp4").exists()
    assert (packaging_env / "annotated.mp4").is_file()


def test_missing_ffmpeg_raises(packaging_env, monkeypatch):
    monkeypatch.setattr(packaging.shutil, "which", lambda _: None)
    with pytest.raises(PackagingError, match="ffmpeg/ffprobe are not installed"):
        packaging.package_for_browser(packaging_env)


def test_packaging_timeout(packaging_env, monkeypatch):
    monkeypatch.setattr(packaging.shutil, "which", lambda _: "/usr/bin/tool")

    def fake_run(command, capture_output, text, timeout, check):
        raise packaging.subprocess.TimeoutExpired(cmd=command, timeout=timeout)

    monkeypatch.setattr(packaging.subprocess, "run", fake_run)
    with pytest.raises(PackagingError, match="timed out"):
        packaging.package_for_browser(packaging_env)
    assert not (packaging_env / PLAYBACK_ARTIFACT).exists()


def test_h264_validation_rejects_wrong_codec(packaging_env, monkeypatch):
    playback = packaging_env / PLAYBACK_ARTIFACT
    playback.write_bytes(b"bad")

    def fake_run(command, capture_output, text, timeout, check):
        class Result:
            returncode = 0
            stdout = json.dumps({"streams": [{"codec_name": "mpeg4", "pix_fmt": "yuv420p"}]})
            stderr = ""
        return Result()

    monkeypatch.setattr(packaging.subprocess, "run", fake_run)
    assert packaging.is_valid_playback(playback) is False


def test_skips_duplicate_conversion_when_playback_is_valid(packaging_env, monkeypatch):
    playback = packaging_env / PLAYBACK_ARTIFACT
    playback.write_bytes(b"already-good")
    monkeypatch.setattr(packaging, "is_valid_playback", lambda path: path == playback)
    called = {"ffmpeg": False}

    def fake_run(command, capture_output, text, timeout, check):
        called["ffmpeg"] = True
        return _probe_result(command)

    monkeypatch.setattr(packaging.subprocess, "run", fake_run)
    result = packaging.package_for_browser(packaging_env)
    assert result == playback
    assert called["ffmpeg"] is False


def _reject_encoding(command, capture_output, text, timeout, check):
    assert command[0] == "ffprobe", "the video must not be encoded again"

    class Result:
        returncode = 0
        stdout = json.dumps({"streams": [{"codec_name": "h264", "pix_fmt": "yuv420p"}]})
        stderr = ""

    return Result()


@pytest.mark.parametrize("links_work", [True, False])
def test_h264_annotated_video_is_not_encoded_again(packaging_env, monkeypatch, links_work):
    monkeypatch.setattr(packaging.shutil, "which", lambda _: "/usr/bin/tool")
    monkeypatch.setattr(packaging.subprocess, "run", _reject_encoding)
    if not links_work:
        def no_links(source, destination):
            raise OSError("links are not supported")

        monkeypatch.setattr(packaging.os, "link", no_links)
    annotated = packaging_env / "annotated.mp4"
    original = annotated.read_bytes()

    playback = packaging.package_for_browser(packaging_env)
    assert playback.read_bytes() == original
    assert playback.samefile(annotated) is links_work

    # A forced rebuild must not lose either file.
    packaging.package_for_browser(packaging_env, force=True)
    assert playback.read_bytes() == annotated.read_bytes() == original
    assert not (packaging_env / "playback.packaging.mp4").exists()
