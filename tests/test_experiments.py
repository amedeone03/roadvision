"""Recorded experiments and the check on the settings in use. No dataset and no model."""

import copy
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "tools"))

import experiments as ex  # noqa: E402
import model_output_check as output  # noqa: E402

RECORDS = ex.read_records()
SMALL, NANO = RECORDS["yolo11s-960"], RECORDS["yolo11n-640"]


def _problems(now, before=None, records=RECORDS, old_records=None, accepted=()):
    lines, problems = ex.find_problems(
        {"default": now}, records, {"default": before} if before else {}, old_records or {}, list(accepted),
    )
    return problems


def _report(drives=24, uncommitted=False):
    score = {key: 1 for key in ex.SCORES} | {"hota": 0.5}
    names = [str(number) for number in range(drives)]
    counts = dict.fromkeys(names, 600)
    if drives == 24:
        counts["0"] = ex.FRAMES - 23 * 600
    return {
        "dataset": "made up",
        "run": {
            "created": "2026-01-01T00:00:00+00:00", "commit": "a" * 40, "uncommitted_changes": uncommitted,
            "labels_sha256": "l", "model_sha256": "m", "tracker_sha256": "t", "tracker": ["a: 1", ""],
            "detector": {"model_path": "some/folder/model.pt", "device": "cpu", "confidence": 0.25,
                         "classes": [0], "backend": "pytorch", "image_size": 960},
            "software": {}, "machine": "x", "drives": counts,
        },
        "scores": {"all": {
            group: {"all_drives": score, "drives": {name: {"hota": 0.5} for name in names}}
            for group in ex.MAIN_GROUPS
        }},
        "found_by_label_height": {},
    }


def test_the_repository_passes_its_own_check(capsys):
    assert ex.check(None) == 0, capsys.readouterr().out


def test_a_record_keeps_the_file_name_and_not_the_folder():
    settings = ex.make_record("x", _report())["settings"]
    assert settings["model"] == "model.pt"
    assert settings["image_size"] == 960


@pytest.mark.parametrize("report", [_report(drives=11), _report(uncommitted=True)])
def test_partial_and_uncommitted_runs_are_refused(report):
    with pytest.raises(ex.ExperimentError):
        ex.make_record("x", report)


@pytest.mark.parametrize("change", [
    {"image_size": 800}, {"confidence": 0.3}, {"classes": [2]}, {"model_sha256": "0" * 64}, {"tracker_sha256": "0"},
])
def test_settings_without_a_record_fail(change):
    assert "no recorded run" in _problems({**SMALL["settings"], **change})[0]


def test_a_drop_fails_and_a_gain_passes():
    assert "lowers vehicle HOTA 0.538 to 0.427" in _problems(NANO["settings"], SMALL["settings"])[0]
    assert _problems(SMALL["settings"], NANO["settings"]) == []


def test_a_drop_passes_only_with_a_reason_for_the_same_pair():
    drop = {"from": "yolo11s-960", "to": "yolo11n-640", "reason": "speed"}
    settings = NANO["settings"], SMALL["settings"]
    assert _problems(*settings, accepted=[drop]) == []
    assert _problems(*settings, accepted=[{**drop, "reason": " "}])
    assert _problems(*settings, accepted=[{**drop, "to": "yolo11s-640"}])


def test_editing_the_old_record_does_not_hide_a_drop():
    edited = copy.deepcopy(RECORDS)
    for group in ex.MAIN_GROUPS:
        edited["yolo11s-960"]["scores"]["all"][group]["hota"] = 0.1
    assert _problems(NANO["settings"], SMALL["settings"], edited, RECORDS)


def test_a_newer_record_of_the_same_settings_is_compared_with_the_old_one():
    repeat = copy.deepcopy(SMALL)
    repeat.update(id="repeat", created="2099-01-01T00:00:00+00:00")
    repeat["scores"]["all"]["person"]["hota"] -= 0.02
    problems = _problems(SMALL["settings"], SMALL["settings"], {**RECORDS, "repeat": repeat}, RECORDS)
    assert "yolo11s-960 to repeat lowers person HOTA" in problems[0]


def test_a_changed_library_version_is_named():
    changes = ex.software_changes(RECORDS, {"default": SMALL["settings"]}, "torch==2.15.0\nultralytics==9.0.0\n")
    assert changes == ["yolo11s-960 was scored with ultralytics 8.4.193, but requirements.txt has 9.0.0"]


def test_published_tables_match_the_records():
    text = (ROOT / "evaluation" / "argoverse_hd.md").read_text(encoding="utf-8")
    section = text.split("### Accuracy")[1].split("Share of labeled vehicles")[0]
    tables = dict(zip(ex.MAIN_GROUPS, section.split("People. 21 of the 24")))
    for group, table in tables.items():
        rows = re.findall(r"^\| `(yolo11\w)` \| (\d+) \| (.+) \|$", table, re.MULTILINE)
        assert len(rows) == 11
        for model, size, cells in rows:
            scores = RECORDS[f"{model}-{size}"]["scores"]["all"][group]
            expected = [f"{scores[key]:.3f}" for key in ("hota", "idf1", "precision", "recall")]
            expected += [f"{scores[key]:,}" for key in ("fp", "identity_switches")]
            assert cells.split(" | ")[:6] == expected, (group, model, size)


def test_model_output_reference_covers_the_detectors_in_use():
    reference = json.loads(output.REFERENCE.read_text(encoding="utf-8"))["detectors"]
    settings = ex.current_settings()
    del settings["default"]
    assert {name: item["settings"] for name, item in reference.items()} == settings


def test_agreement_falls_for_missing_boxes_and_changed_ids():
    boxes = json.loads(output.REFERENCE.read_text(encoding="utf-8"))["detectors"]["small-960"]["boxes"]
    assert output.agreement(boxes, boxes) == pytest.approx(1.0)
    assert output.agreement(boxes, boxes[: len(boxes) * 9 // 10]) < output.MIN_AGREEMENT
    renamed = [{**row, "track_id": f"{row['track_id']}-{row['frame'] // 6}"} for row in boxes]
    assert output.agreement(boxes, renamed) < output.MIN_AGREEMENT


def test_a_model_with_the_wrong_checksum_is_not_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(output, "ROOT", tmp_path)
    (tmp_path / "model.pt").write_bytes(b"other")
    with pytest.raises(ex.ExperimentError, match="checksum"):
        output.model_file("model.pt", "0" * 64)
