"""Review-decision checks. No CVAT server and no model."""

import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "evaluation" / "tools"
sys.path.insert(0, str(TOOLS))

from annotation_review import (  # noqa: E402
    LABEL_ORIGIN,
    REVIEW_DIR,
    UNSET,
    apply_approved,
    approve_frame_proposals,
    attribute_map,
    attributes_complete,
    build_catalog,
    build_plan,
    empty_document,
    fingerprint,
    frame_status,
    frame_view,
    load_document,
    load_frame_map,
    save_document,
    set_attribute,
    set_exhaustiveness,
    set_miss,
    set_miss_attribute,
    verify_applied,
)


def _shape(shape_id=10, frame=5, occlusion=UNSET, occluded=False, source="auto", points=None):
    return {
        "id": shape_id,
        "label_id": 3,
        "type": "rectangle",
        "frame": frame,
        "group": 0,
        "source": source,
        "score": 0.42,
        "occluded": occluded,
        "outside": False,
        "z_order": 0,
        "rotation": 0.0,
        "points": points or [10.0, 20.0, 40.0, 50.0],
        "attributes": [
            {"spec_id": 9, "value": UNSET},
            {"spec_id": 10, "value": occlusion},
            {"spec_id": 11, "value": UNSET},
            {"spec_id": 12, "value": UNSET},
        ],
    }


def _catalog_shape(live, proposal="none"):
    return {
        "shape_id": live["id"],
        "cvat_frame": live["frame"],
        "source_frame": 157,
        "file_name": "rv-seq-05_source_000157.png",
        "class_name": "car",
        "label_id": live["label_id"],
        "model_source": live["source"],
        "proposed": {
            "lane_membership": "OUT_LANE",
            "occlusion": proposal,
            "truncation": "none",
            "difficulty": "difficult",
        },
        "seen": fingerprint(live),
    }


def _catalog(*shapes):
    return {"shapes": [_catalog_shape(shape) for shape in shapes], "misses": []}


def test_approval_sets_occlusion_and_keeps_provenance():
    live = _shape()
    early = _shape(shape_id=1, frame=0)
    catalog = _catalog(live)
    document = empty_document()
    set_attribute(document, catalog, 10, "occlusion", "none", "approved")
    set_attribute(document, catalog, 10, "lane_membership", "", "rejected")
    plan = build_plan(catalog, document, [early, live])
    assert plan["skipped"] == []
    assert len(plan["updates"]) == 1
    update = plan["updates"][0]
    assert update["id"] == 10
    assert update["points"] == live["points"]
    assert update["label_id"] == 3
    assert update["frame"] == 5
    assert update["source"] == "auto"
    assert update["score"] == 0.42
    assert update["occluded"] is False
    assert attribute_map(update)["occlusion"] == "none"
    assert attribute_map(update)["lane_membership"] == UNSET
    assert attribute_map(update)["difficulty"] == UNSET
    assert document["adjudicated"] is False
    assert document["shapes"]["10"]["label_origin"] == LABEL_ORIGIN
    assert document["shapes"]["10"]["adjudicated"] is False


def test_partial_occlusion_turns_the_checkbox_on():
    live = _shape()
    catalog = _catalog(live)
    document = empty_document()
    set_attribute(document, catalog, 10, "occlusion", "partial", "approved")
    plan = build_plan(catalog, document, [live])
    assert plan["updates"][0]["occluded"] is True
    assert plan["field_count"] == 2


def test_stale_cvat_value_is_skipped_and_other_rows_remain():
    current = _shape()
    other = _shape(shape_id=11, points=[12.0, 22.0, 48.0, 70.0])
    catalog = _catalog(current, other)
    document = empty_document()
    set_attribute(document, catalog, 10, "occlusion", "none", "approved")
    set_attribute(document, catalog, 11, "truncation", "edge", "approved")
    drifted = _shape(occlusion="partial")
    plan = build_plan(catalog, document, [drifted, other])
    assert plan["skipped"] == [{"shape_id": 10, "reason": "CVAT changed since the decision"}]
    assert [shape["id"] for shape in plan["updates"]] == [11]
    assert attribute_map(plan["updates"][0])["truncation"] == "edge"
    assert plan["updates"][0]["source"] == "auto"


def test_manual_source_and_early_frames_are_not_written():
    manual = _shape(source="manual")
    catalog = _catalog(manual)
    document = empty_document()
    set_attribute(document, catalog, 10, "difficulty", "difficult", "approved")
    assert build_plan(catalog, document, [manual])["updates"] == []
    early = _shape(frame=2)
    catalog = _catalog(early)
    document = empty_document()
    set_attribute(document, catalog, 10, "difficulty", "normal", "approved")
    plan = build_plan(catalog, document, [early])
    assert plan["updates"] == []
    assert plan["skipped"][0]["reason"] == "frame is outside 5–59"


def test_miss_marked_add_is_held_and_not_created():
    live = _shape()
    catalog = _catalog(live)
    catalog["misses"] = [{
        "miss_id": "5:1.0,2.0,3.0,4.0",
        "cvat_frame": 5,
        "source_frame": 157,
        "file_name": "rv-seq-05_source_000157.png",
        "class_name": "car",
        "points": [1.0, 2.0, 3.0, 4.0],
    }]
    document = empty_document()
    set_miss(document, catalog, "5:1.0,2.0,3.0,4.0", "add")
    plan = build_plan(catalog, document, [live])
    assert plan["updates"] == []
    assert plan["held_additions"][0]["added_to_cvat"] is False
    assert document["misses"]["5:1.0,2.0,3.0,4.0"]["adjudicated"] is False


def test_saved_file_cannot_become_adjudication(tmp_path):
    path = tmp_path / "human_decisions.json"
    document = empty_document()
    document["adjudicated"] = True
    save_document(path, document)
    loaded = load_document(path)
    assert loaded["adjudicated"] is False
    assert loaded["label_origin"] == LABEL_ORIGIN
    csv_text = path.with_suffix(".csv").read_text()
    assert "adjudicated" in csv_text
    assert "True" not in csv_text


def test_verify_rejects_geometry_and_provenance_changes():
    before = {"shapes": [_shape(), _shape(shape_id=1, frame=0)]}
    after = json.loads(json.dumps(before))
    after["shapes"][0]["points"] = [11.0, 20.0, 40.0, 50.0]
    update = json.loads(json.dumps(before["shapes"][0]))
    assert "points" in verify_applied(before, after, [update])[0]
    after = json.loads(json.dumps(before))
    after["shapes"][0]["source"] = "manual"
    assert any("manual" in problem for problem in verify_applied(before, after, [update]))


class _FakeCvat:
    def __init__(self, shapes):
        self.shapes = json.loads(json.dumps(shapes))
        self.patches = []

    def request(self, method, path, payload=None, timeout=120):
        if path.startswith("/api/jobs/"):
            return 200, {"id": 1, "task_id": 1, "stage": "annotation", "state": "in progress"}
        if method == "GET" and path.endswith("/annotations"):
            return 200, {"version": 0, "tags": [], "shapes": json.loads(json.dumps(self.shapes)), "tracks": []}
        if method == "PATCH" and path.endswith("action=update"):
            self.patches.append(payload)
            by_id = {shape["id"]: shape for shape in self.shapes}
            for shape in payload["shapes"]:
                by_id[shape["id"]] = shape
            self.shapes = list(by_id.values())
            return 200, {}
        return 404, None


def test_apply_writes_only_the_approved_field(tmp_path):
    early = _shape(shape_id=1, frame=0)
    target = _shape()
    untouched = _shape(shape_id=12, points=[80.0, 90.0, 120.0, 140.0])
    catalog = _catalog(target)
    document = empty_document()
    set_attribute(document, catalog, 10, "occlusion", "none", "approved")
    client = _FakeCvat([early, target, untouched])
    result = apply_approved(client, catalog, document, tmp_path, "test", expected_shapes=3)
    assert result["problems"] == []
    assert result["updates"] == 1
    assert len(client.patches) == 1
    sent = client.patches[0]["shapes"]
    assert [shape["id"] for shape in sent] == [10]
    assert sent[0]["source"] == "auto"
    assert sent[0]["points"] == target["points"]
    assert attribute_map(sent[0])["occlusion"] == "none"
    assert attribute_map(sent[0])["lane_membership"] == UNSET
    kept = {shape["id"]: shape for shape in client.shapes}
    assert kept[1] == early
    assert kept[12]["attributes"] == untouched["attributes"]
    assert (tmp_path / "task1_annotations_before_review_sync_test.json").is_file()


def _ready_shape(live):
    shape = _catalog_shape(live)
    shape["points"] = list(live["points"])
    shape["current"] = attribute_map(live)
    shape["relative_path"] = "data/evaluation/prepared/rv-seq-05/detection_frames/rv-seq-05_source_000157.png"
    shape["flags"] = []
    shape["proposal_notes"] = {}
    return shape


def test_visiting_a_frame_does_not_approve_anything():
    live = _shape()
    catalog = {"shapes": [_ready_shape(live)], "misses": [], "width": 1164, "height": 874}
    document = empty_document()
    before = json.dumps(document)
    frame_view(catalog, document, 5)
    assert json.dumps(document) == before
    status = frame_status(catalog, document, 5)
    assert status["complete"] is False
    assert status["complete_boxes"] == 0
    assert status["missing_boxes"] == 1
    assert status["exhaustive_scan"] is False


def test_frame_is_not_complete_while_an_addition_is_waiting():
    live = _shape(occlusion="none")
    live["attributes"][0]["value"] = "OUT_LANE"
    live["attributes"][2]["value"] = "none"
    live["attributes"][3]["value"] = "difficult"
    shape = _ready_shape(live)
    miss = {
        "miss_id": "5:1.0,2.0,3.0,4.0",
        "cvat_frame": 5,
        "source_frame": 157,
        "file_name": "rv-seq-05_source_000157.png",
        "class_name": "car",
        "points": [1.0, 2.0, 3.0, 4.0],
    }
    catalog = {"shapes": [shape], "misses": []}
    document = empty_document()
    set_exhaustiveness(document, catalog, 5, True, "2026-11-30T12:00:00Z")
    assert frame_status(catalog, document, 5)["complete"] is True
    catalog["misses"] = [miss]
    assert frame_status(catalog, document, 5)["complete"] is False
    set_miss(document, catalog, miss["miss_id"], "add")
    status = frame_status(catalog, document, 5)
    assert status["complete"] is False
    assert status["adds_awaiting_insertion"] == 1
    assert document["misses"][miss["miss_id"]]["added_to_cvat"] is False
    set_miss_attribute(document, catalog, miss["miss_id"], "occlusion", "none")
    assert attributes_complete(document["misses"][miss["miss_id"]]["attributes"]) is False
    assert build_plan(catalog, document, [live])["updates"] == []
    assert build_plan(catalog, document, [live])["held_additions"][0]["added_to_cvat"] is False


def test_batch_confirmation_does_not_approve_lane_unless_requested():
    live = _shape()
    catalog = {"shapes": [_ready_shape(live)], "misses": []}
    document = empty_document()
    with pytest.raises(ValueError):
        approve_frame_proposals(document, catalog, 5, ["occlusion"], False)
    assert document["shapes"] == {}
    approve_frame_proposals(document, catalog, 5, ["occlusion", "truncation", "difficulty"], True)
    fields = document["shapes"]["10"]["fields"]
    assert fields["occlusion"]["value"] == "none"
    assert "lane_membership" not in fields
    assert document["shapes"]["10"]["label_origin"] == LABEL_ORIGIN
    assert document["adjudicated"] is False


def test_saved_choices_remain_after_opening_another_frame(tmp_path):
    first = _shape()
    second = _shape(shape_id=11, frame=6, points=[12.0, 22.0, 40.0, 60.0])
    catalog = {"shapes": [_ready_shape(first), _ready_shape(second)], "misses": [], "width": 1164, "height": 874}
    document = empty_document()
    set_attribute(document, catalog, 10, "difficulty", "difficult", "approved")
    frame_view(catalog, document, 6)
    assert document["shapes"]["10"]["fields"]["difficulty"]["value"] == "difficult"
    view = frame_view(catalog, document, 5)
    assert view["shapes"][0]["decision"]["difficulty"]["status"] == "approved"
    path = tmp_path / "human_decisions.json"
    save_document(path, document)
    loaded = load_document(path)
    assert loaded["shapes"]["10"]["model_source"] == "auto"
    assert loaded["shapes"]["10"]["fields"]["difficulty"]["value"] == "difficult"
    assert loaded["adjudicated"] is False


def test_confirmed_frame5_cars_keep_their_acceptance(tmp_path):
    document = empty_document()
    document["misses"] = {
        "5:659.4,363.2,678.1,381.0": {
            "miss_id": "5:659.4,363.2,678.1,381.0",
            "cvat_frame": 5,
            "source_frame": 157,
            "file_name": "rv-seq-05_source_000157.png",
            "class_name": "car",
            "points": [659.4, 363.2, 678.1, 381.0],
            "decision": "add",
            "added_to_cvat": False,
            "label_origin": LABEL_ORIGIN,
            "adjudicated": False,
        },
        "5:0.0,398.5,16.8,427.5": {
            "miss_id": "5:0.0,398.5,16.8,427.5",
            "cvat_frame": 5,
            "source_frame": 157,
            "file_name": "rv-seq-05_source_000157.png",
            "class_name": "car",
            "points": [0.0, 398.5, 16.8, 427.5],
            "decision": "add",
            "added_to_cvat": False,
        },
    }
    path = tmp_path / "human_decisions.json"
    path.write_text(json.dumps(document))
    loaded = load_document(path)
    confirmed = loaded["misses"]["5:659.4,363.2,678.1,381.0"]
    held = loaded["misses"]["5:0.0,398.5,16.8,427.5"]
    assert confirmed["decision"] == "add"
    assert confirmed["box_verified"] is True
    assert confirmed["added_to_cvat"] is False
    assert confirmed["attributes"]["lane_membership"] == "UNDETERMINABLE"
    assert attributes_complete(confirmed["attributes"]) is True
    assert held["decision"] == "add"
    assert held["box_verified"] is False
    assert loaded["label_origin"] == LABEL_ORIGIN


def test_exhaustiveness_is_explicit_and_not_adjudication():
    live = _shape(occlusion="none")
    live["attributes"][0]["value"] = "IN_LANE"
    live["attributes"][2]["value"] = "none"
    live["attributes"][3]["value"] = "normal"
    catalog = {"shapes": [_ready_shape(live)], "misses": []}
    document = empty_document()
    assert frame_status(catalog, document, 5)["exhaustive_scan"] is False
    set_exhaustiveness(document, catalog, 5, True, "2026-11-30T12:54:00Z")
    record = document["exhaustiveness"]["5"]
    assert record["source_frame"] == 157
    assert record["confirmation_timestamp"] == "2026-11-30T12:54:00Z"
    assert record["review_status"] == "annotator_review"
    assert record["adjudicated"] is False
    assert frame_status(catalog, document, 5)["complete"] is True


def test_page_exposes_the_review_controls():
    page = (TOOLS / "annotation_review_page.html").read_text()
    for text in (
        "Reject proposal", "Add as eligible", "Needs further review", "Not reviewed",
        "IN_LANE", "OUT_LANE", "UNDETERMINABLE",
        "I have visually inspected this entire frame for all eligible objects.",
    ):
        assert text in page
    assert "does not update CVAT" in page
    assert "does not insert it into CVAT" in page


def _load_server():
    spec = importlib.util.spec_from_file_location("annotation_review_server", TOOLS / "annotation_review_server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_review_server_saves_a_decision_without_cvat(tmp_path):
    server_module = _load_server()
    image = tmp_path / "frame.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    live = _shape()
    shape = _catalog_shape(live)
    shape["relative_path"] = str(image)
    shape["points"] = live["points"]
    shape["current"] = attribute_map(live)
    shape["flags"] = ["missing:lane_membership"]
    shape["proposal_notes"] = {"occlusion": "clear outline"}
    catalog = {"width": 1164, "height": 874, "shapes": [shape], "misses": []}
    state = server_module.ReviewState(catalog, tmp_path / "human_decisions.json", "test")
    state.image_root = tmp_path.resolve()
    httpd = server_module.serve(state, "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    port = httpd.server_address[1]
    try:
        import urllib.request

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/summary") as response:
            summary = json.loads(response.read())
        assert summary["frames"][0]["cvat_frame"] == 5
        assert summary["adjudicated"] is False
        body = json.dumps({
            "shape_id": 10,
            "attribute": "lane_membership",
            "value": "UNDETERMINABLE",
            "status": "approved",
        }).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/decision",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            assert json.loads(response.read())["adjudicated"] is False
        saved = json.loads((tmp_path / "human_decisions.json").read_text())
        field = saved["shapes"]["10"]["fields"]["lane_membership"]
        assert field["status"] == "approved"
        assert field["value"] == "UNDETERMINABLE"
        assert saved["shapes"]["10"]["model_source"] == "auto"
        assert saved["adjudicated"] is False
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/image?frame=5") as response:
            assert response.read().startswith(b"\x89PNG")
    finally:
        httpd.shutdown()
        thread.join(timeout=2)


@pytest.mark.skipif(not (REVIEW_DIR / "metadata_batch.csv").exists(), reason="local review files are gitignored")
def test_local_queue_covers_frames_5_to_59():
    backups = sorted((REVIEW_DIR.parent / "backups").glob("task1_annotations_after_metadata359_*.json"))
    catalog = build_catalog(json.loads(backups[-1].read_text()), REVIEW_DIR, load_frame_map())
    assert catalog["shape_count"] == 484
    assert len(catalog["shapes"]) == 433
    assert len(catalog["misses"]) == 93
    assert {shape["cvat_frame"] for shape in catalog["shapes"]} == set(range(5, 60))
    assert sum(shape["proposed"]["lane_membership"] == "OUT_LANE" for shape in catalog["shapes"]) == 23
    assert sum(shape["proposed"]["lane_membership"] == "IN_LANE" for shape in catalog["shapes"]) == 0
    assert sum("border" in shape["flags"] for shape in catalog["shapes"]) == 48
    assert sum("possible_occlusion" in shape["flags"] for shape in catalog["shapes"]) == 27
