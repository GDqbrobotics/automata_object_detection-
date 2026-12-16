#!/usr/bin/env python3
"""Smoke test for the orchestrator messages (no camera, no broker): python3 test_orchestrator_messages.py"""
import sys
sys.path.insert(0, 'src')

from automata_detection.orchestrator_messages import Capture, parse_capture_event
from automata_detection.tracker import ArtifactTracker

POSE = {"x_1": 100.0, "y_1": -50.0, "z_1": 700.0, "x_2": 110.0, "y_2": -40.0, "z_2": 702.0}


def test_parse_capture_event():
    assert parse_capture_event({"event": "capture"}) == (True, None)
    assert parse_capture_event({"event": "capture", "object_id": "4821937356"}) == (True, "4821937356")
    assert parse_capture_event({"event": "capture", "object_id": "object_004"}) == (True, "004")
    assert parse_capture_event({"event": "capture", "object_id": 7}) == (True, "7")
    for bad in ([1, 2], "capture", {}, {"event": 3}, {"event": "stop"},
                {"event": "capture", "object_id": "../x"}, {"event": "capture", "object_id": True}):
        assert parse_capture_event(bad)[0] is False

    print("OK: capture events are parsed, bad ones are rejected")


def test_general_capture_messages():
    capture = Capture(None, num_cycles=2)
    capture.add_cycle(False, {"20": POSE})
    assert not capture.is_complete()
    capture.add_cycle(False, {"10": POSE})
    assert capture.is_complete()

    messages = capture.result_messages()
    assert messages[0] == {"type": "objects_detected", "objects": ["20", "10"], "count": 2}
    assert messages[1] == {
        "type": "object_points", "object_id": "20",
        "points": [[0.1, -0.05, 0.7], [0.11, -0.04, 0.702]],
    }
    assert len(messages) == 3

    print("OK: general capture sends the list and the points in meters")


def test_single_object_capture():
    capture = Capture("10", num_cycles=1)
    capture.add_cycle(False, {"10": POSE, "20": POSE})
    messages = capture.result_messages()
    assert messages[0]["objects"] == ["10", "20"]
    assert len(messages) == 2 and messages[1]["object_id"] == "10"

    missing = Capture("99", num_cycles=1)
    missing.add_cycle(False, {"10": POSE})
    assert [message["type"] for message in missing.result_messages()] == ["objects_detected"]

    print("OK: single object capture sends the list and only the points of that object")


def test_occlusion_restarts_the_capture():
    capture = Capture(None, num_cycles=2)
    capture.add_cycle(False, {"10": POSE})
    capture.add_cycle(True, {})  # an arm passes over the table
    capture.add_cycle(False, {"20": POSE})
    assert not capture.is_complete()
    capture.add_cycle(False, {"20": POSE})
    assert capture.is_complete()
    assert capture.result_messages()[0]["objects"] == ["20"]

    print("OK: an occlusion restarts the capture")


def test_capture_expires_when_never_clear():
    capture = Capture(None, num_cycles=2)
    while not capture.is_expired():
        capture.add_cycle(True, {})
    assert not capture.is_complete()
    assert capture.total_cycles == 20

    print("OK: a capture that never gets a clear view expires")


def test_object_ids_are_unique_and_stable():
    def detection(x):
        return {"centroid": (x, 100), "contour": None, "segment": None}

    tracker = ArtifactTracker(match_distance_px=20, miss_limit=3)
    tracker.update([detection(100), detection(300)])
    first = [track.object_id for track in tracker.tracks.values()]
    tracker.update([detection(102), detection(301)])
    assert [track.object_id for track in tracker.tracks.values()] == first
    assert len(set(first)) == 2 and all(object_id.isdecimal() for object_id in first)

    # A new mat restarts the internal ids from 1, but not the orchestrator ones.
    tracker.reset()
    tracker.update([detection(100)])
    assert tracker.tracks[1].object_id not in first

    print("OK: object ids are stable and never repeat after a reset")


if __name__ == "__main__":
    try:
        test_parse_capture_event()
        test_general_capture_messages()
        test_single_object_capture()
        test_occlusion_restarts_the_capture()
        test_capture_expires_when_never_clear()
        test_object_ids_are_unique_and_stable()
        print("\nSUCCESS: all orchestrator tests passed!")
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
