#!/usr/bin/env python3
"""Smoke test for the grid geometry on a simulated tilted camera: python3 test_grid.py"""
import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np

from automata_detection.aruco import build_crop_message, draw_grasp_view, fragment_cells, transform_item
from automata_detection.grid import MARKER_PLACES, GridFilter, find_grid_corners, largest_distance, marker_grid_position

K = np.array([[690.0, 0, 640.0], [0, 690.0, 360.0], [0, 0, 1.0]])
CORNERS = [[0, 0], [10, 0], [10, 6], [0, 6]]


def simulate(tilt_deg=5.0, mat_angle_deg=0.0, seed=0, distance_mm=520.0):
    """Simulated camera over the mat: marker corners, ids, reduced depth image, true grid matrix."""
    rng = np.random.default_rng(seed)
    tilt = cv2.Rodrigues(np.radians([tilt_deg, -tilt_deg, 0.0]))[0]
    turn = cv2.Rodrigues(np.radians([0.0, 0.0, mat_angle_deg]))[0]
    rotation = tilt @ turn
    # Grid point (x, y) in cells -> position in mm from the center of the mat.
    to_mm = np.array([[50.0, 0, -250.0], [0, 50.0, -150.0], [0, 0, 1.0]])
    pose = np.column_stack([rotation[:, 0], rotation[:, 1], [0.0, 0.0, distance_mm]])
    matrix = K @ pose @ to_mm

    marker_corners = []
    marker_ids = []
    half = 7.0 / 50.0
    for board_name in ("TL", "TR", "BL"):
        for marker_id in MARKER_PLACES:
            x, y = marker_grid_position(board_name, marker_id)
            square = np.array([[x + half, y - half], [x + half, y + half], [x - half, y + half], [x - half, y - half]])
            pixels = cv2.perspectiveTransform(square[np.newaxis], matrix)[0]
            pixels += rng.normal(0, 0.15, pixels.shape)
            marker_corners.append(pixels[np.newaxis].astype(np.float32))
            marker_ids.append(marker_id)

    # Depth of the mat plane for one pixel every 8, with noise, a fragment and the floor.
    xs, ys = np.meshgrid(np.arange(0, 1280, 8), np.arange(0, 720, 8))
    rays = np.stack([(xs - 640.0) / 690.0, (ys - 360.0) / 690.0, np.ones(xs.shape)], axis=-1)
    normal = rotation[:, 2]
    depth = distance_mm * normal[2] / (rays @ normal) + rng.normal(0, 2.0, xs.shape)
    depth[40:52, 70:85] -= 20
    depth[86:] = 1200
    depth[rng.random(depth.shape) < 0.05] = 0
    return marker_corners, marker_ids, depth.astype(np.uint16), matrix


def true_corners(matrix):
    return cv2.perspectiveTransform(np.array([CORNERS], dtype=np.float64), matrix)[0]


def test_tilted_camera_any_mat_rotation():
    for angle in (0, 20, 90, 180, 250):
        # The camera is higher here, so the rotated mat stays inside the image.
        corners, ids, depth, matrix = simulate(mat_angle_deg=angle, distance_mm=750.0)
        found, _ = find_grid_corners(corners, ids, depth, 1280)
        assert largest_distance(found, true_corners(matrix)) < 3.0, angle

    print("OK: grid found within 3 px with a tilted camera, whatever the mat rotation")


def test_missing_markers_do_not_move_the_grid():
    corners, ids, depth, matrix = simulate()
    for lost in range(12):
        found, _ = find_grid_corners(corners[:lost] + corners[lost + 1:], ids[:lost] + ids[lost + 1:], depth, 1280)
        assert largest_distance(found, true_corners(matrix)) < 3.0

    # A whole board missing: the mat cannot be located.
    assert find_grid_corners(corners[4:], ids[4:], depth, 1280) == (None, None)

    print("OK: a missing marker does not move the grid")


def test_covered_mat():
    corners, ids, depth, matrix = simulate()
    true = true_corners(matrix)
    _, plane = find_grid_corners(corners, ids, depth, 1280)

    # An arm 100 mm over the mat, covering one third of it and then almost all.
    for first_col in (95, 40):
        covered = depth.copy()
        covered[:, first_col:] = 420
        found, _ = find_grid_corners(corners, ids, covered, 1280, plane)
        assert largest_distance(found, true) < 3.0, first_col

    # No depth at all since the start: approximate, but the grid is still there.
    found, plane = find_grid_corners(corners, ids, np.zeros_like(depth), 1280)
    assert plane is None
    assert largest_distance(found, true) < 60

    print("OK: an arm over the mat does not move the grid")


def test_filter_is_still_but_follows_real_moves():
    rng = np.random.default_rng(1)
    grid = GridFilter()
    start = np.array([[100, 100], [800, 100], [800, 500], [100, 500]], dtype=np.float32)
    assert grid.update(start)
    changes = 0
    for _ in range(300):
        before = grid.corners
        assert not grid.update(start + rng.normal(0, 0.5, (4, 2)).astype(np.float32))
        changes += before is not grid.corners
    assert changes <= 2 and largest_distance(grid.corners, start) < 2

    # One wrong frame is ignored, a move that lasts is followed at once.
    assert not grid.update(start + 80)
    assert not grid.update(start)
    moves = [grid.update(start + 30) for _ in range(3)]
    assert moves == [False, False, True]
    assert largest_distance(grid.corners, start + 30) == 0

    print("OK: the grid is still with noise, ignores glitches and follows real moves")


def test_cells_and_crop():
    _, _, _, matrix = simulate()
    # A fragment that covers the cell C4 and half of C5.
    outline = np.array([[[3.0, 2.0], [4.5, 2.0], [4.5, 3.0], [3.0, 3.0]]])
    contour = cv2.perspectiveTransform(outline, matrix)[0].astype(np.int32)[:, np.newaxis]
    cells = fragment_cells(matrix, contour, 10, 6, 0.1, 20)
    assert set(cells) == {(4, 3), (5, 3)}
    assert cells[(4, 3)] > 0.9 and abs(cells[(5, 3)] - 0.5) < 0.1

    # The crop matrix maps the straight grid back to the real corners.
    corners = true_corners(matrix).astype(np.float32)
    crop = build_crop_message(corners, 10, 6)
    right = crop["width"] - crop["margin"]
    bottom = crop["height"] - crop["margin"]
    margin = crop["margin"]
    straight = np.array([[[margin, margin], [right, margin], [right, bottom], [margin, bottom]]], dtype=np.float64)
    assert largest_distance(cv2.perspectiveTransform(straight, crop["matrix"])[0], corners) < 0.1

    print("OK: cells and crop follow the perspective of the mat")


def test_grasp_view_follows_the_mat():
    # A fragment on the mat, seen by the inference before the mat moved.
    outline = np.array([[[3.0, 2.0]], [[4.0, 2.0]], [[4.0, 3.0]], [[3.0, 3.0]]])
    grasp = np.array([[[3.3, 2.5]], [[3.7, 2.5]], [[3.5, 2.5]]])
    item = {"id": 1, "contour": outline, "grasp": grasp, "misses": 0, "pose": None}
    before = simulate()[3]
    seen = transform_item(item, before)
    outlines = {1: transform_item(seen, np.linalg.inv(before))}

    # The mat moved: the old outline must still be around the fragment.
    after = simulate(mat_angle_deg=12)[3]
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cv2.fillPoly(frame, [np.round(transform_item(item, after)["contour"]).astype(np.int32)], (90, 90, 90))
    crop = build_crop_message(true_corners(after).astype(np.float32), 10, 6)
    plain = draw_grasp_view(frame, crop, {}, 10, 6)
    drawn = draw_grasp_view(frame, crop, outlines, 10, 6)
    fragment_box = cv2.boundingRect((plain[:, :, 0] > 45).astype(np.uint8))
    drawn_box = cv2.boundingRect((cv2.absdiff(plain, drawn).max(axis=2) > 60).astype(np.uint8))
    assert np.abs(np.array(fragment_box) - np.array(drawn_box)).max() <= 4

    # An outline not seen any more is not drawn.
    outlines[1]["misses"] = 99
    assert (draw_grasp_view(frame, crop, outlines, 10, 6) == plain).all()

    print("OK: the outlines stay on the fragments when the mat moves")


def test_crop_margin_at_any_distance():
    # Grid of 10 x 6 cells, with the cell size in pixels seen at about 50, 70 and 90 cm.
    for cell_px in (69, 49, 38):
        corners = np.array(CORNERS, dtype=np.float32) * cell_px + 100
        crop = build_crop_message(corners, 10, 6)
        margin_mm = crop["margin"] * 50.0 / cell_px
        assert abs(margin_mm - 25) < 1
        assert crop["width"] == 10 * cell_px + 2 * crop["margin"]

    print("OK: the margin of the crop is the same in mm at any distance")


if __name__ == "__main__":
    try:
        test_tilted_camera_any_mat_rotation()
        test_missing_markers_do_not_move_the_grid()
        test_covered_mat()
        test_filter_is_still_but_follows_real_moves()
        test_cells_and_crop()
        test_grasp_view_follows_the_mat()
        test_crop_margin_at_any_distance()
        print("\nSUCCESS: all grid tests passed!")
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
