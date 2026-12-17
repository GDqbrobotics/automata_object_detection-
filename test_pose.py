#!/usr/bin/env python3
"""Smoke test for the grasp pose with missing depth readings: python3 test_pose.py"""
import sys
from unittest.mock import MagicMock
sys.path.insert(0, 'src')
sys.modules.setdefault("pyrealsense2", MagicMock())  # not needed here

import numpy as np

from automata_detection import pose

SEGMENT = {"1": (100, 100), "2": (114, 100)}


def fake_converter(x, y, z, intrinsics, extrinsic):
    """Like the Orbbec SDK: random numbers when there is no reading."""
    if z == 0:
        return 123.0, -8866.0, 4.0
    return z, x, y


def get_pose(depth):
    return pose.segment_to_pose(SEGMENT, depth, 1.0, 1.0)


def test_missing_readings():
    pose.convert_depth_to_phys_coord_using_realsense = fake_converter
    depth = np.full((200, 200), 500, dtype=np.uint16)
    good = get_pose(depth)
    assert good is not None

    # A dark fragment: no reading on it, but there are readings around.
    depth[96:105, 98:117] = 0
    assert get_pose(depth) == good

    # No reading at all near one point: no pose, never random numbers.
    depth[80:121, 90:140] = 0
    assert get_pose(depth) is None

    print("OK: missing depth readings never give a wrong pose")


def test_grasp_is_wider():
    pose.convert_depth_to_phys_coord_using_realsense = fake_converter
    depth = np.full((200, 200), 500, dtype=np.uint16)
    grasp = get_pose(depth)
    # 14 wide becomes 15.4, around the same center.
    assert abs(grasp["x_1"] - 99.3) < 1e-6 and abs(grasp["x_2"] - 114.7) < 1e-6
    assert grasp["y_1"] == grasp["y_2"] == 100 and grasp["z_1"] == grasp["z_2"] == 500

    print("OK: the grasp is 10% wider than the fragment")


if __name__ == "__main__":
    try:
        test_missing_readings()
        test_grasp_is_wider()
        print("\nSUCCESS: all pose tests passed!")
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
