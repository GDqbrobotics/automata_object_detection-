#!/usr/bin/env python3
"""Smoke test for the fragments found by color: python3 test_mat_color.py"""
import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np

from automata_detection.mat_color import add_missed_fragments


def make_mat():
    """Green mat with noise, dark grid lines and a shadow."""
    image = np.full((494, 770, 3), (95, 150, 75), dtype=np.int16)
    image[100:200, 300:400] = (48, 75, 38)  # shadow: same color, darker
    image += np.random.default_rng(0).integers(-8, 9, image.shape, dtype=np.int16)
    image = image.astype(np.uint8)
    for x in range(40, 740, 69):
        cv2.line(image, (x, 40), (x, 454), (50, 80, 40), 1)
    return image


def test_missed_fragment_is_added():
    image = make_mat()
    cv2.rectangle(image, (690, 60), (703, 84), (60, 50, 50), -1)     # small and dark
    cv2.rectangle(image, (200, 300), (280, 360), (200, 215, 225), -1)  # big and white
    mask = np.zeros((494, 770), dtype=np.uint8)
    mask[305:356, 205:276] = 255  # BiRefNet found only the big one
    mask[65:70, 692:698] = 255    # and a little part of the small one
    big = mask[290:370, 190:290].copy()

    add_missed_fragments(mask, image)
    x, y, w, h = cv2.boundingRect(mask[40:110, 660:740])
    assert abs(x - 30) <= 2 and abs(y - 20) <= 2 and abs(w - 14) <= 3 and abs(h - 25) <= 3
    assert (mask[290:370, 190:290] == big).all()

    print("OK: the missed fragment is added, the other outline is not touched")


def test_empty_mat_and_hand():
    mask = np.zeros((494, 770), dtype=np.uint8)
    add_missed_fragments(mask, make_mat())
    assert mask.max() == 0

    # A hand comes from the border of the crop.
    image = make_mat()
    cv2.rectangle(image, (500, 200), (770, 300), (120, 150, 210), -1)
    add_missed_fragments(mask, image)
    assert mask.max() == 0

    print("OK: nothing is added for shadows, grid lines and hands")


if __name__ == "__main__":
    try:
        test_missed_fragment_is_added()
        test_empty_mat_and_hand()
        print("\nSUCCESS: all mat color tests passed!")
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
