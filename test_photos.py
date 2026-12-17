#!/usr/bin/env python3
"""Smoke test for the photos of the fragments: python3 test_photos.py"""
import os
import sys
import tempfile
sys.path.insert(0, 'src')

import cv2
import numpy as np

from automata_detection import photos


def square(x, y, size):
    return np.array([[[x, y]], [[x + size, y]], [[x + size, y + size]], [[x, y + size]]], dtype=np.int32)


def test_photos():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    image[:, :] = (200, 50, 20)  # blue in BGR

    with tempfile.TemporaryDirectory() as folder:
        photos.PHOTOS_DIR = os.path.join(folder, "captures")
        photos.clear_photos()  # the folder does not exist yet

        photos.save_photo(image, square(100, 80, 40), "111")
        photos.save_photo(image, square(2, 3, 40), "222")  # close to the corner of the image
        assert sorted(os.listdir(photos.PHOTOS_DIR)) == ["111.jpg", "222.jpg"]

        photo = cv2.imread(os.path.join(photos.PHOTOS_DIR, "111.jpg"))
        assert photo.shape == (61, 61, 3)  # the fragment and 10 px on every side
        assert np.abs(photo[30, 30].astype(int) - (200, 50, 20)).max() < 10
        assert cv2.imread(os.path.join(photos.PHOTOS_DIR, "222.jpg")).shape == (54, 53, 3)

        # Outside the image: nothing saved, no error.
        photos.save_photo(image, square(500, 500, 40), "333")
        assert len(os.listdir(photos.PHOTOS_DIR)) == 2

        photos.clear_photos()
        assert os.listdir(photos.PHOTOS_DIR) == []

    print("OK: photos are cut around the fragment and deleted at the next capture")


if __name__ == "__main__":
    try:
        test_photos()
        print("\nSUCCESS: all photo tests passed!")
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
