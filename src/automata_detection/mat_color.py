"""Find the fragments that BiRefNet missed, using the color of the mat."""
import cv2
import numpy as np

from .config import DEFAULT_DETECTION_CONFIG


def add_missed_fragments(mask, image):
    """Add to the BiRefNet mask the fragments that it missed.

    BiRefNet is not sure about small dark fragments and loses them in some cycles.
    The mat has only one color, so everything with another color is an object.

    Args:
        mask: BiRefNet mask (0..255) of the crop. It is changed in place.
        image: the crop.
    """
    # Share of blue, green and red in each pixel (their sum is always 255). A shadow
    # makes the mat darker but does not change the shares, so it is not found.
    smooth = cv2.GaussianBlur(image, (5, 5), 0).astype(np.float32) + 1
    color = 255 * smooth / smooth.sum(axis=2, keepdims=True)
    # The mat covers most of the crop, so the median color is the color of the mat.
    mat_color = np.median(color[::4, ::4].reshape(-1, 3), axis=0)
    distance = np.linalg.norm(color - mat_color, axis=2)
    other_color = (distance > DEFAULT_DETECTION_CONFIG.mat_color_distance).astype(np.uint8)
    other_color = cv2.morphologyEx(other_color, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    height, width = mask.shape
    contours, _ = cv2.findContours(other_color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        # What touches the border comes from outside: a hand, the markers, the table.
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + w == width or y + h == height:
            continue
        blob = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(blob, [contour], -1, 255, -1)
        inside = blob > 0
        found = mask[inside] >= DEFAULT_DETECTION_CONFIG.alpha_threshold
        # When BiRefNet found it, keep its outline: it is more precise.
        if found.mean() < 0.5:
            mask[inside] = 255
