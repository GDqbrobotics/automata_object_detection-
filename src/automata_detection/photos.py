"""Photos of the captured fragments, saved as captures/<object_id>.jpg."""
import glob
import os

import cv2

PHOTOS_DIR = "captures"
PHOTO_MARGIN_PX = 10  # space left around the fragment


def clear_photos():
    """Delete the photos of the previous capture."""
    for path in glob.glob(os.path.join(PHOTOS_DIR, "*.jpg")):
        try:
            os.remove(path)
        except OSError as error:
            print("[PHOTOS] Old photo not deleted:", error)


def save_photo(image, contour, object_id):
    """Save the part of the image (BGR) around one fragment.

    A problem with a photo is only printed: it must never stop a capture.
    """
    x, y, w, h = cv2.boundingRect(contour)
    top = max(y - PHOTO_MARGIN_PX, 0)
    left = max(x - PHOTO_MARGIN_PX, 0)
    photo = image[top:y + h + PHOTO_MARGIN_PX, left:x + w + PHOTO_MARGIN_PX]
    path = os.path.join(PHOTOS_DIR, "%s.jpg" % object_id)
    try:
        os.makedirs(PHOTOS_DIR, exist_ok=True)
        saved = photo.size > 0 and cv2.imwrite(path, photo)
    except OSError as error:
        print("[PHOTOS]", error)
        saved = False
    if not saved:
        print("[PHOTOS] Photo not saved:", path)
