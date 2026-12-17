import time
from multiprocessing import Queue
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

from .camera import DEFAULT_CAMERA_CONFIG
from .config import (
    ARTIFACT_COLORS,
    DEFAULT_DEPTH_FILTER_CONFIG,
    DEFAULT_DETECTION_CONFIG,
    DEFAULT_GRID_CONFIG,
    DEFAULT_TRACKER_CONFIG,
)
from .mat_color import add_missed_fragments
from .model import extract_object, load_model
from .orchestrator_messages import CAPTURING, DETECTING, INITIALIZING, READY, Capture, parse_capture_event, status_message
from .photos import clear_photos, save_photo
from .pose import find_min_segment, segment_to_pose
from .tracker import ArtifactTracker


# Width of the ring around a blob used as its local table baseline (full-frame px),
# and how many valid depth pixels are needed before a blob's height can be judged:
# at least MIN_HEIGHT_PIXELS, and at least MIN_VALID_FRACTION of the blob's area.
# The fraction matters for dark material with no IR return: its few valid pixels
# are rim pixels at mat level, which would wrongly measure the blob as flat.
LOCAL_RING_PX = 20
MIN_HEIGHT_PIXELS = 50
MIN_VALID_FRACTION = 0.3
# The depth image is too coarse for blobs with fewer pixels than this (about 2 x 2 cm):
# a small fragment measures 1-2 mm, like the noise of the mat.
SMALL_BLOB_PIXELS = 1000


def apply_matrix(matrix, x, y):
    """Map one crop pixel to full-frame pixels through the crop->frame matrix."""
    px, py, w = matrix @ np.array([x, y, 1.0])
    return int(px / w), int(py / w)


def crop_region_of_depth(depth: np.ndarray, crop_matrix, crop_width: int, crop_height: int, coeff_height: float, coeff_width: float) -> np.ndarray:
    """Return the part of the depth image that corresponds to the current crop."""
    corners = [
        apply_matrix(crop_matrix, 0, 0),
        apply_matrix(crop_matrix, crop_width, 0),
        apply_matrix(crop_matrix, crop_width, crop_height),
        apply_matrix(crop_matrix, 0, crop_height),
    ]
    xs = [corner[0] for corner in corners]
    ys = [corner[1] for corner in corners]
    row0 = max(int(min(ys) * coeff_height), 0)
    row1 = int(max(ys) * coeff_height)
    col0 = max(int(min(xs) * coeff_width), 0)
    col1 = int(max(xs) * coeff_width)
    return depth[row0:row1, col0:col1]


def update_table_depth(depth_region: np.ndarray, current_estimate: Optional[float], disagree_count: int):
    """Keep an estimate of the table depth (the flat work surface).

    Uses the median of the valid depth pixels in the crop: the fragments cover
    only a small part of the surface, so the median lands on the table itself.
    The estimate moves slowly (EMA) and only when the scene looks undisturbed —
    a big jump of the median usually means a hand/arm is in the way. But if the
    median keeps disagreeing for many cycles in a row (the crop moved to an area
    of the table at a different depth), the estimate is re-learned from scratch
    instead of staying stuck forever.

    Returns (estimate, disagree_count).
    """
    values = depth_region[depth_region > 0]
    if values.size == 0:
        return current_estimate, disagree_count
    median = float(np.median(values))
    if current_estimate is None:
        return median, 0
    if abs(median - current_estimate) < 15.0:
        alpha = DEFAULT_DEPTH_FILTER_CONFIG.table_alpha
        return (1.0 - alpha) * current_estimate + alpha * median, 0
    disagree_count += 1
    if disagree_count >= DEFAULT_DEPTH_FILTER_CONFIG.table_relearn_cycles:
        return median, 0
    return current_estimate, disagree_count


def blob_height_over_table(contour_full: np.ndarray, depth: np.ndarray, coeff_height: float, coeff_width: float, table_depth: float) -> float:
    """Return how much a blob sticks out of the table, in depth units (mm).

    We look at the depth of the pixels inside the blob outline (full-frame
    coordinates) and take a low percentile (a point close to the camera): a flat
    fragment gives a small height, a hand or a robot arm gives a large one even
    when its blob is fused with a fragment's blob.
    """
    x, y, w, h = cv2.boundingRect(contour_full)
    if w <= 0 or h <= 0:
        return 0.0
    mask = np.zeros((h, w), dtype=np.uint8)
    shifted = (contour_full - [x, y]).astype(np.int32)
    cv2.drawContours(mask, [shifted], -1, 255, -1)

    ys, xs = np.nonzero(mask)
    # Full-frame pixels -> depth image pixels.
    depth_x = np.clip(((xs + x) * coeff_width).astype(int), 0, depth.shape[1] - 1)
    depth_y = np.clip(((ys + y) * coeff_height).astype(int), 0, depth.shape[0] - 1)

    values = depth[depth_y, depth_x]
    values = values[values > 0]
    if values.size == 0:
        # No valid depth in the blob: we cannot judge it, treat it as flat.
        return 0.0
    top = float(np.percentile(values, 20))
    return table_depth - top


def blob_height_local(contour_full: np.ndarray, depth: np.ndarray, coeff_height: float, coeff_width: float) -> Optional[float]:
    """Return how much a blob rises above its LOCAL surroundings, in mm.

    Compares the median depth inside the blob with the median depth of a ring
    around it. Using the local ring as the baseline (instead of the global table
    plane) cancels the table's tilt and most of the depth noise, so even a thin
    fragment measures a small positive height, while a phantom "blob" made of
    mat texture measures about zero. Returns None when there are not enough
    valid depth pixels to judge (small blob, or dark material with no IR return) - in that
    case the caller must keep the blob, never reject it.
    """
    x, y, w, h = cv2.boundingRect(contour_full)
    ring = LOCAL_RING_PX
    x0 = x - ring
    y0 = y - ring
    box_w = w + 2 * ring
    box_h = h + 2 * ring

    # Mask of the blob inside the expanded box: 255 = blob, 0 = surroundings.
    mask = np.zeros((box_h, box_w), dtype=np.uint8)
    shifted = (contour_full - [x0, y0]).astype(np.int32)
    cv2.drawContours(mask, [shifted], -1, 255, -1)

    def valid_depth_values(xs, ys):
        depth_x = np.clip(((xs + x0) * coeff_width).astype(int), 0, depth.shape[1] - 1)
        depth_y = np.clip(((ys + y0) * coeff_height).astype(int), 0, depth.shape[0] - 1)
        values = depth[depth_y, depth_x]
        return values[values > 0]

    inside_ys, inside_xs = np.nonzero(mask)
    if inside_xs.size < SMALL_BLOB_PIXELS:
        return None
    around_ys, around_xs = np.nonzero(mask == 0)
    inside = valid_depth_values(inside_xs, inside_ys)
    around = valid_depth_values(around_xs, around_ys)
    if inside.size < MIN_HEIGHT_PIXELS or around.size < MIN_HEIGHT_PIXELS:
        return None
    if inside.size < MIN_VALID_FRACTION * inside_xs.size:
        return None
    return float(np.median(around)) - float(np.median(inside))


def start_inference(*, frame_queue: Queue, parameters_queue: Queue, send_queue: Queue, event_queue: Queue, capture_frames: int = 10, objects_queue: Queue = None, crop_queue: Queue = None, verbose: bool = False, sleep: float = 0.0, depth_height: int = 720, depth_width: int = 1280, camera_type: str = "realsense") -> None:
    state = INITIALIZING  # state sent to the orchestrator
    capture = None        # capture in progress, requested by the orchestrator
    send_queue.put(("status", status_message(state)))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device=device)

    # The crop is described by a 3x3 matrix that maps crop pixels to
    # full-frame pixels. At startup it is the static crop from the config (a
    # plain translation); as soon as the ArUco node finds the grid it sends a
    # rectified crop (the straightened grid + margin) and the crop follows the
    # grid from then on, whatever its rotation.
    crop_matrix = np.array([
        [1.0, 0.0, float(DEFAULT_CAMERA_CONFIG.crop_starting_col)],
        [0.0, 1.0, float(DEFAULT_CAMERA_CONFIG.crop_starting_row)],
        [0.0, 0.0, 1.0],
    ])
    crop_width = DEFAULT_CAMERA_CONFIG.crop_width
    crop_height = DEFAULT_CAMERA_CONFIG.crop_height
    crop_margin = 0  # the static fallback crop has no margin ring around the grid

    # Tracks each artifact across cycles so a placed artifact keeps its pose and
    # color instead of being re-estimated (and re-colored) every BiRefNet cycle.
    tracker = ArtifactTracker(
        match_distance_px=DEFAULT_TRACKER_CONFIG.match_distance_px,
        miss_limit=DEFAULT_TRACKER_CONFIG.miss_limit,
        reacquire_window_s=DEFAULT_TRACKER_CONFIG.reacquire_window_s,
        confirm_hits=DEFAULT_TRACKER_CONFIG.confirm_hits,
        min_height_mm=DEFAULT_DEPTH_FILTER_CONFIG.min_artifact_height_mm,
    )

    depth_intrinsics = None
    extrinsic = None

    table_depth = None        # estimated depth of the work surface (mm)
    table_disagree_count = 0  # cycles in a row the measurement disagreed with the estimate
    scene_occluded = False    # True while a hand/arm is over the table

    grid_lost = False         # True while the ArUco node sees no grid (mat removed)
    reset_pending = False     # a tracker reset is due as soon as the table is really empty

    while True:
        if frame_queue.empty():
            time.sleep(sleep)
            continue

        if camera_type == "orbbec" and not parameters_queue.empty():
            from .camera_orbbec import OBCameraIntrinsic, OBExtrinsic
            parameters = parameters_queue.get()
            depth_intrinsics = OBCameraIntrinsic()
            extrinsic = OBExtrinsic()
            depth_intrinsics.fx = parameters.fx
            depth_intrinsics.fy = parameters.fy
            depth_intrinsics.cx = parameters.cx
            depth_intrinsics.cy = parameters.cy
            depth_intrinsics.width = parameters.width
            depth_intrinsics.height = parameters.height
            extrinsic.rot = parameters.rot
            extrinsic.transform = parameters.transform
            color_width = parameters.color_width
            color_height = parameters.color_height

        # Events of the orchestrator: accepted only when ready.
        while not event_queue.empty():
            is_capture, detail = parse_capture_event(event_queue.get())
            if not is_capture:
                print("[INFERENCE] Event ignored:", detail)
            elif state != READY:
                print("[INFERENCE] Capture ignored, current state:", state)
            else:
                print("[INFERENCE] Capture requested:", detail if detail else "all artifacts")
                capture = Capture(detail, capture_frames)
                clear_photos()
                state = DETECTING if detail is None else CAPTURING
                send_queue.put(("status", status_message(state)))

        # Ready when the model is loaded and the camera gives frames (and intrinsics).
        if state == INITIALIZING and (camera_type != "orbbec" or depth_intrinsics is not None):
            state = READY
            send_queue.put(("status", status_message(state)))
            print("[INFERENCE] Ready, waiting for capture events")

        # Follow the grid: the ArUco node sends a rectified crop (matrix + size)
        # whenever the grid really moves. It sends {"grid_lost": True} instead
        # when no marker has been visible for a while (the mat was removed):
        # the artifact ids must then restart from 1 for the next batch. The
        # current crop is kept as-is until the grid comes back.
        if crop_queue is not None and not crop_queue.empty():
            crop = crop_queue.get()
            # The mat moved or was removed: a capture in progress starts again.
            if capture is not None:
                capture.restart()
            if crop.get("grid_lost"):
                grid_lost = True
                reset_pending = True
                if verbose:
                    print("[INFERENCE] Grid lost (mat removed?): tracker reset pending")
            else:
                grid_lost = False
                crop_matrix = crop["matrix"]
                crop_width = crop["width"]
                crop_height = crop["height"]
                crop_margin = crop["margin"]
                if verbose:
                    print("[INFERENCE] Crop follows the grid: %dx%d px" % (crop_width, crop_height))

                # A crop only arrives when the grid really moved: the fragments
                # moved with the mat, so every stored pose is stale. Drop the
                # poses (the ids are kept!) - each one is re-estimated at the
                # new position as soon as its artifact is seen again.
                for track in tracker.tracks.values():
                    track.pose_valid = False

        frame, depth = frame_queue.get()
        coeff_height = depth_height / frame.shape[0]
        coeff_width = depth_width / frame.shape[1]

        # Filter the depth once and use it for everything this cycle
        # (table estimate, hand filter, pose estimation).
        filtered_depth = cv2.medianBlur(depth, 5)  # Kernel size of 5

        depth_region = crop_region_of_depth(filtered_depth, crop_matrix, crop_width, crop_height, coeff_height, coeff_width)
        table_depth, table_disagree_count = update_table_depth(depth_region, table_depth, table_disagree_count)

        # Rectified crop: warp the frame so the grid fills the crop, straight,
        # whatever its rotation in the camera image. BiRefNet only ever sees the
        # mat (plus the small margin), like it did with a well-tuned static crop.
        warped = cv2.warpPerspective(frame, crop_matrix, (crop_width, crop_height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        # Orbbec frames are BGR, so there the model sees red and blue swapped. This is
        # left on purpose: in our tests a small dark fragment was found more often this way.
        base_image = Image.fromarray(warped)

        if verbose:
            print("[INFERENCE] Inference on image of size", base_image.size)

        annotated_image, _ = extract_object(model, base_image)

        # The frame waiting in the queue got old during the segmentation: drop it,
        # so the next cycle starts from a new one.
        if not frame_queue.empty():
            frame_queue.get()

        cv_image = np.array(annotated_image.convert("RGBA"))
        cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGBA2BGRA)

        # Only when the crop is the mat: on the bare table every object has another color.
        if crop_margin > 0 and not grid_lost:
            add_missed_fragments(cv_image[:, :, 3], warped)

        _, thresholded = cv2.threshold(cv_image[:, :, 3], DEFAULT_DETECTION_CONFIG.alpha_threshold, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresholded, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

        # Build one detection per valid contour: centroid and grasp segment in
        # full-frame pixels (used for matching and pose, so they stay valid even
        # when the crop moves) plus crop-local copies to draw on result.png.
        # A blob that sticks out of the table too much is a hand or a robot arm,
        # not a fragment: it is skipped and it marks the scene as occluded.
        detections = []
        tall_blob_found = False

        # Height of one grid cell in crop pixels (the crop is the straightened
        # grid plus the margin ring). Used to give each detection a reading-order
        # key - grid row first, then x - so that fragments confirmed together
        # get their ids in a predictable order (top-left fragment = lowest id).
        grid_height_px = crop_height - 2 * crop_margin
        if grid_height_px <= 0:
            grid_height_px = crop_height
        cell_px = grid_height_px / DEFAULT_GRID_CONFIG.n_rows
        # Shortest outline accepted, as contour.size: 2 numbers for each point.
        min_contour_size = 2 * DEFAULT_DETECTION_CONFIG.min_outline_mm * cell_px / DEFAULT_GRID_CONFIG.cell_size_mm

        for contour in contours:
            if contour.size < min_contour_size or contour.size > DEFAULT_DETECTION_CONFIG.max_contour_size:
                continue

            # A blob covering a big part of the crop is the bare table seen when
            # the mat is removed (BiRefNet sometimes segments the whole scene as
            # one object), never a fragment. Skipping it also keeps it from
            # blocking the empty-table tracker reset.
            if cv2.contourArea(contour) > DEFAULT_DETECTION_CONFIG.max_area_fraction * crop_width * crop_height:
                if verbose:
                    print("[INFERENCE] Skipping a blob as big as the crop (bare table?)")
                continue

            M = cv2.moments(contour)
            if M["m00"] == 0:
                continue

            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # Blobs centered in the margin ring around the grid are not fragments
            # (fragments sit inside the grid): mat border, marker sheets, table.
            if crop_margin > 0:
                if cx < crop_margin or cy < crop_margin or cx > crop_width - crop_margin or cy > crop_height - crop_margin:
                    continue

            # Full-frame outline of this blob, mapped through the crop matrix.
            contour_full = cv2.perspectiveTransform(contour.astype(np.float32), crop_matrix).astype(np.int32)

            if table_depth is not None:
                height = blob_height_over_table(contour_full, filtered_depth, coeff_height, coeff_width, table_depth)
                if height > DEFAULT_DEPTH_FILTER_CONFIG.max_artifact_height_mm:
                    tall_blob_found = True
                    if verbose:
                        print("[INFERENCE] Skipping a blob %.0f mm above the table (hand/arm?)" % height)
                    continue

            segment_p1, segment_p2 = find_min_segment(cx, cy, contour)

            detections.append({
                # Full-frame coordinates (for the tracker and the pose).
                "centroid": apply_matrix(crop_matrix, cx, cy),
                "segment": {
                    "1": apply_matrix(crop_matrix, segment_p1[0], segment_p1[1]),
                    "2": apply_matrix(crop_matrix, segment_p2[0], segment_p2[1]),
                },
                "contour": contour_full,
                # Rise above the local surroundings (mm, or None if not judgeable):
                # the tracker averages it over the confirmation cycles and drops
                # flat "phantom" blobs that are just mat texture.
                "height_mm": blob_height_local(contour_full, filtered_depth, coeff_height, coeff_width),
                # Reading-order key (grid row, then x in the crop): fragments
                # confirmed in the same cycle get their ids in this order.
                "order_key": (int((cy - crop_margin) / cell_px), cx),
                # Crop-local coordinates (only to draw on this cycle's result.png).
                "centroid_crop": (cx, cy),
                "segment_crop": {"1": segment_p1, "2": segment_p2},
                "contour_crop": contour,
            })

        # The scene counts as occluded when a tall blob was seen, or when a big
        # part of the crop is much closer to the camera than the table (an arm
        # that BiRefNet did not segment still shows up in the depth).
        occluded = tall_blob_found
        if table_depth is not None and depth_region.size > 0:
            valid = depth_region > 0
            tall = valid & (depth_region < table_depth - DEFAULT_DEPTH_FILTER_CONFIG.max_artifact_height_mm)
            valid_count = int(valid.sum())
            if valid_count > 0 and tall.sum() / valid_count > DEFAULT_DEPTH_FILTER_CONFIG.occlusion_freeze_fraction:
                occluded = True
        if verbose and occluded != scene_occluded:
            print("[INFERENCE] Scene occluded:", occluded)
        scene_occluded = occluded

        # Pending tracker reset (the ArUco grid disappeared = mat removed): do
        # it only when the table is really empty and not occluded, so a robot
        # arm that briefly covers all the markers can never wipe live ids. If
        # the grid comes back while the pieces are still detected, it was a
        # false alarm and the reset is cancelled.
        if reset_pending:
            if not grid_lost and len(detections) > 0:
                reset_pending = False
                if verbose:
                    print("[INFERENCE] Grid is back and objects are still there: reset cancelled")
            elif len(detections) == 0 and not occluded:
                tracker.reset()
                reset_pending = False
                print("[INFERENCE] Mat removed - tracker reset, ids restart from 1")

        # Match detections to already tracked artifacts (or create new ones / drop
        # one missing for too long). Matched artifacts keep their pose untouched:
        # re-detecting the grid or re-running BiRefNet must never move an artifact
        # that has already been placed. While the scene is occluded the misses are
        # frozen, so a covered artifact never expires during a pick/place.
        added_ids, removed_ids, detection_track_ids = tracker.update(detections, freeze_misses=occluded)
        if verbose and (added_ids or removed_ids):
            print("[INFERENCE] Tracks added:", added_ids, "removed:", removed_ids)

        # Estimate the pose for any artifact that does not have a valid one yet
        # (a brand new artifact, one whose depth reading was invalid last time,
        # or one whose pose was dropped because the mat moved). Only for
        # artifacts actually seen this cycle: a missed artifact's stored
        # segment is stale, estimating from it would give the old position.
        # During a capture every seen artifact is measured again, so the
        # orchestrator gets where it is now and not where it was first placed.
        seen_ids = set(track_id for track_id in detection_track_ids if track_id is not None)
        measuring = capture is not None and not occluded
        measured_poses = {}  # object_id -> pose measured in this cycle for the capture
        for track_id, track in tracker.tracks.items():
            if track_id not in seen_ids:
                continue
            if track.pose_valid and not measuring:
                continue
            pose = segment_to_pose(
                track.segment, filtered_depth, coeff_height, coeff_width,
                camera_type=camera_type, depth_intrinsics=depth_intrinsics, extrinsic=extrinsic,
            )
            if pose is not None:
                track.pose = pose
                track.pose_valid = True
                if measuring:
                    measured_poses[track.object_id] = pose

        # Draw each of this cycle's detections with its artifact's stable color and id.
        for detection, track_id in zip(detections, detection_track_ids):
            color = ARTIFACT_COLORS[track_id % len(ARTIFACT_COLORS)] if track_id is not None else (255, 0, 0)
            cx, cy = detection["centroid_crop"]
            segment_p1 = detection["segment_crop"]["1"]
            segment_p2 = detection["segment_crop"]["2"]
            cv2.drawContours(cv_image, [detection["contour_crop"]], -1, (*color, 255), 2)
            cv2.circle(cv_image, (cx, cy), 6, (*color, 255), 2)
            cv2.line(cv_image, segment_p1, segment_p2, (*color, 255), 2)
            cv2.circle(cv_image, segment_p1, 7, (0, 255, 255), -1)
            cv2.circle(cv_image, segment_p2, 7, (0, 255, 255), -1)
            if track_id is not None:
                cv2.putText(cv_image, str(track_id), (cx + 10, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (*color, 255), 2, cv2.LINE_AA)

        # Send every currently tracked artifact's outline, grasp and pose to the ArUco
        # node, built from the tracker (not just this cycle's fresh detections)
        # so a briefly occluded artifact keeps being sent with its last known
        # outline instead of disappearing from the grid while it is only
        # temporarily missed. The pose is shown on the web page's info panel.
        if objects_queue is not None and not objects_queue.full():
            items = []
            for track_id, track in tracker.tracks.items():
                items.append({
                    "id": track_id,
                    "contour": track.contour,
                    # The two grasp points and the center, same shape as a contour.
                    "grasp": np.array([[track.segment["1"]], [track.segment["2"]], [track.centroid]]),
                    "misses": track.miss_count,
                    "pose": track.pose if track.pose_valid else None,
                })
            objects_queue.put(items)

        # Capture in progress: when enough clear cycles were collected, send the
        # results to the orchestrator and go back to ready.
        if capture is not None:
            capture.add_cycle(occluded, measured_poses)
            if state == DETECTING and not occluded:
                state = CAPTURING
                send_queue.put(("status", status_message(state)))

            if capture.is_complete() or capture.is_expired():
                if capture.is_complete():
                    # Photos first, so they are ready when the orchestrator gets the results.
                    # The files need BGR: the RealSense frames are RGB, the Orbbec ones already BGR.
                    photo_frame = frame
                    if camera_type == "realsense":
                        photo_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    for track in tracker.tracks.values():
                        requested = capture.object_id is None or capture.object_id == track.object_id
                        if requested and track.object_id in capture.poses:
                            save_photo(photo_frame, track.contour, track.object_id)

                    messages = capture.result_messages()
                    for message in messages:
                        send_queue.put(("response", message))
                    print("[INFERENCE] Capture done, %d messages sent" % len(messages))
                else:
                    print("[INFERENCE] Capture abandoned: the view of the table is never clear")
                capture = None
                state = READY
                send_queue.put(("status", status_message(state)))

        cv2.imwrite("result.png", cv_image)

        if sleep > 0:
            time.sleep(sleep)
