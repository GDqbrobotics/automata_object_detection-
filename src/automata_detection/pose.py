from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from .camera import convert_depth_to_phys_coord_using_realsense

# Note: convert_depth_to_phys_coord_using_orbbec is imported lazily in segment_to_pose()
# to allow the app to work even when pyorbbecsdk is not available (e.g., RealSense mode)


DEPTH_RADIUS_PX = 10  # about 7 mm
GRASP_WIDENING = 0.10  # the grasp is 10% wider than the fragment, half on each side


def find_min_segment(cx: int, cy: int, contour: np.ndarray) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    points = contour.squeeze(axis=1)
    translated_contour = points - [cx, cy]
    angles = np.arctan2(translated_contour[:, 1], translated_contour[:, 0])
    sorted_indices = np.argsort(angles)
    sorted_points = points[sorted_indices]
    sorted_angles = angles[sorted_indices]

    min_dist_sq = float("inf")
    result_points = ((0, 0), (0, 0))
    num_points = len(sorted_points)

    for i in range(num_points):
        p1 = sorted_points[i]
        angle1 = sorted_angles[i]
        target_angle = angle1 + np.pi
        if target_angle > np.pi:
            target_angle -= 2 * np.pi

        idx = np.searchsorted(sorted_angles, target_angle)
        idx1 = idx % num_points
        idx2 = (idx - 1 + num_points) % num_points

        diff1 = abs(target_angle - sorted_angles[idx1])
        diff2 = abs(target_angle - sorted_angles[idx2])
        best_idx = idx1 if diff1 < diff2 else idx2
        p2 = sorted_points[best_idx]

        dist_sq = (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
            result_points = (tuple(p1), tuple(p2))

    return result_points


def read_depth(depth: np.ndarray, x: int, y: int) -> float:
    """Depth at one pixel, or 0 if there is no reading there.

    The camera often has no reading on dark fragments: in that case use the
    readings around the pixel (DEPTH_RADIUS_PX).
    """
    value = float(depth[y, x])
    if value == 0:
        top = max(y - DEPTH_RADIUS_PX, 0)
        left = max(x - DEPTH_RADIUS_PX, 0)
        around = depth[top:y + DEPTH_RADIUS_PX + 1, left:x + DEPTH_RADIUS_PX + 1]
        around = around[around > 0]
        if around.size > 0:
            value = float(np.median(around))
    return value


def segment_to_pose(
    segment: Dict[str, Tuple[int, int]],
    depth: Any,
    coeff_height: float,
    coeff_width: float,
    camera_type: str = "realsense",
    depth_intrinsics: Any = None,
    extrinsic: Any = None,
) -> Optional[Dict[str, float]]:
    """Convert one grasp segment (full-frame pixel coordinates) to physical 3D coordinates.

    Args:
        segment: one detected grasp segment, as {"1": (x, y), "2": (x, y)},
            in full-frame pixels (the crop offset is already applied by the caller)
        depth: Depth image array
        coeff_height: Height coefficient for scaling
        coeff_width: Width coefficient for scaling
        camera_type: Type of camera ("realsense" or "orbbec")
        depth_intrinsics: Intrinsics for the depth camera (required for Orbbec)
        extrinsic: Extrinsic parameters for the camera (required for Orbbec)
    Returns:
        A dict with x_1, y_1, z_1, x_2, y_2, z_2 (the segment widened by GRASP_WIDENING),
        or None if there is no depth reading
        around one of the endpoints and the pose cannot be estimated yet.
    """
    # Select appropriate coordinate conversion function
    coord_converter: Callable[[float, float, float, Any, Any], Tuple[float, float, float]]
    if camera_type == "orbbec":
        # Lazy import to avoid requiring pyorbbecsdk if not using Orbbec camera
        from .camera_orbbec import convert_depth_to_phys_coord_using_orbbec
        coord_converter = convert_depth_to_phys_coord_using_orbbec
    else:
        coord_converter = convert_depth_to_phys_coord_using_realsense

    x1 = segment["1"][0] * coeff_width
    y1 = segment["1"][1] * coeff_height
    z1 = read_depth(depth, int(x1), int(y1))

    x2 = segment["2"][0] * coeff_width
    y2 = segment["2"][1] * coeff_height
    z2 = read_depth(depth, int(x2), int(y2))

    # Check before the conversion: with depth 0 the Orbbec SDK returns random numbers.
    if z1 == 0 or z2 == 0:
        return None

    z1, x1, y1 = coord_converter(x1, y1, z1, depth_intrinsics, extrinsic)
    z2, x2, y2 = coord_converter(x2, y2, z2, depth_intrinsics, extrinsic)

    # Widen here and not in pixels: the depth is read on the fragment and not beside
    # it, and on a small fragment 10% is less than one or two pixels.
    extra_x = (x2 - x1) * GRASP_WIDENING / 2
    extra_y = (y2 - y1) * GRASP_WIDENING / 2
    extra_z = (z2 - z1) * GRASP_WIDENING / 2
    return {
        "x_1": x1 - extra_x, "y_1": y1 - extra_y, "z_1": z1 - extra_z,
        "x_2": x2 + extra_x, "y_2": y2 + extra_y, "z_2": z2 + extra_z,
    }
