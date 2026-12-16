"""Position of the mat grid in the image, from the ArUco markers and the depth.

The grid is described by its 4 corners in frame pixels, in the order top-left,
top-right, bottom-right, bottom-left as printed on the mat (A1 is top-left).
"""
import cv2
import numpy as np

from .config import DEFAULT_ARUCO_CONFIG, DEFAULT_GRID_CONFIG

# Distance from the real grid edge to the center of a marker board, measured with
# a ruler (in mm). MARGIN_X is the left/right distance, MARGIN_Y the top/bottom one.
MARGIN_X_MM = 15
MARGIN_Y_MM = 15
# Place of each marker in its 2x2 board, with the mat the right way up:
# id -> (x, y), where -1 is left/top and 1 is right/bottom.
MARKER_PLACES = {2: (-1, -1), 0: (1, -1), 3: (-1, 1), 1: (1, 1)}

SMOOTHING = 0.1    # 0..1: higher follows the markers faster, lower is smoother
STILL_PX = 1.0     # the grid stays still until its average moves more than this
MOVE_PX = 6.0      # a corner farther than this from the average means that the mat moved...
MOVE_FRAMES = 3    # ...if it lasts this many frames (a single frame is a glitch)


def largest_distance(corners_a, corners_b):
    """Largest distance (pixels) between the matching corners of two grids."""
    return float(np.linalg.norm(corners_a - corners_b, axis=1).max())


def group_boards(marker_corners, marker_ids):
    """Group the markers that are close together: one group for each board.

    Returns a list of boards, each one a list of (marker id, center).
    """
    boards = []
    for corners, marker_id in zip(marker_corners, marker_ids):
        if marker_id not in MARKER_PLACES:
            continue
        points = corners[0]
        center = points.mean(axis=0)
        side = np.linalg.norm(points[0] - points[1])
        board_found = False
        for board in boards:
            if np.linalg.norm(center - board[0][1]) < 3 * side:
                board.append((marker_id, center))
                board_found = True
                break
        if not board_found:
            boards.append([(marker_id, center)])
    return boards


def name_boards(boards):
    """Tell which board is the top-left, the top-right and the bottom-left one.

    The bottom-right corner of the mat has no board, so the 3 boards make a right
    angle with the top-left one at its vertex, whatever the rotation of the mat.
    Returns {"TL": board, "TR": board, "BL": board}, or None if this is not the mat.
    """
    if len(boards) != 3:
        return None
    centers = []
    for board in boards:
        centers.append(np.mean([center for _, center in board], axis=0))

    top_left = None
    smallest_cosine = 0.25  # 0 is a perfect right angle
    for i in range(3):
        side_1 = centers[(i + 1) % 3] - centers[i]
        side_2 = centers[(i + 2) % 3] - centers[i]
        cosine = abs(np.dot(side_1, side_2)) / (np.linalg.norm(side_1) * np.linalg.norm(side_2))
        if cosine < smallest_cosine:
            smallest_cosine = cosine
            top_left = i
    if top_left is None:
        return None

    first = (top_left + 1) % 3
    second = (top_left + 2) % 3
    side_1 = centers[first] - centers[top_left]
    side_2 = centers[second] - centers[top_left]
    # The sign tells if side_2 is clockwise from side_1 (the image y goes down).
    if side_1[0] * side_2[1] - side_1[1] * side_2[0] > 0:
        return {"TL": boards[top_left], "TR": boards[first], "BL": boards[second]}
    return {"TL": boards[top_left], "TR": boards[second], "BL": boards[first]}


def marker_grid_position(board_name, marker_id):
    """Center of one marker in grid coordinates (cells). The markers are outside the grid."""
    cell_mm = DEFAULT_GRID_CONFIG.cell_size_mm
    pitch_mm = 1000 * (DEFAULT_ARUCO_CONFIG.marker_length_m + DEFAULT_ARUCO_CONFIG.marker_separation_m)
    place_x, place_y = MARKER_PLACES[marker_id]
    x_mm = -MARGIN_X_MM + place_x * pitch_mm / 2
    y_mm = -MARGIN_Y_MM + place_y * pitch_mm / 2
    if board_name == "TR":
        x_mm += DEFAULT_GRID_CONFIG.n_cols * cell_mm + 2 * MARGIN_X_MM
    if board_name == "BL":
        y_mm += DEFAULT_GRID_CONFIG.n_rows * cell_mm + 2 * MARGIN_Y_MM
    return x_mm / cell_mm, y_mm / cell_mm


def fit_mat_plane(depth, mat_outline, marker_pixels, frame_width):
    """Fit the plane of the mat on the depth image.

    For a flat surface 1/depth is a linear function of the pixel position:
    1/depth = a*x + b*y + c. Returns (a, b, c), or None when most of the mat is
    covered or has no depth.
    """
    scale = frame_width / depth.shape[1]  # the depth image is smaller than the frame

    # Nothing covers a marker that we can see, so its depth is the depth of the mat.
    marker_cols = (marker_pixels[:, 0] / scale).astype(int)
    marker_rows = (marker_pixels[:, 1] / scale).astype(int)
    marker_depths = depth[marker_rows, marker_cols]
    marker_depths = marker_depths[marker_depths > 0]
    if len(marker_depths) == 0:
        return None
    mat_depth = float(np.median(marker_depths))

    mask = np.zeros(depth.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(mat_outline / scale).astype(np.int32), 1)
    rows, cols = np.nonzero((mask > 0) & (depth > 0))
    if len(rows) < 200:
        return None

    points = np.column_stack([cols * scale, rows * scale, np.ones(len(rows))])
    values = depth[rows, cols].astype(np.float64)
    # Fit more than once, each time without the points far from the plane: they are
    # the fragments, a hand or wrong depth readings.
    keep = np.abs(values - mat_depth) < 60
    if keep.sum() < 0.5 * len(values):
        return None
    for limit_mm in (20, 10, 5):
        plane = np.linalg.lstsq(points[keep], 1.0 / values[keep], rcond=None)[0]
        inverse_depth = points @ plane
        if inverse_depth.min() <= 0:
            return None
        keep = np.abs(1.0 / inverse_depth - values) < limit_mm
        if keep.sum() < 0.5 * len(values):
            return None
    return plane


def find_grid_corners(marker_corners, marker_ids, depth, frame_width, last_plane=None):
    """Find the 4 grid corners in pixels (4x2 array, or None if the mat is not found).

    The markers alone cannot tell the perspective, because the fourth board is
    missing: the tilt of the mat comes from the depth. Returns (corners, plane):
    pass the plane back as last_plane at the next frame. It is used when a hand or
    the robot covers the mat, because the camera does not move over the table.
    """
    boards = name_boards(group_boards(marker_corners, marker_ids))
    if boards is None:
        return None, last_plane

    grid_points = []
    pixels = []
    for board_name, board in boards.items():
        for marker_id, center in board:
            grid_x, grid_y = marker_grid_position(board_name, marker_id)
            grid_points.append([grid_x, grid_y, 1.0])
            pixels.append([center[0], center[1], 1.0])
    grid_points = np.array(grid_points)
    pixels = np.array(pixels)

    top_left = np.mean([center for _, center in boards["TL"]], axis=0)
    top_right = np.mean([center for _, center in boards["TR"]], axis=0)
    bottom_left = np.mean([center for _, center in boards["BL"]], axis=0)
    mat_outline = np.array([top_left, top_right, top_right + bottom_left - top_left, bottom_left])
    plane = fit_mat_plane(depth, mat_outline, pixels, frame_width)
    if plane is None:
        plane = last_plane
    if plane is not None:
        marker_depths = 1.0 / (pixels @ plane)
        # Perspective: pixel * depth is a linear function of the position on the mat.
        pixels = pixels * (marker_depths / marker_depths.mean())[:, np.newaxis]

    matrix = np.linalg.lstsq(grid_points, pixels, rcond=None)[0].T
    n_cols = DEFAULT_GRID_CONFIG.n_cols
    n_rows = DEFAULT_GRID_CONFIG.n_rows
    corners = []
    for grid_x, grid_y in ((0, 0), (n_cols, 0), (n_cols, n_rows), (0, n_rows)):
        x, y, w = matrix @ np.array([grid_x, grid_y, 1.0])
        corners.append([x / w, y / w])
    return np.array(corners, dtype=np.float32), plane


def grid_to_pixel(transform, x, y):
    """Map a point in grid coordinates (cells) to integer frame pixels."""
    px, py, w = transform @ np.array([x, y, 1.0])
    return int(round(px / w)), int(round(py / w))


class GridFilter:
    """Keeps the grid still: it changes only when the mat really moves."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.corners = None  # the grid in use
        self.average = None  # smoothed measures
        self.moving_frames = 0

    def update(self, measured):
        """Add the grid measured in one frame. Returns True when the mat moved."""
        if self.corners is None:
            self.corners = measured
            self.average = measured
            return True

        if largest_distance(self.average, measured) > MOVE_PX:
            self.moving_frames += 1
            if self.moving_frames < MOVE_FRAMES:
                return False
            # A real move: follow it at once, without smoothing.
            self.corners = measured
            self.average = measured
            return True

        self.moving_frames = 0
        self.average = SMOOTHING * measured + (1 - SMOOTHING) * self.average
        if largest_distance(self.corners, self.average) > STILL_PX:
            self.corners = self.average
        return False

    def transform(self):
        """3x3 matrix from grid coordinates (cells) to frame pixels, or None."""
        if self.corners is None:
            return None
        n_cols = DEFAULT_GRID_CONFIG.n_cols
        n_rows = DEFAULT_GRID_CONFIG.n_rows
        grid_points = np.array([[0, 0], [n_cols, 0], [n_cols, n_rows], [0, n_rows]], dtype=np.float32)
        return cv2.getPerspectiveTransform(grid_points, self.corners)
