import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from .config import ARTIFACT_COLORS, DEFAULT_ARUCO_CONFIG, DEFAULT_GRID_CONFIG
from .grid import GridFilter, find_grid_corners, grid_to_pixel, largest_distance

# --- Settings (easy to change) ---
STREAM_PORT = 8090            # open http://localhost:8090 in a browser to watch the video
JPEG_QUALITY = 80             # quality of the video (0..100): higher is sharper but heavier
SNAPSHOT_INTERVAL_S = 5.0     # save aruco_result.png every few seconds
# Color of the row/column labels drawn on the grid border (BGR, red like the grid).
LABEL_COLOR = (0, 0, 255)
# Strongest transparency used to color a fully covered cell (0..1). A cell that is
# only partly covered is drawn lighter, in proportion to its coverage (heatmap).
MAX_ALPHA = 0.6
# Margin around the grid in the rectified crop sent to the inference node, so
# fragments touching the grid border are not cut. In mm and not in pixels: it must
# stay on the mat at any camera distance. If the table gets in the crop, BiRefNet
# takes the whole mat as one object and no fragment is found.
CROP_MARGIN_MM = 25
# Send a new crop only when a grid corner moved more than this (pixels), so the
# crop does not wobble at every smoothing tick and make the segmentation flicker.
CROP_CHANGE_PX = 6
# After this many consecutive frames with no ArUco marker at all, the mat is
# considered removed: the grid is forgotten and the inference node is told, so
# it can reset the artifact ids for the next batch. At ~15 fps this is a few
# seconds - long enough that the robot arm briefly covering the markers can
# never trigger it.
GRID_LOST_FRAMES = 45
# After the mat moved, keep computing the cells again for this long: the outlines
# come from the inference node a little later than the grid.
SETTLE_S = 2.0
# An outline not found for more than this many inference cycles is no longer drawn.
MAX_MISSES_DRAWN = 2
# The latest images (already encoded as JPEG) that the live streams send to the
# browser: one for the ArUco grid view, one for the grasp view.
latest_jpeg = {"aruco": None, "inference": None}
jpeg_lock = threading.Lock()
# The latest artifact info (id, cells, grasp pose) as encoded JSON, polled by the page.
latest_info = {"json": b'{"units": "", "artifacts": []}'}
info_lock = threading.Lock()

# Daily record file: one text block per examination session (a mat placed with
# its artefacts on it), separated by dashed lines, with a daily summary at the
# top. The current session appears in the file too, marked "(in progress)", and
# is finalized when the mat is removed - so the last session of the day is in
# the file even if the app is stopped with the mat still on the table.
RECORDS_FILE = "artefact_records.txt"
RECORDS_HEADER_LINE = "=" * 50
# The records state, shared with the web server thread (the clear button), so
# every access goes through the lock like the other shared data above.
records = {
    "history": "",     # finalized session blocks, as already formatted text
    "sessions": 0,     # number of finalized sessions today
    "artefacts": 0,    # artefacts counted in the finalized sessions
    "current": {},     # current session: {artifact_id: {"cells": ..., "pose": ...}}
    "started_at": "",  # when the current session's first artefact appeared
    "units": "",       # "mm" or "m", same as the web page
}
records_lock = threading.Lock()

# The web page served at "/": the two videos side by side, and the artifact
# info panel (cells + grasp poses) at the bottom left, refreshed twice a second.
PAGE_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Automata Vision</title>
<style>
  body { font-family: system-ui, sans-serif; background: #121212; color: #d6d6d6;
         margin: 0; padding: 22px 26px; }
  h2 { margin: 0 0 8px; font-size: 11px; font-weight: 500; color: #8a8a8a;
       text-transform: uppercase; letter-spacing: 0.09em; }
  .videos { display: flex; gap: 22px; align-items: flex-start; flex-wrap: wrap; }
  .videos .panel { flex: 1; min-width: 320px; }
  .videos img { display: block; width: 100%; border: 1px solid #2c2c2c; }
  #info { margin-top: 26px; max-width: 880px; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid #242424;
           white-space: nowrap; }
  th { color: #7a7a7a; font-weight: 500; font-size: 11px;
       text-transform: uppercase; letter-spacing: 0.06em; }
  td.mono { font-family: ui-monospace, monospace; font-variant-numeric: tabular-nums;
            color: #c4c4c4; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%;
         margin-right: 8px; vertical-align: middle; }
  .empty { color: #6f6f6f; font-size: 13px; }
  #clock { position: absolute; top: 20px; right: 26px; color: #6f6f6f; font-size: 12px;
           font-family: ui-monospace, monospace; font-variant-numeric: tabular-nums; }
  .info-head { display: flex; align-items: baseline; gap: 14px; margin-bottom: 8px; }
  .info-head h2 { margin: 0; }
  .muted { color: #6f6f6f; font-size: 12px; }
  #clear { margin-left: auto; background: none; border: 1px solid #333; color: #8a8a8a;
           font-size: 11px; padding: 3px 10px; cursor: pointer; }
  #clear:hover { border-color: #555; color: #c4c4c4; }
</style>
</head>
<body>
<div id="clock"></div>
<div class="videos">
  <div class="panel"><h2>Artefact Container Cells</h2><img src="/aruco"></div>
  <div class="panel"><h2>Grasping Pose</h2><img src="/inference"></div>
</div>
<div id="info">
  <div class="info-head">
    <h2>Artefacts</h2>
    <span id="daily" class="muted"></span>
    <button id="clear" title="Restart today's artefact_records.txt from zero">Clear daily log</button>
  </div>
  <div id="artifacts"><span class="empty">Waiting for data...</span></div>
</div>
<script>
function fmt(value, units) {
  return units === "mm" ? value.toFixed(0) : value.toFixed(3);
}
async function refresh() {
  try {
    const response = await fetch("/data");
    const data = await response.json();
    const units = data.units;
    const r = data.records;
    document.getElementById("daily").textContent =
      r ? "Today: " + r.examinations + " examinations · " + r.artefacts + " artefacts" : "";
    const box = document.getElementById("artifacts");
    if (!data.artifacts.length) {
      box.innerHTML = "<span class='empty'>No artefacts on the table.</span>";
      return;
    }
    let html = "<table><tr><th>Id</th><th>Cells</th>" +
               "<th>Grasp 1 &mdash; x, y, z (" + units + ")</th>" +
               "<th>Grasp 2 &mdash; x, y, z (" + units + ")</th></tr>";
    for (const a of data.artifacts) {
      const p = a.pose;
      const g1 = p ? fmt(p.x_1, units) + ", " + fmt(p.y_1, units) + ", " + fmt(p.z_1, units) : "waiting for depth";
      const g2 = p ? fmt(p.x_2, units) + ", " + fmt(p.y_2, units) + ", " + fmt(p.z_2, units) : "";
      html += "<tr><td><span class='dot' style='background:" + a.color + "'></span>" + a.id + "</td>" +
              "<td>" + (a.cells || "-") + "</td><td class='mono'>" + g1 + "</td><td class='mono'>" + g2 + "</td></tr>";
    }
    html += "</table>";
    box.innerHTML = html;
  } catch (e) {
    // Server briefly unavailable: keep the last table and retry.
  }
}
setInterval(refresh, 500);
refresh();
function tick() {
  document.getElementById("clock").textContent = new Date().toLocaleTimeString();
}
setInterval(tick, 1000);
tick();
document.getElementById("clear").onclick = async function () {
  if (!confirm("Clear today's records? artefact_records.txt restarts from zero.")) return;
  try { await fetch("/clear_history", {method: "POST"}); } catch (e) {}
  refresh();
};
</script>
</body>
</html>
"""


class MJPEGHandler(BaseHTTPRequestHandler):
    """Serve the web page, the two MJPEG streams and the artifact info JSON."""

    def do_GET(self):
        if self.path == "/":
            body = PAGE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/aruco":
            self.send_mjpeg("aruco")
        elif self.path == "/inference":
            self.send_mjpeg("inference")
        elif self.path == "/data":
            with info_lock:
                body = latest_info["json"]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/clear_history":
            # The web page's clear button: restart the daily records from zero.
            # If a mat is on the table right now, its session simply starts
            # again as Examination #1 on the next update.
            with records_lock:
                records["history"] = ""
                records["sessions"] = 0
                records["artefacts"] = 0
                records["current"] = {}
                records["started_at"] = ""
            write_records_file()
            print("[ARUCO] Daily records cleared from the web page")
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def send_mjpeg(self, name):
        """Send the new frames of one stream as an endless MJPEG video."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last_sent = None
        try:
            while True:
                with jpeg_lock:
                    jpeg = latest_jpeg[name]
                # Send each frame only once.
                if jpeg is not None and jpeg is not last_sent:
                    self.wfile.write(b"--frame\r\n")
                    header = "Content-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg)
                    self.wfile.write(header.encode("ascii"))
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    last_sent = jpeg
                time.sleep(0.005)
        except Exception:
            # The browser closed or reloaded the page: just stop this stream.
            pass

    def log_message(self, *args):
        # Do not print a line for every request.
        return


def start_stream_server(port): #start the video stream server in the background
    server = ThreadingHTTPServer(("0.0.0.0", port), MJPEGHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()


def publish_to_stream(image, name="aruco"): #Encode the image as JPEG and give it to one stream
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if ok:
        with jpeg_lock:
            latest_jpeg[name] = buffer.tobytes()


def color_to_css(artifact_id):
    """Return the artifact's palette color as a CSS string like '#rrggbb'."""
    blue, green, red = ARTIFACT_COLORS[artifact_id % len(ARTIFACT_COLORS)]
    return "#%02x%02x%02x" % (red, green, blue)


def publish_info(objects, cells_by_id, camera_type):
    """Refresh the JSON the web page polls: id, color, cells and grasp pose per artifact."""
    artifacts = []
    for item in sorted(objects or [], key=lambda entry: entry["id"]):
        artifact_id = item["id"]
        occupied = cells_by_id.get(artifact_id, {})
        names = [cell_name(col, row) for (col, row) in sorted(occupied.keys(), key=lambda rc: (rc[1], rc[0]))]
        artifacts.append({
            "id": artifact_id,
            "color": color_to_css(artifact_id),
            "cells": " ".join(names),
            "pose": item.get("pose"),
        })
    # Daily counters for the web page: sessions and artefacts, including the
    # session still in progress.
    with records_lock:
        examinations = records["sessions"] + (1 if records["current"] else 0)
        total_artefacts = records["artefacts"] + len(records["current"])
    body = json.dumps({
        "units": "mm" if camera_type == "orbbec" else "m",
        "artifacts": artifacts,
        "records": {"examinations": examinations, "artefacts": total_artefacts},
    }).encode("utf-8")
    with info_lock:
        latest_info["json"] = body


def load_records_history():
    """Reload today's already saved sessions from the records file.

    Called once at startup: a restart of the app keeps counting from where it
    was. The file only restarts from zero with the web page's clear button.
    """
    try:
        with open(RECORDS_FILE, "r") as records_file:
            content = records_file.read()
    except OSError:
        return
    # The saved sessions are everything below the summary header.
    if RECORDS_HEADER_LINE in content:
        history = content.split(RECORDS_HEADER_LINE, 1)[1].lstrip("\n")
    else:
        history = content
    with records_lock:
        records["history"] = history
        records["sessions"] = history.count("Examination #")
        records["artefacts"] = sum(1 for line in history.splitlines() if line.startswith("id "))


def format_grasp_text(pose, units):
    """The two grasp points as one text line, like the web table shows them."""
    if pose is None:
        return "grasp: waiting for depth"
    number = "%.0f" if units == "mm" else "%.3f"
    grasp_1 = ", ".join(number % pose[key] for key in ("x_1", "y_1", "z_1"))
    grasp_2 = ", ".join(number % pose[key] for key in ("x_2", "y_2", "z_2"))
    return "grasp 1: %s | grasp 2: %s" % (grasp_1, grasp_2)


def format_session_block(number, started_at, session, units, in_progress):
    """One examination session as text: dashed title, then one line per artefact."""
    state = " (in progress)" if in_progress else ""
    lines = [
        "-" * 50,
        "Examination #%d - %s%s" % (number, started_at, state),
        "artefacts: %d | coordinates in %s" % (len(session), units),
        "-" * 50,
    ]
    for artifact_id in sorted(session.keys()):
        entry = session[artifact_id]
        cells = entry["cells"] if entry["cells"] else "-"
        lines.append("id %d | cells: %s | %s" % (artifact_id, cells, format_grasp_text(entry["pose"], units)))
    return "\n".join(lines) + "\n"


def write_records_file():
    """Rewrite the whole records file: summary, saved sessions, current session.

    The file is small, so rewriting it completely (safely, via a temp file) is
    the simplest way to keep the summary on top always up to date.
    """
    with records_lock:
        history = records["history"]
        sessions = records["sessions"]
        artefacts = records["artefacts"]
        current = dict(records["current"])
        started_at = records["started_at"]
        units = records["units"]

    if current:
        sessions += 1
        artefacts += len(current)

    content = "ARTEFACT RECORDS - daily log\n"
    content += "Examinations today: %d | Artefacts examined today: %d\n" % (sessions, artefacts)
    content += RECORDS_HEADER_LINE + "\n\n"
    content += history
    if current:
        content += format_session_block(sessions, started_at, current, units, True)

    temp_path = RECORDS_FILE + ".tmp"
    with open(temp_path, "w") as records_file:
        records_file.write(content)
    os.replace(temp_path, RECORDS_FILE)


def save_image(image, path): #Save the image to disk safely (write a temp file, then rename it)
    temp_path = path + ".tmp.png"
    cv2.imwrite(temp_path, image)
    os.replace(temp_path, path)


def draw_grid(image, transform, n_cols, n_rows):
    """Draw the n_cols x n_rows grid lines using the grid->image transform."""
    # Vertical lines (one per column boundary).
    for c in range(n_cols + 1):
        point1 = grid_to_pixel(transform, c, 0)
        point2 = grid_to_pixel(transform, c, n_rows)
        cv2.line(image, point1, point2, (0, 0, 255), 1, cv2.LINE_AA)

    # Horizontal lines (one per row boundary).
    for r in range(n_rows + 1):
        point1 = grid_to_pixel(transform, 0, r)
        point2 = grid_to_pixel(transform, n_cols, r)
        cv2.line(image, point1, point2, (0, 0, 255), 1, cv2.LINE_AA)


def draw_labels(image, transform, n_cols, n_rows):
    """Write the column numbers (1..n_cols) above the top edge and the row
    letters (A, B, ...) to the left of the grid, using the grid transform.
    """
    # Column numbers along the top border.
    for c in range(1, n_cols + 1):
        px, py = grid_to_pixel(transform, c - 0.5, -0.4)
        cv2.putText(image, str(c), (px - 6, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, LABEL_COLOR, 1, cv2.LINE_AA)

    # Row letters along the left border.
    for r in range(1, n_rows + 1):
        letter = chr(ord("A") + r - 1)
        px, py = grid_to_pixel(transform, -0.5, r - 0.5)
        cv2.putText(image, letter, (px - 6, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, LABEL_COLOR, 1, cv2.LINE_AA)


def build_crop_message(corners, n_cols, n_rows):
    """Build the rectified-crop message for the inference node.

    The crop is a straightened image of the grid only (plus CROP_MARGIN_MM on
    every side), whatever the rotation and the tilt of the mat. This way the
    inference node never sees the table around the mat, which BiRefNet could
    segment instead of the fragments.

    The message carries the 3x3 matrix that maps CROP pixels back to FULL-FRAME
    pixels, so the inference node can both warp the frame and convert its results
    back. Returns None if the grid is degenerate (glitch).
    """
    top_left, top_right, bottom_right, bottom_left = corners
    # Size of one cell in image pixels, so the crop keeps the native resolution.
    grid_width = (np.linalg.norm(top_right - top_left) + np.linalg.norm(bottom_right - bottom_left)) / 2
    grid_height = (np.linalg.norm(bottom_left - top_left) + np.linalg.norm(bottom_right - top_right)) / 2
    cell_px = (grid_width / n_cols + grid_height / n_rows) / 2
    if cell_px < 10:
        return None

    margin = int(round(CROP_MARGIN_MM * cell_px / DEFAULT_GRID_CONFIG.cell_size_mm))
    right = margin + int(round(n_cols * cell_px))
    bottom = margin + int(round(n_rows * cell_px))
    crop_corners = np.array([[margin, margin], [right, margin], [right, bottom], [margin, bottom]], dtype=np.float32)
    return {
        "matrix": cv2.getPerspectiveTransform(crop_corners, corners),
        "width": right + margin,
        "height": bottom + margin,
        "margin": margin,
    }


def cell_name(col, row):
    """Return a cell name like 'C3' from 1-based column and row numbers."""
    letter = chr(ord("A") + row - 1)
    return "%s%d" % (letter, col)


def fragment_cells(transform, contour, n_cols, n_rows, threshold, samples):
    """Return a dict {(col, row): coverage} for the cells this fragment occupies.

    The outline is drawn on a small image of the grid, with samples x samples
    pixels per cell: the coverage (0..1) is the filled part of each cell.
    """
    outline = cv2.perspectiveTransform(contour.astype(np.float32), np.linalg.inv(transform))
    mask = np.zeros((n_rows * samples, n_cols * samples), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(outline * samples).astype(np.int32)], 1)

    occupied = {}
    for col in range(1, n_cols + 1):
        for row in range(1, n_rows + 1):
            cell = mask[(row - 1) * samples:row * samples, (col - 1) * samples:col * samples]
            coverage = float(cell.mean())
            if coverage >= threshold:
                occupied[(col, row)] = coverage
    return occupied


def fill_cell(image, poly, color, alpha):
    """Blend a filled polygon onto the image with the given alpha (0..1).

    We only work on the polygon's bounding box, so coloring many cells stays fast.
    """
    x, y, w, h = cv2.boundingRect(poly)
    # Clip the bounding box to the image, just in case.
    x0 = max(x, 0)
    y0 = max(y, 0)
    x1 = min(x + w, image.shape[1])
    y1 = min(y + h, image.shape[0])
    if x1 <= x0 or y1 <= y0:
        return

    roi = image[y0:y1, x0:x1]
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    shifted = (poly - [x0, y0]).astype(np.int32)
    cv2.fillConvexPoly(mask, shifted, 255)

    color_layer = np.zeros_like(roi)
    color_layer[:] = color
    blended = cv2.addWeighted(roi, 1 - alpha, color_layer, alpha, 0)
    # Replace only the pixels inside the cell polygon.
    roi[mask > 0] = blended[mask > 0]


def draw_heatmap(image, transform, cells_by_id):
    """Color the occupied cells. Each artifact keeps its own color (chosen from its
    stable id) and a cell is drawn stronger the more it is covered (heatmap).
    """
    for artifact_id, occupied in cells_by_id.items():
        color = ARTIFACT_COLORS[artifact_id % len(ARTIFACT_COLORS)]
        for (col, row), coverage in occupied.items():
            # The 4 corners of the cell in image pixels.
            p1 = grid_to_pixel(transform, col - 1, row - 1)
            p2 = grid_to_pixel(transform, col, row - 1)
            p3 = grid_to_pixel(transform, col, row)
            p4 = grid_to_pixel(transform, col - 1, row)
            poly = np.array([p1, p2, p3, p4], dtype=np.int32)
            fill_cell(image, poly, color, MAX_ALPHA * coverage)


def transform_item(item, matrix):
    """Copy of an artifact with its outline and grasp points mapped through a 3x3 matrix."""
    moved = dict(item)
    moved["contour"] = cv2.perspectiveTransform(item["contour"].astype(np.float32), matrix)
    moved["grasp"] = cv2.perspectiveTransform(item["grasp"].astype(np.float32), matrix)
    return moved


def draw_grasps(image, items, matrix):
    """Draw outline, grasp segment and id of each artifact. The matrix maps them to the image."""
    for item in items:
        if item["misses"] > MAX_MISSES_DRAWN:
            continue
        color = ARTIFACT_COLORS[item["id"] % len(ARTIFACT_COLORS)]
        moved = transform_item(item, matrix)
        contour = np.round(moved["contour"]).astype(np.int32)
        point_1, point_2, center = np.round(moved["grasp"][:, 0]).astype(int).tolist()
        cv2.drawContours(image, [contour], -1, color, 2, cv2.LINE_AA)
        cv2.circle(image, center, 6, color, 2, cv2.LINE_AA)
        cv2.line(image, point_1, point_2, color, 2, cv2.LINE_AA)
        cv2.circle(image, point_1, 7, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, point_2, 7, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(image, str(item["id"]), (center[0] + 10, center[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def draw_grasp_view(frame, crop, outlines, n_cols, n_rows):
    """The live frame straightened on the grid, with the grasps drawn on it.

    The outlines are in grid coordinates (cells), so they stay on the fragments
    also while the mat moves.
    """
    size = (crop["width"], crop["height"])
    view = cv2.warpPerspective(frame, crop["matrix"], size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    margin = crop["margin"]
    cells_to_view = np.array([
        [(crop["width"] - 2 * margin) / n_cols, 0.0, margin],
        [0.0, (crop["height"] - 2 * margin) / n_rows, margin],
        [0.0, 0.0, 1.0],
    ])
    draw_grasps(view, outlines.values(), cells_to_view)
    return view


def start_aruco(*, frame_queue, parameters_queue, objects_queue=None, crop_queue=None, verbose=False, sleep=0.0, camera_type="realsense"):
    """ArUco node: read color frames, detect the markers, draw the grid overlay.

    It serves a web page at http://localhost:8090 with two live videos (the
    grid view and the grasp view) plus a realtime panel with each artifact's
    occupied cells and grasp pose, and saves aruco_result.png every few seconds.
    It also colors the grid cells occupied by each artifact (using the outlines
    sent by the inference node).

    Args:
        frame_queue: queue with (color image, reduced depth image) from the camera.
        parameters_queue: camera intrinsics (not used yet, needed later for 3D).
        objects_queue: [{"id": artifact_id, "contour": outline, "grasp": points,
            "misses": count, "pose": ...}, ...] from the inference node,
            full-frame coords, tagged with the artifact's stable id so a cell's
            color/occupancy stays linked to one physical artifact; the pose is
            shown on the web page.
        crop_queue: where to send the grid's rectified crop so the inference
            node's crop follows the grid instead of being static.
        verbose: print debug information.
        sleep: time to wait between iterations.
        camera_type: "realsense" or "orbbec".
    """
    # Build the ArUco detector for our dictionary.
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DEFAULT_ARUCO_CONFIG.dictionary))
    detector_params = cv2.aruco.DetectorParameters()
    # Refine the marker corners to sub-pixel precision: this makes the detected
    # corners much steadier and reduces the small jumps frame to frame.
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, detector_params)

    # Start the web server (page + the two video streams + artifact info).
    start_stream_server(STREAM_PORT)
    print("[ARUCO] Live view available at http://localhost:%d" % STREAM_PORT)

    # Reload today's records so a restart keeps counting from where it was.
    load_records_history()

    n_cols = DEFAULT_GRID_CONFIG.n_cols
    n_rows = DEFAULT_GRID_CONFIG.n_rows

    grid = GridFilter()  # last good grid (kept so the overlay stays stable)
    mat_plane = None     # last good plane of the mat, from the depth
    frames_without_markers = 0  # consecutive frames with no marker detected at all
    grid_lost = False           # True after the mat was judged removed (no markers for a while)
    last_snapshot = 0.0
    objects = None            # latest [{"id":.., "contour":..}] from inference (full-frame)
    objects_dirty = False     # True when a new outlines payload arrived
    settle_until = 0.0        # until this time every id's cells are recomputed (the mat moved)
    cells_by_id = {}          # cached: {artifact_id: {(col, row): coverage}}
    outlines = {}             # {artifact_id: item with outline and grasp in grid coordinates}
    last_sent_corners = None  # grid corners (image px) of the last crop sent to inference

    while True:
        if frame_queue.empty():
            time.sleep(sleep)
            continue

        # Process one frame. Any unexpected error here is caught below so a
        # single bad frame can never kill the process (and freeze the stream).
        try:
            frame, depth = frame_queue.get()

            # Pick up the latest fragment outlines from the inference node (if any).
            if objects_queue is not None and not objects_queue.empty():
                objects = objects_queue.get()
                objects_dirty = True

            # Detect the markers on the gray version of the image.
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detector.detectMarkers(gray)

            image = frame.copy()
            if ids is not None:
                # At least one marker is visible, so the mat is there.
                frames_without_markers = 0
                grid_lost = False

                # Draw only the marker outlines, not the ID numbers (pass None
                # instead of ids so OpenCV does not print the id over the marker).
                cv2.aruco.drawDetectedMarkers(image, corners, None)
                if verbose:
                    print("[ARUCO] Detected markers:", ids.flatten().tolist())

                # When the mat really moved, the cells of every artifact must be
                # computed again. Small changes never touch them: this is what
                # keeps a placed artifact from changing cells by itself.
                measured, mat_plane = find_grid_corners(
                    corners, ids.flatten().tolist(), depth, frame.shape[1], mat_plane)
                if measured is not None and grid.update(measured):
                    settle_until = time.time() + SETTLE_S
            else:
                if verbose:
                    print("[ARUCO] No markers detected")

                # No marker at all: if it lasts long enough, the mat was removed.
                # Forget the grid (the overlay disappears from the web page) and
                # tell the inference node once, so it resets the artifact ids.
                frames_without_markers += 1
                if frames_without_markers >= GRID_LOST_FRAMES and not grid_lost:
                    grid_lost = True
                    grid.reset()
                    cells_by_id = {}
                    outlines = {}
                    # Force an unconditional crop send when the grid comes back,
                    # so the inference node also learns the grid returned.
                    last_sent_corners = None
                    print("[ARUCO] No markers for a while - mat removed")

                    # The mat is gone: finalize the examination session in the
                    # daily records file (if any artefact was seen).
                    with records_lock:
                        if records["current"]:
                            records["sessions"] += 1
                            block = format_session_block(
                                records["sessions"], records["started_at"],
                                records["current"], records["units"], False,
                            )
                            records["history"] += block + "\n"
                            records["artefacts"] += len(records["current"])
                            records["current"] = {}
                            records["started_at"] = ""
                            print("[ARUCO] Examination #%d saved to %s" % (records["sessions"], RECORDS_FILE))
                    write_records_file()
                    if crop_queue is not None:
                        if crop_queue.full():
                            try:
                                crop_queue.get_nowait()
                            except Exception:
                                pass
                        crop_queue.put({"grid_lost": True})

            # Draw the last known grid (stays on screen even if a marker is missed).
            transform = grid.transform()
            crop = None
            if transform is not None:
                crop = build_crop_message(grid.corners, n_cols, n_rows)
                draw_grid(image, transform, n_cols, n_rows)
                draw_labels(image, transform, n_cols, n_rows)

                # Tell the inference node where the grid is, so its crop follows
                # the grid. Sent only when a corner really moved. Freshest wins:
                # a stale crop the inference did not consume yet is replaced,
                # never left in the queue to be applied late.
                if crop_queue is not None and crop is not None:
                    if last_sent_corners is None or largest_distance(last_sent_corners, grid.corners) > CROP_CHANGE_PX:
                        if crop_queue.full():
                            try:
                                crop_queue.get_nowait()
                            except Exception:
                                pass
                        crop_queue.put(crop)
                        last_sent_corners = grid.corners
                        # Also a slow move must update the cells.
                        settle_until = time.time() + SETTLE_S
                        if verbose:
                            print("[ARUCO] New crop sent: %dx%d px" % (crop["width"], crop["height"]))

                # Update which cells each artifact occupies, when new outlines
                # arrive. An artifact already there keeps its cells untouched,
                # unless the mat moved.
                if objects is not None and objects_dirty:
                    current_ids = set(item["id"] for item in objects)

                    # Drop cells for artifacts no longer being tracked (removed).
                    for stale_id in list(cells_by_id.keys()):
                        if stale_id not in current_ids:
                            del cells_by_id[stale_id]
                            del outlines[stale_id]

                    mat_moved = time.time() < settle_until
                    for item in objects:
                        new_item = item["id"] not in cells_by_id
                        if new_item or mat_moved:
                            cells_by_id[item["id"]] = fragment_cells(
                                transform, item["contour"], n_cols, n_rows,
                                DEFAULT_GRID_CONFIG.occupancy_threshold,
                                DEFAULT_GRID_CONFIG.coverage_samples,
                            )
                        # The outlines are a bit late: while the mat moves keep the
                        # old ones, which follow the grid.
                        if new_item or not mat_moved:
                            outlines[item["id"]] = transform_item(item, np.linalg.inv(transform))

                    objects_dirty = False

                # Color the occupied cells every frame, following the current grid.
                draw_heatmap(image, transform, cells_by_id)

            # Keep the daily records' current session up to date: every artefact
            # seen in this session, with its latest cells and grasp pose. Not
            # while the mat is judged removed: right after that, "objects" still
            # holds the last artefacts for a moment (until the inference node's
            # reset arrives), and they must not restart a session by mistake.
            if objects and not grid_lost:
                with records_lock:
                    records["units"] = "mm" if camera_type == "orbbec" else "m"
                    if not records["current"]:
                        records["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    for item in objects:
                        occupied = cells_by_id.get(item["id"], {})
                        names = [cell_name(col, row) for (col, row) in sorted(occupied.keys(), key=lambda rc: (rc[1], rc[0]))]
                        records["current"][item["id"]] = {"cells": " ".join(names), "pose": item.get("pose")}

            # Second video: the straightened mat with the grasps. Without a grid
            # it is the whole frame.
            if crop is not None:
                view = draw_grasp_view(frame, crop, outlines, n_cols, n_rows)
            else:
                view = frame.copy()
                draw_grasps(view, objects or [], np.eye(3))

            # Send the images to the live streams every frame, and refresh the
            # info panel (cells + grasp poses) the web page polls.
            publish_to_stream(image, "aruco")
            publish_to_stream(view, "inference")
            publish_info(objects, cells_by_id, camera_type)

            # Save a snapshot to disk only every few seconds.
            now = time.time()
            if now - last_snapshot >= SNAPSHOT_INTERVAL_S:
                save_image(image, "aruco_result.png")
                # Keep the records file fresh too (the current session is in it,
                # marked "in progress", so nothing is lost if the app stops).
                write_records_file()
                last_snapshot = now
                # Print the occupied cells for each artifact (no percentages),
                # sorted by id so the same artifact always prints on the same line.
                for artifact_id in sorted(cells_by_id.keys()):
                    occupied = cells_by_id[artifact_id]
                    names = [cell_name(col, row) for (col, row) in sorted(occupied.keys(), key=lambda rc: (rc[1], rc[0]))]
                    print("[ARUCO] Reperto %d: %s" % (artifact_id, " ".join(names)))
        except Exception as error:
            # Log the problem and keep going with the next frame.
            print("[ARUCO] Skipping a frame after an error:", error)

        if sleep > 0:
            time.sleep(sleep)
