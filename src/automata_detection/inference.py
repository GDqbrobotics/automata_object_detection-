import os
import time
import threading
from multiprocessing import Queue
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from .camera import DEFAULT_CAMERA_CONFIG, ImageCropper
from .model import extract_object, load_model
from .mqtt import MQTTClient
from .pose import find_min_segment, pixel2pose
from .tracking import ObjectTracker
import time
import random

CAPTURES_DIR = "captures"


class InferenceState:
    INITIALIZING = "initializing"
    READY = "ready"
    CAPTURING = "capturing"
    DETECTING = "detecting"  # New state: detecting objects for general capture


class CaptureSession:
    """Manages a capture session - collects frames and computes averaged poses."""
    
    def __init__(self, target_object_id: Optional[int] = None, num_frames: int = 10, verbose: bool = False):
        self.target_object_id = target_object_id
        self.num_frames = num_frames
        self.verbose = verbose
        self.frames_collected = 0
        self.accumulated_poses: Dict[int, List[Dict[str, float | int]]] = {}
        # Store frame data for each object to save cropped images later
        # obj_id -> List of (frame, contour, segment_p1, segment_p2, cx, cy)
        self.object_frame_data: Dict[int, List[Tuple[np.ndarray, np.ndarray, Tuple[int, int], Tuple[int, int], int, int]]] = {}
        self.clear_captures()  # Clear previous captures on initialization
        
    def add_frame_results(self, results: List[Dict[str, float | int]],
                          frame: np.ndarray,
                          contours_data: List[Tuple[np.ndarray, Tuple[int, int], Tuple[int, int], int, int]],
                          object_ids: List[int]) -> bool:
        """Add results from one frame. Returns True if capture is complete."""
        self.frames_collected += 1

        for pose in results:
            detection_index = int(pose["object_number"])
            contour_data = contours_data[detection_index]
            obj_id = object_ids[detection_index]
            # If target_object_id is specified, only collect for that object
            if self.target_object_id is not None and obj_id != self.target_object_id:
                continue
                
            if obj_id not in self.accumulated_poses:
                self.accumulated_poses[obj_id] = []
            tracked_pose = dict(pose)
            tracked_pose["object_number"] = obj_id
            previous_pose = self.accumulated_poses[obj_id][-1] if self.accumulated_poses[obj_id] else None
            if previous_pose is not None:
                direct_distance = sum(
                    (float(tracked_pose[f"{axis}_1"]) - float(previous_pose[f"{axis}_1"])) ** 2
                    + (float(tracked_pose[f"{axis}_2"]) - float(previous_pose[f"{axis}_2"])) ** 2
                    for axis in ("x", "y", "z")
                )
                swapped_distance = sum(
                    (float(tracked_pose[f"{axis}_2"]) - float(previous_pose[f"{axis}_1"])) ** 2
                    + (float(tracked_pose[f"{axis}_1"]) - float(previous_pose[f"{axis}_2"])) ** 2
                    for axis in ("x", "y", "z")
                )
                if swapped_distance < direct_distance:
                    for axis in ("x", "y", "z"):
                        tracked_pose[f"{axis}_1"], tracked_pose[f"{axis}_2"] = (
                            tracked_pose[f"{axis}_2"],
                            tracked_pose[f"{axis}_1"],
                        )
            self.accumulated_poses[obj_id].append(tracked_pose)
            
            # Store frame data for cropping later
            if obj_id not in self.object_frame_data:
                self.object_frame_data[obj_id] = []
            self.object_frame_data[obj_id].append((frame.copy(), *contour_data))
            
        if self.verbose:
            print(f"[CAPTURE] Collected frame {self.frames_collected}/{self.num_frames}, "
                  f"objects: {list(self.accumulated_poses.keys())}")
        
        return self.frames_collected >= self.num_frames
    
    def get_averaged_results(self) -> List[Dict[str, float | int]]:
        """Compute averaged poses from all collected frames."""
        averaged = []
        for obj_id in sorted(self.accumulated_poses):
            poses = self.accumulated_poses[obj_id]
            if not poses:
                continue
                
            # Average all coordinate fields
            avg_pose: Dict[str, float | int] = {"object_number": obj_id}
            for key in ["x_1", "y_1", "z_1", "x_2", "y_2", "z_2"]:
                values = [p[key] for p in poses if key in p and p[key] != 0]
                if values:
                    avg_pose[key] = sum(values) / len(values)
                else:
                    avg_pose[key] = 0.0
            averaged.append(avg_pose)
            
        if self.verbose:
            print(f"[CAPTURE] Averaged results: {averaged}")
        return averaged

    def clear_captures(self) -> None:
        os.makedirs(CAPTURES_DIR, exist_ok=True)

        # Clear previous captured images in the directory
        for filename in os.listdir(CAPTURES_DIR):
            file_path = os.path.join(CAPTURES_DIR, filename)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
            except Exception as e:
                print(f"[CAPTURE] Warning: Could not delete {file_path}: {e}")
        
    def save_cropped_images(self, base_frame: np.ndarray) -> List[str]:
        """Save cropped images for each captured object.
        
        Args:
            base_frame: The original full frame (before cropping) for coordinate mapping
            
        Returns:
            List of saved file paths
        """
        os.makedirs(CAPTURES_DIR, exist_ok=True)
        saved_paths = []

        self.clear_captures()  # Clear previous captures before saving new ones

        for obj_id, frame_data_list in self.object_frame_data.items():
            if not frame_data_list:
                continue
                
            # Use the middle frame for the best representation
            mid_idx = len(frame_data_list) // 2
            frame, contour, segment_p1, segment_p2, cx, cy = frame_data_list[mid_idx]
            
            # Compute bounding box of the contour
            x, y, w, h = cv2.boundingRect(contour)
            
            # Add some padding around the object
            padding = 10
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(base_frame.shape[1], x + w + padding)
            y2 = min(base_frame.shape[0], y + h + padding)
            
            # Crop the object region
            cropped = base_frame[y1:y2, x1:x2]
            
            if cropped.size == 0:
                if self.verbose:
                    print(f"[CAPTURE] Warning: Empty crop for object {obj_id}")
                continue
            
            # Save as JPG
            filename = f"{obj_id}.jpg"
            filepath = os.path.join(CAPTURES_DIR, filename)
            
            cv2.imwrite(filepath, cropped)
            saved_paths.append(filepath)
            
            if self.verbose:
                print(f"[CAPTURE] Saved cropped image for object {obj_id}: {filepath} ({cropped.shape})")
        
        return saved_paths
    
    def is_complete(self) -> bool:
        return self.frames_collected >= self.num_frames


def run_detection(frame: np.ndarray, cropper: ImageCropper, model, tracker: Optional[ObjectTracker] = None) -> Tuple[List[int], List[Tuple[np.ndarray, Tuple[int, int], Tuple[int, int], int, int]], np.ndarray]:
    """Run object detection on a frame and return detected object IDs, contours data, and annotated image.
    
    Returns:
        Tuple of (object_ids, contours_data, cv_image)
        object_ids: List of sequential object IDs (0, 1, 2, ...)
        contours_data: List of (contour, segment_p1, segment_p2, cx, cy)
        cv_image: Annotated image for debug
    """
    base_image = Image.fromarray(frame)
    base_image = cropper.crop(base_image)
    
    annotated_image, _ = extract_object(model, base_image)
    cv_image = np.array(annotated_image.convert("RGBA"))
    cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGBA2BGRA)
    
    _, thresholded = cv2.threshold(cv_image[:, :, 3], 254, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresholded, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    
    object_ids = []
    contours_data = []
    for contour in contours:
        if contour.size < 300 or contour.size > 1000:
            continue
        
        M = cv2.moments(contour)
        if M["m00"] == 0:
            continue
        
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        cv2.drawContours(cv_image, [contour], -1, (255, 0, 0, 255), 2)
        cv2.circle(cv_image, (cx, cy), 6, (0, 255, 0, 255), 2)
        
        segment_p1, segment_p2 = find_min_segment(cx, cy, contour)
        cv2.line(cv_image, segment_p1, segment_p2, (0, 255, 0), 2)
        cv2.circle(cv_image, segment_p1, 7, (0, 255, 255), -1)
        cv2.circle(cv_image, segment_p2, 7, (0, 255, 255), -1)
        
        contours_data.append((contour, segment_p1, segment_p2, cx, cy))
    
    if tracker is None:
        # Generate timestamp-based object IDs like the simulation
        object_ids = []
        for _ in range(len(contours_data)):
            timestamp = int(time.time() * 1000000) % 1_000_000  # microseconds % 1M
            random_suffix = random.randint(1000, 9999)
            object_ids.append(f"{timestamp}{random_suffix:04d}")

        # Update tracker with new IDs
        object_tracker.update_ids(object_ids, [(data[3], data[4]) for data in contours_data])
    else:
        object_ids = tracker.update([(data[3], data[4]) for data in contours_data])

    return object_ids, contours_data, cv_image


def start_inference(*, frame_queue: Queue, parameters_queue: Queue, send_queue: Queue = None, 
                    verbose: bool = False, sleep: float = 0.0, depth_height: int = 720, 
                    depth_width: int = 1280, camera_type: str = "realsense",
                    mqtt_host: str = "192.168.139.70", mqtt_port: int = 1883,
                    mqtt_user: str = "mqtt", mqtt_password: str = "Vn370gi@lo#T",
                    mqtt_status_topic: str = "/status", mqtt_results_topic: str = "/results",
                    mqtt_command_topic: str = "/command", capture_frames: int = 10) -> None:
    """
    Main inference loop with MQTT state machine.
    
    States:
    - INITIALIZING: Starting up, loading model, connecting to camera
    - READY: Model loaded, camera running, waiting for capture command
    - DETECTING: Detecting objects for general capture (no object_id specified)
    - CAPTURING: Collecting N frames, computing averaged poses, saving cropped images
    
    MQTT Topics:
    - /status: Publishes {"status": "INITIALIZING|READY|DETECTING|CAPTURING"}
    - /results: Publishes object_points messages (one per object) and objects_detected message
    - /command: Subscribes to {"event": "capture", "object_id": optional}
    """
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device=device)

    cropper = ImageCropper(
        DEFAULT_CAMERA_CONFIG.crop_width,
        DEFAULT_CAMERA_CONFIG.crop_height,
        DEFAULT_CAMERA_CONFIG.crop_starting_row,
        DEFAULT_CAMERA_CONFIG.crop_starting_col,
    )

    depth_intrinsics = None
    extrinsic = None
    
    # MQTT Client for status/results publishing and command subscription
    mqtt_client = MQTTClient(
        host=mqtt_host,
        port=mqtt_port,
        status_topic=mqtt_status_topic,
        results_topic=mqtt_results_topic,
        command_topic=mqtt_command_topic,
        username=mqtt_user,
        password=mqtt_password,
        verbose=verbose,
    )
    
    # State management
    current_state = InferenceState.INITIALIZING
    capture_session: Optional[CaptureSession] = None
    object_tracker = ObjectTracker()
    state_lock = threading.Lock()
    latest_command: Optional[Dict] = None
    command_lock = threading.Lock()
    
    # State for handling general capture (detect objects first)
    pending_general_capture = False
    detected_object_ids: List[int] = []
    detected_contours_data: List[Tuple[np.ndarray, Tuple[int, int], Tuple[int, int], int, int]] = []
    
    def handle_command(payload: Dict):
        """Callback for incoming MQTT commands."""
        nonlocal latest_command
        with command_lock:
            latest_command = payload
        if verbose:
            print(f"[INFERENCE] Received command: {payload}")
    
    mqtt_client.set_command_callback(handle_command)
    mqtt_client.connect()
    
    # Publish initial status
    mqtt_client.publish_status(InferenceState.INITIALIZING)
    
    # Wait for camera parameters (especially for Orbbec)
    print("[INFERENCE] Waiting for camera parameters...")
    param_timeout = time.time() + 10
    while camera_type == "orbbec" and (depth_intrinsics is None or extrinsic is None):
        if not parameters_queue.empty():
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
            print("[INFERENCE] Camera parameters received")
            break
        if time.time() > param_timeout:
            print("[INFERENCE] Warning: Camera parameters not received within timeout")
            break
        time.sleep(0.1)
    
    # Transition to READY state
    with state_lock:
        current_state = InferenceState.READY
    mqtt_client.publish_status(InferenceState.READY)
    print("[INFERENCE] System READY - waiting for capture commands")
    
    try:
        while True:
            # Process incoming commands
            with command_lock:
                command = latest_command
                latest_command = None
            
            if command:
                event = command.get("event", "").lower()
                if "capture" in event:
                    requested_object_id = command.get("object_id")
                    if isinstance(requested_object_id, str):
                        object_id_text = requested_object_id.removeprefix("object_")
                        if not object_id_text.isdecimal():
                            print(f"[INFERENCE] Ignoring invalid object_id: {requested_object_id}")
                            continue
                        object_id = int(object_id_text)
                    elif isinstance(requested_object_id, int) and not isinstance(requested_object_id, bool):
                        object_id = requested_object_id
                    elif requested_object_id is None:
                        object_id = None
                    else:
                        print(f"[INFERENCE] Ignoring invalid object_id: {requested_object_id}")
                        continue
                    with state_lock:
                        if current_state == InferenceState.READY:
                            if object_id is None:
                                # General capture: need to detect objects first
                                pending_general_capture = True
                                print(f"[INFERENCE] General capture requested - will detect objects first")
                            else:
                                # Specific object capture: start directly
                                current_state = InferenceState.CAPTURING
                                capture_session = CaptureSession(
                                    target_object_id=object_id,
                                    num_frames=capture_frames,
                                    verbose=verbose
                                )
                                mqtt_client.publish_status(InferenceState.CAPTURING)
                                print(f"[INFERENCE] Starting CAPTURING phase for object_id={object_id} ({capture_frames} frames)")
                        else:
                            print(f"[INFERENCE] Ignoring capture command - current state: {current_state}")
            
            # Get frame from camera
            if frame_queue.empty():
                time.sleep(sleep)
                continue
            
            frame, depth = frame_queue.get()
            # Keep a copy of the original full frame for cropping
            original_frame = frame.copy()
            coeff_height = 1.0# * depth_height / frame.shape[0]
            coeff_width = 1.0# * depth_width / frame.shape[1]
            
            # Handle DETECTING state - run detection to find all objects
            with state_lock:
                state = current_state
            
            if state == InferenceState.READY and pending_general_capture:
                # Switch to DETECTING state and run detection on this frame
                with state_lock:
                    current_state = InferenceState.DETECTING
                mqtt_client.publish_status(InferenceState.DETECTING)
                print("[INFERENCE] DETECTING objects...")
                
                # Run detection
                detected_object_ids, detected_contours_data, cv_image = run_detection(
                    frame, cropper, model, object_tracker
                )
                
                if detected_object_ids:
                    # Publish objects_detected message
                    detected_object_ids.sort()
                    # mqtt_client.publish_objects_detected(detected_object_ids)
                    print(f"[INFERENCE] Detected {len(detected_object_ids)} objects: {detected_object_ids}")
                    
                    # Start CAPTURING for all detected objects
                    with state_lock:
                        current_state = InferenceState.CAPTURING
                        capture_session = CaptureSession(
                            target_object_id=None,  # Capture all detected objects
                            num_frames=capture_frames,
                            verbose=verbose
                        )
                    mqtt_client.publish_status(InferenceState.CAPTURING)
                    print(f"[INFERENCE] Starting CAPTURING phase for all {len(detected_object_ids)} objects ({capture_frames} frames)")
                    pending_general_capture = False
                else:
                    print("[INFERENCE] No objects detected - returning to READY")
                    with state_lock:
                        current_state = InferenceState.READY
                    mqtt_client.publish_status(InferenceState.READY)
                    pending_general_capture = False
                
                # Save debug image and continue to next frame
                cv2.imwrite("result.png", cv_image)
                if sleep > 0:
                    time.sleep(sleep)
                continue
            
            # Normal frame processing for CAPTURING or READY state
            base_image = Image.fromarray(frame)
            base_image = cropper.crop(base_image)
            
            if verbose:
                print("[INFERENCE] Inference on image of size", base_image.size)
            
            # Run object detection
            annotated_image, _ = extract_object(model, base_image)
            cv_image = np.array(annotated_image.convert("RGBA"))
            cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGBA2BGRA)
            
            _, thresholded = cv2.threshold(cv_image[:, :, 3], 254, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(thresholded, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
            
            results = []
            contours_data = []  # Store contour data for cropping later
            for contour in contours:
                if contour.size < 300 or contour.size > 1000:
                    continue
                
                M = cv2.moments(contour)
                if M["m00"] == 0:
                    continue
                
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.drawContours(cv_image, [contour], -1, (255, 0, 0, 255), 2)
                cv2.circle(cv_image, (cx, cy), 6, (0, 255, 0, 255), 2)
                
                segment_p1, segment_p2 = find_min_segment(cx, cy, contour)
                cv2.line(cv_image, segment_p1, segment_p2, (0, 255, 0), 2)
                cv2.circle(cv_image, segment_p1, 7, (0, 255, 255), -1)
                cv2.circle(cv_image, segment_p2, 7, (0, 255, 255), -1)
                
                results.append({"1": segment_p1, "2": segment_p2})
                # Store data needed for cropping: contour, segment points, centroid
                contours_data.append((contour, segment_p1, segment_p2, cx, cy))

            # Generate timestamp-based object IDs like the simulation
            object_ids = []
            for _ in range(len(contours_data)):
                timestamp = int(time.time() * 1000000) % 1_000_000  # microseconds % 1M
                random_suffix = random.randint(1000, 9999)
                object_ids.append(f"{timestamp}{random_suffix:04d}")

            # Update tracker with new IDs
            object_tracker.update_ids(object_ids, [(data[3], data[4]) for data in contours_data])
            
            # Convert pixel coordinates to 3D poses
            filtered_depth = cv2.medianBlur(depth, 5)
            filtered_depth = cv2.medianBlur(filtered_depth, 5)
            message = pixel2pose(
                results, filtered_depth, coeff_height, coeff_width, 
                camera_type=camera_type, depth_intrinsics=depth_intrinsics, extrinsic=extrinsic
            )
            
            # Handle capturing state
            with state_lock:
                state = current_state
                session = capture_session
            
            if state == InferenceState.CAPTURING and session and message:
                # Pass both message and contour data for frame storage
                capture_complete = session.add_frame_results(message, cv_image, contours_data, object_ids)
                
                if capture_complete:
                    mqtt_client.publish_objects_detected(object_ids)
                    # Compute averaged results and publish
                    averaged_results = session.get_averaged_results()
                    mqtt_client.publish_results(averaged_results)
                    
                    # Save cropped images for each captured object
                    saved_images = session.save_cropped_images(cv2.cvtColor(np.array(base_image.convert("RGBA")), cv2.COLOR_RGBA2BGRA))
                    if saved_images and verbose:
                        print(f"[INFERENCE] Saved {len(saved_images)} cropped object images to {CAPTURES_DIR}/")
                    
                    # Return to READY state
                    with state_lock:
                        current_state = InferenceState.READY
                        capture_session = None
                    mqtt_client.publish_status(InferenceState.READY)
                    print("[INFERENCE] Capture complete - returned to READY state")
            
            # Save debug image
            cv2.imwrite("result.png", cv_image)
            
            if sleep > 0:
                time.sleep(sleep)
                
    except KeyboardInterrupt:
        print("[INFERENCE] Interrupted")
    except Exception as e:
        print(f"[INFERENCE] Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        mqtt_client.disconnect()
        print("[INFERENCE] Shutdown complete")