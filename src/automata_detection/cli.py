import argparse
from multiprocessing import Process, Queue

from .aruco import start_aruco
from .inference import start_inference
from .mqtt import mqtt_node


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automata object detection with depth camera and MQTT")

    parser.add_argument("--camera-type", type=str, default="realsense", choices=["realsense", "orbbec"], help="Type of depth camera to use")
    parser.add_argument("--stream-width", type=int, default=1920, help="Width of the RGB stream")
    parser.add_argument("--stream-height", type=int, default=1080, help="Height of the RGB stream")
    parser.add_argument("--mqtt-host", type=str, default="192.168.139.70", help="MQTT broker host")
    parser.add_argument("--mqtt-port", type=int, default=1883, help="MQTT broker port")
    parser.add_argument("--mqtt-user", type=str, default="mqtt", help="MQTT username")
    parser.add_argument("--mqtt-password", type=str, default="Vn370gi@lo#T", help="MQTT password")
    parser.add_argument("--mqtt-status-topic", type=str, default="automata/subsystem/vision/status", help="MQTT topic for status updates")
    parser.add_argument("--mqtt-results-topic", type=str, default="automata/subsystem/vision/response", help="MQTT topic for capture results")
    parser.add_argument("--mqtt-command-topic", type=str, default="automata/subsystem/vision/event", help="MQTT topic for the orchestrator events")
    parser.add_argument("--capture-frames", type=int, default=10, help="Consecutive inference cycles with a clear view needed by a capture")
    parser.add_argument("--inference-sleep", type=float, default=0.01, help="Sleep time between inference iterations")
    parser.add_argument("--verbose", action="store_true", help="Print detailed debug information")

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    # Import the appropriate camera module based on camera type
    if args.camera_type == "realsense":
        from .camera import read_camera
        camera_name = "RealSense"
    elif args.camera_type == "orbbec":
        from .camera_orbbec import read_camera
        camera_name = "Orbbec"
    else:
        raise ValueError(f"Unknown camera type: {args.camera_type}")

    if args.verbose:
        print(f"[CLI] Using {camera_name} camera")

    frame_queue = Queue(maxsize=1)
    parameters_queue = Queue(maxsize=1)
    send_queue = Queue()   # (kind, message) from inference to MQTT
    event_queue = Queue()  # orchestrator events from MQTT to inference

    # Queues that feed the ArUco node (so it does not steal frames/intrinsics
    # from the inference process, which has its own queues).
    aruco_frame_queue = Queue(maxsize=1)
    aruco_parameters_queue = Queue(maxsize=1)

    # Fragment outlines from inference to the ArUco node, used to color the
    # occupied grid cells. maxsize=1 so only the freshest result is kept.
    objects_queue = Queue(maxsize=1)

    # Grid bounding box from the ArUco node to inference, so the crop that
    # BiRefNet runs on follows the grid instead of being static.
    crop_queue = Queue(maxsize=1)

    # Annotated inference frames (what result.png shows) from inference to the
    # ArUco node, which serves them as a second video on the web page.
    result_frame_queue = Queue(maxsize=1)

    read_process = Process(
        target=read_camera,
        kwargs={
            "width": args.stream_width,
            "height": args.stream_height,
            "frame_queue": frame_queue,
            "parameters_queue": parameters_queue,
            "aruco_frame_queue": aruco_frame_queue,
            "aruco_parameters_queue": aruco_parameters_queue,
            "verbose": args.verbose,
        },
    )

    send_process = Process(
        target=mqtt_node,
        kwargs={
            "host": args.mqtt_host,
            "port": args.mqtt_port,
            "status_topic": args.mqtt_status_topic,
            "results_topic": args.mqtt_results_topic,
            "command_topic": args.mqtt_command_topic,
            "send_queue": send_queue,
            "event_queue": event_queue,
            "username": args.mqtt_user,
            "password": args.mqtt_password,
            "verbose": args.verbose,
        },
    )

    inference_process = Process(
        target=start_inference,
        kwargs={
            "frame_queue": frame_queue,
            "parameters_queue": parameters_queue,
            "send_queue": send_queue,
            "event_queue": event_queue,
            "capture_frames": args.capture_frames,
            "objects_queue": objects_queue,
            "crop_queue": crop_queue,
            "result_frame_queue": result_frame_queue,
            "verbose": args.verbose,
            "sleep": args.inference_sleep,
            "camera_type": args.camera_type,
        },
    )

    aruco_process = Process(
        target=start_aruco,
        kwargs={
            "frame_queue": aruco_frame_queue,
            "parameters_queue": aruco_parameters_queue,
            "objects_queue": objects_queue,
            "crop_queue": crop_queue,
            "result_frame_queue": result_frame_queue,
            "verbose": args.verbose,
            "sleep": args.inference_sleep,
            "camera_type": args.camera_type,
        },
    )

    read_process.start()
    send_process.start()
    inference_process.start()
    aruco_process.start()
    inference_process.join()
