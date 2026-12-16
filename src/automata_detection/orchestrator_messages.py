"""Messages exchanged with the orchestrator, and the state of one capture."""

# States sent on the status topic.
INITIALIZING = "initializing"
READY = "ready"
DETECTING = "detecting"  # general capture: waiting for a clear view of the table
CAPTURING = "capturing"  # measuring the artifacts

# A capture gives up after MAX_CYCLES_FACTOR * num_cycles inference cycles, if the
# view of the table never stays clear long enough.
MAX_CYCLES_FACTOR = 10


def status_message(state):
    return {"state": state}


def objects_detected_message(object_ids):
    return {"type": "objects_detected", "objects": list(object_ids), "count": len(object_ids)}


def object_points_message(object_id, pose):
    # The poses are in millimeters, the orchestrator expects meters.
    point_1 = [pose["x_1"] / 1000.0, pose["y_1"] / 1000.0, pose["z_1"] / 1000.0]
    point_2 = [pose["x_2"] / 1000.0, pose["y_2"] / 1000.0, pose["z_2"] / 1000.0]
    return {"type": "object_points", "object_id": object_id, "points": [point_1, point_2]}


def parse_capture_event(payload):
    """Read an event of the orchestrator.

    Returns (True, object_id) for a valid capture, where object_id is None when
    every artifact is requested, or (False, reason) when it must be ignored.
    """
    if not isinstance(payload, dict):
        return False, "not a JSON object"
    event = payload.get("event")
    if not isinstance(event, str) or "capture" not in event.lower():
        return False, "unknown event '%s'" % event
    object_id = payload.get("object_id")
    if object_id is None:
        return True, None
    text = str(object_id).removeprefix("object_")
    if not text.isdecimal():
        return False, "invalid object_id '%s'" % object_id
    return True, text


class Capture:
    """One capture requested by the orchestrator, spread over several inference cycles.

    It needs num_cycles consecutive cycles with a clear view, so that an artifact
    just placed has the time to be confirmed by the tracker. Only the artifacts
    really seen during the capture are sent, each one with its last measured pose.
    """

    def __init__(self, object_id, num_cycles):
        self.object_id = object_id  # None = every artifact
        self.num_cycles = num_cycles
        self.total_cycles = 0
        self.clear_cycles = 0
        self.poses = {}  # object_id -> last measured pose

    def restart(self):
        """The view was disturbed or the mat moved: the poses measured so far are not valid."""
        self.clear_cycles = 0
        self.poses = {}

    def add_cycle(self, occluded, poses):
        self.total_cycles += 1
        if occluded:
            self.restart()
            return
        self.clear_cycles += 1
        self.poses.update(poses)

    def is_complete(self):
        return self.clear_cycles >= self.num_cycles

    def is_expired(self):
        return self.total_cycles >= MAX_CYCLES_FACTOR * self.num_cycles

    def result_messages(self):
        """The messages for the response topic (an empty list when nothing was found)."""
        if not self.poses:
            return []
        # The list always has every artifact, the points only the requested ones.
        messages = [objects_detected_message(self.poses)]
        for object_id, pose in self.poses.items():
            if self.object_id is None or self.object_id == object_id:
                messages.append(object_points_message(object_id, pose))
        return messages
