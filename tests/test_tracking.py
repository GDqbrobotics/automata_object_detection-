import unittest

import numpy as np

from automata_detection.inference import CaptureSession
from automata_detection.tracking import ObjectTracker


class ObjectTrackerTests(unittest.TestCase):
    def test_ids_follow_centroids_when_detection_order_changes(self):
        tracker = ObjectTracker()

        self.assertEqual(tracker.update([(10, 20), (200, 20)]), [0, 1])
        self.assertEqual(tracker.update([(198, 21), (11, 19)]), [1, 0])

    def test_track_survives_short_detection_gap(self):
        tracker = ObjectTracker(max_missed_frames=2)

        self.assertEqual(tracker.update([(10, 20)]), [0])
        self.assertEqual(tracker.update([]), [])
        self.assertEqual(tracker.update([(12, 20)]), [0])

    def test_new_id_after_track_expires_or_detection_moves_too_far(self):
        tracker = ObjectTracker(max_distance=20, max_missed_frames=1)

        self.assertEqual(tracker.update([(10, 20)]), [0])
        self.assertEqual(tracker.update([(100, 20)]), [1])
        tracker.update([])
        tracker.update([])
        self.assertEqual(tracker.update([(10, 20)]), [2])

    def test_capture_groups_by_track_id_and_aligns_swapped_grasp_points(self):
        session = CaptureSession(num_frames=2)
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        contour_data = [
            (np.array([[[0, 0]]]), (0, 0), (1, 1), 0, 0),
            (np.array([[[1, 1]]]), (1, 1), (2, 2), 1, 1),
        ]
        first_pose = {
            "object_number": 1,
            "x_1": 1.0, "y_1": 2.0, "z_1": 3.0,
            "x_2": 4.0, "y_2": 5.0, "z_2": 6.0,
        }
        swapped_pose = {
            "object_number": 1,
            "x_1": 4.0, "y_1": 5.0, "z_1": 6.0,
            "x_2": 1.0, "y_2": 2.0, "z_2": 3.0,
        }

        session.add_frame_results([first_pose], frame, contour_data, [3, 7])
        session.add_frame_results([swapped_pose], frame, contour_data, [3, 7])

        [averaged] = session.get_averaged_results()
        self.assertEqual(averaged["object_number"], 7)
        self.assertEqual((averaged["x_1"], averaged["x_2"]), (1.0, 4.0))

    def test_capture_results_are_ordered_by_stable_id(self):
        session = CaptureSession(num_frames=1)
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        contour_data = [
            (np.array([[[0, 0]]]), (0, 0), (1, 1), 0, 0),
            (np.array([[[1, 1]]]), (1, 1), (2, 2), 1, 1),
        ]
        pose = {
            "object_number": 0,
            "x_1": 1.0, "y_1": 2.0, "z_1": 3.0,
            "x_2": 4.0, "y_2": 5.0, "z_2": 6.0,
        }

        session.add_frame_results(
            [dict(pose, object_number=0), dict(pose, object_number=1)],
            frame,
            contour_data,
            [8, 2],
        )

        self.assertEqual(
            [result["object_number"] for result in session.get_averaged_results()],
            [2, 8],
        )


if __name__ == "__main__":
    unittest.main()
