from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class _Track:
    centroid: Tuple[float, float]
    missed_frames: int = 0


class ObjectTracker:
    """Assign persistent IDs to detections by matching their centroids across frames."""

    def __init__(self, max_distance: float = 50.0, max_missed_frames: int = 5):
        self.max_distance = max_distance
        self.max_missed_frames = max_missed_frames
        self._tracks: dict[int, _Track] = {}
        self._next_id = 0

    def update_ids(self, ids: Sequence[str], centroids: Sequence[Tuple[float, float]]) -> List[str]:
        """Update tracker with pre-assigned timestamp-based IDs."""
        object_ids: List[str | None] = [None] * len(centroids)
        matched_track_ids = set()

        if self._tracks and centroids:
            track_ids = list(self._tracks)
            track_centroids = np.array([self._tracks[track_id].centroid for track_id in track_ids])
            detection_centroids = np.array(centroids, dtype=float)
            distances = np.linalg.norm(
                track_centroids[:, np.newaxis, :] - detection_centroids[np.newaxis, :, :],
                axis=2,
            )
            costs = np.where(distances <= self.max_distance, distances, 1_000_000.0)
            track_indices, detection_indices = linear_sum_assignment(costs)

            for track_index, detection_index in zip(track_indices, detection_indices):
                if distances[track_index, detection_index] > self.max_distance:
                    continue
                track_id = track_ids[track_index]
                # Use the provided ID instead of track_id
                object_ids[detection_index] = ids[detection_index]
                matched_track_ids.add(track_id)
                self._tracks[track_id] = _Track(tuple(centroids[detection_index]))

        for track_id in list(self._tracks):
            if track_id not in matched_track_ids:
                track = self._tracks[track_id]
                track.missed_frames += 1
                if track.missed_frames > self.max_missed_frames:
                    del self._tracks[track_id]

        for detection_index, object_id in enumerate(object_ids):
            if object_id is None:
                object_ids[detection_index] = ids[detection_index]
                self._tracks[ids[detection_index]] = _Track(tuple(centroids[detection_index]))
                self._next_id = max(self._next_id, int(ids[detection_index]) + 1)

        return [str(object_id) for object_id in object_ids]

    def update(self, centroids: Sequence[Tuple[float, float]]) -> List[int]:
        object_ids: List[int | None] = [None] * len(centroids)
        matched_track_ids = set()

        if self._tracks and centroids:
            track_ids = list(self._tracks)
            track_centroids = np.array([self._tracks[track_id].centroid for track_id in track_ids])
            detection_centroids = np.array(centroids, dtype=float)
            distances = np.linalg.norm(
                track_centroids[:, np.newaxis, :] - detection_centroids[np.newaxis, :, :],
                axis=2,
            )
            costs = np.where(distances <= self.max_distance, distances, 1_000_000.0)
            track_indices, detection_indices = linear_sum_assignment(costs)

            for track_index, detection_index in zip(track_indices, detection_indices):
                if distances[track_index, detection_index] > self.max_distance:
                    continue
                track_id = track_ids[track_index]
                object_ids[detection_index] = track_id
                matched_track_ids.add(track_id)
                self._tracks[track_id] = _Track(tuple(centroids[detection_index]))

        for track_id in list(self._tracks):
            if track_id not in matched_track_ids:
                track = self._tracks[track_id]
                track.missed_frames += 1
                if track.missed_frames > self.max_missed_frames:
                    del self._tracks[track_id]

        for detection_index, object_id in enumerate(object_ids):
            if object_id is None:
                object_ids[detection_index] = self._next_id
                self._tracks[self._next_id] = _Track(tuple(centroids[detection_index]))
                self._next_id += 1

        return [int(object_id) for object_id in object_ids]
