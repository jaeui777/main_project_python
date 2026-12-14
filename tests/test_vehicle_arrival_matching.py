from io import BytesIO
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import cv2
import numpy as np

from Service import parking_video_service, vehicle_match_session, vehicle_parking_match_service


class _TrackValues(list):
    def int(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self)


def _tracking_frames():
    """Recreate an overlapping duplicate, a short false track, and a brief occlusion."""
    for frame_index in range(94):
        detections = [(1, [15, 10, 115, 75])]
        # The white car moves from ID 2 to its overlapping duplicate, then back to ID 2.
        if 14 <= frame_index < 32 or frame_index >= 43:
            detections.append((2, [160, 100, 280, 180]))
        if 28 <= frame_index < 43:
            detections.append((7, [163, 102, 281, 181]))
        if 36 <= frame_index < 42:
            detections.append((8, [400, 5, 460, 50]))
        if frame_index == 49:
            detections.append((3, [16, 11, 115, 75]))
        # The next two cars arrive together with the right-hand detection listed first.
        if frame_index >= 50:
            detections.append((4, [405, 100, 505, 180]))
        if 50 <= frame_index < 67:
            detections.append((3, [330, 100, 430, 180]))
        if frame_index >= 72:
            detections.append((9, [337, 102, 437, 182]))
        yield [SimpleNamespace(boxes=SimpleNamespace(
            id=_TrackValues(track_id for track_id, _ in detections),
            xyxy=_TrackValues(box for _, box in detections),
        ))]


class VehicleArrivalMatchingTest(unittest.TestCase):
    def test_duplicate_and_brief_false_track_do_not_consume_plates(self):
        tracking_frames = list(_tracking_frames())
        fps = 25.0
        timestamps_ms = iter(frame_index * 1000 / fps for frame_index in range(len(tracking_frames)))
        frame = np.zeros((1, 1, 3), dtype=np.uint8)
        capture = Mock()
        capture.read.side_effect = [(True, frame)] * len(tracking_frames) + [(False, None)]
        capture.get.side_effect = lambda prop: fps if prop == cv2.CAP_PROP_FPS else next(timestamps_ms)
        detector = Mock()
        detector.track.side_effect = tracking_frames
        ultralytics = SimpleNamespace(YOLO=Mock(return_value=detector))

        plates = ('12가3456', '34바5678', '78나9012')
        session_id = str(uuid4())
        with vehicle_match_session.scan_session(session_id) as queue:
            for plate in plates:
                queue.append(plate)

        with (
            patch.dict(sys.modules, ultralytics=ultralytics),
            patch.object(parking_video_service, 'open_video', return_value=capture),
            patch.object(parking_video_service.parking_seat_service, 'load_parking_model'),
            patch.object(parking_video_service, 'detect_parking_spaces', return_value={}),
        ):
            result = vehicle_parking_match_service.match_video(session_id, BytesIO(b'mocked frames'), 'replay.mp4')

        self.assertEqual(result.matches, {1: plates[0], 2: plates[1], 3: plates[2], 4: 'unmatched'})
        self.assertEqual(result.remaining_plates, {})
        self.assertEqual([vehicle.track_ids for vehicle in result.vehicles], [[1], [2, 7, 2], [3, 9], [4]])
        self.assertEqual([vehicle.first_frame for vehicle in result.vehicles], [1, 15, 51, 51])
        third_vehicle = result.vehicles[2]
        self.assertEqual(third_vehicle.tracking_status, 'RECOVERED')
        self.assertTrue(any(
            gap.recovered and gap.duration_sec == 0.2 and not gap.exceeded_grace
            for gap in third_vehicle.tracking_gaps
        ))
