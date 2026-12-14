import asyncio
from contextlib import contextmanager
from io import BytesIO
import json
import sys
from threading import get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import cv2
from fastapi import FastAPI
import numpy as np

from Controller import plate_controller, plate_scan_controller, vehicle_parking_match_controller
from Service import parking_video_service, plate_service, vehicle_match_session, vehicle_parking_match_service
from Service.plate_recognizer import PlateRecognizerOnnx
from Service.plate_video_io import InvalidVideoError


class _TrackValues(list):
    def int(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self)


def _tracked(detections):
    return [SimpleNamespace(boxes=SimpleNamespace(
        id=_TrackValues(track_id for track_id, _ in detections),
        xyxy=_TrackValues(box for _, box in detections),
    ))]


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
        yield _tracked(detections)


def _capture(frame_count, fps=25.0):
    timestamps_ms = iter(frame_index * 1000 / fps for frame_index in range(frame_count))
    frames = [np.full((1, 1, 3), index, dtype=np.uint8) for index in range(frame_count)]
    capture = Mock()
    capture.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
    capture.get.side_effect = lambda prop: fps if prop == cv2.CAP_PROP_FPS else next(timestamps_ms)
    return capture


def _scan_session(plates):
    session_id = str(uuid4())
    with vehicle_match_session.scan_session(session_id) as queue:
        for plate in plates:
            queue.append(plate)
    return session_id


@contextmanager
def _fake_parking(capture, tracking_frames, spaces=None, **open_options):
    detector = Mock()
    detector.track.side_effect = tracking_frames
    ultralytics = SimpleNamespace(YOLO=Mock(return_value=detector))
    with (
        patch.dict(sys.modules, ultralytics=ultralytics),
        patch.object(parking_video_service, 'open_video', return_value=capture, **open_options),
        patch.object(parking_video_service.parking_seat_service, 'load_parking_model'),
        patch.object(parking_video_service, 'detect_parking_spaces', return_value=spaces or {}),
    ):
        yield detector


class VehicleArrivalMatchingTest(unittest.TestCase):
    def test_duplicate_and_brief_false_track_do_not_consume_plates(self):
        tracking_frames = list(_tracking_frames())
        plates = ('12가3456', '34바5678', '78나9012')
        session_id = _scan_session(plates)
        with _fake_parking(_capture(len(tracking_frames)), tracking_frames):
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


class VehicleMatchStreamTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(plate_scan_controller.router)
        self.app.include_router(vehicle_parking_match_controller.router)
        self.app.include_router(plate_controller.router)

    async def _post(self, path, *, upload=b'mocked frames', on_event=None):
        path, _, query = path.partition('?')
        body = (
            b'--boundary\r\nContent-Disposition: form-data; name="file"; filename="replay.mp4"\r\n'
            b'Content-Type: video/mp4\r\n\r\n' + upload + b'\r\n--boundary--\r\n'
        )
        incoming = asyncio.Queue()
        incoming.put_nowait({'type': 'http.request', 'body': body, 'more_body': False})
        response = SimpleNamespace(status=None, content_type=None, lines=[], events=[], body=b'')

        async def send(message):
            if message['type'] == 'http.response.start':
                response.status = message['status']
                response.content_type = dict(message['headers'])[b'content-type']
            elif message.get('body'):
                chunk = message['body']
                response.body += chunk
                if response.content_type == b'application/x-ndjson':
                    response.lines.append(chunk)
                    event = json.loads(chunk)
                    response.events.append(event)
                    if on_event is not None and on_event(event):
                        incoming.put_nowait({'type': 'http.disconnect'})

        scope = {
            'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.4'}, 'http_version': '1.1',
            'method': 'POST', 'scheme': 'http', 'path': path, 'query_string': query.encode(),
            'headers': [(b'content-type', b'multipart/form-data; boundary=boundary')],
        }
        await asyncio.wait_for(self.app(scope, incoming.get, send), timeout=5)
        return response

    @contextmanager
    def _fake_scan(self, *, failure_at=None):
        first = [([0, 0, 20, 10], .9)]
        second = [([25, 0, 45, 10], .9)]
        sampled = [first] * 8 + [[]] * 16 + [second] * 6 + [[]] * 17
        detections = [value for value in sampled for _ in range(2)]
        model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        model.find_plates = lambda frame: detections[int(frame[0, 0, 0])]
        model.read_plate = lambda _, box: ('12가3456', True) if box[0] == 0 else ('?', False)
        capture = _capture(len(detections))
        if failure_at is not None:
            reads = capture.read.side_effect
            capture.read.side_effect = [next(reads) for _ in range(failure_at)] + [InvalidVideoError('프레임 오류')]
        staged = []

        def open_staged(path):
            staged.append((path, path.read_bytes(), get_ident()))
            return capture

        with patch.object(plate_service, 'get_model', return_value=model), patch.object(plate_service, 'open_video', open_staged):
            yield capture, staged, len(detections)

    def _assert_ndjson(self, response, session_id):
        self.assertEqual(response.status, 200)
        self.assertEqual(response.content_type, b'application/x-ndjson')
        for line, event in zip(response.lines, response.events, strict=True):
            self.assertEqual(line.count(b'\n'), 1)
            self.assertTrue(line.endswith(b'\n'))
            self.assertEqual(set(event), {'type', 'session_id', 'data'})
            self.assertEqual(event['session_id'], session_id)

    async def test_scan_yields_ocr_results_before_eof_and_matches_json(self):
        plain_id, stream_id = str(uuid4()), str(uuid4())
        with self._fake_scan():
            plain = await self._post(f'/vehicle-match/{plain_id}/scan?step=2')
        counts = []
        committed = []
        with self._fake_scan() as (capture, staged, frame_count):
            def on_event(event):
                if event['type'] == 'scan_vehicle':
                    counts.append((capture.read.call_count, staged[0][0].is_file()))
                else:
                    with vehicle_match_session.parking_session(stream_id) as queue:
                        committed.extend(slot.result for slot in queue.slots)

            stream = await self._post(f'/vehicle-match/{stream_id}/scan/stream?step=2', on_event=on_event)

        self._assert_ndjson(stream, stream_id)
        self.assertEqual([event['type'] for event in stream.events], ['scan_vehicle', 'scan_vehicle', 'scan_complete'])
        self.assertTrue(all(count < frame_count and exists for count, exists in counts))
        self.assertEqual(committed, ['12가3456', 'error'])
        self.assertEqual(stream.events[-1]['data'], dict(json.loads(plain.body), session_id=stream_id))
        self.assertEqual(
            [event['data']['vehicle'] for event in stream.events[:-1]], stream.events[-1]['data']['vehicles'],
        )
        self.assertIn('12가3456'.encode(), stream.lines[0])
        capture.release.assert_called_once()
        path, uploaded, analysis_thread = staged[0]
        self.assertEqual(uploaded, b'mocked frames')
        self.assertNotEqual(analysis_thread, get_ident())
        self.assertFalse(path.exists())

    async def test_parking_updates_stable_ids_and_matches_json(self):
        frames = list(_tracking_frames())
        plates = ('12가3456', None, '78나9012')
        spaces = {'P01': np.array([(0, 0), (120, 0), (120, 90), (0, 90)], dtype=np.float32)}
        plain_id, stream_id = _scan_session(plates), _scan_session(plates)
        with _fake_parking(_capture(len(frames)), frames, spaces):
            plain = await self._post(f'/vehicle-match/{plain_id}/parking')

        staged, counts, committed = [], [], []
        capture = _capture(len(frames))

        def open_staged(path):
            staged.append(path)
            return capture

        with _fake_parking(capture, frames, spaces, side_effect=open_staged) as detector:
            def on_event(event):
                if event['type'] == 'parking_vehicle':
                    counts.append((detector.track.call_count, staged[0].is_file()))
                else:
                    with vehicle_match_session.parking_session(stream_id) as queue:
                        committed.append(queue.snapshot())

            stream = await self._post(f'/vehicle-match/{stream_id}/parking/stream', on_event=on_event)

        self._assert_ndjson(stream, stream_id)
        self.assertEqual(counts[0], (14, True))
        self.assertEqual(committed, [()])
        self.assertEqual(stream.events[-1]['type'], 'parking_complete')
        self.assertEqual(stream.events[-1]['data'], dict(json.loads(plain.body), session_id=stream_id))
        updates = [event['data']['vehicle'] for event in stream.events[:-1]]
        self.assertEqual([v['track_ids'] for v in updates if v['vehicle_id'] == 2], [[2], [2, 7], [2, 7, 2]])
        self.assertEqual([v['parking_status'] for v in updates if v['vehicle_id'] == 1], ['NOT_PARKED', 'PARKED'])
        self.assertEqual([v['parking_space_ids'] for v in updates if v['vehicle_id'] == 1], [[], ['P01']])
        self.assertFalse(any(v['vehicle_id'] == 8 for v in updates))
        capture.release.assert_called_once()
        self.assertFalse(staged[0].exists())

    async def test_parking_reassigns_fifo_when_an_earlier_candidate_qualifies(self):
        frames = []
        for index in range(16):
            detections = [(1, [0, 0, 100, 100])] if index == 0 or index >= 7 else []
            if index:
                detections += [(2, [10, 0, 110, 100]), (3, [-10, 0, 90, 100]), (4, [300, 0, 400, 100])]
            frames.append(_tracked(detections))
        session_id = _scan_session(('12가3456', None, '78나9012'))
        with _fake_parking(_capture(len(frames), fps=10.0), frames):
            stream = await self._post(f'/vehicle-match/{session_id}/parking/stream')

        self._assert_ndjson(stream, session_id)
        updates = [event['data']['vehicle'] for event in stream.events[:-1]]
        self.assertEqual(
            [(v['entry_order'], v['scan_order'], v['possible_vehicle_ids']) for v in updates if v['vehicle_id'] == 3],
            [(1, 1, []), (2, None, [1])],
        )
        self.assertEqual(
            [(v['entry_order'], v['scan_order'], v['match_status']) for v in updates if v['vehicle_id'] == 4],
            [(3, 3, 'MATCHED'), (4, 2, 'OCR_ERROR')],
        )
        report = stream.events[-1]['data']
        self.assertEqual(report['matches'], {'1': '12가3456', '2': 'error', '3': 'error', '4': 'error'})
        self.assertEqual(report['remaining_plates'], {'3': '78나9012'})

    async def test_stream_uses_http_errors_before_headers_and_preserves_legacy_format(self):
        session_id = str(uuid4())
        for stage, upload, status in [('scan', b'', 400), ('parking', b'mock', 404)]:
            path = f'/vehicle-match/{session_id}/{stage}'
            plain = await self._post(path, upload=upload)
            stream = await self._post(path + '/stream', upload=upload)
            self.assertEqual(stream.status, status)
            self.assertEqual(stream.body, plain.body)
        with vehicle_match_session.scan_session(session_id):
            busy = await self._post(f'/vehicle-match/{session_id}/scan/stream')
            self.assertEqual(busy.status, 409)
        invalid_step = await self._post(f'/vehicle-match/{session_id}/scan/stream?step=0')
        self.assertEqual(invalid_step.status, 422)
        with patch.object(plate_service, 'get_model', side_effect=plate_service.PlateModelUnavailableError('모델 없음')):
            unavailable = await self._post(f'/vehicle-match/{session_id}/scan/stream')
        self.assertEqual((unavailable.status, json.loads(unavailable.body)), (503, {'detail': '모델 없음'}))

        with self._fake_scan():
            legacy = await self._post('/plate/video/stream?step=2')
        self.assertEqual([event['종류'] for event in legacy.events], ['차량', '차량'])
        self.assertEqual(legacy.events[0]['번호판'], '12가3456')

    async def test_scan_rolls_back_and_cleans_up_after_error_or_disconnect(self):
        for disconnect in (False, True):
            with self.subTest(disconnect=disconnect):
                session_id = _scan_session(('34바5678',))
                with self._fake_scan(failure_at=None if disconnect else 12) as (capture, staged, frame_count):
                    stream = await self._post(
                        f'/vehicle-match/{session_id}/scan/stream?step=2', on_event=lambda _: disconnect,
                    )
                self.assertEqual(
                    [event['type'] for event in stream.events], ['scan_vehicle'] if disconnect else ['scan_vehicle', 'error'],
                )
                if not disconnect:
                    self.assertEqual(stream.events[-1]['data'], {'stage': 'scan', 'status': 400, 'message': '프레임 오류'})
                self.assertLess(capture.read.call_count, frame_count)
                capture.release.assert_called_once()
                self.assertFalse(staged[0][0].exists())
                with vehicle_match_session.parking_session(session_id) as queue:
                    self.assertEqual([(slot.order, slot.result) for slot in queue.slots], [(1, '34바5678')])
                    self.assertEqual(queue.next_order, 2)

    async def test_parking_rolls_back_and_cleans_up_after_error_or_disconnect(self):
        for disconnect in (False, True):
            with self.subTest(disconnect=disconnect):
                plates = ('12가3456', None)
                session_id = _scan_session(plates)
                frames = list(_tracking_frames())
                capture = _capture(len(frames))
                staged = []

                def open_staged(path):
                    staged.append(path)
                    return capture

                if not disconnect:
                    frames[15] = FileNotFoundError('모델 없음')
                with _fake_parking(capture, frames, side_effect=open_staged) as detector:
                    stream = await self._post(f'/vehicle-match/{session_id}/parking/stream', on_event=lambda _: disconnect)
                self.assertEqual(
                    [event['type'] for event in stream.events],
                    ['parking_vehicle'] if disconnect else ['parking_vehicle', 'error'],
                )
                if not disconnect:
                    self.assertEqual(stream.events[-1]['data'], {'stage': 'parking', 'status': 503, 'message': '모델 없음'})
                self.assertLess(detector.track.call_count, len(frames))
                capture.release.assert_called_once()
                self.assertFalse(staged[0].exists())
                self.assertFalse(parking_video_service.TRACKING_LOCK.locked())
                with vehicle_match_session.parking_session(session_id) as queue:
                    self.assertEqual(tuple(slot.plate for slot in queue.slots), plates)
