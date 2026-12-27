"""Wook 실시간 주차분석 결과 영상(/wook-live-parking/v1) 엔드포인트·렌더링·H.264 MP4 검증 테스트."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from fractions import Fraction
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import av
import cv2
from fastapi import APIRouter, FastAPI
import numpy as np

from Controller import wook_live_parking_controller
from Service import (
    wook_analysis_service_v2,
    wook_live_parking_models,
    wook_live_parking_renderer,
    wook_live_parking_video_io,
    wook_live_parking_video_service,
    wook_parking_analyzer_v2,
)
from Service.plate_recognizer import PlateRecognizerOnnx
from Service.wook_analysis_service_v2 import VehicleBoxDetection
from Service.wook_live_parking_models import (
    LiveParkingResolvedSeat,
    OverlayTrackSnapshot,
    WookLiveParkingError,
)
from Service.wook_live_parking_video_io import (
    DecodedInputFrame,
    LiveParkingResultStore,
    VideoInputMetadata,
    _check_mp4_faststart,
)


def _build_multipart(
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes]],
) -> bytes:
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--boundary\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode("utf-8")
        )
    for field_name, (filename, content) in files.items():
        parts.append(
            (
                f'--boundary\r\nContent-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                f"Content-Type: video/mp4\r\n\r\n"
            ).encode("utf-8")
            + content
            + b"\r\n"
        )
    parts.append(b"--boundary--\r\n")
    return b"".join(parts)


def _encode_index_frame(index: int, width: int, height: int) -> np.ndarray:
    frame = np.full((height, width, 3), 36, dtype=np.uint8)
    frame[0, 0, 0] = index % 256
    frame[0, 0, 1] = index // 256
    return frame


def _decode_index(frame: np.ndarray) -> int:
    return int(frame[0, 0, 0]) + int(frame[0, 0, 1]) * 256


def _create_h264_mp4_bytes(pts_ms_list: list[int], *, width: int = 320, height: int = 240) -> bytes:
    """실제 테스트용 CFR/VFR H.264 MP4 바이트를 생성한다."""
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "src.mp4")
        with av.open(out_path, mode="w", options={"movflags": "+faststart"}) as out:
            stream = out.add_stream("libx264")
            ctx = stream.codec_context
            ctx.width = width + (width % 2)
            ctx.height = height + (height % 2)
            ctx.pix_fmt = "yuv420p"
            ctx.time_base = Fraction(1, 1000)
            ctx.max_b_frames = 0
            ctx.options = {"preset": "ultrafast", "crf": "28"}
            stream.time_base = Fraction(1, 1000)
            for idx, pts_ms in enumerate(pts_ms_list):
                bgr = np.full((ctx.height, ctx.width, 3), (idx * 17 + 30) % 240, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
                frame.pts = pts_ms
                frame.time_base = Fraction(1, 1000)
                for pkt in stream.encode(frame):
                    out.mux(pkt)
            for pkt in stream.encode(None):
                out.mux(pkt)
        return Path(out_path).read_bytes()


class _FakeInputReader:
    """테스트 전용 프레임·PTS 입력 리더 (운영 경로 미사용)."""

    def __init__(
        self,
        pts_ms_list: list[int],
        *,
        width: int = 640,
        height: int = 480,
        total_frames: int | None = None,
    ) -> None:
        self._pts_ms_list = pts_ms_list
        self._width = width
        self._height = height
        self._metadata = VideoInputMetadata(
            width=width,
            height=height,
            total_frames=len(pts_ms_list) if total_frames is None else total_frames,
            avg_fps=None,
        )
        self.frames_yielded = 0
        self.closed = False

    @property
    def metadata(self) -> VideoInputMetadata:
        return self._metadata

    def iter_frames(self, *, checkpoint=None):
        origin = self._pts_ms_list[0] if self._pts_ms_list else 0
        for idx, raw_ms in enumerate(self._pts_ms_list):
            if checkpoint is not None:
                checkpoint()
            self.frames_yielded += 1
            dur_ms = (
                self._pts_ms_list[idx + 1] - raw_ms
                if idx + 1 < len(self._pts_ms_list)
                else (raw_ms - self._pts_ms_list[idx - 1] if idx > 0 else 100)
            )

            def _make(i: int = idx) -> np.ndarray:
                return _encode_index_frame(i, self._width, self._height)

            yield DecodedInputFrame(
                frame_index=idx,
                pts_ms=raw_ms - origin,
                duration_ms=max(1, dur_ms),
                width=self._width,
                height=self._height,
                _decode_bgr=_make,
            )

    def close(self) -> None:
        self.closed = True


def _sample_parking_context(*, ref_width: int = 1920, ref_height: int = 1080) -> dict:
    return {
        "zone_id": 1,
        "reference_width": ref_width,
        "reference_height": ref_height,
        "seats": [
            {
                "seat_id": 101,
                "seat_no": "A-01",
                "polygon": [[0.10, 0.60], [0.35, 0.60], [0.35, 0.90], [0.10, 0.90]],
            },
            {
                "seat_id": 102,
                "seat_no": "A-02",
                "polygon": [[0.10, 0.15], [0.35, 0.15], [0.35, 0.45], [0.10, 0.45]],
            },
            {
                "seat_id": 205,
                "seat_no": "B-05",
                "polygon": [[0.65, 0.60], [0.90, 0.60], [0.90, 0.90], [0.65, 0.90]],
            },
        ],
    }


class WookLiveParkingTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.app = FastAPI()
        self.app.include_router(wook_live_parking_controller.router)
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="test_wook_live_parking_store_")
        self.store = LiveParkingResultStore(base_dir=Path(self._tmp_dir.name), ttl_sec=300.0)

    def tearDown(self) -> None:
        self._tmp_dir.cleanup()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        body: bytes = b"",
        headers: list[tuple[bytes, bytes]] | None = None,
        on_event=None,
    ):
        incoming: asyncio.Queue[dict] = asyncio.Queue()
        incoming.put_nowait({"type": "http.request", "body": body, "more_body": False})
        response = SimpleNamespace(status=None, headers={}, content_type=None, lines=[], events=[], body=b"")

        async def send(message):
            if message["type"] == "http.response.start":
                response.status = message["status"]
                response.headers = {k.lower(): v for k, v in message["headers"]}
                response.content_type = response.headers.get(b"content-type")
            elif message.get("body"):
                chunk = message["body"]
                response.body += chunk
                if response.content_type == b"application/x-ndjson":
                    for line in chunk.splitlines(keepends=True):
                        response.lines.append(line)
                        event = json.loads(line.decode("utf-8"))
                        response.events.append(event)
                        if on_event is not None and on_event(event):
                            incoming.put_nowait({"type": "http.disconnect"})

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "query_string": b"",
            "headers": headers or [],
        }
        await asyncio.wait_for(self.app(scope, incoming.get, send), timeout=30)
        return response

    async def _post_analyze(
        self,
        fields: dict[str, str],
        *,
        plate_bytes: bytes = b"mock-plate",
        parking_bytes: bytes = b"mock-parking",
        on_event=None,
    ):
        body = _build_multipart(
            fields,
            {
                "plate_video": ("plate.mp4", plate_bytes),
                "parking_video": ("parking.mp4", parking_bytes),
            },
        )
        return await self._request(
            "POST",
            "/wook-live-parking/v1/analyze",
            body=body,
            headers=[(b"content-type", b"multipart/form-data; boundary=boundary")],
            on_event=on_event,
        )

    def _assert_ndjson_envelope(self, response, session_id: str) -> None:
        self.assertEqual(response.status, 200)
        self.assertEqual(response.content_type, b"application/x-ndjson")
        self.assertEqual(response.headers.get(b"x-accel-buffering"), b"no")
        self.assertGreater(len(response.events), 0)
        for idx, (line, event) in enumerate(zip(response.lines, response.events, strict=True), start=1):
            self.assertEqual(line.count(b"\n"), 1)
            self.assertTrue(line.endswith(b"\n"))
            self.assertEqual(set(event.keys()), {"session_id", "seq", "type", "data"})
            self.assertEqual(event["session_id"], session_id)
            self.assertEqual(event["seq"], idx)

    # ------------------------------------------------------------------
    # 1. FIFO 큐 + OCR 실패 자리 보존 + 미래 결과 과거 미표시 + 실제 seat_id 판정 + 완성 MP4 재생·GET·DELETE
    # ------------------------------------------------------------------
    async def test_e2e_fifo_ocr_error_slot_no_future_leak_and_playable_h264_mp4(self):
        # 번호판 영상 (10fps, 110프레임, step=2):
        # - 통과 1 (0..18): "12가3456" OK (4회 중 3표 -> vote=0.75)
        # - 통과 2 (34..52): OCR 전부 실패 -> OCR_ERROR/null (FIFO 2번 자리 보존!)
        # - 통과 3 (70..88): "34나5678" OK (3/3 -> vote=1.0)
        plate_count = 110
        plate_dets: dict[int, list] = {}
        for i in range(plate_count):
            if 0 <= i <= 18:
                plate_dets[i] = [([120.0, 200.0, 240.0, 240.0], 0.88)]
            elif 34 <= i <= 52:
                plate_dets[i] = [([300.0, 200.0, 420.0, 240.0], 0.84)]
            elif 70 <= i <= 88:
                plate_dets[i] = [([450.0, 200.0, 570.0, 240.0], 0.92)]
            else:
                plate_dets[i] = []

        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: plate_dets.get(_decode_index(f), [])

        def fake_read(frame, box):
            idx = _decode_index(frame)
            if idx == 4:
                return "BAD", False
            if idx <= 18:
                return "12가3456", True
            if idx <= 52:
                return "???", False
            return "34나5678", True

        plate_model.read_plate = fake_read

        # 주차 영상 (10fps, 48프레임 -> 0..4700ms, 640x480):
        # - Car 1 (frames 0..47): seat 101(A-01) 정차 -> 0.5s 진입 확정 시 "12가3456" 소비, 2.0s 후 PARKED(A-01) 확정
        # - Car 2 (frames 10..47): seat 205(B-05) 정차 -> 0.5s 진입 확정 시 2번 실패 항목 소비 -> 번호판 없이 ID 유지, PARKED(B-05)
        # - Car 3 (frames 20..47): seat 101+102 걸침 -> 0.5s 진입 확정 시 "34나5678" 소비, 2.0s 후 WRONG_PARKING(A-01, A-02) 확정!
        # - 짧은 오탐 후보 (frames 2..4, 0.2s < 0.5s): 큐를 소비하면 안 됨!
        park_pts = [i * 100 for i in range(48)]
        # 640x480 기준:
        # seat 101 [0.10..0.35, 0.60..0.90] => [64..224, 288..432]
        # seat 102 [0.10..0.35, 0.15..0.45] => [64..224, 72..216]
        # seat 205 [0.65..0.90, 0.60..0.90] => [416..576, 288..432]
        park_dets: dict[int, list[VehicleBoxDetection]] = {}
        for i in range(48):
            items = [VehicleBoxDetection((80.0, 305.0, 210.0, 415.0), 0.91, 0)]  # Car 1 in seat 101
            if 2 <= i <= 4:
                items.append(VehicleBoxDetection((280.0, 20.0, 360.0, 80.0), 0.70, 0))  # short false track
            if i >= 10:
                items.append(VehicleBoxDetection((430.0, 305.0, 560.0, 415.0), 0.89, 0))  # Car 2 in seat 205
            if i >= 20:
                items.append(VehicleBoxDetection((80.0, 160.0, 210.0, 330.0), 0.87, 0))  # Car 3 straddling 101+102
            park_dets[i] = items

        veh_infer_frames: list[int] = []
        fake_veh = SimpleNamespace(
            detect_vehicles=lambda frame, conf_threshold=0.10: (
                veh_infer_frames.append(_decode_index(frame)) or park_dets[_decode_index(frame)]
            )
        )

        plate_reader = _FakeInputReader([i * 100 for i in range(plate_count)], width=640, height=480)
        park_reader = _FakeInputReader(park_pts, width=640, height=480)
        readers = iter([plate_reader, park_reader])
        rendered_history: list[tuple[int, int, list[OverlayTrackSnapshot]]] = []

        @contextmanager
        def fake_open(_path):
            r = next(readers)
            try:
                yield r
            finally:
                r.close()

        session_id = str(uuid4())
        orig_analyze = wook_live_parking_video_service.analyze_and_render_live_parking

        def wrapped_analyze(*args, **kwargs):
            return orig_analyze(
                *args,
                result_store=self.store,
                plate_model_factory=lambda: plate_model,
                entrance_detector_factory=lambda: None,
                vehicle_detector_factory=lambda: fake_veh,
                video_opener=fake_open,
                on_frame_rendered=lambda idx, ms, tracks: rendered_history.append((idx, ms, tracks)),
                **kwargs,
            )

        with (
            patch.object(wook_live_parking_video_service, "analyze_and_render_live_parking", side_effect=wrapped_analyze),
            patch.object(wook_live_parking_controller, "get_result_store", return_value=self.store),
        ):
            res = await self._post_analyze(
                {
                    "session_id": session_id,
                    "parking_context": json.dumps(_sample_parking_context(ref_width=1920, ref_height=1080)),
                }
            )

            self._assert_ndjson_envelope(res, session_id)
            self.assertTrue(plate_reader.closed)
            self.assertTrue(park_reader.closed)

            # 1) progress 단계(PLATE -> PARKING -> ENCODING) + 최종 ready
            stages = [e["data"]["stage"] for e in res.events if e["type"] == "progress"]
            self.assertIn("PLATE", stages)
            self.assertIn("PARKING", stages)
            self.assertIn("ENCODING", stages)
            self.assertEqual(res.events[-1]["type"], "ready")
            ready = res.events[-1]["data"]
            self.assertEqual(ready["width"], 640)
            self.assertEqual(ready["height"], 480)
            self.assertEqual(ready["mime_type"], "video/mp4")
            self.assertGreaterEqual(ready["duration_ms"], 4700)
            result_id = ready["result_id"]

            # 2) 중간 프레임은 모델 추론을 생략하고 결과 MP4에는 모든 원본 프레임(48장)을 포함
            self.assertEqual(len(rendered_history), 48)
            self.assertEqual(len(veh_infer_frames), 24)  # 200ms 간격 -> 절반만 추론

            # 3) 미래 결과가 과거 프레임에 미리 표시되지 않는지 검증 (Car 1 기준)
            snap_t0 = next(s for s in rendered_history[0][2] if s.analysis_vehicle_id == "v-1")
            self.assertIsNone(snap_t0.matched_plate)
            self.assertEqual(snap_t0.parking_status, "NOT_PARKED")
            self.assertEqual(snap_t0.seat_nos, ())
            self.assertEqual(snap_t0.vehicle_detection, 0.91)

            # t=600ms (0.5s 진입 확정 직후): 번호판 "12가3456" 매칭, 주차는 2.0s 미달이므로 아직 NOT_PARKED
            snap_t600 = next(s for s in rendered_history[6][2] if s.analysis_vehicle_id == "v-1")
            self.assertEqual(snap_t600.matched_plate, "12가3456")
            self.assertEqual(snap_t600.plate_detection, 0.88)
            self.assertEqual(snap_t600.ocr_vote_agreement, 0.75)
            self.assertEqual(snap_t600.parking_status, "NOT_PARKED")

            # t=700ms (비추론 중간 프레임): 직전 유효 관측 재사용으로 끊김 없이 표시
            snap_t700 = next(s for s in rendered_history[7][2] if s.analysis_vehicle_id == "v-1")
            self.assertEqual(snap_t700.matched_plate, "12가3456")

            # t=2000ms (정지 2.0s 확정): 실제 seat_id=101, seat_no="A-01"로 PARKED
            snap_t2000 = next(s for s in rendered_history[20][2] if s.analysis_vehicle_id == "v-1")
            self.assertEqual(snap_t2000.parking_status, "PARKED")
            self.assertEqual(snap_t2000.seat_ids, (101,))
            self.assertEqual(snap_t2000.seat_nos, ("A-01",))

            # 4) FIFO + OCR 실패 자리 보존 검증 (t=4200ms 최종 상태)
            final_snaps = {s.analysis_vehicle_id: s for s in rendered_history[-2][2]}
            vids_sorted = sorted(final_snaps.keys(), key=lambda v: int(v.split("-")[1]))
            self.assertEqual(len(vids_sorted), 3)
            c1, c2, c3 = (final_snaps[v] for v in vids_sorted)
            self.assertEqual(c1.matched_plate, "12가3456")
            self.assertEqual(c1.seat_ids, (101,))
            self.assertEqual(c1.seat_nos, ("A-01",))
            # Car 2는 OCR_ERROR 항목을 소비해 번호판 없이 추적 ID 유지 (Car 3 번호판이 당겨지면 안 됨!)
            self.assertIsNone(c2.matched_plate)
            self.assertEqual(c2.parking_status, "PARKED")
            self.assertEqual(c2.seat_ids, (205,))
            self.assertEqual(c2.seat_nos, ("B-05",))
            # Car 3은 3번 큐 항목 "34나5678"을 정확히 소비 + 두 칸 걸침 WRONG_PARKING(101, 102)
            self.assertEqual(c3.matched_plate, "34나5678")
            self.assertEqual(c3.parking_status, "WRONG_PARKING")
            self.assertEqual(c3.seat_ids, (101, 102))
            self.assertEqual(c3.seat_nos, ("A-01", "A-02"))

            # 5) GET /results/{resultId}/video로 실제 완성 MP4 다운로드 및 재생 가능성 검증
            video_res = await self._request("GET", f"/wook-live-parking/v1/results/{result_id}/video")
            self.assertEqual(video_res.status, 200)
            self.assertEqual(video_res.content_type, b"video/mp4")
            self.assertGreater(len(video_res.body), 1024)

            with tempfile.TemporaryDirectory() as td:
                dl_path = Path(td) / "downloaded.mp4"
                dl_path.write_bytes(video_res.body)
                self.assertTrue(_check_mp4_faststart(dl_path))
                # PyAV로 H.264 / yuv420p / 프레임 수 / 타임스탬프 검증
                with av.open(os.fspath(dl_path), mode="r") as container:
                    vs = container.streams.video[0]
                    self.assertEqual(vs.codec_context.name, "h264")
                    decoded_pts = []
                    for f in container.decode(vs):
                        self.assertEqual(f.format.name, "yuv420p")
                        decoded_pts.append(int(round(float(f.pts * f.time_base) * 1000.0)))
                    self.assertEqual(len(decoded_pts), 48)
                    self.assertEqual(decoded_pts[0], 0)
                    self.assertEqual(decoded_pts[-1], 4700)
                # OpenCV로도 실제 디코딩 가능 확인
                cap = cv2.VideoCapture(os.fspath(dl_path))
                ok, first_frame = cap.read()
                cap.release()
                self.assertTrue(ok)
                self.assertEqual(first_frame.shape, (480, 640, 3))

            # 6) DELETE 결과 정리 + 멱등성(이미 삭제된 결과도 안전 처리) + 삭제 후 GET 404
            del1 = await self._request("DELETE", f"/wook-live-parking/v1/results/{result_id}")
            self.assertEqual(del1.status, 200)
            self.assertEqual(json.loads(del1.body), {"result_id": result_id, "deleted": True})
            del2 = await self._request("DELETE", f"/wook-live-parking/v1/results/{result_id}")
            self.assertEqual(del2.status, 200)
            self.assertEqual(json.loads(del2.body), {"result_id": result_id, "deleted": False})
            get_after = await self._request("GET", f"/wook-live-parking/v1/results/{result_id}/video")
            self.assertEqual(get_after.status, 404)

    # ------------------------------------------------------------------
    # 2. ID 재연결 시 큐 중복 소비 방지 + 긴 유실 구간 박스 제거
    # ------------------------------------------------------------------
    async def test_relink_does_not_reconsume_plate_queue_and_long_loss_hides_stale_box(self):
        # 번호판 큐: ["11가1111", "22나2222"]
        plate_dets = {}
        for i in range(60):
            if 0 <= i <= 14:
                plate_dets[i] = [([100.0, 200.0, 220.0, 240.0], 0.90)]
            elif 34 <= i <= 48:
                plate_dets[i] = [([300.0, 200.0, 420.0, 240.0], 0.91)]
            else:
                plate_dets[i] = []

        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: plate_dets.get(_decode_index(f), [])
        plate_model.read_plate = lambda f, b: ("11가1111", True) if _decode_index(f) <= 14 else ("22나2222", True)

        # 주차 영상 (5fps, 200ms 간격, 0..3800ms):
        # - 0..1000ms: Car 1(raw track_id=1) -> 0.5s 진입 확정, "11가1111" 소비
        # - 1200..2000ms (0.8s 긴 가림 > overlay_stale_hold_ms=400ms, <= relink_limit_sec=1.2s):
        #   1600, 1800, 2000ms 프레임에서는 이전 박스가 사라져야 함!
        # - 2200..3000ms: 동일 위치 재등장, raw track_id=9로 변경 -> analysis_vehicle_id="v-1" 재연결!
        #   큐의 "22나2222"를 소비하면 안 되고 계속 "11가1111" 유지!
        # - 2400..3800ms: 두 번째 실제 차량 Car 2(raw track_id=10) 등장 -> "22나2222" 소비!
        park_pts = [i * 200 for i in range(20)]
        box1 = (80.0, 305.0, 210.0, 415.0)
        box2 = (430.0, 305.0, 560.0, 415.0)

        class _RelinkSwapTracker:
            def update(self, detections, video_time_sec: float):
                out = []
                for det in detections:
                    if det.box[0] < 300.0:
                        tid = 1 if video_time_sec < 1.2 else 9
                        start_sec = 0.0 if tid == 1 else 2.2
                        out.append((tid, det.box, det.score, start_sec))
                    else:
                        out.append((10, det.box, det.score, 2.4))
                return out

        park_dets: dict[int, list[VehicleBoxDetection]] = {}
        for i in range(20):
            t_ms = i * 200
            items = []
            if t_ms <= 1000 or t_ms >= 2200:
                items.append(VehicleBoxDetection(box1, 0.93, 0))
            if t_ms >= 2400:
                items.append(VehicleBoxDetection(box2, 0.90, 0))
            park_dets[i] = items

        fake_veh = SimpleNamespace(detect_vehicles=lambda frame, conf_threshold=0.10: park_dets[_decode_index(frame)])
        readers = iter([
            _FakeInputReader([i * 100 for i in range(60)], width=640, height=480),
            _FakeInputReader(park_pts, width=640, height=480),
        ])
        rendered_by_ms: dict[int, list[OverlayTrackSnapshot]] = {}

        @contextmanager
        def fake_open(_path):
            r = next(readers)
            try:
                yield r
            finally:
                r.close()

        orig_analyze = wook_live_parking_video_service.analyze_and_render_live_parking

        def wrapped_analyze(*args, **kwargs):
            return orig_analyze(
                *args,
                result_store=self.store,
                plate_model_factory=lambda: plate_model,
                entrance_detector_factory=lambda: None,
                vehicle_detector_factory=lambda: fake_veh,
                tracker_factory=lambda _cfg: _RelinkSwapTracker(),
                video_opener=fake_open,
                on_frame_rendered=lambda _idx, ms, tracks: rendered_by_ms.__setitem__(ms, tracks),
                **kwargs,
            )

        with patch.object(wook_live_parking_video_service, "analyze_and_render_live_parking", side_effect=wrapped_analyze):
            res = await self._post_analyze(
                {
                    "session_id": str(uuid4()),
                    "parking_context": json.dumps(_sample_parking_context()),
                }
            )

        self.assertEqual(res.events[-1]["type"], "ready")
        # 긴 가림 구간(t=1600, 1800, 2000ms)에는 이전 박스를 계속 남기지 않음
        for occluded_ms in (1600, 1800, 2000):
            self.assertEqual(rendered_by_ms[occluded_ms], [])

        # 재연결 시점(t=2200ms): raw track_id="9"지만 analysis_vehicle_id="v-1" & "11가1111" 그대로 유지
        snap_relink = rendered_by_ms[2200][0]
        self.assertEqual(snap_relink.track_id, "9")
        self.assertEqual(snap_relink.analysis_vehicle_id, "v-1")
        self.assertEqual(snap_relink.matched_plate, "11가1111")

        # 최종 프레임(t=3800ms): Car 2가 "22나2222"를 소비 (Car 1 재연결이 큐를 갉아먹지 않음!)
        final_map = {s.analysis_vehicle_id: s for s in rendered_by_ms[3800]}
        self.assertEqual(final_map["v-1"].matched_plate, "11가1111")
        self.assertEqual(final_map["v-10"].matched_plate, "22나2222")

    # ------------------------------------------------------------------
    # 3. 실제 VFR MP4 타임스탬프·길이 보존 + 홀수 해상도 인코딩 + 한글 번호판 렌더링 검증
    # ------------------------------------------------------------------
    async def test_vfr_mp4_preserves_timestamps_duration_odd_dims_and_korean_plate_rendering(self):
        # 1) 실제 VFR 입력 MP4 (PTS: 0, 100, 400, 450, 700, 800ms -> 가변 간격)
        vfr_pts = [0, 100, 400, 450, 700, 800]
        plate_mp4 = _create_h264_mp4_bytes([0, 100, 200], width=320, height=240)
        vfr_park_mp4 = _create_h264_mp4_bytes(vfr_pts, width=320, height=240)

        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: []
        plate_model.read_plate = lambda f, b: ("", False)
        fake_veh = SimpleNamespace(detect_vehicles=lambda frame, conf_threshold=0.10: [])

        orig_analyze = wook_live_parking_video_service.analyze_and_render_live_parking

        def wrapped_analyze(*args, **kwargs):
            return orig_analyze(
                *args,
                result_store=self.store,
                plate_model_factory=lambda: plate_model,
                entrance_detector_factory=lambda: None,
                vehicle_detector_factory=lambda: fake_veh,
                **kwargs,
            )

        with (
            patch.object(wook_live_parking_video_service, "analyze_and_render_live_parking", side_effect=wrapped_analyze),
            patch.object(wook_live_parking_controller, "get_result_store", return_value=self.store),
        ):
            res = await self._post_analyze(
                {
                    "session_id": str(uuid4()),
                    "parking_context": json.dumps(_sample_parking_context(ref_width=320, ref_height=240)),
                },
                plate_bytes=plate_mp4,
                parking_bytes=vfr_park_mp4,
            )

            self.assertEqual(res.events[-1]["type"], "ready")
            rid = res.events[-1]["data"]["result_id"]
            out_path = self.store.get_video_path(rid)
            assert out_path is not None
            self.assertTrue(_check_mp4_faststart(out_path))
            with av.open(os.fspath(out_path), mode="r") as container:
                vs = container.streams.video[0]
                self.assertEqual(vs.codec_context.name, "h264")
                out_pts = [int(round(float(f.pts * f.time_base) * 1000.0)) for f in container.decode(vs)]
            # 원본 VFR 타임스탬프가 고정 FPS로 왜곡되지 않고 그대로 보존됨
            self.assertEqual(out_pts, vfr_pts)

        # 2) 홀수 해상도(321x241)도 yuv420p 짝수(322x242)로 깨짐 없이 인코딩 확인
        odd_tmp = self.store.reserve_temp_path()
        w = wook_live_parking_video_io.H264Mp4Writer(odd_tmp, width=321, height=241)
        w.write_frame(np.full((241, 321, 3), 80, dtype=np.uint8), 0)
        w.write_frame(np.full((241, 321, 3), 120, dtype=np.uint8), 200)
        verified = w.finish(last_frame_duration_ms=200)
        self.assertEqual((verified.width, verified.height), (322, 242))
        self.assertEqual(verified.codec_name, "h264")
        self.assertEqual(verified.pix_fmt, "yuv420p")
        self.assertTrue(verified.faststart)
        odd_tmp.unlink(missing_ok=True)

        # 3) 한글 폰트 확인 및 한글 번호판 라벨이 실제로 깨지지 않고 구별되어 그려지는지 검증
        font_path = wook_live_parking_renderer.find_korean_font_path()
        self.assertIsNotNone(font_path, "한글 TrueType 폰트를 찾을 수 있어야 합니다.")
        renderer = wook_live_parking_renderer.LiveParkingFrameRenderer(font_path=font_path)
        seat = LiveParkingResolvedSeat(
            seat_id=101,
            seat_no="A-01",
            polygon_px=np.array([[60, 260], [220, 260], [220, 420], [60, 420]], dtype=np.float32),
            polygon_norm=[[0.1, 0.54], [0.34, 0.54], [0.34, 0.87], [0.1, 0.87]],
            box_px=(60.0, 260.0, 220.0, 420.0),
            area_px=25600.0,
        )
        base = np.full((480, 640, 3), 30, dtype=np.uint8)
        snap_ga = OverlayTrackSnapshot(
            analysis_vehicle_id="v-1",
            track_id="1",
            box_px=(80.0, 280.0, 200.0, 400.0),
            vehicle_detection=0.91,
            parking_status="PARKED",
            seat_ids=(101,),
            seat_nos=("A-01",),
            matched_plate="123가4567",
            plate_detection=0.88,
            ocr_vote_agreement=0.75,
            observed_at_ms=2000,
        )
        snap_na = OverlayTrackSnapshot(
            analysis_vehicle_id="v-1",
            track_id="1",
            box_px=(80.0, 280.0, 200.0, 400.0),
            vehicle_detection=0.91,
            parking_status="PARKED",
            seat_ids=(101,),
            seat_nos=("A-01",),
            matched_plate="123나4567",
            plate_detection=0.88,
            ocr_vote_agreement=0.75,
            observed_at_ms=2000,
        )
        img_ga = renderer.render_frame(base, [seat], [snap_ga])
        img_na = renderer.render_frame(base, [seat], [snap_na])
        # "가"와 "나"가 두부(□)로 깨지지 않고 실제 다른 글리프 픽셀로 렌더링되어야 함
        self.assertFalse(np.array_equal(img_ga, base))
        self.assertFalse(np.array_equal(img_ga, img_na))

        # 근거 없는 정확도/확률 문구 금지 확인
        primary = wook_live_parking_renderer.format_primary_vehicle_label(snap_ga)
        secondary = wook_live_parking_renderer.format_matched_plate_label(snap_ga)
        assert secondary is not None
        for forbidden in ("정확도", "확률", "%"):
            self.assertNotIn(forbidden, primary)
            self.assertNotIn(forbidden, secondary)
        self.assertIn("v-1", primary)
        self.assertIn("A-01", primary)
        self.assertIn("det 0.91", primary)
        self.assertIn("123가4567", secondary)
        self.assertIn("p-det 0.88", secondary)
        self.assertIn("vote 0.75", secondary)

    # ------------------------------------------------------------------
    # 4. 연결 종료·인코딩 실패·인코더 부재·배치 오류·경로 보안·TTL 정리 검증
    # ------------------------------------------------------------------
    async def test_disconnect_encoding_failure_invalid_layout_and_store_security_cleanup(self):
        # 1) 인코더 없음 -> ENCODER_UNAVAILABLE, ready 미발행, 잔여 파일 없음
        with patch.object(
            wook_live_parking_video_service,
            "check_h264_encoder_available",
            side_effect=WookLiveParkingError(code="ENCODER_UNAVAILABLE", message="H.264 인코더 없음"),
        ):
            res_enc = await self._post_analyze(
                {"session_id": str(uuid4()), "parking_context": json.dumps(_sample_parking_context())}
            )
        self.assertEqual(res_enc.events[-1]["type"], "error")
        self.assertEqual(res_enc.events[-1]["data"]["code"], "ENCODER_UNAVAILABLE")
        self.assertFalse(any(e["type"] == "ready" for e in res_enc.events))

        # 2) 배치 누락/무효 -> INVALID_LAYOUT
        res_layout = await self._post_analyze({"session_id": str(uuid4())})
        self.assertEqual(res_layout.events[-1]["type"], "error")
        self.assertEqual(res_layout.events[-1]["data"]["code"], "INVALID_LAYOUT")

        # 3) 인코딩 실패 시 불완전 임시 MP4 삭제 및 ready 미발행
        class _FailingWriter:
            def __init__(self, tmp_path: Path, width: int, height: int) -> None:
                self.tmp_path = tmp_path
                self.tmp_path.write_bytes(b"partial-broken-mp4")
                self.aborted = False

            def write_frame(self, bgr, pts_ms: int) -> None:
                raise WookLiveParkingError(code="ENCODING_FAILED", message="인코딩 실패 테스트")

            def finish(self, **kwargs):
                raise AssertionError("실패 시 finish 호출 금지")

            def abort(self) -> None:
                self.aborted = True
                self.tmp_path.unlink(missing_ok=True)

        created_writers: list[_FailingWriter] = []
        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: []
        plate_model.read_plate = lambda f, b: ("", False)
        fake_veh = SimpleNamespace(detect_vehicles=lambda frame, conf_threshold=0.10: [])
        readers = iter([
            _FakeInputReader([0, 100], width=320, height=240),
            _FakeInputReader([0, 100, 200], width=320, height=240),
        ])

        @contextmanager
        def fake_open(_path):
            r = next(readers)
            try:
                yield r
            finally:
                r.close()

        orig_analyze = wook_live_parking_video_service.analyze_and_render_live_parking

        def wrapped_fail(*args, **kwargs):
            def make_w(tmp_p, w, h):
                inst = _FailingWriter(tmp_p, w, h)
                created_writers.append(inst)
                return inst

            return orig_analyze(
                *args,
                result_store=self.store,
                plate_model_factory=lambda: plate_model,
                entrance_detector_factory=lambda: None,
                vehicle_detector_factory=lambda: fake_veh,
                video_opener=fake_open,
                writer_factory=make_w,
                **kwargs,
            )

        with patch.object(wook_live_parking_video_service, "analyze_and_render_live_parking", side_effect=wrapped_fail):
            res_fail = await self._post_analyze(
                {"session_id": str(uuid4()), "parking_context": json.dumps(_sample_parking_context())}
            )
        self.assertEqual(res_fail.events[-1]["type"], "error")
        self.assertEqual(res_fail.events[-1]["data"]["code"], "ENCODING_FAILED")
        self.assertFalse(any(e["type"] == "ready" for e in res_fail.events))
        self.assertTrue(created_writers[0].aborted)
        self.assertEqual(list(self.store.base_dir.glob("*.mp4")), [])

        # 4) 연결 종료 시 즉시 중단 + 리더/임시 업로드/부분 결과 파일 정리
        long_park = _FakeInputReader([i * 100 for i in range(120)], width=320, height=240)
        long_plate = _FakeInputReader([i * 100 for i in range(10)], width=320, height=240)
        staged_paths: list[Path] = []
        disc_readers = iter([long_plate, long_park])

        @contextmanager
        def fake_open_disc(path: Path):
            staged_paths.append(path)
            r = next(disc_readers)
            try:
                yield r
            finally:
                r.close()

        def wrapped_disc(*args, **kwargs):
            return orig_analyze(
                *args,
                result_store=self.store,
                plate_model_factory=lambda: plate_model,
                entrance_detector_factory=lambda: None,
                vehicle_detector_factory=lambda: fake_veh,
                video_opener=fake_open_disc,
                **kwargs,
            )

        with patch.object(wook_live_parking_video_service, "analyze_and_render_live_parking", side_effect=wrapped_disc):
            res_disc = await self._post_analyze(
                {"session_id": str(uuid4()), "parking_context": json.dumps(_sample_parking_context())},
                on_event=lambda e: e["type"] == "progress" and e["data"]["stage"] == "PARKING",
            )
        self.assertFalse(any(e["type"] == "ready" for e in res_disc.events))
        self.assertLess(long_park.frames_yielded, 120)
        self.assertTrue(long_park.closed)
        self.assertTrue(all(not p.exists() for p in staged_paths))
        self.assertEqual(list(self.store.base_dir.glob("*.mp4")), [])

        # 5) 경로 탈출 시도 차단 및 보관 기간(TTL) 초과 정리 검증
        with patch.object(wook_live_parking_controller, "get_result_store", return_value=self.store):
            bad_get = await self._request("GET", "/wook-live-parking/v1/results/..%2FAppStart/video")
            self.assertEqual(bad_get.status, 404)
            bad_del = await self._request("DELETE", "/wook-live-parking/v1/results/not-a-valid-id")
            self.assertEqual(bad_del.status, 400)

        short_store = LiveParkingResultStore(base_dir=Path(self._tmp_dir.name) / "ttl", ttl_sec=1.0)
        tmp_f = short_store.reserve_temp_path()
        tmp_f.write_bytes(b"mp4")
        art = short_store.commit_result(tmp_f, width=320, height=240, duration_ms=500)
        self.assertTrue(art.path.exists())
        # 생성 시각을 만료 시점으로 당겨 정리 검증
        short_store._entries[art.result_id].created_at = time.time() - 5.0
        self.assertIsNone(short_store.get_video_path(art.result_id))
        self.assertFalse(art.path.exists())

    # ------------------------------------------------------------------
    # 5. AppStart 라우터 등록 및 운영 경로 실제 모델 로더 연결 검증
    # ------------------------------------------------------------------
    def test_appstart_registers_live_parking_routes_and_real_model_loaders(self):
        import importlib
        import sys

        dummy_chatbot = SimpleNamespace(router=APIRouter(prefix="/chatbot"))
        dummy_report = SimpleNamespace(router=APIRouter(prefix="/report"))
        stub_modules: dict[str, object] = {}
        if "Controller.chatbot_controller" not in sys.modules:
            stub_modules["Controller.chatbot_controller"] = dummy_chatbot
        if "Controller.report_controller" not in sys.modules:
            stub_modules["Controller.report_controller"] = dummy_report

        with patch.dict(sys.modules, stub_modules):
            app_start = importlib.import_module("AppStart")
            app = app_start.create_app()

        openapi_paths = app.openapi()["paths"]
        self.assertIn("/wook-live-parking/v1/analyze", openapi_paths)
        self.assertIn("/wook-live-parking/v1/results/{resultId}/video", openapi_paths)
        self.assertIn("/wook-live-parking/v1/results/{resultId}", openapi_paths)
        # 기존 라우트 보존
        self.assertIn("/wook-analysis/v2/plate", openapi_paths)
        self.assertIn("/wook-analysis/v2/parking", openapi_paths)

        sentinel_plate = object()
        sentinel_car_seg = object()
        with patch.object(wook_analysis_service_v2, "get_plate_model", return_value=(sentinel_plate, False)) as mp:
            self.assertIs(wook_live_parking_video_service._load_real_plate_model(), sentinel_plate)
            mp.assert_called_once()
        with patch.object(
            wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(sentinel_car_seg, False)
        ) as mv:
            self.assertIs(wook_live_parking_video_service._load_real_parking_detector(), sentinel_car_seg)
            mv.assert_called_once()


if __name__ == "__main__":
    unittest.main()
