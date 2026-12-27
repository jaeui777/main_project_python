"""Wook 실시간 분석(/wook-live-analysis/v1) 엔드포인트·엔진·영상 IO 검증 테스트."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from fractions import Fraction
import json
import os
from pathlib import Path
import struct
import tempfile
from threading import Barrier, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import cv2
from fastapi import FastAPI
import numpy as np

from Controller import wook_live_analysis_controller
from Service import (
    wook_analysis_service_v2,
    wook_live_models,
    wook_live_parking_service,
    wook_live_plate_service,
    wook_live_video_io,
    wook_parking_analyzer_v2,
)
from Service.plate_recognizer import PlateRecognizerOnnx
from Service.wook_analysis_service_v2 import VehicleBoxDetection
from Service.wook_live_video_io import LiveVideoFrame


def _build_multipart(
    fields: dict[str, str],
    *,
    file_bytes: bytes = b"mock-live-video",
    filename: str = "sample.mp4",
) -> bytes:
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--boundary\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode("utf-8")
        )
    parts.append(
        (
            f'--boundary\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: video/mp4\r\n\r\n"
        ).encode("utf-8")
        + file_bytes
        + b"\r\n--boundary--\r\n"
    )
    return b"".join(parts)


def _encode_frame(index: int, width: int, height: int) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[0, 0, 0] = index % 256
    frame[0, 0, 1] = index // 256
    return frame


def _decode_frame_index(frame: np.ndarray) -> int:
    return int(frame[0, 0, 0]) + int(frame[0, 0, 1]) * 256


class _FakeLiveVideoReader:
    """테스트 전용 프레임·PTS 시퀀스 리더 (운영 경로에는 사용하지 않는다)."""

    def __init__(
        self,
        pts_ms_list: list[int],
        *,
        width: int = 1000,
        height: int = 600,
    ) -> None:
        self._pts_ms_list = pts_ms_list
        self._width = width
        self._height = height
        self.frames_yielded = 0
        self.bgr_decoded = 0
        self.closed = False

    def iter_frames(self, *, checkpoint=None):
        origin = self._pts_ms_list[0] if self._pts_ms_list else 0
        for idx, raw_ms in enumerate(self._pts_ms_list):
            if checkpoint is not None:
                checkpoint()
            self.frames_yielded += 1

            def _make_bgr(i: int = idx) -> np.ndarray:
                self.bgr_decoded += 1
                return _encode_frame(i, self._width, self._height)

            yield LiveVideoFrame(
                frame_index=idx,
                pts_ms=raw_ms - origin,
                width=self._width,
                height=self._height,
                _decode_bgr=_make_bgr,
            )

    def close(self) -> None:
        self.closed = True


def _sample_parking_context(
    *,
    zone_id: int = 1,
    ref_width: int = 1920,
    ref_height: int = 1080,
) -> dict:
    return {
        "zone_id": zone_id,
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


def _create_cfr_mp4_bytes(frame_count: int, *, fps: float = 10.0, width: int = 320, height: int = 240) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "cfr.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        for i in range(frame_count):
            writer.write(np.full((height, width, 3), (i * 25) % 255, dtype=np.uint8))
        writer.release()
        return Path(out_path).read_bytes()


def _patch_mp4_to_vfr(raw: bytes, entries: list[tuple[int, int]], *, timescale: int = 10240) -> bytes:
    """실제 MP4의 stts/mdhd/mvhd/tkhd를 수정하고 edts를 제거해 유효한 가변 FPS MP4를 생성한다."""
    total_dur = sum(cnt * delta for cnt, delta in entries)
    containers = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}

    def transform(buf: bytes) -> bytes:
        out = bytearray()
        pos = 0
        n = len(buf)
        while pos + 8 <= n:
            size, kind = struct.unpack(">I4s", buf[pos : pos + 8])
            if size == 0:
                size = n - pos
            payload = buf[pos + 8 : pos + size]
            if kind in containers:
                new_payload = transform(payload)
                out.extend(struct.pack(">I4s", 8 + len(new_payload), kind))
                out.extend(new_payload)
            elif kind == b"edts":
                pass
            elif kind == b"stts":
                body = struct.pack(">II", 0, len(entries))
                for cnt, delta in entries:
                    body += struct.pack(">II", cnt, delta)
                out.extend(struct.pack(">I4s", 8 + len(body), b"stts"))
                out.extend(body)
            elif kind == b"mdhd":
                b = bytearray(payload)
                struct.pack_into(">I", b, 16, total_dur)
                out.extend(struct.pack(">I4s", 8 + len(b), kind))
                out.extend(b)
            elif kind == b"mvhd":
                b = bytearray(payload)
                mvhd_ts = struct.unpack_from(">I", b, 12)[0]
                struct.pack_into(">I", b, 16, int(total_dur * mvhd_ts / timescale))
                out.extend(struct.pack(">I4s", 8 + len(b), kind))
                out.extend(b)
            elif kind == b"tkhd":
                b = bytearray(payload)
                struct.pack_into(">I", b, 20, int(total_dur * 1000 / timescale))
                out.extend(struct.pack(">I4s", 8 + len(b), kind))
                out.extend(b)
            else:
                out.extend(buf[pos : pos + size])
            pos += size
        return bytes(out)

    return transform(raw)


class WookLiveAnalysisTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.app = FastAPI()
        self.app.include_router(wook_live_analysis_controller.router)

    async def _post(
        self,
        path: str,
        fields: dict[str, str],
        *,
        file_bytes: bytes = b"mock-live-video",
        filename: str = "sample.mp4",
        on_event=None,
    ):
        body = _build_multipart(fields, file_bytes=file_bytes, filename=filename)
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
            "method": "POST",
            "scheme": "http",
            "path": path,
            "query_string": b"",
            "headers": [(b"content-type", b"multipart/form-data; boundary=boundary")],
        }
        await asyncio.wait_for(self.app(scope, incoming.get, send), timeout=15)
        return response

    def _assert_live_envelope(self, response, session_id: str, source: str) -> None:
        self.assertEqual(response.status, 200)
        self.assertEqual(response.content_type, b"application/x-ndjson")
        self.assertEqual(response.headers.get(b"x-accel-buffering"), b"no")
        self.assertIn(b"no-cache", response.headers.get(b"cache-control", b""))
        self.assertGreater(len(response.events), 0)
        for idx, (line, event) in enumerate(zip(response.lines, response.events, strict=True), start=1):
            self.assertEqual(line.count(b"\n"), 1)
            self.assertTrue(line.endswith(b"\n"))
            self.assertEqual(
                set(event.keys()),
                {"session_id", "seq", "source", "type", "video_time_ms", "data"},
            )
            self.assertNotIn("event_seq", event)
            self.assertEqual(event["session_id"], session_id)
            self.assertEqual(event["source"], source)
            self.assertEqual(event["seq"], idx)
            if event["video_time_ms"] is not None:
                self.assertIsInstance(event["video_time_ms"], int)
                self.assertGreaterEqual(event["video_time_ms"], 0)

    # ------------------------------------------------------------------
    # 1. 좌표 정규화, PTS/워터마크, 빈 프레임, 진입 전후 ID 연결, 주차 판정
    # ------------------------------------------------------------------
    async def test_parking_bbox_normalization_empty_frames_pre_entry_id_and_real_seat_judgment(self):
        # 10fps, 0~7.0s (71 프레임, 100ms 간격, 첫 PTS가 1500ms인 오프셋 -> 0ms로 정규화 검증)
        # - 0.0~0.4s (frames 0..4): 차량 없음 -> tracks: []로 tracking_frame 송신 및 워터마크 갱신
        # - 0.6~0.8s (frames 6..8): 짧은 미확정 후보(0.2s < 0.5s) -> tracking_frame만 나오고 vehicle_entered 금지!
        # - 1.4~4.4s (frames 14..44): Car 1이 seat 101(A-01) 내부 정차
        #   - 1.4s..1.8s: 진입 확정(0.5s) 전에도 동일 analysis_vehicle_id로 tracking_frame 송신 (parking_status=NOT_PARKED)
        #   - 2.0s: vehicle_entered 1회 발행 (동일 analysis_vehicle_id, entry_order=1)
        #   - 2.0s~3.2s: 정지 2.0s 미달 -> 여전히 NOT_PARKED (과거 프레임 덮어쓰지 않음)
        #   - 3.6s: 정지 2.0s 달성 -> parking_changed(version=1, PARKED, [101], ["A-01"]) 발행
        # - 4.6~5.4s (frames 46..54): Car 1 통로로 부드럽게 이동 (동일 트랙 유지)
        # - 5.6~7.0s (frames 56..70): 통로에서 0.8s 이탈 유지 -> parking_changed(version=2, NOT_PARKED, [], [])
        pts_list = [1500 + i * 100 for i in range(71)]
        # 1280x720 영상 기준 seat 101 정규화 [0.10..0.35, 0.60..0.90] => 픽셀 [128..448, 432..648]
        # Car 1 박스: (160, 468, 416, 612) -> 정규화 [0.125, 0.65, 0.325, 0.85]
        # 통로 박스: (512, 468, 768, 612) -> 정규화 [0.40, 0.65, 0.60, 0.85]
        # 화면 경계 초과 박스 테스트용 미확정 후보: (-10, 72, 128, 216) -> 정규화 [0.0, 0.1, 0.1, 0.3]
        dets_by_frame: dict[int, list[VehicleBoxDetection]] = {}
        for i in range(71):
            if 6 <= i <= 8:
                dets_by_frame[i] = [VehicleBoxDetection((-10.0, 72.0, 128.0, 216.0), 0.77, 0)]
            elif 14 <= i <= 44:
                dets_by_frame[i] = [VehicleBoxDetection((160.0, 468.0, 416.0, 612.0), 0.9123, 0)]
            elif 46 <= i <= 54:
                frac = (i - 44) / 10.0
                x1 = 160.0 + (512.0 - 160.0) * frac
                dets_by_frame[i] = [VehicleBoxDetection((x1, 468.0, x1 + 256.0, 612.0), 0.89, 0)]
            elif 56 <= i <= 70:
                dets_by_frame[i] = [VehicleBoxDetection((512.0, 468.0, 768.0, 612.0), 0.88, 0)]
            else:
                dets_by_frame[i] = []

        detector_calls: list[int] = []
        fake_detector = SimpleNamespace(
            detect_vehicles=lambda frame, conf_threshold=0.10: (
                detector_calls.append(_decode_frame_index(frame)) or dets_by_frame[_decode_frame_index(frame)]
            )
        )
        reader = _FakeLiveVideoReader(pts_list, width=1280, height=720)

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        session_id = str(uuid4())
        with (
            patch.object(wook_live_parking_service, "_load_live_parking_detector", return_value=fake_detector),
            patch.object(wook_live_parking_service, "open_live_video", side_effect=fake_open),
            patch.object(
                wook_analysis_service_v2,
                "get_slot_model",
                side_effect=AssertionError("실시간 분석에서 slot.onnx를 자동 재탐지하면 안 됨"),
            ),
        ):
            res = await self._post(
                "/wook-live-analysis/v1/parking/stream",
                {
                    "session_id": session_id,
                    "parking_context": json.dumps(_sample_parking_context(ref_width=1920, ref_height=1080)),
                },
            )

        self._assert_live_envelope(res, session_id, "parking")
        self.assertTrue(reader.closed)

        # 1) 처리 간격 0.2초: 71개 원본 프레임 중 2프레임(200ms)마다 36프레임만 추론 (모든 원본 프레임 추론 금지)
        self.assertEqual(len(detector_calls), 36)
        self.assertEqual(reader.bgr_decoded, 36)

        # 2) 첫 이벤트는 layout_ready
        self.assertEqual(res.events[0]["type"], "layout_ready")
        self.assertIsNone(res.events[0]["video_time_ms"])
        layout_data = res.events[0]["data"]
        self.assertEqual(layout_data["source_width"], 1280)
        self.assertEqual(layout_data["source_height"], 720)
        self.assertEqual([s["seat_id"] for s in layout_data["seats"]], [101, 102, 205])

        # 3) tracking_frame: 첫 표시 프레임 기준 0ms 정규화 + 빈 프레임 tracks: [] + 단조 워터마크
        frames = [e["data"] for e in res.events if e["type"] == "tracking_frame"]
        self.assertEqual(len(frames), 36)
        self.assertEqual(frames[0]["frame_index"], 0)
        self.assertEqual(frames[0]["pts_ms"], 0)
        self.assertEqual(frames[0]["processed_until_ms"], 0)
        self.assertEqual(frames[0]["tracks"], [])
        self.assertEqual(frames[1]["frame_index"], 2)
        self.assertEqual(frames[1]["pts_ms"], 200)
        self.assertEqual(frames[1]["tracks"], [])
        watermarks = [f["processed_until_ms"] for f in frames]
        self.assertEqual(watermarks, sorted(watermarks))

        # 4) 미확정 후보(frame 8, 800ms)는 tracking_frame에 좌표 정규화 클램핑([0.0, 0.1, 0.1, 0.3])으로 나오지만
        #    vehicle_entered로는 절대 확정되지 않는다.
        frame_800 = next(f for f in frames if f["pts_ms"] == 800)
        self.assertEqual(len(frame_800["tracks"]), 1)
        cand_track = frame_800["tracks"][0]
        self.assertEqual(cand_track["bbox"], [0.0, 0.1, 0.1, 0.3])
        self.assertEqual(cand_track["detection_score"], 0.77)
        self.assertTrue(cand_track["observed"])
        self.assertNotIn("plate", cand_track)
        self.assertNotIn("MATCHED", cand_track)

        # 5) vehicle_entered: 미확정 후보는 제외, 실제 Car 1만 정확히 1회 발행
        entered = [e for e in res.events if e["type"] == "vehicle_entered"]
        self.assertEqual(len(entered), 1)
        car1_vid = entered[0]["data"]["analysis_vehicle_id"]
        self.assertNotEqual(car1_vid, cand_track["analysis_vehicle_id"])
        self.assertEqual(entered[0]["data"]["entry_order"], 1)
        self.assertIsInstance(entered[0]["data"]["initial_track_id"], str)
        entered_ms = entered[0]["video_time_ms"]
        # 0.5초 진입 확인 기준 유지: Car 1 첫 등장 1400ms, ByteTrack 확정 1600ms -> 진입 확정은 >= 1900ms
        self.assertGreaterEqual(entered_ms, 1900)

        # 6) 확정 전 tracking_frame에서도 동일한 analysis_vehicle_id 사용 + 정확한 좌표 정규화
        pre_entry_frames = [
            f for f in frames
            if f["pts_ms"] < entered_ms and any(t["analysis_vehicle_id"] == car1_vid for t in f["tracks"])
        ]
        self.assertGreater(len(pre_entry_frames), 0)
        pre_track = next(t for t in pre_entry_frames[0]["tracks"] if t["analysis_vehicle_id"] == car1_vid)
        self.assertEqual(pre_track["bbox"], [0.125, 0.65, 0.325, 0.85])
        self.assertEqual(pre_track["detection_score"], 0.9123)
        self.assertEqual(pre_track["parking_status"], "NOT_PARKED")
        self.assertEqual(pre_track["seat_ids"], [])
        self.assertEqual(pre_track["seat_nos"], [])

        # 7) 주차 판정 (정지 2초 유지 + 실제 DB seat_id=101, seat_no="A-01" + 판정 시각·신뢰도 + 과거 프레임 비덮어쓰기)
        changes = [e for e in res.events if e["type"] == "parking_changed"]
        self.assertEqual(len(changes), 2)
        parked_ev, left_ev = changes[0], changes[1]
        self.assertEqual(parked_ev["data"]["analysis_vehicle_id"], car1_vid)
        self.assertEqual(parked_ev["data"]["version"], 1)
        self.assertEqual(parked_ev["data"]["parking_status"], "PARKED")
        self.assertEqual(parked_ev["data"]["seat_ids"], [101])
        self.assertEqual(parked_ev["data"]["seat_nos"], ["A-01"])
        self.assertEqual(parked_ev["data"]["decided_at_ms"], parked_ev["video_time_ms"])
        self.assertEqual(
            parked_ev["data"]["confidence"],
            {"vehicle_detection": 0.9123, "plate_detection": None, "ocr_vote_agreement": None},
        )
        self.assertEqual(entered[0]["data"]["entered_at_ms"], entered_ms)
        self.assertEqual(entered[0]["data"]["first_seen_ms"], 1400)
        self.assertEqual(
            entered[0]["data"]["confidence"],
            {"vehicle_detection": 0.9123, "plate_detection": None, "ocr_vote_agreement": None},
        )
        # 첫 주차 체크(1600ms)로부터 최소 2000ms 이상 지난 시점(>= 3600ms)에 PARKED 확정
        self.assertGreaterEqual(parked_ev["video_time_ms"], 3600)

        # 확정 이전 프레임은 NOT_PARKED, 확정 이후~이탈 전 프레임은 PARKED 유지
        for f in frames:
            t_list = [t for t in f["tracks"] if t["analysis_vehicle_id"] == car1_vid]
            if not t_list:
                continue
            tr = t_list[0]
            if f["pts_ms"] < parked_ev["video_time_ms"]:
                self.assertEqual(tr["parking_status"], "NOT_PARKED")
                self.assertEqual(tr["seat_ids"], [])
            elif f["pts_ms"] < left_ev["video_time_ms"]:
                self.assertEqual(tr["parking_status"], "PARKED")
                self.assertEqual(tr["seat_ids"], [101])
                self.assertEqual(tr["seat_nos"], ["A-01"])
            else:
                self.assertEqual(tr["parking_status"], "NOT_PARKED")
                self.assertEqual(tr["seat_ids"], [])

        self.assertEqual(left_ev["data"]["analysis_vehicle_id"], car1_vid)
        self.assertEqual(left_ev["data"]["version"], 2)
        self.assertEqual(left_ev["data"]["parking_status"], "NOT_PARKED")
        self.assertEqual(left_ev["data"]["seat_ids"], [])
        self.assertEqual(left_ev["data"]["seat_nos"], [])
        self.assertEqual(left_ev["data"]["decided_at_ms"], left_ev["video_time_ms"])
        self.assertEqual(
            left_ev["data"]["confidence"],
            {"vehicle_detection": 0.88, "plate_detection": None, "ocr_vote_agreement": None},
        )

        # 8) 종료 source_complete (실제 처리량 포함, 미확정 duration/total_frames는 None이며 임의 퍼센트 없음)
        self.assertEqual(res.events[-1]["type"], "source_complete")
        complete_data = res.events[-1]["data"]
        self.assertEqual(complete_data["source"], "parking")
        self.assertEqual(complete_data["status"], "COMPLETED")
        self.assertEqual(complete_data["processed_until_ms"], 7000)
        self.assertEqual(complete_data["frames_read"], 71)
        self.assertEqual(complete_data["frames_processed"], 36)
        self.assertIsNone(complete_data["total_frames"])
        self.assertIsNone(complete_data["duration_ms"])
        self.assertNotIn("progress_percent", complete_data)
        self.assertEqual(res.events[-1]["video_time_ms"], 7000)

    # ------------------------------------------------------------------
    # 2. 추적 ID 재연결, 가림 구간 가짜 박스 금지, WRONG_PARKING 다중 seat_id
    # ------------------------------------------------------------------
    async def test_parking_track_relink_no_fake_box_on_occlusion_and_wrong_parking(self):
        # 5fps (200ms 간격, 0..7600ms):
        # - 0..2400ms: seat 101 내부 정차 (PARKED 확정 at 2000ms)
        # - 2600..3000ms (0.6초 가림): 차량 미관측 -> tracking_frame은 tracks: [] (가짜 박스 생성 금지!)
        # - 3200..4400ms: 동일 위치 재등장, tracker가 새 raw track_id="9" 부여 -> 기존 analysis_vehicle_id="v-1"로 재연결!
        # - 4600..7600ms: seat 101과 seat 102 두 칸에 걸침 -> WRONG_PARKING([101, 102], ["A-01", "A-02"]) 확정 (version=2)
        pts_list = [i * 200 for i in range(39)]
        box_seat_101 = (130.0, 390.0, 310.0, 500.0)   # 1000x600 기준 seat 101=[100..350, 360..540]
        box_straddle = (130.0, 210.0, 310.0, 430.0)   # seat 102=[100..350, 90..270] + seat 101=[100..350, 360..540]

        class _SwapIdTracker:
            def update(self, detections, video_time_sec: float):
                if not detections:
                    return []
                # 가림 이후에는 raw track_id가 1에서 9로 바뀜
                tid = 1 if video_time_sec < 2.6 else 9
                start_sec = 0.0 if tid == 1 else 3.2
                return [(tid, detections[0].box, detections[0].score, start_sec)]

        dets_by_idx: dict[int, list[VehicleBoxDetection]] = {}
        for i in range(39):
            t_ms = i * 200
            if t_ms <= 2400:
                dets_by_idx[i] = [VehicleBoxDetection(box_seat_101, 0.94, 0)]
            elif 2600 <= t_ms <= 3000:
                dets_by_idx[i] = []
            elif 3200 <= t_ms <= 4400:
                dets_by_idx[i] = [VehicleBoxDetection(box_seat_101, 0.93, 0)]
            else:
                dets_by_idx[i] = [VehicleBoxDetection(box_straddle, 0.92, 0)]

        fake_detector = SimpleNamespace(
            detect_vehicles=lambda frame, conf_threshold=0.10: dets_by_idx[_decode_frame_index(frame)]
        )
        reader = _FakeLiveVideoReader(pts_list, width=1000, height=600)

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        session_id = str(uuid4())
        with (
            patch.object(wook_live_parking_service, "_load_live_parking_detector", return_value=fake_detector),
            patch.object(wook_live_parking_service, "_create_default_tracker", return_value=_SwapIdTracker()),
            patch.object(wook_live_parking_service, "open_live_video", side_effect=fake_open),
        ):
            res = await self._post(
                "/wook-live-analysis/v1/parking/stream",
                {
                    "session_id": session_id,
                    "parking_context": json.dumps(_sample_parking_context(ref_width=1000, ref_height=600)),
                },
            )

        self._assert_live_envelope(res, session_id, "parking")

        # 동일 차량 진입 이벤트는 재연결 후에도 중복 발행 금지 (1회만)
        entered = [e["data"] for e in res.events if e["type"] == "vehicle_entered"]
        self.assertEqual(len(entered), 1)
        self.assertEqual(entered[0]["analysis_vehicle_id"], "v-1")
        self.assertEqual(entered[0]["initial_track_id"], "1")
        self.assertEqual(entered[0]["entry_order"], 1)

        # 가림 구간(2600~3000ms)에는 가짜 박스를 생성하지 않고 tracks: [] 송신
        frames = [e["data"] for e in res.events if e["type"] == "tracking_frame"]
        for occ_ms in (2600, 2800, 3000):
            occ_frame = next(f for f in frames if f["pts_ms"] == occ_ms)
            self.assertEqual(occ_frame["tracks"], [])

        # 재연결 후 raw track_id는 "9"지만 analysis_vehicle_id는 "v-1" 유지 및 기존 PARKED 상태 유지
        relinked_frame = next(f for f in frames if f["pts_ms"] == 3200)
        self.assertEqual(len(relinked_frame["tracks"]), 1)
        self.assertEqual(relinked_frame["tracks"][0]["track_id"], "9")
        self.assertEqual(relinked_frame["tracks"][0]["analysis_vehicle_id"], "v-1")
        self.assertEqual(relinked_frame["tracks"][0]["parking_status"], "PARKED")
        self.assertEqual(relinked_frame["tracks"][0]["seat_ids"], [101])

        # 두 칸 걸침 WRONG_PARKING 전환도 동일 analysis_vehicle_id="v-1", version=2로 발행
        changes = [e["data"] for e in res.events if e["type"] == "parking_changed"]
        self.assertEqual(
            [
                (c["analysis_vehicle_id"], c["version"], c["parking_status"], c["seat_ids"], c["seat_nos"])
                for c in changes
            ],
            [
                ("v-1", 1, "PARKED", [101], ["A-01"]),
                ("v-1", 2, "WRONG_PARKING", [101, 102], ["A-01", "A-02"]),
            ],
        )
        self.assertLess(changes[0]["decided_at_ms"], changes[1]["decided_at_ms"])
        self.assertEqual(changes[0]["confidence"]["vehicle_detection"], 0.94)
        self.assertEqual(changes[1]["confidence"]["vehicle_detection"], 0.92)

    # ------------------------------------------------------------------
    # 3. 실제 VFR MP4 PTS 읽기 + VFR 타임스탬프 누락 시 임의 계산 금지 + PyAV 지원 검증
    # ------------------------------------------------------------------
    async def test_real_vfr_mp4_pts_watermark_and_no_unverified_fps_fabrication(self):
        # 1) 실제 VFR MP4 생성 (timescale=10240 -> 각 프레임 간격: 100, 300, 50, 250, 100, 400ms)
        #    실제 표시 시각: 0, 100, 400, 450, 700, 800ms (평균 FPS ~ 5.0 -> frame_index/fps라면 0, 200, 400, 600, 800, 1000으로 틀림!)
        cfr_bytes = _create_cfr_mp4_bytes(6, fps=10.0, width=320, height=240)
        vfr_entries = [(1, 1024), (1, 3072), (1, 512), (1, 2560), (1, 1024), (1, 4096)]
        vfr_bytes = _patch_mp4_to_vfr(cfr_bytes, vfr_entries)

        fake_detector = SimpleNamespace(detect_vehicles=lambda frame, conf_threshold=0.10: [])
        session_id = str(uuid4())
        with patch.object(wook_live_parking_service, "_load_live_parking_detector", return_value=fake_detector):
            res = await self._post(
                "/wook-live-analysis/v1/parking/stream",
                {
                    "session_id": session_id,
                    "parking_context": json.dumps(_sample_parking_context(ref_width=320, ref_height=240)),
                },
                file_bytes=vfr_bytes,
                filename="vfr_parking.mp4",
            )

        self._assert_live_envelope(res, session_id, "parking")
        frames = [e["data"] for e in res.events if e["type"] == "tracking_frame"]
        # 200ms 처리 간격 기준 실제 처리되는 프레임: (0, 0ms), (2, 400ms), (4, 700ms)
        self.assertEqual(
            [(f["frame_index"], f["pts_ms"], f["processed_until_ms"]) for f in frames],
            [(0, 0, 0), (2, 400, 400), (4, 700, 700)],
        )
        # 최종 프레임(index=5, 800ms)까지 처리 완료 워터마크 + 실제 컨테이너 duration_ms(1200ms)·total_frames(6) 반영
        self.assertEqual(res.events[-1]["type"], "source_complete")
        vfr_complete = res.events[-1]["data"]
        self.assertEqual(vfr_complete["source"], "parking")
        self.assertEqual(vfr_complete["status"], "COMPLETED")
        self.assertEqual(vfr_complete["processed_until_ms"], 800)
        self.assertEqual(vfr_complete["duration_ms"], 1200)
        self.assertEqual(vfr_complete["frames_read"], 6)
        self.assertEqual(vfr_complete["frames_processed"], 3)
        self.assertEqual(vfr_complete["total_frames"], 6)

        # 2) OpenCV에서 CAP_PROP_POS_MSEC가 VFR/비검증 영상에 대해 0.0으로 멈춰 있을 때
        #    frame_index/fps로 임의 생성하지 않고 INVALID_VIDEO_TIMESTAMPS 오류를 발생시켜야 한다.
        broken_cap = Mock()
        broken_cap.grab.side_effect = [True, True, True, False]
        broken_cap.retrieve.return_value = (True, np.zeros((240, 320, 3), dtype=np.uint8))
        broken_cap.get.side_effect = lambda prop: (
            30.0 if prop == cv2.CAP_PROP_FPS
            else 320.0 if prop == cv2.CAP_PROP_FRAME_WIDTH
            else 240.0 if prop == cv2.CAP_PROP_FRAME_HEIGHT
            else 0.0  # 모든 프레임 POS_MSEC=0.0 (검증 불가)
        )
        with tempfile.TemporaryDirectory() as td:
            dummy_avi = Path(td) / "no_ts.avi"
            dummy_avi.write_bytes(b"RIFF\x10\x00\x00\x00AVI dummydata123456")
            with patch.object(wook_live_video_io.plate_video_io, "open_video", return_value=broken_cap):
                with self.assertRaises(wook_live_models.WookLiveError) as ctx:
                    with wook_live_video_io.open_live_video(dummy_avi, prefer_pyav=False) as r:
                        list(r.iter_frames())
                self.assertEqual(ctx.exception.code, "INVALID_VIDEO_TIMESTAMPS")
                broken_cap.release.assert_called_once()

        # 3) PyAV가 설치된 환경에서는 _PyAvVideoReader가 frame.pts * time_base를 0ms 정규화하고 close()를 보장한다.
        class _FakeAvFrame:
            def __init__(self, pts: int, idx: int) -> None:
                self.pts = pts
                self.time_base = Fraction(1, 1000)
                self.width = 320
                self.height = 240
                self._idx = idx

            def to_ndarray(self, format: str = "bgr24") -> np.ndarray:
                assert format == "bgr24"
                return _encode_frame(self._idx, 320, 240)

        fake_container = Mock()
        fake_stream = SimpleNamespace(type="video", time_base=Fraction(1, 1000))
        fake_container.streams = [fake_stream]
        fake_container.decode.return_value = iter([
            _FakeAvFrame(500, 0),
            _FakeAvFrame(600, 1),
            _FakeAvFrame(900, 2),
        ])
        fake_av = SimpleNamespace(open=Mock(return_value=fake_container))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.mp4"
            p.write_bytes(cfr_bytes)
            with patch.object(wook_live_video_io, "_pyav", fake_av):
                with wook_live_video_io.open_live_video(p, prefer_pyav=True) as r:
                    got = [(f.frame_index, f.pts_ms) for f in r.iter_frames()]
            self.assertEqual(got, [(0, 0), (1, 100), (2, 400)])
            fake_container.close.assert_called_once()

    # ------------------------------------------------------------------
    # 4. 번호판 분석: OCR 실패 자리 보존, 동일 번호판 비중복제거, 진입 순서, 즉시 스트리밍
    # ------------------------------------------------------------------
    async def test_plate_stream_preserves_ocr_errors_duplicate_plates_and_entry_order(self):
        # 10fps, 160프레임 (100ms 간격, frame_step=2 -> 짝수 프레임 처리):
        # - Car 1 (frames 0..24): "12가3456" OK (3회 조기 확정 후 OCR 중단)
        # - Car 2 (frames 40..58): 번호판 미탐지 + 입구 차량 존재 -> entrance_vehicle_fallback -> OCR_ERROR/null (entry_order=2)
        # - Car 3 (frames 76..94): 번호판 탐지되나 OCR 계속 실패 -> OCR_ERROR/null (entry_order=3)
        # - Car 4 (frames 112..126): "12가3456" (Car 1과 동일 번호판!) -> 중복 제거 금지! OK (entry_order=4)
        # - Car 5 (frames 144..158): "78나9012" OK (entry_order=5)
        frame_count = 160
        pts_list = [i * 100 for i in range(frame_count)]
        plate_dets: dict[int, list] = {}
        veh_dets: dict[int, list[VehicleBoxDetection]] = {}
        for i in range(frame_count):
            if 0 <= i <= 24:
                plate_dets[i] = [([200.0, 300.0, 320.0, 340.0], 0.95)]
            elif 40 <= i <= 58:
                plate_dets[i] = []
                veh_dets[i] = [VehicleBoxDetection((250.0, 180.0, 750.0, 520.0), 0.92, 2)]
            elif 76 <= i <= 94:
                plate_dets[i] = [([450.0, 300.0, 570.0, 340.0], 0.90)]
            elif 112 <= i <= 126:
                plate_dets[i] = [([200.0, 300.0, 320.0, 340.0], 0.95)]
            elif 144 <= i <= 158:
                plate_dets[i] = [([700.0, 300.0, 820.0, 340.0], 0.96)]
            else:
                plate_dets[i] = []

        ocr_calls = {"car1": 0, "car3": 0, "car4": 0, "car5": 0}
        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: plate_dets[_decode_frame_index(f)]

        def fake_read(frame, box):
            idx = _decode_frame_index(frame)
            if idx <= 24:
                ocr_calls["car1"] += 1
                return "12가3456", True
            if idx <= 94:
                ocr_calls["car3"] += 1
                return "BAD", False
            if idx <= 126:
                ocr_calls["car4"] += 1
                return "12가3456", True
            ocr_calls["car5"] += 1
            return "78나9012", True

        plate_model.read_plate = fake_read
        fake_entrance = SimpleNamespace(
            detect_vehicles=lambda f, conf_threshold=0.35: veh_dets.get(_decode_frame_index(f), [])
        )
        reader = _FakeLiveVideoReader(pts_list, width=1000, height=600)
        yielded_at_first_plate: list[int] = []

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        def on_event(event):
            if event["type"] == "plate_result" and not yielded_at_first_plate:
                yielded_at_first_plate.append(reader.frames_yielded)
            return False

        session_id = str(uuid4())
        with (
            patch.object(wook_live_plate_service, "_load_live_plate_model", return_value=plate_model),
            patch.object(wook_live_plate_service, "_load_optional_entrance_detector", return_value=fake_entrance),
            patch.object(wook_live_plate_service, "open_live_video", side_effect=fake_open),
        ):
            res = await self._post(
                "/wook-live-analysis/v1/plate/stream",
                {"session_id": session_id},
                on_event=on_event,
            )

        self._assert_live_envelope(res, session_id, "plate")
        self.assertTrue(reader.closed)

        plate_events = [e["data"] for e in res.events if e["type"] == "plate_result"]
        self.assertEqual(
            [(p["entry_order"], p["plate"], p["ocr_status"]) for p in plate_events],
            [
                (1, "12가3456", "OK"),
                (2, None, "OCR_ERROR"),
                (3, None, "OCR_ERROR"),
                (4, "12가3456", "OK"),
                (5, "78나9012", "OK"),
            ],
        )
        # 요청 내 고유 detection_id 보장
        det_ids = [p["detection_id"] for p in plate_events]
        self.assertEqual(len(det_ids), len(set(det_ids)))
        self.assertTrue(all(isinstance(did, str) and did for did in det_ids))
        # 조기 확정 후 추가 OCR 중단 검증
        self.assertEqual(ocr_calls["car1"], 3)
        self.assertEqual(ocr_calls["car4"], 3)
        self.assertEqual(ocr_calls["car5"], 3)
        # 전체 영상 종료 전 실시간 스트리밍 도착 검증
        self.assertLess(yielded_at_first_plate[0], frame_count)
        # 종료 이벤트 및 신뢰도 확인
        self.assertEqual(
            plate_events[0]["confidence"],
            {"vehicle_detection": None, "plate_detection": 0.95, "ocr_vote_agreement": 1.0},
        )
        self.assertEqual(
            plate_events[1]["confidence"],
            {"vehicle_detection": 0.92, "plate_detection": None, "ocr_vote_agreement": None},
        )
        self.assertEqual(
            plate_events[2]["confidence"],
            {"vehicle_detection": None, "plate_detection": 0.9, "ocr_vote_agreement": 0.0},
        )
        self.assertEqual(
            plate_events[4]["confidence"],
            {"vehicle_detection": None, "plate_detection": 0.96, "ocr_vote_agreement": 1.0},
        )
        self.assertEqual(res.events[-1]["type"], "source_complete")
        plate_complete = res.events[-1]["data"]
        self.assertEqual(plate_complete["source"], "plate")
        self.assertEqual(plate_complete["status"], "COMPLETED")
        self.assertEqual(plate_complete["processed_until_ms"], 15900)
        self.assertEqual(plate_complete["frames_read"], 160)
        self.assertEqual(plate_complete["frames_processed"], 80)

    # ------------------------------------------------------------------
    # 5. 오류 구분 (업로드/영상 손상/모델 없음/배치 불일치·무효)
    # ------------------------------------------------------------------
    async def test_errors_distinguish_upload_corrupt_video_missing_model_and_invalid_layout(self):
        session_id = str(uuid4())

        # 1) 빈 session_id -> INVALID_REQUEST
        res_req = await self._post("/wook-live-analysis/v1/plate/stream", {"session_id": "   "})
        self._assert_live_envelope(res_req, "   ", "plate")
        self.assertEqual(res_req.events[-1]["type"], "error")
        self.assertEqual(res_req.events[-1]["data"]["code"], "INVALID_REQUEST")
        self.assertTrue(res_req.events[-1]["data"]["fatal"])

        # 2) 빈 업로드 파일 -> UPLOAD_ERROR
        res_empty = await self._post(
            "/wook-live-analysis/v1/plate/stream",
            {"session_id": session_id},
            file_bytes=b"",
        )
        self._assert_live_envelope(res_empty, session_id, "plate")
        self.assertEqual(res_empty.events[-1]["type"], "error")
        self.assertEqual(res_empty.events[-1]["data"]["code"], "UPLOAD_ERROR")
        self.assertFalse(any(e["type"] == "source_complete" for e in res_empty.events))

        # 3) 손상/잘린 영상 -> INVALID_VIDEO
        dummy_det = SimpleNamespace(detect_vehicles=lambda frame, conf_threshold=0.10: [])
        with patch.object(wook_live_parking_service, "_load_live_parking_detector", return_value=dummy_det):
            res_corrupt = await self._post(
                "/wook-live-analysis/v1/parking/stream",
                {
                    "session_id": session_id,
                    "parking_context": json.dumps(_sample_parking_context()),
                },
                file_bytes=b"not-a-valid-video-container",
            )
        self._assert_live_envelope(res_corrupt, session_id, "parking")
        self.assertEqual(res_corrupt.events[-1]["type"], "error")
        self.assertEqual(res_corrupt.events[-1]["data"]["code"], "INVALID_VIDEO")

        # 4) 모델 없음 -> MODEL_UNAVAILABLE (운영 경로의 실제 모델 로더 실패)
        with patch.object(
            wook_parking_analyzer_v2,
            "get_parking_vehicle_detector",
            side_effect=wook_analysis_service_v2.V2AnalysisError(
                stage="model_load", code="MODEL_UNAVAILABLE", message="car_seg.onnx 없음", fatal=True
            ),
        ):
            res_model = await self._post(
                "/wook-live-analysis/v1/parking/stream",
                {
                    "session_id": session_id,
                    "parking_context": json.dumps(_sample_parking_context()),
                },
            )
        self._assert_live_envelope(res_model, session_id, "parking")
        self.assertEqual(res_model.events[-1]["type"], "error")
        self.assertEqual(res_model.events[-1]["data"]["code"], "MODEL_UNAVAILABLE")

        # 5) 배치 누락 / 픽셀 좌표(0~1 위반) / 빈 seats -> INVALID_LAYOUT
        bad_pixel_ctx = _sample_parking_context()
        bad_pixel_ctx["seats"][0]["polygon"] = [[100, 200], [300, 200], [300, 400], [100, 400]]
        empty_seats_ctx = {"zone_id": 1, "reference_width": 1920, "reference_height": 1080, "seats": []}
        for raw_ctx in (None, "{bad-json", json.dumps(bad_pixel_ctx), json.dumps(empty_seats_ctx)):
            fields = {"session_id": session_id}
            if raw_ctx is not None:
                fields["parking_context"] = raw_ctx
            res_bad = await self._post("/wook-live-analysis/v1/parking/stream", fields)
            self._assert_live_envelope(res_bad, session_id, "parking")
            self.assertEqual(res_bad.events[-1]["type"], "error")
            self.assertEqual(res_bad.events[-1]["data"]["code"], "INVALID_LAYOUT")
            self.assertFalse(any(e["type"] == "source_complete" for e in res_bad.events))

        # 6) 중복 seat_id -> LAYOUT_MISMATCH
        dup_ctx = _sample_parking_context()
        dup_ctx["seats"][1]["seat_id"] = dup_ctx["seats"][0]["seat_id"]
        res_dup = await self._post(
            "/wook-live-analysis/v1/parking/stream",
            {"session_id": session_id, "parking_context": json.dumps(dup_ctx)},
        )
        self._assert_live_envelope(res_dup, session_id, "parking")
        self.assertEqual(res_dup.events[-1]["type"], "error")
        self.assertEqual(res_dup.events[-1]["data"]["code"], "LAYOUT_MISMATCH")

    # ------------------------------------------------------------------
    # 6. 연결 종료 시 분석 즉시 중단 + 리더/임시파일 정리 + 동시 요청 완전 격리
    # ------------------------------------------------------------------
    async def test_disconnect_stops_analysis_cleans_resources_and_concurrent_sessions_isolated(self):
        # 1) 주차 스트림 중 클라이언트 연결 종료 -> 조기 중단, reader.close(), 임시 파일 삭제
        pts_list = [i * 200 for i in range(100)]
        reader = _FakeLiveVideoReader(pts_list, width=1000, height=600)
        staged_paths: list[Path] = []
        worker_threads: list[int] = []
        loop_thread = get_ident()

        @contextmanager
        def fake_open(path: Path):
            staged_paths.append(path)
            worker_threads.append(get_ident())
            try:
                yield reader
            finally:
                reader.close()

        box = [VehicleBoxDetection((130.0, 390.0, 310.0, 500.0), 0.94, 0)]
        fake_detector = SimpleNamespace(detect_vehicles=lambda frame, conf_threshold=0.10: box)

        with (
            patch.object(wook_live_parking_service, "_load_live_parking_detector", return_value=fake_detector),
            patch.object(wook_live_parking_service, "open_live_video", side_effect=fake_open),
        ):
            res_disc = await self._post(
                "/wook-live-analysis/v1/parking/stream",
                {
                    "session_id": str(uuid4()),
                    "parking_context": json.dumps(_sample_parking_context(ref_width=1000, ref_height=600)),
                },
                on_event=lambda e: e["type"] == "vehicle_entered",
            )

        self.assertTrue(any(e["type"] == "vehicle_entered" for e in res_disc.events))
        self.assertFalse(any(e["type"] == "source_complete" for e in res_disc.events))
        self.assertLess(reader.frames_yielded, len(pts_list))
        self.assertTrue(reader.closed)
        self.assertFalse(staged_paths[0].exists())
        self.assertNotEqual(worker_threads[0], loop_thread)

        # 2) 번호판 스트림 중 연결 종료 -> 조기 중단, reader.close(), 임시 파일 삭제
        plate_reader = _FakeLiveVideoReader([i * 100 for i in range(120)], width=1000, height=600)
        plate_staged: list[Path] = []

        @contextmanager
        def fake_plate_open(path: Path):
            plate_staged.append(path)
            try:
                yield plate_reader
            finally:
                plate_reader.close()

        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: [([200.0, 300.0, 320.0, 340.0], 0.95)]
        plate_model.read_plate = lambda f, b: ("12가3456", True)

        with (
            patch.object(wook_live_plate_service, "_load_live_plate_model", return_value=plate_model),
            patch.object(wook_live_plate_service, "_load_optional_entrance_detector", return_value=None),
            patch.object(wook_live_plate_service, "open_live_video", side_effect=fake_plate_open),
        ):
            res_plate_disc = await self._post(
                "/wook-live-analysis/v1/plate/stream",
                {"session_id": str(uuid4())},
                on_event=lambda e: e["type"] == "plate_result",
            )

        self.assertTrue(any(e["type"] == "plate_result" for e in res_plate_disc.events))
        self.assertFalse(any(e["type"] == "source_complete" for e in res_plate_disc.events))
        self.assertLess(plate_reader.frames_yielded, 120)
        self.assertTrue(plate_reader.closed)
        self.assertFalse(plate_staged[0].exists())

        # 3) 동시 2개 주차 세션이 추적기·차량 ID·seq를 공유하지 않는지 Barrier로 검증
        barrier = Barrier(2, timeout=5.0)

        def sync_detect(frame, conf_threshold=0.10):
            if _decode_frame_index(frame) == 0:
                barrier.wait()
            return box

        sync_detector = SimpleNamespace(detect_vehicles=sync_detect)
        readers = iter([
            _FakeLiveVideoReader([i * 200 for i in range(15)], width=1000, height=600),
            _FakeLiveVideoReader([i * 200 for i in range(15)], width=1000, height=600),
        ])

        @contextmanager
        def open_next(_path):
            r = next(readers)
            try:
                yield r
            finally:
                r.close()

        s1, s2 = str(uuid4()), str(uuid4())
        ctx_str = json.dumps(_sample_parking_context(ref_width=1000, ref_height=600))
        with (
            patch.object(wook_live_parking_service, "_load_live_parking_detector", return_value=sync_detector),
            patch.object(wook_live_parking_service, "open_live_video", side_effect=open_next),
        ):
            r1, r2 = await asyncio.gather(
                self._post("/wook-live-analysis/v1/parking/stream", {"session_id": s1, "parking_context": ctx_str}),
                self._post("/wook-live-analysis/v1/parking/stream", {"session_id": s2, "parking_context": ctx_str}),
            )

        self._assert_live_envelope(r1, s1, "parking")
        self._assert_live_envelope(r2, s2, "parking")
        e1 = [e["data"] for e in r1.events if e["type"] == "vehicle_entered"]
        e2 = [e["data"] for e in r2.events if e["type"] == "vehicle_entered"]
        self.assertEqual([(e["analysis_vehicle_id"], e["initial_track_id"], e["entry_order"]) for e in e1], [("v-1", "1", 1)])
        self.assertEqual([(e["analysis_vehicle_id"], e["initial_track_id"], e["entry_order"]) for e in e2], [("v-1", "1", 1)])

    # ------------------------------------------------------------------
    # 7. AppStart 라우터 등록 및 운영 경로 실제 모델 연결 검증
    # ------------------------------------------------------------------
    def test_appstart_registers_live_routes_and_production_uses_real_model_loaders(self):
        import importlib
        import sys
        from fastapi import APIRouter

        # 오프라인 환경에서 챗봇/리포트의 외부 토크나이저·DB 초기화로 막히지 않도록 무관 라우터만 격리한다.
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
        self.assertIn("/wook-live-analysis/v1/plate/stream", openapi_paths)
        self.assertIn("post", openapi_paths["/wook-live-analysis/v1/plate/stream"])
        self.assertIn("/wook-live-analysis/v1/parking/stream", openapi_paths)
        self.assertIn("post", openapi_paths["/wook-live-analysis/v1/parking/stream"])
        # 별도 결과 MP4 라우터는 AppStart에서 해제되었음을 확인
        self.assertNotIn("/wook-live-parking/v1/analyze", openapi_paths)
        self.assertNotIn("/wook-live-parking/v1/results/{resultId}/video", openapi_paths)
        # 기존 라우트 보존 확인
        self.assertIn("/wook-analysis/v2/plate", openapi_paths)
        self.assertIn("/wook-analysis/v2/parking", openapi_paths)
        self.assertIn("/admin/wook-parking-only/analyze", openapi_paths)

        # 운영 로더가 실제 V2 모델 로더를 호출하는지 검증
        sentinel_plate = object()
        sentinel_car_seg = object()
        with patch.object(wook_analysis_service_v2, "get_plate_model", return_value=(sentinel_plate, False)) as m_plate:
            self.assertIs(wook_live_plate_service._load_live_plate_model(), sentinel_plate)
            m_plate.assert_called_once()
        with patch.object(
            wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(sentinel_car_seg, False)
        ) as m_park:
            self.assertIs(wook_live_parking_service._load_live_parking_detector(), sentinel_car_seg)
            m_park.assert_called_once()

    async def test_stream_emitter_enforces_dedup_monotonic_version_and_terminal_fatal_error(self):
        # 1) parking 스트림에서 동일 vehicle_entered 중복, 역행 version, source_complete 이후 이벤트를 차단한다.
        def fake_parking_worker(sid, file_stream, filename, raw_ctx, emitter):
            emitter.emit(
                "vehicle_entered",
                {"analysis_vehicle_id": "v-1", "initial_track_id": "1", "entry_order": 1},
                video_time_ms=600,
            )
            emitter.emit(
                "vehicle_entered",
                {"analysis_vehicle_id": "v-1", "initial_track_id": "1", "entry_order": 1},
                video_time_ms=800,
            )
            emitter.emit(
                "parking_changed",
                {
                    "analysis_vehicle_id": "v-1",
                    "version": 1,
                    "parking_status": "PARKED",
                    "seat_ids": [101],
                    "seat_nos": ["A-01"],
                },
                video_time_ms=2600,
            )
            emitter.emit(
                "parking_changed",
                {
                    "analysis_vehicle_id": "v-1",
                    "version": 1,
                    "parking_status": "NOT_PARKED",
                    "seat_ids": [],
                    "seat_nos": [],
                },
                video_time_ms=2800,
            )
            emitter.emit(
                "parking_changed",
                {
                    "analysis_vehicle_id": "v-1",
                    "version": 2,
                    "parking_status": "WRONG_PARKING",
                    "seat_ids": [101, 102],
                    "seat_nos": ["A-01", "A-02"],
                },
                video_time_ms=5000,
            )
            emitter.emit("source_complete", {"source": "parking", "processed_until_ms": 5000}, video_time_ms=5000)
            # 완료 후 추가 이벤트 무시
            emitter.emit("source_complete", {"source": "parking", "processed_until_ms": 6000}, video_time_ms=6000)

        sid = str(uuid4())
        with patch.object(wook_live_parking_service, "analyze_live_parking_video", side_effect=fake_parking_worker):
            res = await self._post(
                "/wook-live-analysis/v1/parking/stream",
                {"session_id": sid, "parking_context": json.dumps(_sample_parking_context())},
            )
        self._assert_live_envelope(res, sid, "parking")
        self.assertEqual([e["type"] for e in res.events], ["vehicle_entered", "parking_changed", "parking_changed", "source_complete"])
        self.assertEqual([e["data"]["version"] for e in res.events if e["type"] == "parking_changed"], [1, 2])

        # 2) 치명 error 이후에는 source_complete를 절대 전송하지 않는다.
        def fatal_worker(sid, file_stream, filename, emitter):
            emitter.emit(
                "plate_result",
                {"detection_id": "plate-1", "entry_order": 1, "plate": "12가3456", "ocr_status": "OK"},
                video_time_ms=500,
            )
            emitter.emit(
                "error",
                {"code": "INVALID_VIDEO", "message": "스트림 손상", "fatal": True},
                video_time_ms=600,
            )
            emitter.emit("source_complete", {"source": "plate", "processed_until_ms": 600}, video_time_ms=600)

        fatal_sid = str(uuid4())
        with patch.object(wook_live_plate_service, "analyze_live_plate_video", side_effect=fatal_worker):
            res_fatal = await self._post("/wook-live-analysis/v1/plate/stream", {"session_id": fatal_sid})
        self._assert_live_envelope(res_fatal, fatal_sid, "plate")
        self.assertEqual([e["type"] for e in res_fatal.events], ["plate_result", "error"])
        self.assertTrue(res_fatal.events[-1]["data"]["fatal"])

    # ------------------------------------------------------------------
    # 8. 신뢰도 비혼합, EOF 마지막 결과 선전송, source_complete 직후 연결 종료 정상 완료 구분
    # ------------------------------------------------------------------
    async def test_confidence_non_mixing_eof_flush_before_complete_and_post_complete_disconnect(self):
        # 1) 번호판: 4회 중 1회 오판(score=0.45) + 3회 정답(0.80, 0.88, 0.90) -> plate_detection=0.86, agreement=0.75
        #    + 영상 끝(EOF)에 아직 열려 있던 2번 차량(미확정 1표)이 source_complete 직전에 반드시 전달됨!
        #    + source_complete 수신 즉시 클라이언트가 연결을 닫아도 정상 완료(error 없음, 리소스 정상 정리)
        plate_dets: dict[int, list] = {}
        car1_scores = {0: 0.80, 2: 0.80, 4: 0.45, 6: 0.88, 8: 0.90}
        for i in range(40):
            if i in car1_scores:
                plate_dets[i] = [([200.0, 300.0, 320.0, 340.0], car1_scores[i])]
            elif 34 <= i <= 38:
                plate_dets[i] = [([520.0, 300.0, 640.0, 340.0], 0.83)]
            else:
                plate_dets[i] = []

        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: plate_dets.get(_decode_frame_index(f), [])

        def fake_read(frame, box):
            idx = _decode_frame_index(frame)
            if idx == 4:
                return "99허9999", True
            if idx <= 8:
                return "12가3456", True
            return ("55마5555", True) if idx == 36 else ("???", False)

        plate_model.read_plate = fake_read
        reader = _FakeLiveVideoReader([i * 100 for i in range(40)], width=1000, height=600)
        staged_paths: list[Path] = []

        @contextmanager
        def fake_open(path: Path):
            staged_paths.append(path)
            try:
                yield reader
            finally:
                reader.close()

        sid = str(uuid4())
        with (
            patch.object(wook_live_plate_service, "_load_live_plate_model", return_value=plate_model),
            patch.object(wook_live_plate_service, "_load_optional_entrance_detector", return_value=None),
            patch.object(wook_live_plate_service, "open_live_video", side_effect=fake_open),
        ):
            # Spring이 source_complete 수신 직후 HTTP 연결을 즉시 종료하는 경합 시나리오 재현
            res = await self._post(
                "/wook-live-analysis/v1/plate/stream",
                {"session_id": sid},
                on_event=lambda e: e["type"] == "source_complete",
            )

        self._assert_live_envelope(res, sid, "plate")
        self.assertTrue(reader.closed)
        self.assertFalse(staged_paths[0].exists())
        self.assertEqual(res.events[-1]["type"], "source_complete")
        self.assertFalse(any(e["type"] == "error" for e in res.events))

        plate_results = [e["data"] for e in res.events if e["type"] == "plate_result"]
        self.assertEqual(len(plate_results), 2)
        # 1번 차: 오판 후보(0.45) 혼합 없이 정답 후보(0.80,0.88,0.90) 평균 0.86, 3/4=0.75
        self.assertEqual(
            plate_results[0]["confidence"],
            {"vehicle_detection": None, "plate_detection": 0.86, "ocr_vote_agreement": 0.75},
        )
        # 2번 차: 영상 끝(EOF)에서 source_complete 직전에 OCR_ERROR 자리 보존 + 1/2=0.50 일치율
        self.assertEqual(plate_results[1]["entry_order"], 2)
        self.assertEqual(plate_results[1]["ocr_status"], "OCR_ERROR")
        self.assertIsNone(plate_results[1]["plate"])
        self.assertEqual(
            plate_results[1]["confidence"],
            {"vehicle_detection": None, "plate_detection": 0.83, "ocr_vote_agreement": 0.5},
        )

        # 2) 스트림 송신기 수준에서 정상 완료 후 disconnect vs 명시적 중간 취소 구분 직접 검증
        from threading import Event
        from Service.wook_live_stream import WookLiveNdjsonResponse, WookLiveStreamEmitter

        sent_chunks: list[dict] = []
        stopped_ok = Event()

        async def send_then_close(msg):
            sent_chunks.append(msg)
            if msg.get("type") == "http.response.body" and not msg.get("more_body", True):
                # source_complete 전송 완료 직후 즉시 연결 종료 신호 발생
                stopped_ok.set()

        response_ok = WookLiveNdjsonResponse(
            source="parking",
            session_id="complete-race",
            worker=lambda em: em.emit("source_complete", {"source": "parking", "processed_until_ms": 1000}, video_time_ms=1000),
        )
        # 실제 이벤트루프 위에서 실행하여 완료 플래그 확인
        captured_emitter: list[WookLiveStreamEmitter] = []
        orig_cls = WookLiveStreamEmitter

        def spy_emitter(**kw):
            em = orig_cls(**kw)
            captured_emitter.append(em)
            return em

        incoming_ok: asyncio.Queue[dict] = asyncio.Queue()
        with patch("Service.wook_live_stream.WookLiveStreamEmitter", side_effect=spy_emitter):
            async def send_and_disconnect(msg):
                if msg.get("type") == "http.response.body" and not msg.get("more_body", True):
                    incoming_ok.put_nowait({"type": "http.disconnect"})
            await response_ok({"type": "http"}, incoming_ok.get, send_and_disconnect)

        self.assertTrue(captured_emitter[0].completed)
        self.assertFalse(captured_emitter[0].cancelled)
        self.assertFalse(captured_emitter[0].failed)


if __name__ == "__main__":
    unittest.main()
