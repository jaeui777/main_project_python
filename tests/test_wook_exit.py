"""Wook 출차하기 전용(/wook-exit/v1/analyze/stream) 분석 서비스·컨트롤러 검증 테스트."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import cv2
from fastapi import FastAPI
import numpy as np

import AppStart
from Controller import wook_exit_controller
from Service import wook_exit_analysis_service, wook_exit_models, wook_live_video_io
from Service.wook_analysis_service_v2 import VehicleBoxDetection
from Service.wook_exit_models import WookExitConfig, compute_seat_overlap, parse_exit_context, resolve_exit_seats
from Service.wook_live_video_io import LiveVideoFrame


def _build_multipart(
    fields: dict[str, str],
    *,
    file_bytes: bytes = b"mock-exit-video",
    filename: str = "exit_sample.mp4",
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


class _FakeExitVideoReader:
    """테스트 전용 프레임·실제 PTS 시퀀스 리더 (운영 경로에는 사용하지 않는다)."""

    def __init__(
        self,
        pts_ms_list: list[int],
        *,
        width: int = 1000,
        height: int = 1000,
        total_frames: int | None = None,
        duration_ms: int | None = None,
    ) -> None:
        self._pts_ms_list = pts_ms_list
        self._width = width
        self._height = height
        self.total_frames = total_frames
        self.duration_ms = duration_ms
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


def _sample_exit_context(
    *,
    seat1_occupied: bool = True,
    seat2_occupied: bool = True,
    seat3_occupied: bool = False,
) -> dict:
    seats = [
        {
            "seat_id": 101,
            "seat_no": "A-01",
            "polygon": [[0.10, 0.20], [0.30, 0.20], [0.30, 0.40], [0.10, 0.40]],
            "occupancy_status": "OCCUPIED" if seat1_occupied else "EMPTY",
            "parking_record_id": 501 if seat1_occupied else None,
            "vehicle_id": 201 if seat1_occupied else None,
            "plate": "12가3456" if seat1_occupied else None,
            "record_status": "PARKED" if seat1_occupied else None,
        },
        {
            "seat_id": 102,
            "seat_no": "A-02",
            "polygon": [[0.40, 0.20], [0.60, 0.20], [0.60, 0.40], [0.40, 0.40]],
            "occupancy_status": "OCCUPIED" if seat2_occupied else "EMPTY",
            "parking_record_id": 502 if seat2_occupied else None,
            "vehicle_id": 202 if seat2_occupied else None,
            "plate": "34나7890" if seat2_occupied else None,
            "record_status": "PARKED" if seat2_occupied else None,
        },
        {
            "seat_id": 103,
            "seat_no": "A-03",
            "polygon": [[0.70, 0.20], [0.90, 0.20], [0.90, 0.40], [0.70, 0.40]],
            "occupancy_status": "OCCUPIED" if seat3_occupied else "EMPTY",
            "parking_record_id": 503 if seat3_occupied else None,
            "vehicle_id": 203 if seat3_occupied else None,
            "plate": "56다1111" if seat3_occupied else None,
            "record_status": "PARKED" if seat3_occupied else None,
        },
    ]
    return {
        "zone_id": 1,
        "reference_width": 1000,
        "reference_height": 1000,
        "seats": seats,
    }


def _create_cfr_mp4_bytes(frame_count: int, *, fps: float = 10.0, width: int = 320, height: int = 240) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "exit_cfr.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        for i in range(frame_count):
            writer.write(np.full((height, width, 3), (i * 20) % 255, dtype=np.uint8))
        writer.release()
        return Path(out_path).read_bytes()


def _patch_mp4_to_vfr(raw: bytes, entries: list[tuple[int, int]], *, timescale: int = 10240) -> bytes:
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


class WookExitAnalysisTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.app = FastAPI()
        self.app.include_router(wook_exit_controller.router)

    async def _post(
        self,
        fields: dict[str, str],
        *,
        file_bytes: bytes = b"mock-exit-video",
        filename: str = "exit_sample.mp4",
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
            "path": "/wook-exit/v1/analyze/stream",
            "query_string": b"",
            "headers": [(b"content-type", b"multipart/form-data; boundary=boundary")],
        }
        await asyncio.wait_for(self.app(scope, incoming.get, send), timeout=15)
        return response

    def _assert_exit_envelope(self, response, session_id: str) -> None:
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
                {"session_id", "seq", "type", "video_time_ms", "data"},
            )
            self.assertNotIn("event_seq", event)
            self.assertNotIn("source", event)
            self.assertEqual(event["session_id"], session_id)
            self.assertEqual(event["seq"], idx)
            if event["video_time_ms"] is not None:
                self.assertIsInstance(event["video_time_ms"], int)
                self.assertGreaterEqual(event["video_time_ms"], 0)

    # ------------------------------------------------------------------
    # 0. AppStart 최소 라우터 등록 및 단일 겹침률 정의 검증
    # ------------------------------------------------------------------
    def test_router_registered_in_app_start_and_single_overlap_metric(self):
        app = AppStart.create_app()
        paths = {getattr(route, "path", None) for route in app.routes} | set(app.openapi().get("paths", {}).keys())
        self.assertIn("/wook-exit/v1/analyze/stream", paths)
        self.assertIn("/wook-live-analysis/v1/parking/stream", paths)

        ctx = parse_exit_context(json.dumps(_sample_exit_context(seat2_occupied=False)))
        seats = resolve_exit_seats(ctx, 1000, 1000)
        seat1 = seats[0]  # [100..300, 200..400]

        # 완전 내부: 1.0
        inside = compute_seat_overlap((120.0, 220.0, 280.0, 380.0), seat1, 1000, 1000)
        self.assertAlmostEqual(inside.overlap_ratio, 1.0, places=4)
        # 절반 돌출(50%): 0.5
        half = compute_seat_overlap((120.0, 300.0, 280.0, 500.0), seat1, 1000, 1000)
        self.assertAlmostEqual(half.overlap_ratio, 0.5, places=4)
        # 95% 돌출(5% 겹침): 0.05 (완전 이탈 아님)
        tiny = compute_seat_overlap((120.0, 390.0, 280.0, 590.0), seat1, 1000, 1000)
        self.assertAlmostEqual(tiny.overlap_ratio, 0.05, places=4)
        # 완전 이탈: 0.0
        clear = compute_seat_overlap((120.0, 405.0, 280.0, 605.0), seat1, 1000, 1000)
        self.assertEqual(clear.overlap_ratio, 0.0)

    # ------------------------------------------------------------------
    # 1. 초기 정상 연결 + 단일 프레임 오탐 억제 + 부분 이탈 유지 + 완전 이탈 즉시 1회
    #    + 과거 프레임 비혼입 + 빈 프레임 tracks:[] + 방향 무관 소멸 + 실제 PTS/겹침률
    # ------------------------------------------------------------------
    async def test_normal_initial_binding_partial_vs_full_departure_and_direction_agnostic_disappear(self):
        # 1000x1000 프레임, VFR 스타일 PTS (오프셋 1200ms -> 0ms 정규화, 불규칙 간격 포함)
        # seat 101 (A-01, 501, 201, "12가3456"): [100..300, 200..400]
        # seat 102 (A-02, 502, 202, "34나7890"): [400..600, 200..400]
        # seat 103 (A-03, EMPTY):                [700..900, 200..400]
        #
        # Frame 0 (0ms):    Car1 in A-01, Car2 in A-02, + 1프레임 오탐 ghost in A-03 (단일 프레임 노이즈)
        # Frame 1 (220ms):  Car1 in A-01, Car2 in A-02 (ghost 소멸)
        # Frame 2 (450ms):  Car1 in A-01, Car2 in A-02 -> 초기 검증 통과!
        # Frame 3 (700ms):  Car1 35% 돌출 (65% 겹침 -> 기존 30% 기준이면 위반이지만 출차 기준 PARKED 유지!)
        # Frame 4 (950ms):  Car1 95% 돌출 (5% 겹침 -> 여전히 PARKED 유지!)
        # Frame 5 (1200ms): Car1 완전 이탈 (y=[405..565], 0% 겹침) -> 즉시 seat_departed 1회, status=EXITING!
        # Frame 6 (1450ms): Car1 재이동(다시 살짝 겹쳐도 재주차 미처리/중복 이탈 금지), Car2 위쪽(top)으로 완전 이탈!
        # Frame 7 (1700ms): Car1 왼쪽으로 화면 밖 소멸, Car2 위쪽으로 화면 밖 소멸 -> tracks: []
        # Frame 8..13 (2000..3200ms): 차량 없음 -> tracks: [], missing >= 1.2s 후 둘 다 track_disappeared 발행!
        pts_list = [1200, 1420, 1650, 1900, 2150, 2400, 2650, 2900, 3200, 3500, 3800, 4100, 4400]
        car1_parked = (120.0, 220.0, 280.0, 380.0)  # 160x160, seat 101과 100% 겹침
        car2_parked = (420.0, 220.0, 580.0, 380.0)  # 160x160, seat 102와 100% 겹침
        ghost_a03 = (720.0, 220.0, 880.0, 380.0)

        dets_by_frame: dict[int, list[VehicleBoxDetection]] = {
            0: [
                VehicleBoxDetection(car1_parked, 0.92, 0),
                VehicleBoxDetection(car2_parked, 0.88, 0),
                VehicleBoxDetection(ghost_a03, 0.61, 0),  # 1프레임 오탐
            ],
            1: [
                VehicleBoxDetection(car1_parked, 0.91, 0),
                VehicleBoxDetection(car2_parked, 0.87, 0),
            ],
            2: [
                VehicleBoxDetection(car1_parked, 0.93, 0),
                VehicleBoxDetection(car2_parked, 0.89, 0),
            ],
            3: [
                # y=[296..456]: 104/160 = 0.65 겹침 (35% 돌출 -> PARKED 유지!)
                VehicleBoxDetection((120.0, 296.0, 280.0, 456.0), 0.90, 0),
                VehicleBoxDetection(car2_parked, 0.88, 0),
            ],
            4: [
                # y=[392..552]: 8/160 = 0.05 겹침 (95% 돌출 -> 여전히 PARKED 유지!)
                VehicleBoxDetection((120.0, 392.0, 280.0, 552.0), 0.91, 0),
                VehicleBoxDetection((420.0, 120.0, 580.0, 280.0), 0.87, 0),  # Car2 위쪽 50% 돌출 -> PARKED 유지
            ],
            5: [
                # y=[405..565]: 0% 겹침 -> Car1 즉시 seat_departed!
                VehicleBoxDetection((120.0, 405.0, 280.0, 565.0), 0.94, 0),
                VehicleBoxDetection((420.0, 120.0, 580.0, 280.0), 0.86, 0),
            ],
            6: [
                # Car1이 다시 살짝 seat 101 경계로 올라와도 EXITING 유지·중복 이탈 없음
                VehicleBoxDetection((120.0, 395.0, 280.0, 555.0), 0.91, 0),
                # Car2가 위쪽(top)으로 완전 이탈: y=[10..170] (seat 102 y=[200..400]와 0% 겹침)
                VehicleBoxDetection((420.0, 10.0, 580.0, 170.0), 0.85, 0),
            ],
        }
        for i in range(7, len(pts_list)):
            dets_by_frame[i] = []

        fake_detector = SimpleNamespace(
            detect_vehicles=lambda frame, conf_threshold=0.10: dets_by_frame[_decode_frame_index(frame)]
        )
        reader = _FakeExitVideoReader(pts_list, width=1000, height=1000, total_frames=None, duration_ms=None)

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        session_id = str(uuid4())
        with (
            patch.object(wook_exit_analysis_service, "_load_exit_vehicle_detector", return_value=fake_detector),
            patch.object(wook_exit_analysis_service, "open_live_video", side_effect=fake_open),
        ):
            res = await self._post(
                {
                    "session_id": session_id,
                    "exit_context": json.dumps(_sample_exit_context()),
                }
            )

        self._assert_exit_envelope(res, session_id)
        self.assertTrue(reader.closed)

        # 1) 첫 이벤트는 initial_validated
        self.assertEqual(res.events[0]["type"], "initial_validated")
        self.assertEqual(res.events[0]["video_time_ms"], 450)
        bindings = res.events[0]["data"]["bindings"]
        self.assertEqual(len(bindings), 2)
        self.assertEqual([b["parking_record_id"] for b in bindings], [501, 502])
        self.assertEqual([b["plate"] for b in bindings], ["12가3456", "34나7890"])
        self.assertEqual([b["original_seat_id"] for b in bindings], [101, 102])
        self.assertEqual([b["original_seat_no"] for b in bindings], ["A-01", "A-02"])
        self.assertTrue(all(b["initial_seat_overlap"] == 1.0 for b in bindings))
        self.assertTrue(all(b["analysis_status"] == "PARKED" for b in bindings))
        # OCR 신뢰도나 가짜 정확도 필드 금지
        for b in bindings:
            self.assertNotIn("ocr_confidence", b["confidence"])
            self.assertNotIn("accuracy", b["confidence"])

        car1_vid = bindings[0]["analysis_vehicle_id"]
        car2_vid = bindings[1]["analysis_vehicle_id"]

        # 2) tracking_frame: 실제 VFR PTS와 frame_index 보존, 빈 프레임도 tracks: [] 송신
        frames = [e["data"] for e in res.events if e["type"] == "tracking_frame"]
        self.assertEqual([f["pts_ms"] for f in frames], [p - 1200 for p in pts_list])
        self.assertEqual([f["frame_index"] for f in frames], list(range(len(pts_list))))
        self.assertEqual([f["processed_until_ms"] for f in frames], sorted(f["processed_until_ms"] for f in frames))

        # 부분 이탈 프레임(700ms: 35% 돌출, 950ms: 95% 돌출)은 모두 PARKED 유지 (과거 프레임 덮어쓰기 없음)
        f_700 = next(f for f in frames if f["pts_ms"] == 700)
        c1_700 = next(t for t in f_700["tracks"] if t["analysis_vehicle_id"] == car1_vid)
        self.assertEqual(c1_700["analysis_status"], "PARKED")
        self.assertEqual(c1_700["confidence"]["initial_seat_overlap"], 1.0)
        self.assertAlmostEqual(c1_700["confidence"]["current_seat_overlap"], 0.65, places=3)
        self.assertEqual(c1_700["confidence"]["vehicle_detection"], 0.9)
        self.assertEqual(c1_700["plate"], "12가3456")
        self.assertTrue(c1_700["observed"])
        self.assertEqual(c1_700["bbox"], [0.12, 0.296, 0.28, 0.456])

        f_950 = next(f for f in frames if f["pts_ms"] == 950)
        c1_950 = next(t for t in f_950["tracks"] if t["analysis_vehicle_id"] == car1_vid)
        self.assertEqual(c1_950["analysis_status"], "PARKED")
        self.assertAlmostEqual(c1_950["confidence"]["current_seat_overlap"], 0.05, places=3)

        # 완전 이탈 프레임(1200ms)에서 즉시 EXITING, current_seat_overlap=0.0
        f_1200 = next(f for f in frames if f["pts_ms"] == 1200)
        c1_1200 = next(t for t in f_1200["tracks"] if t["analysis_vehicle_id"] == car1_vid)
        self.assertEqual(c1_1200["analysis_status"], "EXITING")
        self.assertEqual(c1_1200["confidence"]["current_seat_overlap"], 0.0)
        self.assertEqual(c1_1200["confidence"]["initial_seat_overlap"], 1.0)

        # 빈 프레임도 tracks: []로 송신
        f_1700 = next(f for f in frames if f["pts_ms"] == 1700)
        self.assertEqual(f_1700["tracks"], [])

        # 3) seat_departed: Car1(1200ms), Car2(1450ms, 위쪽 방향 이탈) 각 정확히 1회만 발행
        departed = [e for e in res.events if e["type"] == "seat_departed"]
        self.assertEqual(len(departed), 2)
        dep_by_vid = {e["data"]["analysis_vehicle_id"]: e for e in departed}
        self.assertEqual(dep_by_vid[car1_vid]["video_time_ms"], 1200)
        self.assertEqual(dep_by_vid[car1_vid]["data"]["detected_video_time_ms"], 1200)
        self.assertEqual(dep_by_vid[car1_vid]["data"]["seat_id"], 101)
        self.assertEqual(dep_by_vid[car1_vid]["data"]["parking_record_id"], 501)
        self.assertEqual(dep_by_vid[car1_vid]["data"]["vehicle_id"], 201)
        self.assertEqual(dep_by_vid[car1_vid]["data"]["confidence"]["current_seat_overlap"], 0.0)
        self.assertEqual(dep_by_vid[car1_vid]["data"]["confidence"]["initial_seat_overlap"], 1.0)
        self.assertEqual(dep_by_vid[car1_vid]["data"]["confidence"]["vehicle_detection"], 0.94)
        self.assertNotIn("exit_time", dep_by_vid[car1_vid]["data"])
        self.assertNotIn("fee", dep_by_vid[car1_vid]["data"])

        self.assertEqual(dep_by_vid[car2_vid]["video_time_ms"], 1450)
        self.assertEqual(dep_by_vid[car2_vid]["data"]["seat_id"], 102)

        # 4) 방향 무관 소멸: track_disappeared는 둘 다 EXITING 유지 (EXITED 금지)
        disappeared = [e for e in res.events if e["type"] == "track_disappeared"]
        self.assertEqual(len(disappeared), 2)
        for ev in disappeared:
            self.assertEqual(ev["data"]["analysis_status"], "EXITING")
            self.assertNotEqual(ev["data"]["analysis_status"], "EXITED")
            self.assertNotIn("exit_time", ev["data"])

        # 5) progress: 전체 길이를 알 수 없을 때 progress_ratio=None (임의 진행률 금지)
        progress_events = [e for e in res.events if e["type"] == "progress"]
        self.assertGreaterEqual(len(progress_events), 2)
        for ev in progress_events:
            self.assertIsNone(ev["data"]["total_frames"])
            self.assertIsNone(ev["data"]["duration_ms"])
            self.assertIsNone(ev["data"]["progress_ratio"])

        # 6) 마지막 이벤트는 source_complete (모든 실제 이벤트 이후 송신)
        self.assertEqual(res.events[-1]["type"], "source_complete")
        self.assertEqual(res.events[-1]["data"]["status"], "COMPLETED")
        self.assertEqual(res.events[-1]["data"]["departed_count"], 2)

    # ------------------------------------------------------------------
    # 2. DB·영상 불일치 & 모호한 초기 연결 거부 (위치별 사유 포함)
    # ------------------------------------------------------------------
    async def test_initial_mismatch_cases_emit_exact_error_and_stop(self):
        car1 = (120.0, 220.0, 280.0, 380.0)  # A-01
        car_empty_a03 = (720.0, 220.0, 880.0, 380.0)  # A-03 (DB EMPTY)
        car_aisle = (120.0, 620.0, 280.0, 780.0)  # 통로
        car_straddle = (220.0, 220.0, 480.0, 380.0)  # A-01 + A-02 걸침

        scenarios = [
            (
                "missing_occupied_vehicle",
                _sample_exit_context(seat1_occupied=True, seat2_occupied=True, seat3_occupied=False),
                [VehicleBoxDetection(car1, 0.9, 0)],  # A-02 차량 누락
                {"MISSING_OCCUPIED_VEHICLE"},
                {"A-02"},
            ),
            (
                "unexpected_vehicle_in_empty_seat",
                _sample_exit_context(seat1_occupied=True, seat2_occupied=False, seat3_occupied=False),
                [VehicleBoxDetection(car1, 0.9, 0), VehicleBoxDetection(car_empty_a03, 0.9, 0)],
                {"UNEXPECTED_VEHICLE_IN_EMPTY_SEAT"},
                {"A-03"},
            ),
            (
                "position_mismatch_db_a01_video_a03",
                _sample_exit_context(seat1_occupied=True, seat2_occupied=False, seat3_occupied=False),
                [VehicleBoxDetection(car_empty_a03, 0.9, 0)],  # 차량 수(1대)는 같으나 위치 불일치
                {"MISSING_OCCUPIED_VEHICLE", "UNEXPECTED_VEHICLE_IN_EMPTY_SEAT"},
                {"A-01", "A-03"},
            ),
            (
                "extra_vehicle_in_aisle",
                _sample_exit_context(seat1_occupied=True, seat2_occupied=False, seat3_occupied=False),
                [VehicleBoxDetection(car1, 0.9, 0), VehicleBoxDetection(car_aisle, 0.9, 0)],
                {"UNASSIGNED_EXTRA_VEHICLE"},
                set(),
            ),
            (
                "single_vehicle_ambiguous_two_seats",
                _sample_exit_context(seat1_occupied=True, seat2_occupied=True, seat3_occupied=False),
                [VehicleBoxDetection(car_straddle, 0.9, 0)],
                {"AMBIGUOUS_VEHICLE_SEAT_MATCH", "MISSING_OCCUPIED_VEHICLE"},
                {"A-01", "A-02"},
            ),
            (
                "two_vehicles_on_single_seat",
                _sample_exit_context(seat1_occupied=True, seat2_occupied=False, seat3_occupied=False),
                [
                    VehicleBoxDetection((110.0, 210.0, 200.0, 300.0), 0.9, 0),
                    VehicleBoxDetection((205.0, 290.0, 295.0, 390.0), 0.88, 0),
                ],
                {"DUPLICATE_SEAT_MATCH"},
                {"A-01"},
            ),
            (
                "ambiguous_vehicle_overlaps_occupied_and_empty",
                _sample_exit_context(seat1_occupied=False, seat2_occupied=True, seat3_occupied=False),
                [VehicleBoxDetection((520.0, 220.0, 780.0, 380.0), 0.9, 0)],  # A-02와 A-03(EMPTY) 동시 겹침
                {"UNEXPECTED_VEHICLE_IN_EMPTY_SEAT", "AMBIGUOUS_VEHICLE_SEAT_MATCH", "MISSING_OCCUPIED_VEHICLE"},
                {"A-02", "A-03"},
            ),
        ]

        for name, ctx_dict, frame_dets, expected_reason_codes, expected_seat_nos in scenarios:
            with self.subTest(scenario=name):
                pts_list = [0, 200, 400, 600, 800, 1000]
                fake_detector = SimpleNamespace(
                    detect_vehicles=lambda frame, conf_threshold=0.10, dets=frame_dets: dets
                )
                reader = _FakeExitVideoReader(pts_list, width=1000, height=1000)

                @contextmanager
                def fake_open(_path, r=reader):
                    try:
                        yield r
                    finally:
                        r.close()

                session_id = str(uuid4())
                with (
                    patch.object(wook_exit_analysis_service, "_load_exit_vehicle_detector", return_value=fake_detector),
                    patch.object(wook_exit_analysis_service, "open_live_video", side_effect=fake_open),
                ):
                    res = await self._post(
                        {"session_id": session_id, "exit_context": json.dumps(ctx_dict)}
                    )

                self._assert_exit_envelope(res, session_id)
                self.assertTrue(reader.closed)
                self.assertEqual(len(res.events), 1)
                err = res.events[0]
                self.assertEqual(err["type"], "error")
                self.assertEqual(err["data"]["code"], "INITIAL_STATE_MISMATCH")
                self.assertTrue(err["data"]["message"].startswith("출차영상을 확인해주세요"))
                self.assertTrue(err["data"]["fatal"])
                details = err["data"].get("details")
                self.assertIsInstance(details, dict)
                reasons = details["reasons"]
                self.assertEqual({r["reason_code"] for r in reasons}, expected_reason_codes)
                reported_seats = {r["seat_no"] for r in reasons if r.get("seat_no")}
                for r in reasons:
                    for cand in r.get("candidate_seats") or []:
                        if cand.get("seat_no"):
                            reported_seats.add(cand["seat_no"])
                for expected_seat in expected_seat_nos:
                    self.assertIn(expected_seat, reported_seats)
                # 초기 검증 실패 시 본 추적·이탈·완료 이벤트는 절대 송신되지 않는다.
                self.assertEqual(
                    [
                        e
                        for e in res.events
                        if e["type"] in {"initial_validated", "tracking_frame", "seat_departed", "source_complete"}
                    ],
                    [],
                )

    # ------------------------------------------------------------------
    # 2-1. occupancy_status=UNKNOWN 전용 오류 (임의 EMPTY 변환 금지, 초기화 필요 면 명시)
    # ------------------------------------------------------------------
    async def test_unknown_occupancy_status_requires_init_and_differs_from_mismatch(self):
        ctx = _sample_exit_context(seat1_occupied=True, seat2_occupied=False, seat3_occupied=False)
        ctx["seats"][1]["occupancy_status"] = "UNKNOWN"
        ctx["seats"][2]["occupancy_status"] = "UNKNOWN"

        session_id = str(uuid4())
        with patch.object(
            wook_exit_analysis_service,
            "open_live_video",
            side_effect=AssertionError("UNKNOWN 상태에서는 영상 분석을 진행하면 안 됨"),
        ):
            res = await self._post({"session_id": session_id, "exit_context": json.dumps(ctx)})

        self._assert_exit_envelope(res, session_id)
        self.assertEqual(len(res.events), 1)
        err = res.events[0]
        self.assertEqual(err["type"], "error")
        self.assertEqual(err["data"]["code"], "OCCUPANCY_INIT_REQUIRED")
        self.assertNotEqual(err["data"]["code"], "INITIAL_STATE_MISMATCH")
        self.assertNotEqual(err["data"]["code"], "INVALID_CONTEXT")
        self.assertTrue(err["data"]["fatal"])
        self.assertIn("A-02", err["data"]["message"])
        self.assertIn("A-03", err["data"]["message"])
        unknown_seats = err["data"]["details"]["unknown_seats"]
        self.assertEqual(
            unknown_seats,
            [
                {"seat_id": 102, "seat_no": "A-02", "occupancy_status": "UNKNOWN"},
                {"seat_id": 103, "seat_no": "A-03", "occupancy_status": "UNKNOWN"},
            ],
        )

    # ------------------------------------------------------------------
    # 3. exit_context 중복 ID·잘못된 좌표·누락 관계 거부
    # ------------------------------------------------------------------
    async def test_invalid_exit_context_rejected(self):
        bad_contexts = [
            # 중복 seat_id
            {
                "zone_id": 1,
                "seats": [
                    {
                        "seat_id": 101, "seat_no": "A-01",
                        "polygon": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.4], [0.1, 0.4]],
                        "occupancy_status": "OCCUPIED", "parking_record_id": 501,
                        "vehicle_id": 201, "plate": "12가3456", "record_status": "PARKED",
                    },
                    {
                        "seat_id": 101, "seat_no": "A-02",
                        "polygon": [[0.4, 0.2], [0.6, 0.2], [0.6, 0.4], [0.4, 0.4]],
                        "occupancy_status": "EMPTY", "parking_record_id": None,
                        "vehicle_id": None, "plate": None, "record_status": None,
                    },
                ],
            },
            # 중복 parking_record_id
            {
                "zone_id": 1,
                "seats": [
                    {
                        "seat_id": 101, "seat_no": "A-01",
                        "polygon": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.4], [0.1, 0.4]],
                        "occupancy_status": "OCCUPIED", "parking_record_id": 501,
                        "vehicle_id": 201, "plate": "12가3456", "record_status": "PARKED",
                    },
                    {
                        "seat_id": 102, "seat_no": "A-02",
                        "polygon": [[0.4, 0.2], [0.6, 0.2], [0.6, 0.4], [0.4, 0.4]],
                        "occupancy_status": "OCCUPIED", "parking_record_id": 501,
                        "vehicle_id": 202, "plate": "34나7890", "record_status": "PARKED",
                    },
                ],
            },
            # 중복 plate
            {
                "zone_id": 1,
                "seats": [
                    {
                        "seat_id": 101, "seat_no": "A-01",
                        "polygon": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.4], [0.1, 0.4]],
                        "occupancy_status": "OCCUPIED", "parking_record_id": 501,
                        "vehicle_id": 201, "plate": "12가3456", "record_status": "PARKED",
                    },
                    {
                        "seat_id": 102, "seat_no": "A-02",
                        "polygon": [[0.4, 0.2], [0.6, 0.2], [0.6, 0.4], [0.4, 0.4]],
                        "occupancy_status": "OCCUPIED", "parking_record_id": 502,
                        "vehicle_id": 202, "plate": "12가3456", "record_status": "PARKED",
                    },
                ],
            },
            # 잘못된 정규화 좌표 (> 1.0)
            {
                "zone_id": 1,
                "seats": [
                    {
                        "seat_id": 101, "seat_no": "A-01",
                        "polygon": [[0.1, 0.2], [1.2, 0.2], [0.3, 0.4], [0.1, 0.4]],
                        "occupancy_status": "OCCUPIED", "parking_record_id": 501,
                        "vehicle_id": 201, "plate": "12가3456", "record_status": "PARKED",
                    },
                ],
            },
            # OCCUPIED인데 plate 누락
            {
                "zone_id": 1,
                "seats": [
                    {
                        "seat_id": 101, "seat_no": "A-01",
                        "polygon": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.4], [0.1, 0.4]],
                        "occupancy_status": "OCCUPIED", "parking_record_id": 501,
                        "vehicle_id": 201, "plate": None, "record_status": "PARKED",
                    },
                ],
            },
            # EMPTY인데 parking_record_id 존재
            {
                "zone_id": 1,
                "seats": [
                    {
                        "seat_id": 101, "seat_no": "A-01",
                        "polygon": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.4], [0.1, 0.4]],
                        "occupancy_status": "EMPTY", "parking_record_id": 501,
                        "vehicle_id": None, "plate": None, "record_status": None,
                    },
                ],
            },
            # OCCUPIED인데 record_status != PARKED
            {
                "zone_id": 1,
                "seats": [
                    {
                        "seat_id": 101, "seat_no": "A-01",
                        "polygon": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.4], [0.1, 0.4]],
                        "occupancy_status": "OCCUPIED", "parking_record_id": 501,
                        "vehicle_id": 201, "plate": "12가3456", "record_status": "EXITED",
                    },
                ],
            },
        ]

        for idx, ctx in enumerate(bad_contexts):
            with self.subTest(case=idx):
                session_id = str(uuid4())
                res = await self._post({"session_id": session_id, "exit_context": json.dumps(ctx)})
                self._assert_exit_envelope(res, session_id)
                self.assertEqual(len(res.events), 1)
                self.assertEqual(res.events[0]["type"], "error")
                self.assertEqual(res.events[0]["data"]["code"], "INVALID_CONTEXT")
                self.assertTrue(res.events[0]["data"]["fatal"])

    # ------------------------------------------------------------------
    # 4. 가림·유실·예측 위치만으로 이탈 확정 금지
    # ------------------------------------------------------------------
    async def test_occlusion_loss_or_stationary_never_confirms_departure(self):
        # Frame 0..2: Car1 parked in A-01 (초기 검증 통과)
        # Frame 3:    Car1 살짝 이동 (부분 이탈, 여전히 겹침 0.75)
        # Frame 4..10: Car1 완전 가림/유실 (탐지 0건, 1.4초 이상 유실)
        # -> 예측 위치나 가림/유실만으로 절대 seat_departed 송신 금지!
        pts_list = [i * 200 for i in range(11)]
        dets_by_frame = {
            0: [VehicleBoxDetection((120.0, 220.0, 280.0, 380.0), 0.91, 0)],
            1: [VehicleBoxDetection((120.0, 220.0, 280.0, 380.0), 0.91, 0)],
            2: [VehicleBoxDetection((120.0, 220.0, 280.0, 380.0), 0.91, 0)],
            3: [VehicleBoxDetection((120.0, 260.0, 280.0, 420.0), 0.90, 0)],  # 속도 생겼지만 여전히 겹침
        }
        for i in range(4, 11):
            dets_by_frame[i] = []

        fake_detector = SimpleNamespace(
            detect_vehicles=lambda frame, conf_threshold=0.10: dets_by_frame[_decode_frame_index(frame)]
        )
        reader = _FakeExitVideoReader(pts_list, width=1000, height=1000)

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        session_id = str(uuid4())
        with (
            patch.object(wook_exit_analysis_service, "_load_exit_vehicle_detector", return_value=fake_detector),
            patch.object(wook_exit_analysis_service, "open_live_video", side_effect=fake_open),
        ):
            res = await self._post(
                {
                    "session_id": session_id,
                    "exit_context": json.dumps(_sample_exit_context(seat1_occupied=True, seat2_occupied=False)),
                }
            )

        self._assert_exit_envelope(res, session_id)
        self.assertEqual([e for e in res.events if e["type"] == "seat_departed"], [])
        self.assertEqual([e for e in res.events if e["type"] == "track_disappeared"], [])
        self.assertEqual(res.events[-1]["type"], "source_complete")
        self.assertEqual(res.events[-1]["data"]["departed_count"], 0)

    # ------------------------------------------------------------------
    # 5. raw track_id 재연결 유지 + 동일 숫자 ID 타 차량 점프 차단 + 새 차량 미연결
    # ------------------------------------------------------------------
    async def test_raw_track_id_relink_preserves_binding_and_blocks_id_hijack_and_new_cars(self):
        # 커스텀 테스트 트래커로 다음 3가지를 동시에 검증:
        # 1) Car1 (A-01, plate 12가3456): frames 0..2 raw tid=1 -> frame 3 누락 -> frame 4 raw tid=99로 변경(같은 자리)
        #    -> 확실히 재연결되어 동일 analysis_vehicle_id / plate / record 유지 -> frame 5 완전 이탈 시 seat_departed!
        # 2) Car2 (A-02, plate 34나7890): frames 0..2 raw tid=2 -> frame 3..5에서 raw tid=2가 갑자기 통로 구석(800,800)으로 점프!
        #    -> 숫자 ID만 같은 다른 차량으로 판단하여 Car2 번호판을 넘기지 않고 seat_departed도 발생하지 않음!
        # 3) frame 4..5에 예상하지 못한 새 차량(raw tid=77, 통로 (10, 800)) 등장 -> 기존 DB 차량에 억지로 붙이지 않음!
        pts_list = [0, 200, 400, 600, 800, 1000]
        car1_parked = (120.0, 220.0, 280.0, 380.0)
        car2_parked = (420.0, 220.0, 580.0, 380.0)
        car1_out = (120.0, 410.0, 280.0, 570.0)
        hijack_box = (780.0, 780.0, 940.0, 940.0)
        new_car_box = (10.0, 780.0, 170.0, 940.0)

        tracker_outputs = [
            [(1, car1_parked, 0.92, 0.0), (2, car2_parked, 0.90, 0.0)],
            [(1, car1_parked, 0.92, 0.0), (2, car2_parked, 0.90, 0.0)],
            [(1, car1_parked, 0.92, 0.0), (2, car2_parked, 0.90, 0.0)],
            # frame 3: Car1 일시 유실, tid=2가 완전히 다른 위치로 텔레포트(타 차량 ID 재사용 시뮬레이션)
            [(2, hijack_box, 0.89, 0.0)],
            # frame 4: Car1이 새 raw tid=99로 복귀(같은 위치), 새 진입 차량 tid=77 등장
            [(99, (125.0, 230.0, 285.0, 390.0), 0.91, 0.8), (2, hijack_box, 0.88, 0.0), (77, new_car_box, 0.85, 0.8)],
            # frame 5: Car1(tid=99) 완전 이탈
            [(99, car1_out, 0.93, 0.8), (2, hijack_box, 0.88, 0.0), (77, new_car_box, 0.85, 0.8)],
        ]

        class _ScriptedTracker:
            def __init__(self) -> None:
                self._idx = 0

            def update(self, _dets, _t_sec):
                out = tracker_outputs[self._idx]
                self._idx += 1
                return out

        fake_detector = SimpleNamespace(detect_vehicles=lambda frame, conf_threshold=0.10: [])
        reader = _FakeExitVideoReader(pts_list, width=1000, height=1000)

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        session_id = str(uuid4())
        with (
            patch.object(wook_exit_analysis_service, "_load_exit_vehicle_detector", return_value=fake_detector),
            patch.object(wook_exit_analysis_service, "_create_exit_tracker", side_effect=lambda _cfg: _ScriptedTracker()),
            patch.object(wook_exit_analysis_service, "open_live_video", side_effect=fake_open),
        ):
            res = await self._post(
                {
                    "session_id": session_id,
                    "exit_context": json.dumps(_sample_exit_context()),
                }
            )

        self._assert_exit_envelope(res, session_id)
        init_bindings = res.events[0]["data"]["bindings"]
        car1_vid = init_bindings[0]["analysis_vehicle_id"]
        car2_vid = init_bindings[1]["analysis_vehicle_id"]

        # frame 4(800ms): tid=99가 Car1로 재연결되어 동일 analysis_vehicle_id/plate/record 유지,
        #                 hijack된 tid=2와 새 차량 tid=77은 절대 DB 차량으로 송신되지 않음!
        frames = [e["data"] for e in res.events if e["type"] == "tracking_frame"]
        f_800 = next(f for f in frames if f["pts_ms"] == 800)
        self.assertEqual(len(f_800["tracks"]), 1)
        t_relinked = f_800["tracks"][0]
        self.assertEqual(t_relinked["analysis_vehicle_id"], car1_vid)
        self.assertEqual(t_relinked["track_id"], "99")
        self.assertEqual(t_relinked["plate"], "12가3456")
        self.assertEqual(t_relinked["parking_record_id"], 501)
        self.assertEqual(t_relinked["original_seat_id"], 101)
        self.assertEqual(t_relinked["analysis_status"], "PARKED")

        # frame 5(1000ms): Car1만 정확히 1회 이탈, Car2는 텔레포트된 tid=2로 잘못 이탈 처리되지 않음!
        departed = [e for e in res.events if e["type"] == "seat_departed"]
        self.assertEqual(len(departed), 1)
        self.assertEqual(departed[0]["data"]["analysis_vehicle_id"], car1_vid)
        self.assertEqual(departed[0]["data"]["track_id"], "99")
        self.assertEqual(departed[0]["data"]["parking_record_id"], 501)
        self.assertNotEqual(departed[0]["data"]["analysis_vehicle_id"], car2_vid)

    # ------------------------------------------------------------------
    # 6. 모호한 재연결 거부 (두 유실 차량 사이에 등장한 단일 트랙)
    # ------------------------------------------------------------------
    async def test_ambiguous_relink_is_not_forced(self):
        # 두 인접한 주차면(간격 좁음)의 두 차량이 동시에 유실되고, 둘 다와 비슷하게 겹치는 1개 트랙만 등장 -> 모호하므로 재연결 금지!
        ctx = {
            "zone_id": 1,
            "seats": [
                {
                    "seat_id": 101, "seat_no": "A-01",
                    "polygon": [[0.10, 0.20], [0.30, 0.20], [0.30, 0.40], [0.10, 0.40]],
                    "occupancy_status": "OCCUPIED", "parking_record_id": 501,
                    "vehicle_id": 201, "plate": "11가1111", "record_status": "PARKED",
                },
                {
                    "seat_id": 102, "seat_no": "A-02",
                    "polygon": [[0.32, 0.20], [0.52, 0.20], [0.52, 0.40], [0.32, 0.40]],
                    "occupancy_status": "OCCUPIED", "parking_record_id": 502,
                    "vehicle_id": 202, "plate": "22나2222", "record_status": "PARKED",
                },
            ],
        }
        car1 = (120.0, 220.0, 290.0, 380.0)
        car2 = (330.0, 220.0, 500.0, 380.0)
        # 두 차량의 정중앙에 걸친 모호한 박스 (car1, car2 모두와 IoU >= 0.25)
        ambiguous_box = (210.0, 220.0, 410.0, 380.0)

        tracker_outputs = [
            [(1, car1, 0.9, 0.0), (2, car2, 0.9, 0.0)],
            [(1, car1, 0.9, 0.0), (2, car2, 0.9, 0.0)],
            [(1, car1, 0.9, 0.0), (2, car2, 0.9, 0.0)],
            [],  # 둘 다 일시 유실
            [(55, ambiguous_box, 0.85, 0.8)],  # 둘 다 후보 -> 모호함 -> 재연결 금지!
        ]

        class _ScriptedTracker:
            def __init__(self) -> None:
                self._i = 0

            def update(self, _dets, _t):
                out = tracker_outputs[self._i]
                self._i += 1
                return out

        fake_detector = SimpleNamespace(detect_vehicles=lambda frame, conf_threshold=0.10: [])
        reader = _FakeExitVideoReader([0, 200, 400, 600, 800], width=1000, height=1000)

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        session_id = str(uuid4())
        with (
            patch.object(wook_exit_analysis_service, "_load_exit_vehicle_detector", return_value=fake_detector),
            patch.object(wook_exit_analysis_service, "_create_exit_tracker", side_effect=lambda _cfg: _ScriptedTracker()),
            patch.object(wook_exit_analysis_service, "open_live_video", side_effect=fake_open),
        ):
            res = await self._post({"session_id": session_id, "exit_context": json.dumps(ctx)})

        self._assert_exit_envelope(res, session_id)
        f_800 = next(e["data"] for e in res.events if e["type"] == "tracking_frame" and e["data"]["pts_ms"] == 800)
        self.assertEqual(f_800["tracks"], [])
        self.assertEqual([e for e in res.events if e["type"] == "seat_departed"], [])

    # ------------------------------------------------------------------
    # 7. 취소(Spring upstream disconnect) vs 정상 완료 구분 및 리소스·임시 파일 정리
    # ------------------------------------------------------------------
    async def test_cancellation_stops_at_checkpoint_and_cleans_resources(self):
        pts_list = [i * 200 for i in range(50)]
        car1 = (120.0, 220.0, 280.0, 380.0)
        fake_detector = SimpleNamespace(
            detect_vehicles=lambda frame, conf_threshold=0.10: [VehicleBoxDetection(car1, 0.91, 0)]
        )
        reader = _FakeExitVideoReader(pts_list, width=1000, height=1000)
        staged_paths: list[Path] = []
        orig_stage = wook_live_video_io.stage_live_video

        @contextmanager
        def tracking_stage(*args, **kwargs):
            with orig_stage(*args, **kwargs) as path:
                staged_paths.append(path)
                self.assertTrue(path.is_file())
                yield path

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        captured_responses: list[wook_exit_controller.WookExitNdjsonResponse] = []
        orig_cls = wook_exit_controller.WookExitNdjsonResponse

        def wrap_response(*args, **kwargs):
            resp = orig_cls(*args, **kwargs)
            captured_responses.append(resp)
            return resp

        # 첫 번째 tracking_frame 수신 직후 Spring upstream 연결 종료(명시적 취소) 시뮬레이션
        def disconnect_after_first_frame(event):
            return event["type"] == "tracking_frame"

        session_id = str(uuid4())
        with (
            patch.object(wook_exit_analysis_service, "stage_live_video", side_effect=tracking_stage),
            patch.object(wook_exit_analysis_service, "_load_exit_vehicle_detector", return_value=fake_detector),
            patch.object(wook_exit_analysis_service, "open_live_video", side_effect=fake_open),
            patch.object(wook_exit_controller, "WookExitNdjsonResponse", side_effect=wrap_response),
        ):
            res = await self._post(
                {
                    "session_id": session_id,
                    "exit_context": json.dumps(_sample_exit_context(seat1_occupied=True, seat2_occupied=False)),
                },
                on_event=disconnect_after_first_frame,
            )

        # 리소스 정리 및 취소/완료 구분 검증
        self.assertTrue(reader.closed)
        self.assertLess(reader.frames_yielded, len(pts_list))
        self.assertEqual(len(staged_paths), 1)
        self.assertFalse(staged_paths[0].exists())
        self.assertFalse(staged_paths[0].parent.exists())
        self.assertEqual([e for e in res.events if e["type"] == "source_complete"], [])

        emitter = captured_responses[0].last_emitter
        self.assertIsNotNone(emitter)
        assert emitter is not None
        self.assertTrue(emitter.cancelled)
        self.assertFalse(emitter.completed)

    # ------------------------------------------------------------------
    # 8. 실제 VFR MP4 컨테이너에서 실제 PTS 읽기 및 정상 완료 후 리소스 정리
    # ------------------------------------------------------------------
    async def test_real_vfr_mp4_pts_and_clean_completion_state(self):
        cfr = _create_cfr_mp4_bytes(8, fps=10.0, width=320, height=240)
        # 가변 프레임 간격: 앞 4프레임 100ms(1024 ticks), 뒤 4프레임 250ms(2560 ticks) -> PTS: 0,100,200,300,400,650,900,1150
        vfr = _patch_mp4_to_vfr(cfr, [(4, 1024), (4, 2560)], timescale=10240)

        car1_px = (32.0, 48.0, 96.0, 96.0)  # 320x240 기준 [0.10..0.30, 0.20..0.40]
        car1_moving_px = (32.0, 76.0, 96.0, 124.0)  # 부분 이탈 (여전히 겹침 -> PARKED 유지)
        car1_out_px = (32.0, 100.0, 96.0, 148.0)  # y>=96 완전 이탈 (0% 겹침 -> 즉시 seat_departed!)
        call_count = 0

        def fake_detect(_frame, conf_threshold=0.10):
            nonlocal call_count
            call_count += 1
            if call_count <= 3:
                return [VehicleBoxDetection(car1_px, 0.90, 0)]
            if call_count == 4:
                return [VehicleBoxDetection(car1_moving_px, 0.91, 0)]
            return [VehicleBoxDetection(car1_out_px, 0.92, 0)]

        fake_detector = SimpleNamespace(detect_vehicles=fake_detect)
        staged_paths: list[Path] = []
        orig_stage = wook_live_video_io.stage_live_video

        @contextmanager
        def tracking_stage(*args, **kwargs):
            with orig_stage(*args, **kwargs) as path:
                staged_paths.append(path)
                yield path

        captured_responses: list[wook_exit_controller.WookExitNdjsonResponse] = []
        orig_cls = wook_exit_controller.WookExitNdjsonResponse

        def wrap_response(*args, **kwargs):
            resp = orig_cls(*args, **kwargs)
            captured_responses.append(resp)
            return resp

        session_id = str(uuid4())
        with (
            patch.object(wook_exit_analysis_service, "stage_live_video", side_effect=tracking_stage),
            patch.object(wook_exit_analysis_service, "_load_exit_vehicle_detector", return_value=fake_detector),
            patch.object(wook_exit_controller, "WookExitNdjsonResponse", side_effect=wrap_response),
        ):
            res = await self._post(
                {
                    "session_id": session_id,
                    "exit_context": json.dumps(_sample_exit_context(seat1_occupied=True, seat2_occupied=False)),
                },
                file_bytes=vfr,
                filename="vfr_exit.mp4",
            )

        self._assert_exit_envelope(res, session_id)
        # 임시 파일 정상 삭제
        self.assertEqual(len(staged_paths), 1)
        self.assertFalse(staged_paths[0].exists())

        # 정상 완료 상태 확인 (취소와 명확히 구분)
        emitter = captured_responses[0].last_emitter
        assert emitter is not None
        self.assertTrue(emitter.completed)
        self.assertFalse(emitter.cancelled)

        # 실제 VFR PTS 반영 확인 (고정 FPS 환산 아님: 0, 200, 400, 650, 900, 1150)
        frame_pts = [e["data"]["pts_ms"] for e in res.events if e["type"] == "tracking_frame"]
        self.assertEqual(frame_pts, [0, 200, 400, 650, 900, 1150])
        departed = [e for e in res.events if e["type"] == "seat_departed"]
        self.assertEqual(len(departed), 1)
        self.assertEqual(departed[0]["video_time_ms"], 900)

        # 신뢰 가능한 영상 길이가 있는 경우 progress_ratio 제공 (0~1 범위)
        progress_events = [e for e in res.events if e["type"] == "progress"]
        self.assertGreater(len(progress_events), 0)
        self.assertIsNotNone(progress_events[-1]["data"]["progress_ratio"])
        self.assertLessEqual(progress_events[-1]["data"]["progress_ratio"], 1.0)

    # ------------------------------------------------------------------
    # 9. 실시간 스트리밍 즉시 송신(완료 후 일괄 송신 금지) 및 요청 간 완전 격리
    # ------------------------------------------------------------------
    async def test_streaming_immediacy_and_per_request_isolation(self):
        pts_list = [0, 200, 400, 600, 800, 1000]
        car1_parked = (120.0, 220.0, 280.0, 380.0)
        car1_moving = (120.0, 310.0, 280.0, 470.0)
        car1_out = (120.0, 405.0, 280.0, 565.0)
        dets = {
            0: [VehicleBoxDetection(car1_parked, 0.90, 0)],
            1: [VehicleBoxDetection(car1_parked, 0.90, 0)],
            2: [VehicleBoxDetection(car1_parked, 0.90, 0)],
            3: [VehicleBoxDetection(car1_moving, 0.91, 0)],
            4: [VehicleBoxDetection(car1_out, 0.92, 0)],
            5: [VehicleBoxDetection(car1_out, 0.92, 0)],
        }

        async def run_one(session_id: str):
            reader = _FakeExitVideoReader(pts_list, width=1000, height=1000)
            yielded_when_departed: list[int] = []

            def observe(event):
                if event["type"] == "seat_departed":
                    yielded_when_departed.append(reader.frames_yielded)
                return False

            fake_detector = SimpleNamespace(
                detect_vehicles=lambda frame, conf_threshold=0.10: dets[_decode_frame_index(frame)]
            )

            @contextmanager
            def fake_open(_path):
                try:
                    yield reader
                finally:
                    reader.close()

            with (
                patch.object(wook_exit_analysis_service, "_load_exit_vehicle_detector", return_value=fake_detector),
                patch.object(wook_exit_analysis_service, "open_live_video", side_effect=fake_open),
            ):
                res = await self._post(
                    {
                        "session_id": session_id,
                        "exit_context": json.dumps(_sample_exit_context(seat1_occupied=True, seat2_occupied=False)),
                    },
                    on_event=observe,
                )
            return res, yielded_when_departed

        sid1, sid2 = str(uuid4()), str(uuid4())
        res1, dep_yielded1 = await run_one(sid1)
        res2, dep_yielded2 = await run_one(sid2)

        self._assert_exit_envelope(res1, sid1)
        self._assert_exit_envelope(res2, sid2)
        # 요청마다 seq는 1부터 독립 시작, track_id도 요청별 독립 SessionByteTracker로 "1"부터 시작
        self.assertEqual(res1.events[0]["seq"], 1)
        self.assertEqual(res2.events[0]["seq"], 1)
        self.assertEqual(res1.events[0]["data"]["bindings"][0]["track_id"], "1")
        self.assertEqual(res2.events[0]["data"]["bindings"][0]["track_id"], "1")
        # seat_departed는 전체 영상(6프레임) 종료를 기다리지 않고 frame 4(5번째 프레임) 처리 중 즉시 송신됨
        self.assertEqual(dep_yielded1, [5])
        self.assertEqual(dep_yielded2, [5])

    # ------------------------------------------------------------------
    # 10. 첫 프레임 즉시 1:1 매칭 (OCR 미사용, 첫 프레임 직후 이동·이탈 정상 처리)
    # ------------------------------------------------------------------
    async def test_first_frame_exact_match_binds_immediately_without_ocr(self):
        # Frame 0 (0ms):   Car1 in A-01 -> 첫 프레임 즉시 1:1 검증 통과! (validated_frame_index=0, pts_ms=0)
        # Frame 1 (200ms): Car1 바로 부분 이동 (PARKED 유지)
        # Frame 2 (400ms): Car1 완전 이탈 -> 즉시 seat_departed 1회 발행!
        pts_list = [0, 200, 400]
        dets = {
            0: [VehicleBoxDetection((120.0, 220.0, 280.0, 380.0), 0.93, 0)],
            1: [VehicleBoxDetection((120.0, 310.0, 280.0, 470.0), 0.92, 0)],
            2: [VehicleBoxDetection((120.0, 405.0, 280.0, 565.0), 0.94, 0)],
        }
        fake_detector = SimpleNamespace(
            detect_vehicles=lambda frame, conf_threshold=0.10: dets[_decode_frame_index(frame)]
        )
        reader = _FakeExitVideoReader(pts_list, width=1000, height=1000)

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        session_id = str(uuid4())
        with (
            patch.object(wook_exit_analysis_service, "_load_exit_vehicle_detector", return_value=fake_detector),
            patch.object(wook_exit_analysis_service, "open_live_video", side_effect=fake_open),
        ):
            res = await self._post(
                {
                    "session_id": session_id,
                    "exit_context": json.dumps(_sample_exit_context(seat1_occupied=True, seat2_occupied=False)),
                }
            )

        self._assert_exit_envelope(res, session_id)
        self.assertEqual(res.events[0]["type"], "initial_validated")
        self.assertEqual(res.events[0]["data"]["validated_frame_index"], 0)
        self.assertEqual(res.events[0]["data"]["validated_pts_ms"], 0)
        binding = res.events[0]["data"]["bindings"][0]
        self.assertEqual(binding["plate"], "12가3456")
        self.assertEqual(binding["vehicle_id"], 201)
        self.assertEqual(binding["parking_record_id"], 501)
        self.assertEqual(binding["original_seat_id"], 101)
        self.assertEqual(binding["track_id"], "1")
        self.assertNotEqual(binding["track_id"], binding["plate"])

        departed = [e for e in res.events if e["type"] == "seat_departed"]
        self.assertEqual(len(departed), 1)
        self.assertEqual(departed[0]["video_time_ms"], 400)
        self.assertEqual(departed[0]["data"]["parking_record_id"], 501)
        self.assertEqual(departed[0]["data"]["vehicle_id"], 201)
        self.assertEqual(departed[0]["data"]["seat_id"], 101)

    # ------------------------------------------------------------------
    # 11. 동시 출차 및 근접 교차 시 번호판 연결 유지 (raw track_id 스왑 방지)
    # ------------------------------------------------------------------
    async def test_simultaneous_exit_and_close_proximity_prevents_plate_swap(self):
        # Car1 (A-01, 501, 201, "12가3456")와 Car2 (A-02, 502, 202, "34나7890")가
        # 동시에 출차해 통로에서 서로 근접·교차하는 상황에서 트래커가 raw track_id 1과 2를
        # 순간 맞바꾸더라도 각 차량의 DB 번호판·recordId 연결이 바뀌지 않고 정확한 출차 이벤트를 보낸다.
        pts_list = [0, 200, 400, 600, 800]
        c1_f0 = (120.0, 220.0, 280.0, 380.0)  # A-01 내부
        c2_f0 = (420.0, 220.0, 580.0, 380.0)  # A-02 내부
        c1_f1 = (160.0, 320.0, 320.0, 480.0)  # 오른쪽 아래로 이동(부분 이탈)
        c2_f1 = (380.0, 320.0, 540.0, 480.0)  # 왼쪽 아래로 이동(부분 이탈)
        c1_f2 = (200.0, 410.0, 360.0, 570.0)  # 완전 이탈! (A-01 y<=400 벗어남)
        c2_f2 = (340.0, 410.0, 500.0, 570.0)  # 완전 이탈! (A-02 y<=400 벗어남, c1과 근접)
        c1_f3 = (250.0, 480.0, 410.0, 640.0)  # 계속 오른쪽 아래
        c2_f3 = (290.0, 480.0, 450.0, 640.0)  # 계속 왼쪽 아래 (매우 근접)
        c1_f4 = (310.0, 540.0, 470.0, 700.0)
        c2_f4 = (220.0, 540.0, 380.0, 700.0)

        # Frame 2(동시 이탈 순간)에 트래커가 raw tid 1↔2를 잘못 스왑해서 반환하는 최악 시나리오 주입!
        tracker_outputs = [
            [(1, c1_f0, 0.92, 0.0), (2, c2_f0, 0.91, 0.0)],
            [(1, c1_f1, 0.91, 0.0), (2, c2_f1, 0.90, 0.0)],
            # 스왑 발생: tid=1이 c2_f2를, tid=2가 c1_f2를 가리킴!
            [(1, c2_f2, 0.90, 0.0), (2, c1_f2, 0.91, 0.0)],
            [(1, c2_f3, 0.89, 0.0), (2, c1_f3, 0.90, 0.0)],
            [(1, c2_f4, 0.89, 0.0), (2, c1_f4, 0.90, 0.0)],
        ]

        class _SwappingTracker:
            def __init__(self) -> None:
                self._idx = 0

            def update(self, _dets, _t_sec):
                out = tracker_outputs[self._idx]
                self._idx += 1
                return out

        fake_detector = SimpleNamespace(detect_vehicles=lambda frame, conf_threshold=0.10: [])
        reader = _FakeExitVideoReader(pts_list, width=1000, height=1000)

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        session_id = str(uuid4())
        with (
            patch.object(wook_exit_analysis_service, "_load_exit_vehicle_detector", return_value=fake_detector),
            patch.object(wook_exit_analysis_service, "_create_exit_tracker", side_effect=lambda _cfg: _SwappingTracker()),
            patch.object(wook_exit_analysis_service, "open_live_video", side_effect=fake_open),
        ):
            res = await self._post(
                {
                    "session_id": session_id,
                    "exit_context": json.dumps(_sample_exit_context(seat1_occupied=True, seat2_occupied=True)),
                }
            )

        self._assert_exit_envelope(res, session_id)
        # Frame 2 (400ms)에서 동시 이탈: 각 차량이 자기 원래 좌표와 번호판/기록을 유지한다.
        frames = [e["data"] for e in res.events if e["type"] == "tracking_frame"]
        f_400 = next(f for f in frames if f["pts_ms"] == 400)
        tracks_by_plate = {t["plate"]: t for t in f_400["tracks"]}
        self.assertEqual(set(tracks_by_plate.keys()), {"12가3456", "34나7890"})
        # 12가3456(Car1)은 c1_f2=[0.20, 0.41, 0.36, 0.57], 34나7890(Car2)은 c2_f2=[0.34, 0.41, 0.50, 0.57] 유지!
        self.assertEqual(tracks_by_plate["12가3456"]["bbox"], [0.2, 0.41, 0.36, 0.57])
        self.assertEqual(tracks_by_plate["12가3456"]["parking_record_id"], 501)
        self.assertEqual(tracks_by_plate["12가3456"]["original_seat_id"], 101)
        self.assertEqual(tracks_by_plate["34나7890"]["bbox"], [0.34, 0.41, 0.5, 0.57])
        self.assertEqual(tracks_by_plate["34나7890"]["parking_record_id"], 502)
        self.assertEqual(tracks_by_plate["34나7890"]["original_seat_id"], 102)

        # 동시 출차 시 두 차량 모두 각자 정확한 DB 기록으로 seat_departed 1회씩 송신
        departed = [e for e in res.events if e["type"] == "seat_departed"]
        self.assertEqual(len(departed), 2)
        self.assertEqual(
            {(d["data"]["parking_record_id"], d["data"]["vehicle_id"], d["data"]["seat_id"]) for d in departed},
            {(501, 201, 101), (502, 202, 102)},
        )

    # ------------------------------------------------------------------
    # 12. 일시적 검출 누락 후 복구 및 중복 출차 이벤트 차단 정책 검증
    # ------------------------------------------------------------------
    async def test_temporary_detection_dropout_then_recovery_and_duplicate_event_guard(self):
        # Frame 0 (0ms):    Car1 in A-01 -> 첫 프레임 즉시 검증
        # Frame 1..2 (200..400ms): 일시적 검출 누락 2프레임 -> seat_departed 절대 미발생!
        # Frame 3 (600ms):  Car1 A-01에서 재검출 -> PARKED 및 기존 DB 번호판 연결 유지
        # Frame 4 (800ms):  Car1 부분 이탈 -> PARKED 유지
        # Frame 5 (1000ms): Car1 완전 이탈 -> seat_departed 1회 발생
        # Frame 6 (1200ms): Car1 다시 A-01 경계 걸침 -> 중복 이벤트 없음
        # Frame 7 (1400ms): Car1 다시 완전 이탈 -> 중복 seat_departed 절대 미발생!
        pts_list = [i * 200 for i in range(8)]
        dets = {
            0: [VehicleBoxDetection((120.0, 220.0, 280.0, 380.0), 0.92, 0)],
            1: [],  # 일시적 검출 누락
            2: [],  # 일시적 검출 누락
            3: [VehicleBoxDetection((122.0, 224.0, 282.0, 384.0), 0.91, 0)],
            4: [VehicleBoxDetection((122.0, 320.0, 282.0, 480.0), 0.90, 0)],
            5: [VehicleBoxDetection((122.0, 410.0, 282.0, 570.0), 0.93, 0)],
            6: [VehicleBoxDetection((122.0, 380.0, 282.0, 540.0), 0.89, 0)],
            7: [VehicleBoxDetection((122.0, 430.0, 282.0, 590.0), 0.92, 0)],
        }
        fake_detector = SimpleNamespace(
            detect_vehicles=lambda frame, conf_threshold=0.10: dets[_decode_frame_index(frame)]
        )
        reader = _FakeExitVideoReader(pts_list, width=1000, height=1000)

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        session_id = str(uuid4())
        with (
            patch.object(wook_exit_analysis_service, "_load_exit_vehicle_detector", return_value=fake_detector),
            patch.object(wook_exit_analysis_service, "open_live_video", side_effect=fake_open),
        ):
            res = await self._post(
                {
                    "session_id": session_id,
                    "exit_context": json.dumps(_sample_exit_context(seat1_occupied=True, seat2_occupied=False)),
                }
            )

        self._assert_exit_envelope(res, session_id)
        departed = [e for e in res.events if e["type"] == "seat_departed"]
        self.assertEqual(len(departed), 1)
        self.assertEqual(departed[0]["video_time_ms"], 1000)
        self.assertEqual(departed[0]["data"]["parking_record_id"], 501)

        # 누락 구간(200ms, 400ms) 동안 tracking_frame은 tracks: []이며 복구 시점(600ms)에 PARKED/번호판 유지
        frames = {e["data"]["pts_ms"]: e["data"] for e in res.events if e["type"] == "tracking_frame"}
        self.assertEqual(frames[200]["tracks"], [])
        self.assertEqual(frames[400]["tracks"], [])
        self.assertEqual(len(frames[600]["tracks"]), 1)
        self.assertEqual(frames[600]["tracks"][0]["plate"], "12가3456")
        self.assertEqual(frames[600]["tracks"][0]["analysis_status"], "PARKED")

        # 스트림 emitter 계층의 중복 송신 차단 정책도 직접 검증 (동일 analysis_vehicle_id 및 동일 parking_record_id)
        sent_messages: list[dict] = []

        def direct_worker(emitter):
            emitter.emit("initial_validated", {"zone_id": 1, "bindings": []}, video_time_ms=0)
            payload1 = {
                "analysis_vehicle_id": "exit-v-501",
                "track_id": "1",
                "parking_record_id": 501,
                "vehicle_id": 201,
                "seat_id": 101,
                "detected_video_time_ms": 1000,
                "confidence": {"vehicle_detection": 0.9, "initial_seat_overlap": 1.0, "current_seat_overlap": 0.0},
            }
            # 동일 vehicle_id 재송신 시도 -> 차단
            emitter.emit("seat_departed", payload1, video_time_ms=1000)
            emitter.emit("seat_departed", payload1, video_time_ms=1200)
            # 다른 vehicle_id 문자열이지만 동일 parking_record_id 재송신 시도 -> 차단
            emitter.emit(
                "seat_departed",
                {**payload1, "analysis_vehicle_id": "exit-v-501-dup"},
                video_time_ms=1400,
            )
            emitter.emit("source_complete", {"status": "COMPLETED"}, video_time_ms=1400)

        response = wook_exit_controller.WookExitNdjsonResponse(session_id="dedup-test", worker=direct_worker)
        incoming: asyncio.Queue[dict] = asyncio.Queue()

        async def collect(msg):
            if msg.get("body"):
                for line in msg["body"].splitlines():
                    sent_messages.append(json.loads(line.decode("utf-8")))

        await response({"type": "http"}, incoming.get, collect)
        dep_events = [m for m in sent_messages if m["type"] == "seat_departed"]
        self.assertEqual(len(dep_events), 1)
        self.assertEqual(dep_events[0]["data"]["parking_record_id"], 501)


if __name__ == "__main__":
    unittest.main()
