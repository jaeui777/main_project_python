import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
from threading import Barrier, Event, get_ident
from math import isfinite
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import cv2
from fastapi import FastAPI
import numpy as np

from Controller import wook_analysis_controller_v2
from Service import hoonseok_service, plate_service, wook_analysis_service_v2, wook_parking_analyzer_v2
from Service.plate_recognizer import PlateRecognizerOnnx
from Service.wook_analysis_service_v2 import VehicleBoxDetection


def _build_multipart(fields: dict[str, str], *, file_bytes: bytes = b"mock-video", filename: str = "sample.mp4") -> bytes:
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


def _mock_capture(frame_count: int, *, fps: float = 10.0, width: int = 1000, height: int = 600):
    timestamps_ms = iter(i * 1000.0 / fps for i in range(frame_count))
    frames = []
    for i in range(frame_count):
        # 첫 픽셀에 프레임 인덱스를 인코딩해 가짜 탐지기가 프레임을 구분하게 한다.
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[0, 0, 0] = i % 256
        frame[0, 0, 1] = i // 256
        frames.append(frame)
    capture = Mock()
    capture.read.side_effect = [(True, f) for f in frames] + [(False, None)]
    capture.get.side_effect = lambda prop: fps if prop == cv2.CAP_PROP_FPS else next(timestamps_ms, frame_count * 1000.0 / fps)
    return capture


def _frame_index(frame: np.ndarray) -> int:
    return int(frame[0, 0, 0]) + int(frame[0, 0, 1]) * 256


def _sample_context(*, with_layout: bool = True, seats: list[dict] | None = None, layout_seats: list[dict] | None = None) -> dict:
    # 좌측 아래=01, 좌측 위=02, 우측 아래=11
    if seats is None:
        seats = [
            {"seat_id": 302, "seat_no": "A-02", "canonical_no": "02"},
            {"seat_id": 301, "seat_no": "A-01", "canonical_no": "01"},
            {"seat_id": 311, "seat_no": "A-11", "canonical_no": "11"},
        ]
    layout = None
    if with_layout:
        layout = {
            "reference_width": 1000,
            "reference_height": 600,
            "seats": layout_seats
            or [
                {
                    "seat_id": 301,
                    "seat_no": "A-01",
                    "canonical_no": "01",
                    "polygon": [[0.10, 0.60], [0.35, 0.60], [0.35, 0.90], [0.10, 0.90]],
                },
                {
                    "seat_id": 302,
                    "seat_no": "A-02",
                    "canonical_no": "02",
                    "polygon": [[0.10, 0.15], [0.35, 0.15], [0.35, 0.45], [0.10, 0.45]],
                },
                {
                    "seat_id": 311,
                    "seat_no": "A-11",
                    "canonical_no": "11",
                    "polygon": [[0.65, 0.60], [0.90, 0.60], [0.90, 0.90], [0.65, 0.90]],
                },
            ],
        }
    return {"zone_id": 3, "seats": seats, "layout": layout}


class WookAnalysisV2Test(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(wook_analysis_controller_v2.router)

    async def _post(
        self,
        path: str,
        fields: dict[str, str],
        *,
        file_bytes: bytes = b"mock-video",
        on_event=None,
    ):
        body = _build_multipart(fields, file_bytes=file_bytes)
        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "http.request", "body": body, "more_body": False})
        response = SimpleNamespace(status=None, content_type=None, lines=[], events=[], body=b"")

        async def send(message):
            if message["type"] == "http.response.start":
                response.status = message["status"]
                response.content_type = dict(message["headers"])[b"content-type"]
            elif message.get("body"):
                chunk = message["body"]
                response.body += chunk
                if response.content_type == b"application/x-ndjson":
                    for line in chunk.splitlines(keepends=True):
                        response.lines.append(line)
                        event = json.loads(line)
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
        await asyncio.wait_for(self.app(scope, incoming.get, send), timeout=10)
        return response

    def _assert_v2_envelope(self, response, session_id: str, source: str):
        self.assertEqual(response.status, 200)
        self.assertEqual(response.content_type, b"application/x-ndjson")
        self.assertGreater(len(response.events), 0)
        for idx, (line, event) in enumerate(zip(response.lines, response.events, strict=True), start=1):
            self.assertEqual(line.count(b"\n"), 1)
            self.assertTrue(line.endswith(b"\n"))
            self.assertEqual(set(event.keys()), {"session_id", "source", "seq", "type", "video_time_sec", "data"})
            self.assertNotIn("event_seq", event)
            self.assertEqual(event["session_id"], session_id)
            self.assertEqual(event["source"], source)
            self.assertEqual(event["seq"], idx)

    async def test_plate_early_confirm_stops_ocr_preserves_ocr_error_and_fallback_order(self):
        # 10fps, 120프레임 (12초):
        # 0..24: 1번 차 번호판 정상 판독 (3회 일치 후 OCR 즉시 중단, 추적은 유지)
        # 35..54: 2번 차 입구 차량 통과는 확인되나 번호판 미탐지 -> entrance_vehicle_fallback OCR_ERROR 자리 보존
        # 65..84: 3번 차 번호판은 탐지되나 OCR 실패 -> OCR_ERROR 자리 보존
        # 95..114: 4번 차 번호판 정상 판독 -> entry_order=4 유지 (앞 실패로 당겨지지 않음)
        frame_count = 120
        plate_dets = {}
        veh_dets = {}
        for i in range(frame_count):
            if 0 <= i <= 24:
                plate_dets[i] = [([200.0, 300.0, 320.0, 340.0], 0.95)]
            elif 35 <= i <= 54:
                plate_dets[i] = []
                veh_dets[i] = [VehicleBoxDetection((250.0, 180.0, 750.0, 520.0), 0.92, 2)]
            elif 65 <= i <= 84:
                plate_dets[i] = [([450.0, 300.0, 570.0, 340.0], 0.90)]
            elif 95 <= i <= 114:
                plate_dets[i] = [([700.0, 300.0, 820.0, 340.0], 0.96)]
            else:
                plate_dets[i] = []

        ocr_calls_by_region = {"car1": 0, "car3": 0, "car4": 0}
        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: plate_dets[_frame_index(f)]

        def fake_read(frame, box):
            if box[0] < 350:
                ocr_calls_by_region["car1"] += 1
                return "12가3456", True
            if box[0] < 600:
                ocr_calls_by_region["car3"] += 1
                return "???", False
            ocr_calls_by_region["car4"] += 1
            return "78나9012", True

        plate_model.read_plate = fake_read

        fake_veh = SimpleNamespace(
            device="cpu",
            provider="CPUExecutionProvider",
            detect_vehicles=lambda f, conf_threshold=0.35: veh_dets.get(_frame_index(f), []),
        )
        capture = _mock_capture(frame_count, fps=10.0)
        staged = []
        read_counts_at_plate_events = []

        def fake_open(path):
            staged.append((path, get_ident()))
            return capture

        def on_event(event):
            if event["type"] == "plate_result":
                read_counts_at_plate_events.append((event["data"]["entry_order"], capture.read.call_count))
            return False

        session_id = str(uuid4())
        opts = {
            "detect_interval_sec": 0.1,
            "post_confirm_detect_interval_sec": 0.2,
            "ocr_interval_sec": 0.2,
            "start_hits": 2,
            "early_confirm_votes": 3,
            "lost_timeout_sec": 0.5,
            "entrance_min_presence_sec": 0.5,
            "entrance_check_interval_sec": 0.2,
            "metrics_interval_sec": 5.0,
        }
        with (
            patch.object(wook_analysis_service_v2, "get_plate_model", return_value=(plate_model, False)),
            patch.object(wook_analysis_service_v2, "get_vehicle_detector", return_value=(fake_veh, False)),
            patch.object(wook_analysis_service_v2, "open_video", side_effect=fake_open),
        ):
            res = await self._post(
                "/wook-analysis/v2/plate",
                {"session_id": session_id, "options": json.dumps(opts)},
                on_event=on_event,
            )

        self._assert_v2_envelope(res, session_id, "plate")
        self.assertEqual(res.events[-1]["type"], "source_complete")
        self.assertFalse(any(e["type"] == "complete" for e in res.events))

        plate_events = [e["data"] for e in res.events if e["type"] == "plate_result"]
        self.assertEqual(
            [(p["entry_order"], p["plate"], p["ocr_status"]) for p in plate_events],
            [
                (1, "12가3456", "OK"),
                (2, None, "OCR_ERROR"),
                (3, None, "OCR_ERROR"),
                (4, "78나9012", "OK"),
            ],
        )
        self.assertEqual(plate_events[1]["trigger"], "entrance_vehicle_fallback")
        # 1번 차는 3회 확정 후 추가 OCR 중단 (25프레임 동안 계속 보였지만 3회만 수행)
        self.assertEqual(ocr_calls_by_region["car1"], 3)
        self.assertEqual(ocr_calls_by_region["car4"], 3)
        # 첫 결과가 영상 끝 전에 도착
        self.assertLess(read_counts_at_plate_events[0][1], frame_count)
        self.assertNotEqual(staged[0][1], get_ident())
        self.assertFalse(staged[0][0].exists())
        capture.release.assert_called_once()

        metrics = res.events[-1]["data"]["metrics"]
        self.assertIn("breakdown_ms", metrics)
        self.assertIn("milestones_ms", metrics)
        self.assertIsNotNone(metrics["milestones_ms"]["time_to_first_plate_ms"])
        self.assertEqual(metrics["counts"]["ocr_runs"], sum(ocr_calls_by_region.values()))

    async def test_parking_entry_a_then_b_parks_b_then_a_relink_and_state_transitions(self):
        # 10fps, 145프레임 (14.5초):
        # A는 t=0.0에 먼저 등장(t=0.2에 1프레임 결손 후 복구 -> 지연 확인돼도 entry_order=1 유지),
        # B는 t=0.2에 등장하여 먼저 A-01(301)에 주차(t=1.2~3.8s -> PARKED@301),
        # A는 부드럽게 이동해 t=4.4~13.0s에 A-02(302)에 주차(PARKED@302),
        # B는 t=4.6~6.8s에 부드럽게 통로로 이동(NOT_PARKED) -> t=7.0~11.2s에 A-01/A-02 경계(y=210..430) 걸쳐 WRONG_PARKING,
        # t=13.2s 이후 A가 추적 유실돼도 NOT_PARKED로 출차 단정하지 않음!
        frame_count = 145
        dets_by_frame: dict[int, list[VehicleBoxDetection]] = {}

        def lerp(a: float, b: float, frac: float) -> float:
            f = max(0.0, min(1.0, frac))
            return a + (b - a) * f

        for i in range(frame_count):
            t = i / 10.0
            frame_dets = []
            # Car A: t=0.0, 그리고 t=0.4~13.0s (t=0.2s 짧게 가림, 부드럽게 seat 302로 이동 후 정차)
            if i == 0 or (4 <= i <= 130):
                if t < 4.4:
                    ax = lerp(430.0, 130.0, t / 4.4)
                    ay = 120.0
                else:
                    ax, ay = 130.0, 120.0  # seat 302=[100..350, 90..270] 내부
                frame_dets.append(VehicleBoxDetection((ax, ay, ax + 180.0, ay + 110.0), 0.92, 2))

            # Car B: t=0.2~14.4s (연속 주행)
            if i >= 2:
                if t < 1.2:
                    bx = lerp(310.0, 130.0, (t - 0.2) / 1.0)
                    by, bh = 390.0, 110.0
                elif t < 4.4:
                    bx, by, bh = 130.0, 390.0, 110.0  # seat 301=[100..350, 360..540] 내부
                elif t < 5.6:
                    bx = lerp(130.0, 420.0, (t - 4.4) / 1.2)  # 통로로 부드럽게 이동
                    by, bh = 390.0, 110.0
                elif t < 7.0:
                    bx, by, bh = 420.0, 390.0, 110.0  # 통로에 1.4초 머무름 -> NOT_PARKED 확정
                elif t < 8.4:
                    bx = lerp(420.0, 130.0, (t - 7.0) / 1.4)  # 두 칸 걸침 위치로 부드럽게 복귀
                    by = lerp(390.0, 210.0, (t - 7.0) / 1.4)
                    bh = lerp(110.0, 220.0, (t - 7.0) / 1.4)
                else:
                    bx, by, bh = 130.0, 210.0, 220.0  # seat 302(90..270)와 seat 301(360..540) 두 칸 걸침
                frame_dets.append(VehicleBoxDetection((bx, by, bx + 180.0, by + bh), 0.91, 2))
            dets_by_frame[i] = frame_dets

        fake_veh = SimpleNamespace(
            device="cpu",
            provider="CPUExecutionProvider",
            detect_vehicles=lambda f, conf_threshold=0.10: dets_by_frame[_frame_index(f)],
        )
        capture = _mock_capture(frame_count, fps=10.0)
        read_counts_at_events = []

        def on_event(event):
            if event["type"] in {"vehicle_entered", "parking_changed"}:
                read_counts_at_events.append((event["type"], capture.read.call_count))
            return False

        context = _sample_context(with_layout=True)
        opts = {
            "track_interval_sec": 0.2,
            "parking_check_interval_sec": 0.4,
            "entry_confirm_sec": 0.5,
            "parking_confirm_sec": 2.0,
            "leave_confirm_sec": 0.8,
            "lost_grace_sec": 0.5,
            "metrics_interval_sec": 5.0,
        }
        session_id = str(uuid4())
        slot_loader = Mock(side_effect=AssertionError("layout 재사용 + geometry에서는 slot 모델을 로드하면 안 됨"))
        with (
            patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
            patch.object(wook_parking_analyzer_v2, "get_slot_model", slot_loader),
            patch.object(wook_parking_analyzer_v2, "open_video", return_value=capture),
        ):
            res = await self._post(
                "/wook-analysis/v2/parking",
                {
                    "session_id": session_id,
                    "parking_engine": "geometry",
                    "context": json.dumps(context),
                    "options": json.dumps(opts),
                },
                on_event=on_event,
            )

        self._assert_v2_envelope(res, session_id, "parking")
        slot_loader.assert_not_called()
        # layout 재사용 시 layout_ready 미발행
        self.assertFalse(any(e["type"] == "layout_ready" for e in res.events))
        self.assertTrue(res.events[-1]["data"]["layout_reused"])

        entered = [e["data"] for e in res.events if e["type"] == "vehicle_entered"]
        self.assertEqual([v["entry_order"] for v in entered], [1, 2])
        vid_a, vid_b = entered[0]["analysis_vehicle_id"], entered[1]["analysis_vehicle_id"]
        self.assertNotEqual(vid_a, vid_b)

        parking_events = [e["data"] for e in res.events if e["type"] == "parking_changed"]
        # B가 A보다 먼저 주차 완료
        self.assertEqual(parking_events[0]["analysis_vehicle_id"], vid_b)
        self.assertEqual(parking_events[0]["parking_status"], "PARKED")
        self.assertEqual(parking_events[0]["seat_ids"], [301])
        self.assertEqual(parking_events[0]["seat_nos"], ["A-01"])

        b_changes = [p for p in parking_events if p["analysis_vehicle_id"] == vid_b]
        self.assertEqual([p["version"] for p in b_changes], [1, 2, 3])
        self.assertEqual([p["parking_status"] for p in b_changes], ["PARKED", "NOT_PARKED", "WRONG_PARKING"])
        self.assertEqual(b_changes[2]["seat_ids"], [301, 302])
        self.assertEqual(b_changes[2]["seat_nos"], ["A-01", "A-02"])

        a_changes = [p for p in parking_events if p["analysis_vehicle_id"] == vid_a]
        # A는 추적 유실돼도 NOT_PARKED로 바뀌지 않음!
        self.assertEqual([(p["version"], p["parking_status"], p["seat_ids"]) for p in a_changes], [(1, "PARKED", [302])])

        # 마지막 parking_changed 이벤트와 source_complete 최종 차량 상태·seat_ids·seat_nos 일치 검증
        final_vehicles = {v["analysis_vehicle_id"]: v for v in res.events[-1]["data"]["vehicles"]}
        for vid, last_ev in ((vid_a, a_changes[-1]), (vid_b, b_changes[-1])):
            final_v = final_vehicles[vid]
            self.assertEqual(final_v["version"], last_ev["version"])
            self.assertEqual(final_v["parking_status"], last_ev["parking_status"])
            self.assertEqual(final_v["seat_ids"], last_ev["seat_ids"])
            self.assertEqual(final_v["seat_nos"], last_ev["seat_nos"])

        # source_complete metrics 시간값 유효성 검증 (유한한 음수 아닌 ms)
        final_metrics = res.events[-1]["data"]["metrics"]
        for key, value in final_metrics["breakdown_ms"].items():
            self.assertTrue(isinstance(value, (int, float)) and isfinite(value) and value >= 0.0, msg=f"{key}={value}")
        for key, value in final_metrics["milestones_ms"].items():
            if value is not None:
                self.assertTrue(isinstance(value, (int, float)) and isfinite(value) and value >= 0.0, msg=f"{key}={value}")

        # 영상 끝 전에 이벤트 도착 확인
        self.assertTrue(any(cnt < frame_count for _, cnt in read_counts_at_events))

    async def test_parking_auto_layout_canonical_order_and_slot_vs_geometry_contract(self):
        # layout=None일 때 empty + occupied 주차면을 모두 검출해 좌우 아래→위 canonical_no로 매핑
        # 그리고 slot 엔진과 geometry 엔진이 같은 이벤트 계약을 지키는지 비교한다.
        frame_count = 45  # 4.5초 (10fps)
        # 차량 1대가 seat 301(좌측 아래, canonical 01)에 처음부터 정차
        veh_det = [VehicleBoxDetection((120.0, 380.0, 330.0, 520.0), 0.94, 2)]
        fake_veh = SimpleNamespace(
            device="cpu",
            provider="CPUExecutionProvider",
            detect_vehicles=lambda f, conf_threshold=0.10: veh_det,
        )

        # slot.onnx 검출 결과 (의도적으로 순서를 섞고, 01번은 occupied, 02/11번은 empty로 반환)
        def make_slot(label: str, x1: float, y1: float, x2: float, y2: float) -> hoonseok_service.Detection:
            box = np.array([x1, y1, x2, y2], dtype=np.float32)
            poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            return hoonseok_service.Detection("slot", label, 0.90, box, poly)

        fake_slot_dets = [
            make_slot("empty", 650, 360, 900, 540),     # 우측 아래 -> canonical "11" -> seat_id 311
            make_slot("empty", 100, 90, 350, 270),      # 좌측 위   -> canonical "02" -> seat_id 302
            make_slot("occupied", 100, 360, 350, 540),  # 좌측 아래 -> canonical "01" -> seat_id 301
        ]
        fake_slot_model = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))

        context_no_layout = _sample_context(with_layout=False)
        opts = {
            "track_interval_sec": 0.2,
            "parking_check_interval_sec": 0.4,
            "entry_confirm_sec": 0.4,
            "parking_confirm_sec": 1.2,
        }

        results_by_engine = {}
        for engine in ("geometry", "slot"):
            capture = _mock_capture(frame_count, fps=10.0)
            session_id = str(uuid4())
            with (
                patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
                patch.object(wook_parking_analyzer_v2, "get_slot_model", return_value=(fake_slot_model, False)),
                patch.object(hoonseok_service, "detect", return_value=(3, fake_slot_dets)),
                patch.object(hoonseok_service, "analyze_image", side_effect=AssertionError("전체 사진 분석 호출 금지")),
                patch.object(wook_parking_analyzer_v2, "open_video", return_value=capture),
            ):
                res = await self._post(
                    "/wook-analysis/v2/parking",
                    {
                        "session_id": session_id,
                        "parking_engine": engine,
                        "context": json.dumps(context_no_layout),
                        "options": json.dumps(opts),
                    },
                )
            self._assert_v2_envelope(res, session_id, "parking")
            results_by_engine[engine] = res.events

        for engine, events in results_by_engine.items():
            layout_events = [e["data"] for e in events if e["type"] == "layout_ready"]
            self.assertEqual(len(layout_events), 1, msg=engine)
            by_canonical = {s["canonical_no"]: s for s in layout_events[0]["seats"]}
            # canonical 01 -> seat_id 301 (좌측 아래: y=0.6..0.9)
            self.assertEqual(by_canonical["01"]["seat_id"], 301)
            self.assertAlmostEqual(by_canonical["01"]["polygon"][0][1], 0.6, places=2)
            # canonical 02 -> seat_id 302 (좌측 위: y=0.15..0.45)
            self.assertEqual(by_canonical["02"]["seat_id"], 302)
            self.assertAlmostEqual(by_canonical["02"]["polygon"][0][1], 0.15, places=2)
            # canonical 11 -> seat_id 311 (우측 아래: x=0.65..0.90)
            self.assertEqual(by_canonical["11"]["seat_id"], 311)

            parking_events = [e["data"] for e in events if e["type"] == "parking_changed"]
            self.assertEqual(len(parking_events), 1, msg=engine)
            self.assertEqual(parking_events[0]["parking_status"], "PARKED")
            self.assertEqual(parking_events[0]["seat_ids"], [301])
            self.assertEqual(parking_events[0]["seat_nos"], ["A-01"])

        # slot 엔진은 slot 진단 정보를 보존하고 실제 slot 추론을 수행함
        slot_metrics = results_by_engine["slot"][-1]["data"]["metrics"]
        self.assertGreater(slot_metrics["counts"]["slot_inference_runs"], 0)
        self.assertEqual(slot_metrics["slot_diagnostics"], {"empty": 2, "occupied": 1})

    async def test_slot_engine_respects_empty_slot_and_requires_time_for_violation(self):
        # 1) slot.onnx가 해당 칸을 empty로 보고하면 단일 칸 PARKED 확정 보류
        # 2) 1프레임 위반 후보는 즉시 WRONG_PARKING으로 확정되지 않음
        frame_count = 35
        veh_det = [VehicleBoxDetection((120.0, 380.0, 330.0, 520.0), 0.92, 2)]
        fake_veh = SimpleNamespace(
            device="cpu",
            provider="CPUExecutionProvider",
            detect_vehicles=lambda f, conf_threshold=0.10: veh_det,
        )
        empty_slot = hoonseok_service.Detection(
            "slot", "empty", 0.90,
            np.array([100, 360, 350, 540], dtype=np.float32),
            np.array([[100, 360], [350, 360], [350, 540], [100, 540]], dtype=np.float32),
        )
        fake_slot_model = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
        context = _sample_context(with_layout=True)
        opts = {"track_interval_sec": 0.2, "parking_check_interval_sec": 0.4, "entry_confirm_sec": 0.4, "parking_confirm_sec": 1.2}
        session_id = str(uuid4())
        with (
            patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
            patch.object(wook_parking_analyzer_v2, "get_slot_model", return_value=(fake_slot_model, False)),
            patch.object(hoonseok_service, "detect", return_value=(1, [empty_slot])),
            patch.object(wook_parking_analyzer_v2, "open_video", return_value=_mock_capture(frame_count, fps=10.0)),
        ):
            res = await self._post(
                "/wook-analysis/v2/parking",
                {
                    "session_id": session_id,
                    "parking_engine": "slot",
                    "context": json.dumps(context),
                    "options": json.dumps(opts),
                },
            )
        self._assert_v2_envelope(res, session_id, "parking")
        self.assertEqual([e for e in res.events if e["type"] == "parking_changed"], [])

    async def test_errors_distinguish_invalid_video_missing_model_and_seat_mismatch(self):
        session_id = str(uuid4())
        # 1) 빈 영상 -> INVALID_VIDEO
        res_empty = await self._post("/wook-analysis/v2/plate", {"session_id": session_id}, file_bytes=b"")
        self._assert_v2_envelope(res_empty, session_id, "plate")
        self.assertEqual(res_empty.events[-1]["type"], "error")
        self.assertEqual(res_empty.events[-1]["data"]["code"], "INVALID_VIDEO")
        self.assertTrue(res_empty.events[-1]["data"]["fatal"])

        # 2) 모델 없음 -> MODEL_UNAVAILABLE
        with patch.object(plate_service, "get_model", side_effect=plate_service.PlateModelUnavailableError("모델 없음")):
            res_model = await self._post("/wook-analysis/v2/plate", {"session_id": session_id})
        self._assert_v2_envelope(res_model, session_id, "plate")
        self.assertEqual(res_model.events[-1]["type"], "error")
        self.assertEqual(res_model.events[-1]["data"]["stage"], "model_load")
        self.assertEqual(res_model.events[-1]["data"]["code"], "MODEL_UNAVAILABLE")

        # 3) 주차면 불일치 -> SEAT_MISMATCH (존재하지 않는 seat_id)
        bad_context = _sample_context(
            with_layout=True,
            layout_seats=[
                {
                    "seat_id": 9999,
                    "seat_no": "FAKE-01",
                    "canonical_no": "01",
                    "polygon": [[0.1, 0.6], [0.3, 0.6], [0.3, 0.9], [0.1, 0.9]],
                }
            ],
        )
        fake_veh = SimpleNamespace(device="cpu", provider="CPUExecutionProvider", detect_vehicles=lambda f, **kw: [])
        with (
            patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
            patch.object(wook_parking_analyzer_v2, "open_video", return_value=_mock_capture(5, fps=10.0)),
        ):
            res_mismatch = await self._post(
                "/wook-analysis/v2/parking",
                {"session_id": session_id, "parking_engine": "geometry", "context": json.dumps(bad_context)},
            )
        self._assert_v2_envelope(res_mismatch, session_id, "parking")
        self.assertEqual(res_mismatch.events[-1]["type"], "error")
        self.assertEqual(res_mismatch.events[-1]["data"]["stage"], "layout")
        self.assertEqual(res_mismatch.events[-1]["data"]["code"], "SEAT_MISMATCH")
        self.assertFalse(any(e["type"] == "source_complete" for e in res_mismatch.events))

    async def test_plate_and_parking_run_independently_in_parallel_with_same_session_id(self):
        # 같은 session_id로 plate와 parking을 동시에 호출했을 때 Barrier를 함께 통과해야 한다.
        barrier = Barrier(2, timeout=5.0)
        session_id = str(uuid4())

        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"

        def plate_find(f):
            if _frame_index(f) == 0:
                barrier.wait()
            return [([200.0, 300.0, 320.0, 340.0], 0.95)]

        plate_model.find_plates = plate_find
        plate_model.read_plate = lambda f, b: ("12가3456", True)

        def veh_detect(f, conf_threshold=0.10):
            if _frame_index(f) == 0:
                barrier.wait()
            return [VehicleBoxDetection((120.0, 380.0, 330.0, 520.0), 0.95, 2)]

        fake_veh = SimpleNamespace(device="cpu", provider="CPUExecutionProvider", detect_vehicles=veh_detect)
        context = _sample_context(with_layout=True)

        with (
            patch.object(wook_analysis_service_v2, "get_plate_model", return_value=(plate_model, False)),
            patch.object(wook_analysis_service_v2, "get_vehicle_detector", return_value=(None, False)),
            patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
            patch.object(wook_analysis_service_v2, "open_video", return_value=_mock_capture(25, fps=10.0)),
            patch.object(wook_parking_analyzer_v2, "open_video", return_value=_mock_capture(35, fps=10.0)),
        ):
            plate_res, park_res = await asyncio.gather(
                self._post(
                    "/wook-analysis/v2/plate",
                    {
                        "session_id": session_id,
                        "options": json.dumps({"enable_entrance_vehicle_check": False, "detect_interval_sec": 0.1, "ocr_interval_sec": 0.1}),
                    },
                ),
                self._post(
                    "/wook-analysis/v2/parking",
                    {
                        "session_id": session_id,
                        "parking_engine": "geometry",
                        "context": json.dumps(context),
                        "options": json.dumps({"track_interval_sec": 0.2, "parking_check_interval_sec": 0.4, "entry_confirm_sec": 0.4, "parking_confirm_sec": 1.2}),
                    },
                ),
            )

        self._assert_v2_envelope(plate_res, session_id, "plate")
        self._assert_v2_envelope(park_res, session_id, "parking")
        self.assertEqual(plate_res.events[-1]["type"], "source_complete")
        self.assertEqual(park_res.events[-1]["type"], "source_complete")

    async def test_disconnect_stops_processing_and_cleans_resources(self):
        frame_count = 100
        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: [([200.0, 300.0, 320.0, 340.0], 0.95)]
        plate_model.read_plate = lambda f, b: ("12가3456", True)
        capture = _mock_capture(frame_count, fps=10.0)
        staged = []

        def fake_open(path):
            staged.append(path)
            return capture

        session_id = str(uuid4())
        with (
            patch.object(wook_analysis_service_v2, "get_plate_model", return_value=(plate_model, False)),
            patch.object(wook_analysis_service_v2, "get_vehicle_detector", return_value=(None, False)),
            patch.object(wook_analysis_service_v2, "open_video", side_effect=fake_open),
        ):
            res = await self._post(
                "/wook-analysis/v2/plate",
                {
                    "session_id": session_id,
                    "options": json.dumps({"enable_entrance_vehicle_check": False, "detect_interval_sec": 0.1, "ocr_interval_sec": 0.1}),
                },
                on_event=lambda e: e["type"] == "plate_result",
            )

        self.assertTrue(any(e["type"] == "plate_result" for e in res.events))
        self.assertFalse(any(e["type"] == "source_complete" for e in res.events))
        self.assertLess(capture.read.call_count, frame_count)
        capture.release.assert_called_once()
        self.assertFalse(staged[0].exists())

    def test_parking_recorded_three_car_video_keeps_three_tracker_ids(self):
        # 실제 16초 영상의 car_seg 결과: 수정 전에는 회전 중 ID 분할 + 조명 오탐으로 9개 ID 생성.
        fixture = json.loads(
            (Path(__file__).parent / "fixtures/wook_parking_three_cars_detections.json").read_text(encoding="utf-8")
        )
        opts = wook_parking_analyzer_v2.ParkingOptionsV2()
        tracker = wook_parking_analyzer_v2.SessionByteTracker(
            track_high_thresh=opts.vehicle_conf_high,
            track_low_thresh=opts.vehicle_conf_low,
            new_track_thresh=max(opts.vehicle_conf_high, opts.vehicle_conf_new),
            track_buffer_sec=opts.track_buffer_sec,
        )
        seen_ids = set()
        for sample in fixture["samples"]:
            detections = [VehicleBoxDetection(tuple(d[:4]), d[4], 0) for d in sample["detections"]]
            tracks = tracker.update(detections, sample["time"])
            seen_ids.update(t[0] for t in tracks)
            self.assertLessEqual(len(tracks), 3)
        self.assertEqual(seen_ids, {1, 2, 3})
        self.assertEqual({t[0] for t in tracks}, {1, 2, 3})

    async def test_parking_weak_detections_keep_existing_car_without_starting_false_car(self):
        def detect(frame, **kwargs):
            score = 0.85 if _frame_index(frame) < 8 else 0.18
            return [
                VehicleBoxDetection((120.0, 380.0, 330.0, 520.0), score, 0),
                VehicleBoxDetection((560.0, 2.0, 780.0, 43.0), 0.27, 0),
            ]

        detector = SimpleNamespace(device="cpu", provider="CPUExecutionProvider", detect_vehicles=detect)
        with (
            patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(detector, False)),
            patch.object(wook_parking_analyzer_v2, "open_video", return_value=_mock_capture(35)),
        ):
            res = await self._post(
                "/wook-analysis/v2/parking",
                {"session_id": str(uuid4()), "parking_engine": "geometry", "context": json.dumps(_sample_context())},
            )
        entered = [e["data"] for e in res.events if e["type"] == "vehicle_entered"]
        self.assertEqual([v["analysis_vehicle_id"] for v in entered], ["v-1"])
        final = res.events[-1]["data"]
        self.assertEqual(len(final["vehicles"]), 1)
        self.assertEqual(final["vehicles"][0]["parking_status"], "PARKED")
        self.assertEqual(final["options"]["vehicle_conf_new"], 0.40)

    async def test_parking_immediate_track_id_changes_keep_three_vehicle_rows(self):
        # 세 차량이 계속 보이는데 내부 ID만 두 번 바뀌어도 최초 차량 ID를 유지해야 한다.
        boxes = [
            VehicleBoxDetection((120.0, 380.0, 330.0, 520.0), 0.94, 0),
            VehicleBoxDetection((120.0, 110.0, 330.0, 240.0), 0.94, 0),
            VehicleBoxDetection((680.0, 380.0, 860.0, 520.0), 0.94, 0),
        ]

        def tracked(detections, at_sec):
            generation = 2 if at_sec >= 3.0 - 1e-6 else 1 if at_sec >= 1.2 - 1e-6 else 0
            started = (0.0, 1.2, 3.0)[generation]
            return [(generation * 3 + i + 1, d.box, d.score, started) for i, d in enumerate(detections)]

        detector = SimpleNamespace(device="cpu", provider="CPUExecutionProvider", detect_vehicles=lambda *a, **kw: boxes)
        with (
            patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(detector, False)),
            patch.object(wook_parking_analyzer_v2, "open_video", return_value=_mock_capture(48)),
            patch.object(wook_parking_analyzer_v2, "SessionByteTracker", return_value=SimpleNamespace(update=tracked)),
        ):
            res = await self._post(
                "/wook-analysis/v2/parking",
                {"session_id": str(uuid4()), "parking_engine": "geometry", "context": json.dumps(_sample_context())},
            )
        entered = [e["data"] for e in res.events if e["type"] == "vehicle_entered"]
        self.assertEqual([v["analysis_vehicle_id"] for v in entered], ["v-1", "v-2", "v-3"])
        self.assertEqual(len(res.events[-1]["data"]["vehicles"]), 3)

    async def test_parking_relink_keeps_fixed_vehicle_id_and_scales_normalized_layout(self):
        # 1) layout은 1920x1080 기준이지만 실제 영상은 1280x720 해상도 -> 정규화 좌표로 정상 스케일링
        # 2) 차량이 0.6초(track_buffer_sec=0.4s 초과, relink_limit_sec=1.2s 이내) 가려져 내부 ByteTrack ID가 바뀌어도
        #    analysis_vehicle_id와 initial_track_id는 최초 값을 끝까지 유지한다.
        frame_count = 55  # 5.5초 (10fps)
        # 1280x720 기준 seat 301 정규화 [0.10..0.35, 0.60..0.90] => [128..448, 432..648]
        box_in_seat = VehicleBoxDetection((160.0, 460.0, 400.0, 610.0), 0.94, 2)
        dets_by_frame = {
            i: ([] if 12 <= i <= 17 else [box_in_seat])
            for i in range(frame_count)
        }
        fake_veh = SimpleNamespace(
            device="cpu",
            provider="CPUExecutionProvider",
            detect_vehicles=lambda f, conf_threshold=0.10: dets_by_frame[_frame_index(f)],
        )
        context = _sample_context(with_layout=True)
        context["layout"]["reference_width"] = 1920
        context["layout"]["reference_height"] = 1080
        opts = {
            "track_interval_sec": 0.2,
            "parking_check_interval_sec": 0.4,
            "entry_confirm_sec": 0.4,
            "parking_confirm_sec": 1.2,
            "track_buffer_sec": 0.4,   # 0.6초 가림 동안 ByteTrack이 새 track_id 발급 유도
            "lost_grace_sec": 0.4,
            "relink_limit_sec": 1.2,
        }
        session_id = str(uuid4())
        with (
            patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
            patch.object(wook_parking_analyzer_v2, "open_video", return_value=_mock_capture(frame_count, fps=10.0, width=1280, height=720)),
        ):
            res = await self._post(
                "/wook-analysis/v2/parking",
                {
                    "session_id": session_id,
                    "parking_engine": "geometry",
                    "context": json.dumps(context),
                    "options": json.dumps(opts),
                },
            )
        self._assert_v2_envelope(res, session_id, "parking")
        entered = [e["data"] for e in res.events if e["type"] == "vehicle_entered"]
        # 내부 tracker ID가 바뀌었더라도 동일 차량 1대로 유지
        self.assertEqual(len(entered), 1)
        self.assertEqual(entered[0]["initial_track_id"], 1)
        self.assertEqual(entered[0]["analysis_vehicle_id"], "v-1")
        parking_events = [e["data"] for e in res.events if e["type"] == "parking_changed"]
        self.assertEqual(len(parking_events), 1)
        self.assertEqual(parking_events[0]["analysis_vehicle_id"], "v-1")
        self.assertEqual(parking_events[0]["seat_ids"], [301])

    async def test_two_concurrent_parking_sessions_do_not_share_tracker_state(self):
        barrier = Barrier(2, timeout=5.0)
        box = [VehicleBoxDetection((120.0, 380.0, 330.0, 520.0), 0.94, 2)]

        def detect(f, conf_threshold=0.10):
            if _frame_index(f) == 0:
                barrier.wait()
            return box

        fake_veh = SimpleNamespace(device="cpu", provider="CPUExecutionProvider", detect_vehicles=detect)
        context = _sample_context(with_layout=True)
        opts = {"track_interval_sec": 0.2, "parking_check_interval_sec": 0.4, "entry_confirm_sec": 0.4, "parking_confirm_sec": 1.0}
        s1, s2 = str(uuid4()), str(uuid4())
        with (
            patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
            patch.object(wook_parking_analyzer_v2, "open_video", side_effect=[_mock_capture(25, fps=10.0), _mock_capture(25, fps=10.0)]),
        ):
            r1, r2 = await asyncio.gather(
                self._post("/wook-analysis/v2/parking", {"session_id": s1, "parking_engine": "geometry", "context": json.dumps(context), "options": json.dumps(opts)}),
                self._post("/wook-analysis/v2/parking", {"session_id": s2, "parking_engine": "geometry", "context": json.dumps(context), "options": json.dumps(opts)}),
            )
        e1 = [e["data"] for e in r1.events if e["type"] == "vehicle_entered"]
        e2 = [e["data"] for e in r2.events if e["type"] == "vehicle_entered"]
        # 두 세션 모두 독립 ByteTrack 인스턴스를 사용하므로 각자 initial_track_id=1로 시작한다.
        self.assertEqual(e1[0]["initial_track_id"], 1)
        self.assertEqual(e2[0]["initial_track_id"], 1)

    async def test_spring_options_contract_and_first_frame_or_brief_pause_not_parked(self):
        # Spring AnalysisOptions 키(track_interval_sec, ocr_interval_sec, parking_check_interval_sec, stop_confirm_sec) 수용 검증
        # + 첫 프레임이나 stop_confirm_sec 미만의 일시 정지는 PARKED로 확정하지 않음을 검증
        frame_count = 35  # 3.5초 (10fps)
        # 차량이 0.0~1.2s 동안 seat 301에 잠깐 멈췄다가 통로로 이동 -> stop_confirm_sec=2.0 미만이므로 NOT_PARKED 유지
        dets_by_frame = {}
        for i in range(frame_count):
            if i <= 12:
                dets_by_frame[i] = [VehicleBoxDetection((120.0, 380.0, 330.0, 520.0), 0.94, 2)]
            else:
                shift = min(300.0, (i - 12) * 30.0)
                dets_by_frame[i] = [VehicleBoxDetection((120.0 + shift, 380.0, 330.0 + shift, 520.0), 0.94, 2)]

        fake_veh = SimpleNamespace(
            device="cpu",
            provider="CPUExecutionProvider",
            detect_vehicles=lambda f, conf_threshold=0.10: dets_by_frame[_frame_index(f)],
        )
        spring_options = {
            "track_interval_sec": 0.2,
            "ocr_interval_sec": 0.25,
            "parking_check_interval_sec": 0.5,
            "stop_confirm_sec": 2.0,
        }
        session_id = str(uuid4())
        with (
            patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
            patch.object(wook_parking_analyzer_v2, "open_video", return_value=_mock_capture(frame_count, fps=10.0)),
        ):
            res = await self._post(
                "/wook-analysis/v2/parking",
                {
                    "session_id": session_id,
                    "parking_engine": "geometry",
                    "context": json.dumps(_sample_context(with_layout=True)),
                    "options": json.dumps(spring_options),
                },
            )
        self._assert_v2_envelope(res, session_id, "parking")
        complete = res.events[-1]["data"]
        self.assertEqual(complete["options"]["parking_confirm_sec"], 2.0)
        self.assertEqual(complete["options"]["stop_confirm_sec"], 2.0)
        # 일시 정지는 PARKED 확정되지 않아야 함
        self.assertEqual([e for e in res.events if e["type"] == "parking_changed"], [])
        self.assertEqual(len(complete["vehicles"]), 1)
        self.assertEqual(complete["vehicles"][0]["parking_status"], "NOT_PARKED")
        self.assertEqual(complete["vehicles"][0]["seat_ids"], [])

        # PlateOptionsV2도 Spring의 track_interval_sec을 detect_interval_sec으로 수용
        plate_opts = wook_analysis_service_v2.PlateOptionsV2.from_raw(json.dumps(spring_options))
        self.assertEqual(plate_opts.detect_interval_sec, 0.2)
        self.assertEqual(plate_opts.ocr_interval_sec, 0.25)

    async def test_slot_and_geometry_map_real_seat_id_across_different_resolution(self):
        # layout 기준 해상도(1920x1080)와 다른 영상 해상도(1280x720)에서도 geometry/slot 모두 실제 seat_id(301)로 매핑
        frame_count = 35
        veh_box = [VehicleBoxDetection((160.0, 460.0, 400.0, 610.0), 0.94, 2)]
        fake_veh = SimpleNamespace(
            device="cpu",
            provider="CPUExecutionProvider",
            detect_vehicles=lambda f, conf_threshold=0.10: veh_box,
        )
        # 1280x720 좌표의 occupied 슬롯 (seat 301 정규화 [0.10..0.35, 0.60..0.90] => [128..448, 432..648])
        occ_slot = hoonseok_service.Detection(
            "slot",
            "occupied",
            0.93,
            np.array([128, 432, 448, 648], dtype=np.float32),
            np.array([[128, 432], [448, 432], [448, 648], [128, 648]], dtype=np.float32),
        )
        fake_slot_model = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
        context = _sample_context(with_layout=True)
        context["layout"]["zone_id"] = 3
        context["layout"]["reference_width"] = 1920
        context["layout"]["reference_height"] = 1080
        opts = {"track_interval_sec": 0.2, "parking_check_interval_sec": 0.4, "entry_confirm_sec": 0.4, "stop_confirm_sec": 1.2}

        for engine in ("geometry", "slot"):
            session_id = str(uuid4())
            with (
                patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
                patch.object(wook_parking_analyzer_v2, "get_slot_model", return_value=(fake_slot_model, False)),
                patch.object(hoonseok_service, "detect", return_value=(1, [occ_slot])),
                patch.object(
                    wook_parking_analyzer_v2,
                    "open_video",
                    return_value=_mock_capture(frame_count, fps=10.0, width=1280, height=720),
                ),
            ):
                res = await self._post(
                    "/wook-analysis/v2/parking",
                    {
                        "session_id": session_id,
                        "parking_engine": engine,
                        "context": json.dumps(context),
                        "options": json.dumps(opts),
                    },
                )
            self._assert_v2_envelope(res, session_id, "parking")
            changes = [e["data"] for e in res.events if e["type"] == "parking_changed"]
            self.assertEqual(len(changes), 1, msg=engine)
            self.assertEqual(changes[0]["parking_status"], "PARKED")
            self.assertEqual(changes[0]["seat_ids"], [301])
            self.assertEqual(changes[0]["seat_nos"], ["A-01"])
            final_v = res.events[-1]["data"]["vehicles"][0]
            self.assertEqual(final_v["seat_ids"], changes[-1]["seat_ids"])
            self.assertEqual(final_v["seat_nos"], changes[-1]["seat_nos"])

    async def test_rejects_invalid_context_variants_with_structured_error(self):
        fake_veh = SimpleNamespace(device="cpu", provider="CPUExecutionProvider", detect_vehicles=lambda f, **kw: [])
        # 1) context 누락 -> INVALID_CONTEXT
        res_missing = await self._post("/wook-analysis/v2/parking", {"session_id": str(uuid4()), "parking_engine": "geometry"})
        self.assertEqual(res_missing.events[-1]["type"], "error")
        self.assertEqual(res_missing.events[-1]["data"]["code"], "INVALID_CONTEXT")

        # 2) layout.zone_id 불일치 -> SEAT_MISMATCH
        ctx_zone = _sample_context(with_layout=True)
        ctx_zone["layout"]["zone_id"] = 999

        # 3) layout.seats[].seat_no 불일치 -> SEAT_MISMATCH
        ctx_seat_no = _sample_context(with_layout=True)
        ctx_seat_no["layout"]["seats"][0]["seat_no"] = "P01"

        # 4) 정규화 범위 [0, 1] 벗어난 픽셀 좌표 -> INVALID_LAYOUT
        ctx_pixel = _sample_context(with_layout=True)
        ctx_pixel["layout"]["seats"][0]["polygon"] = [[100, 200], [300, 200], [300, 400], [100, 400]]

        for ctx, expected_code in (
            (ctx_zone, "SEAT_MISMATCH"),
            (ctx_seat_no, "SEAT_MISMATCH"),
            (ctx_pixel, "INVALID_LAYOUT"),
        ):
            session_id = str(uuid4())
            with (
                patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
                patch.object(wook_parking_analyzer_v2, "open_video", return_value=_mock_capture(5, fps=10.0)),
            ):
                res = await self._post(
                    "/wook-analysis/v2/parking",
                    {"session_id": session_id, "parking_engine": "geometry", "context": json.dumps(ctx)},
                )
            self._assert_v2_envelope(res, session_id, "parking")
            self.assertEqual(res.events[-1]["type"], "error")
            self.assertEqual(res.events[-1]["data"]["code"], expected_code)
            self.assertTrue(res.events[-1]["data"]["fatal"])
            self.assertFalse(any(e["type"] == "source_complete" for e in res.events))

    async def test_worker_thread_offload_keeps_event_loop_responsive_and_parking_disconnect_cleans_up(self):
        # 1) 작업 스레드가 블로킹 추론 중이어도 asyncio 이벤트루프가 다른 요청을 즉시 처리하는지 Event로 검증
        in_worker = Event()
        release_worker = Event()
        worker_threads: list[int] = []
        loop_thread = get_ident()

        @self.app.get("/_ping_v2_test")
        async def _ping():
            return {"ok": True}

        def blocking_detect(f, conf_threshold=0.10):
            if _frame_index(f) == 0:
                worker_threads.append(get_ident())
                in_worker.set()
                release_worker.wait(timeout=5.0)
            return [VehicleBoxDetection((120.0, 380.0, 330.0, 520.0), 0.94, 2)]

        fake_veh = SimpleNamespace(device="cpu", provider="CPUExecutionProvider", detect_vehicles=blocking_detect)
        session_id = str(uuid4())
        context = _sample_context(with_layout=True)

        async def call_ping():
            incoming = asyncio.Queue()
            incoming.put_nowait({"type": "http.request", "body": b"", "more_body": False})
            got = []

            async def send(msg):
                if msg.get("body"):
                    got.append(msg["body"])

            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.4"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/_ping_v2_test",
                "query_string": b"",
                "headers": [],
            }
            await self.app(scope, incoming.get, send)
            return json.loads(b"".join(got))

        with (
            patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
            patch.object(wook_parking_analyzer_v2, "open_video", return_value=_mock_capture(10, fps=10.0)),
        ):
            parking_task = asyncio.create_task(
                self._post(
                    "/wook-analysis/v2/parking",
                    {
                        "session_id": session_id,
                        "parking_engine": "geometry",
                        "context": json.dumps(context),
                        "options": json.dumps({"track_interval_sec": 0.2, "entry_confirm_sec": 0.4}),
                    },
                )
            )
            # 작업 스레드 진입 대기 (이벤트루프를 양보하며 대기)
            for _ in range(200):
                if in_worker.is_set():
                    break
                await asyncio.sleep(0.01)
            self.assertTrue(in_worker.is_set())
            # 작업 스레드가 블로킹 중일 때 이벤트루프가 /_ping_v2_test를 즉시 응답해야 함
            ping_resp = await asyncio.wait_for(call_ping(), timeout=2.0)
            self.assertEqual(ping_resp, {"ok": True})
            self.assertNotEqual(worker_threads[0], loop_thread)
            release_worker.set()
            res = await parking_task
        self.assertEqual(res.events[-1]["type"], "source_complete")

        # 2) 주차 스트림 도중 Spring 연결 종료 시 즉시 중단하고 VideoCapture와 임시 파일을 정리
        frame_count = 100
        capture = _mock_capture(frame_count, fps=10.0)
        staged = []

        def fake_open(path):
            staged.append(path)
            return capture

        fast_veh = SimpleNamespace(
            device="cpu",
            provider="CPUExecutionProvider",
            detect_vehicles=lambda f, conf_threshold=0.10: [VehicleBoxDetection((120.0, 380.0, 330.0, 520.0), 0.94, 2)],
        )
        with (
            patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fast_veh, False)),
            patch.object(wook_parking_analyzer_v2, "open_video", side_effect=fake_open),
        ):
            res_disc = await self._post(
                "/wook-analysis/v2/parking",
                {
                    "session_id": str(uuid4()),
                    "parking_engine": "geometry",
                    "context": json.dumps(context),
                    "options": json.dumps({"track_interval_sec": 0.2, "entry_confirm_sec": 0.4}),
                },
                on_event=lambda e: e["type"] == "vehicle_entered",
            )
        self.assertTrue(any(e["type"] == "vehicle_entered" for e in res_disc.events))
        self.assertFalse(any(e["type"] == "source_complete" for e in res_disc.events))
        self.assertLess(capture.read.call_count, frame_count)
        capture.release.assert_called_once()
        self.assertFalse(staged[0].exists())

    async def test_stream_adapter_deduplicates_same_entry_order_preserves_distinct_failures_and_recoverable_errors(self):
        # 어댑터 계층 검증 (보호된 모델 파일 수정 없이):
        # - 동일 entry_order의 중복 OCR 실패/재발행은 1회만 전달
        # - 서로 다른 entry_order의 OCR 실패(2, 3)는 각각 보존 (plate=null 합치지 않음)
        # - 같은 번호판 문자열을 가진 서로 다른 entry_order(1, 4)도 합치지 않음
        # - 복구 가능한 오류(fatal=False)는 다음 결과와 source_complete를 막지 않음
        # - source_complete는 1회만 발행되며 중복 호출은 무시됨
        session_id = str(uuid4())

        def fake_plate_worker(sid, file_stream, filename, raw_options, emitter):
            emitter.emit("plate_result", {"entry_order": 1, "plate": "12가3456", "ocr_status": "OK"}, video_time_sec=0.5)
            emitter.emit("plate_result", {"entry_order": 1, "plate": "12가3456", "ocr_status": "OK"}, video_time_sec=0.6)
            emitter.emit("plate_result", {"entry_order": 2, "plate": "?", "ocr_status": "NEEDS_CHECK"}, video_time_sec=1.0)
            # 같은 탐지(entry_order=2)의 프레임별 중복 실패 시도는 차단되어야 함
            emitter.emit("plate_result", {"entry_order": 2, "plate": None, "ocr_status": "OCR_ERROR"}, video_time_sec=1.1)
            # 복구 가능한 개별 오류(fatal=False)는 다음 결과를 막지 않아야 함
            emitter.emit(
                "error",
                {"stage": "ocr", "code": "FRAME_WARN", "message": "단일 프레임 경고", "fatal": False},
                video_time_sec=1.2,
            )
            # 서로 다른 실패 차량(entry_order=3)은 별개 슬롯으로 유지
            emitter.emit("plate_result", {"entry_order": 3, "plate": None, "ocr_status": "OCR_ERROR"}, video_time_sec=2.0)
            # 번호판 문자열이 같더라도 서로 다른 entry_order(4)는 합치지 않고 유지
            emitter.emit("plate_result", {"entry_order": 4, "plate": "12가3456", "ocr_status": "OK"}, video_time_sec=3.0)
            emitter.emit("source_complete", {"session_id": sid, "source": "plate", "total_vehicles": 4}, video_time_sec=3.5)
            # 중복 source_complete와 이후 이벤트는 무시
            emitter.emit("plate_result", {"entry_order": 5, "plate": None, "ocr_status": "OCR_ERROR"}, video_time_sec=3.6)
            emitter.emit("source_complete", {"session_id": sid, "source": "plate", "total_vehicles": 5}, video_time_sec=3.7)

        with patch.object(wook_analysis_service_v2, "analyze_plate_video_v2", side_effect=fake_plate_worker):
            res = await self._post("/wook-analysis/v2/plate", {"session_id": session_id})

        self._assert_v2_envelope(res, session_id, "plate")
        plate_results = [e["data"] for e in res.events if e["type"] == "plate_result"]
        self.assertEqual(
            [(p["entry_order"], p["plate"], p["ocr_status"]) for p in plate_results],
            [
                (1, "12가3456", "OK"),
                (2, None, "OCR_ERROR"),
                (3, None, "OCR_ERROR"),
                (4, "12가3456", "OK"),
            ],
        )
        non_fatal_errors = [e["data"] for e in res.events if e["type"] == "error"]
        self.assertEqual(len(non_fatal_errors), 1)
        self.assertFalse(non_fatal_errors[0]["fatal"])
        completes = [e for e in res.events if e["type"] == "source_complete"]
        self.assertEqual(len(completes), 1)

        # 치명 오류(fatal=True) 이후에는 정상 source_complete가 절대 발행되지 않아야 함
        def fatal_then_complete_worker(sid, file_stream, filename, raw_options, emitter):
            emitter.emit("plate_result", {"entry_order": 1, "plate": "12가3456", "ocr_status": "OK"}, video_time_sec=0.5)
            emitter.emit(
                "error",
                {"stage": "decode", "code": "CORRUPT_STREAM", "message": "치명적 디코드 오류", "fatal": True},
                video_time_sec=0.9,
            )
            emitter.emit("source_complete", {"session_id": sid, "source": "plate"}, video_time_sec=1.0)

        fatal_sid = str(uuid4())
        with patch.object(wook_analysis_service_v2, "analyze_plate_video_v2", side_effect=fatal_then_complete_worker):
            res_fatal = await self._post("/wook-analysis/v2/plate", {"session_id": fatal_sid})
        self._assert_v2_envelope(res_fatal, fatal_sid, "plate")
        self.assertEqual([e["type"] for e in res_fatal.events], ["plate_result", "error"])
        self.assertTrue(res_fatal.events[-1]["data"]["fatal"])

    async def test_parking_adapter_enforces_single_entry_monotonic_version_and_preserves_seats(self):
        session_id = str(uuid4())

        def fake_parking_worker(sid, file_stream, filename, engine, raw_ctx, raw_opts, emitter):
            emitter.emit(
                "vehicle_entered",
                {"entry_order": 1, "analysis_vehicle_id": "v-1", "initial_track_id": 1},
                video_time_sec=0.5,
            )
            # 동일 차량 중복 vehicle_entered 차단
            emitter.emit(
                "vehicle_entered",
                {"entry_order": 1, "analysis_vehicle_id": "v-1", "initial_track_id": 1},
                video_time_sec=1.0,
            )
            emitter.emit(
                "parking_changed",
                {
                    "analysis_vehicle_id": "v-1",
                    "version": 1,
                    "parking_status": "WRONG_PARKING",
                    "seat_ids": [311, 302],
                    "seat_nos": ["A-11", "A-02"],
                },
                video_time_sec=2.5,
            )
            # 중복/역행 version 무시
            emitter.emit(
                "parking_changed",
                {
                    "analysis_vehicle_id": "v-1",
                    "version": 1,
                    "parking_status": "PARKED",
                    "seat_ids": [301],
                    "seat_nos": ["A-01"],
                },
                video_time_sec=2.7,
            )
            emitter.emit(
                "parking_changed",
                {
                    "analysis_vehicle_id": "v-1",
                    "version": 2,
                    "parking_status": "PARKED",
                    "seat_ids": [302],
                    "seat_nos": ["A-02"],
                },
                video_time_sec=4.0,
            )
            emitter.emit("source_complete", {"session_id": sid, "source": "parking"}, video_time_sec=4.5)

        with patch.object(wook_parking_analyzer_v2, "analyze_parking_video_v2", side_effect=fake_parking_worker):
            res = await self._post(
                "/wook-analysis/v2/parking",
                {
                    "session_id": session_id,
                    "parking_engine": "geometry",
                    "context": json.dumps(_sample_context(with_layout=True)),
                },
            )
        self._assert_v2_envelope(res, session_id, "parking")
        entered = [e["data"] for e in res.events if e["type"] == "vehicle_entered"]
        changes = [e["data"] for e in res.events if e["type"] == "parking_changed"]
        self.assertEqual(len(entered), 1)
        self.assertEqual([c["version"] for c in changes], [1, 2])
        # 실제 seat_ids/seat_nos 순서를 임의 변경하지 않고 그대로 전달
        self.assertEqual(changes[0]["seat_ids"], [311, 302])
        self.assertEqual(changes[0]["seat_nos"], ["A-11", "A-02"])
        self.assertEqual(changes[1]["seat_ids"], [302])
        self.assertEqual(changes[1]["seat_nos"], ["A-02"])

    async def test_one_source_failure_does_not_cancel_other_independent_source(self):
        # 같은 session_id로 동시 실행 중 plate가 치명 오류로 실패해도 parking은 영향 없이 정상 완료되어야 한다.
        session_id = str(uuid4())
        plate_failed = Event()

        def failing_plate(sid, file_stream, filename, raw_options, emitter):
            plate_failed.set()
            raise wook_analysis_service_v2.V2AnalysisError(
                stage="decode", code="INVALID_VIDEO", message="번호판 영상 손상", fatal=True
            )

        def healthy_parking(sid, file_stream, filename, engine, raw_ctx, raw_opts, emitter):
            plate_failed.wait(timeout=5.0)
            emitter.emit(
                "vehicle_entered",
                {"entry_order": 1, "analysis_vehicle_id": "v-1", "initial_track_id": 1},
                video_time_sec=0.5,
            )
            emitter.emit(
                "parking_changed",
                {
                    "analysis_vehicle_id": "v-1",
                    "version": 1,
                    "parking_status": "PARKED",
                    "seat_ids": [301],
                    "seat_nos": ["A-01"],
                },
                video_time_sec=2.5,
            )
            emitter.emit("source_complete", {"session_id": sid, "source": "parking"}, video_time_sec=3.0)

        with (
            patch.object(wook_analysis_service_v2, "analyze_plate_video_v2", side_effect=failing_plate),
            patch.object(wook_parking_analyzer_v2, "analyze_parking_video_v2", side_effect=healthy_parking),
        ):
            plate_res, park_res = await asyncio.gather(
                self._post("/wook-analysis/v2/plate", {"session_id": session_id}),
                self._post(
                    "/wook-analysis/v2/parking",
                    {
                        "session_id": session_id,
                        "parking_engine": "geometry",
                        "context": json.dumps(_sample_context(with_layout=True)),
                    },
                ),
            )

        self._assert_v2_envelope(plate_res, session_id, "plate")
        self.assertEqual(plate_res.events[-1]["type"], "error")
        self.assertTrue(plate_res.events[-1]["data"]["fatal"])
        self.assertFalse(any(e["type"] == "source_complete" for e in plate_res.events))

        self._assert_v2_envelope(park_res, session_id, "parking")
        self.assertEqual([e["type"] for e in park_res.events], ["vehicle_entered", "parking_changed", "source_complete"])

    async def test_disconnect_stops_subsequent_events_and_next_session_starts_cleanly(self):
        # 1) 첫 번째 세션 연결 종료 -> 추가 이벤트/source_complete 미발행 + 자원 정리
        # 2) 두 번째 세션 시작 -> 이전 중지 플래그·결과를 물려받지 않고 seq=1부터 정상 완료
        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: [([200.0, 300.0, 320.0, 340.0], 0.95)]
        plate_model.read_plate = lambda f, b: ("12가3456", True)

        cap1 = _mock_capture(80, fps=10.0)
        cap2 = _mock_capture(25, fps=10.0)
        staged_paths = []
        captures = iter([cap1, cap2])

        def fake_open(path):
            staged_paths.append(path)
            return next(captures)

        opts = json.dumps({"enable_entrance_vehicle_check": False, "detect_interval_sec": 0.1, "ocr_interval_sec": 0.1})
        with (
            patch.object(wook_analysis_service_v2, "get_plate_model", return_value=(plate_model, False)),
            patch.object(wook_analysis_service_v2, "get_vehicle_detector", return_value=(None, False)),
            patch.object(wook_analysis_service_v2, "open_video", side_effect=fake_open),
        ):
            s1 = str(uuid4())
            res1 = await self._post(
                "/wook-analysis/v2/plate",
                {"session_id": s1, "options": opts},
                on_event=lambda e: e["type"] == "plate_result",
            )
            self.assertFalse(any(e["type"] == "source_complete" for e in res1.events))
            self.assertLess(cap1.read.call_count, 80)
            cap1.release.assert_called_once()
            self.assertFalse(staged_paths[0].exists())

            s2 = str(uuid4())
            res2 = await self._post("/wook-analysis/v2/plate", {"session_id": s2, "options": opts})

        self._assert_v2_envelope(res2, s2, "plate")
        self.assertEqual(res2.events[-1]["type"], "source_complete")
        plates2 = [e["data"] for e in res2.events if e["type"] == "plate_result"]
        self.assertEqual([(p["entry_order"], p["plate"], p["ocr_status"]) for p in plates2], [(1, "12가3456", "OK")])
        cap2.release.assert_called_once()
        self.assertFalse(staged_paths[1].exists())

    def test_car_seg_adapter_parses_single_class_1280_output_and_keeps_plate_detector_untouched(self):
        # car_seg.onnx 출력 형식 [1, 37, 33600](4 box + 1 class(0='car') + 32 mask) 해석 검증
        raw_out = np.zeros((1, 37, 33600), dtype=np.float32)
        # 1280x1280 letterbox 좌표 (원본 1280x720 => scale=1.0, left=0, top=280)
        # 차량 1: 원본 (100, 100, 300, 220) -> letterbox 중심 (200, 440), w=200, h=120, score=0.85
        raw_out[0, 0:5, 0] = [200.0, 440.0, 200.0, 120.0, 0.85]
        # 차량 2: 원본 (500, 200, 700, 320) -> letterbox 중심 (600, 540), w=200, h=120, score=0.18 (ByteTrack low tier)
        raw_out[0, 0:5, 1] = [600.0, 540.0, 200.0, 120.0, 0.18]
        proto_out = np.zeros((1, 32, 320, 320), dtype=np.float32)

        fake_session = Mock()
        fake_session.run.return_value = [raw_out, proto_out]
        fake_session.get_providers.return_value = ["CPUExecutionProvider"]
        fake_model = hoonseok_service.Model(
            session=fake_session,
            input_name="images",
            size=1280,
            names={0: "car"},
            processed=False,
        )

        adapter = wook_parking_analyzer_v2.CarSegVehicleDetector(fake_model)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        orig_car_conf = hoonseok_service.CAR_CONF

        # conf_threshold=0.10 전달 시 high(0.85) + low(0.18) 모두 class_id=0으로 반환
        dets_low = adapter.detect_vehicles(frame, conf_threshold=0.10)
        self.assertEqual(len(dets_low), 2)
        self.assertEqual([d.class_id for d in dets_low], [0, 0])
        self.assertAlmostEqual(dets_low[0].score, 0.85, places=4)
        self.assertAlmostEqual(dets_low[0].box[0], 100.0, delta=2.0)
        self.assertAlmostEqual(dets_low[0].box[1], 100.0, delta=2.0)
        self.assertAlmostEqual(dets_low[1].score, 0.18, places=4)

        # 기본 호출(conf_threshold=None)은 기존 hoonseok_service.CAR_CONF(0.30)를 유지하고 전역 상수를 바꾸지 않음
        dets_default = adapter.detect_vehicles(frame)
        self.assertEqual(len(dets_default), 1)
        self.assertAlmostEqual(dets_default[0].score, 0.85, places=4)
        self.assertEqual(hoonseok_service.CAR_CONF, orig_car_conf)

        # 공용/번호판 차량 탐지 경로(yolo26l-seg.onnx)는 변경되지 않았음을 확인
        self.assertEqual(wook_analysis_service_v2.VEHICLE_MODEL_PATH.name, "yolo26l-seg.onnx")
        self.assertEqual(wook_analysis_service_v2.VEHICLE_CLASS_IDS, frozenset([2, 3, 5, 7]))

    async def test_car_seg_load_failure_emits_model_unavailable_without_fallback(self):
        session_id = str(uuid4())
        with (
            patch.object(wook_parking_analyzer_v2, "_parking_car_seg_cache", None),
            patch.object(hoonseok_service, "load_model", side_effect=FileNotFoundError("car_seg.onnx 없음")),
            patch.object(
                wook_analysis_service_v2,
                "get_vehicle_detector",
                side_effect=AssertionError("yolo26l-seg로 대체하면 안 됨"),
            ),
        ):
            res = await self._post(
                "/wook-analysis/v2/parking",
                {
                    "session_id": session_id,
                    "parking_engine": "geometry",
                    "context": json.dumps(_sample_context(with_layout=True)),
                },
            )
        self._assert_v2_envelope(res, session_id, "parking")
        self.assertEqual(res.events[-1]["type"], "error")
        self.assertEqual(res.events[-1]["data"]["stage"], "model_load")
        self.assertEqual(res.events[-1]["data"]["code"], "MODEL_UNAVAILABLE")
        self.assertTrue(res.events[-1]["data"]["fatal"])
        self.assertFalse(any(e["type"] == "source_complete" for e in res.events))

    def test_parking_car_seg_cache_is_thread_safe(self):
        from concurrent.futures import ThreadPoolExecutor

        fake_session = Mock()
        fake_session.get_providers.return_value = ["CPUExecutionProvider"]
        fake_model = hoonseok_service.Model(fake_session, "images", 1280, {0: "car"}, False)
        load_calls = 0

        def slow_load(key):
            nonlocal load_calls
            self.assertEqual(key, "car_seg")
            load_calls += 1
            return fake_model

        with (
            patch.object(wook_parking_analyzer_v2, "_parking_car_seg_cache", None),
            patch.object(hoonseok_service, "load_model", side_effect=slow_load),
        ):
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda _: wook_parking_analyzer_v2.get_parking_vehicle_detector(), range(4)))

        self.assertEqual(load_calls, 1)
        detectors = {id(det) for det, _ in results}
        self.assertEqual(len(detectors), 1)
        self.assertEqual(sum(1 for _, cold in results if cold), 1)

    async def test_v2_parking_retention_time_default_applied_and_concurrently_isolated(self):
        # 10fps, 85프레임: 정차 차량이 t=1.2..2.8s(1.8초) 또는 t=1.2..3.6s(2.6초) 가림 후 동일 위치 재등장.
        # - 기본 1.2초: 1.8초 가림 시 분리(2대)
        # - 2.4초: 1.8초 가림 유지(1대), 2.6초 가림 분리(2대)
        # - 3.0초: 2.6초 가림 유지(1대)
        box_in_seat = VehicleBoxDetection((120.0, 380.0, 330.0, 520.0), 0.94, 0)
        context = _sample_context(with_layout=True)

        async def run_v2(gap_start: int, gap_end: int, retention: float | None):
            frame_count = 85
            dets = {i: ([] if gap_start <= i <= gap_end else [box_in_seat]) for i in range(frame_count)}
            fake_veh = SimpleNamespace(
                device="cpu",
                provider="CPUExecutionProvider",
                detect_vehicles=lambda f, conf_threshold=0.10: dets[_frame_index(f)],
            )
            tracker_buffers: list[float] = []
            orig_tracker = wook_parking_analyzer_v2.SessionByteTracker

            def spy_tracker(*args, **kwargs):
                tracker_buffers.append(kwargs["track_buffer_sec"])
                return orig_tracker(*args, **kwargs)

            opts_dict: dict = {
                "track_interval_sec": 0.2,
                "parking_check_interval_sec": 0.4,
                "entry_confirm_sec": 0.4,
                "parking_confirm_sec": 1.2,
            }
            if retention is not None:
                opts_dict["relink_limit_sec"] = retention
                opts_dict["track_buffer_sec"] = retention

            sid = str(uuid4())
            with (
                patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
                patch.object(wook_parking_analyzer_v2, "open_video", return_value=_mock_capture(frame_count, fps=10.0)),
                patch.object(wook_parking_analyzer_v2, "SessionByteTracker", side_effect=spy_tracker),
            ):
                res = await self._post(
                    "/wook-analysis/v2/parking",
                    {
                        "session_id": sid,
                        "parking_engine": "geometry",
                        "context": json.dumps(context),
                        "options": json.dumps(opts_dict),
                    },
                )
            self._assert_v2_envelope(res, sid, "parking")
            return res, tracker_buffers

        res_default, buf_default = await run_v2(12, 28, None)
        res_24, buf_24 = await run_v2(12, 28, 2.4)
        self.assertEqual(buf_default, [1.2])
        self.assertEqual(buf_24, [2.4])
        # 초기 metrics와 source_complete 모두에 세션별 유효 옵션이 포함되어야 한다.
        first_metrics = next(e["data"] for e in res_default.events if e["type"] == "metrics")
        self.assertEqual(first_metrics["options"]["relink_limit_sec"], 1.2)
        self.assertEqual(first_metrics["options"]["track_buffer_sec"], 1.2)
        self.assertEqual(res_default.events[-1]["data"]["options"]["relink_limit_sec"], 1.2)
        self.assertEqual(res_24.events[-1]["data"]["options"]["relink_limit_sec"], 2.4)
        self.assertEqual(len(res_default.events[-1]["data"]["vehicles"]), 2)
        self.assertEqual(len(res_24.events[-1]["data"]["vehicles"]), 1)

        res_24_long, _ = await run_v2(12, 38, 2.4)
        res_30_long, buf_30 = await run_v2(12, 38, 3.0)
        self.assertEqual(buf_30, [3.0])
        self.assertEqual(len(res_24_long.events[-1]["data"]["vehicles"]), 2)
        self.assertEqual(len(res_30_long.events[-1]["data"]["vehicles"]), 1)

        # 서로 다른 동시 요청(1.2초 vs 3.0초)의 옵션 격리 검증
        barrier = Barrier(2, timeout=5.0)
        dets_gap = {i: ([] if 12 <= i <= 28 else [box_in_seat]) for i in range(75)}

        def make_sync_veh():
            def detect(f, conf_threshold=0.10):
                if _frame_index(f) == 0:
                    barrier.wait()
                return dets_gap[_frame_index(f)]

            return SimpleNamespace(device="cpu", provider="CPUExecutionProvider", detect_vehicles=detect)

        s1, s2 = str(uuid4()), str(uuid4())
        with (
            patch.object(
                wook_parking_analyzer_v2,
                "get_parking_vehicle_detector",
                side_effect=[(make_sync_veh(), False), (make_sync_veh(), False)],
            ),
            patch.object(
                wook_parking_analyzer_v2,
                "open_video",
                side_effect=[_mock_capture(75, fps=10.0), _mock_capture(75, fps=10.0)],
            ),
        ):
            r1, r2 = await asyncio.gather(
                self._post(
                    "/wook-analysis/v2/parking",
                    {
                        "session_id": s1,
                        "parking_engine": "geometry",
                        "context": json.dumps(context),
                        "options": json.dumps({"track_interval_sec": 0.2, "entry_confirm_sec": 0.4, "relink_limit_sec": 1.2, "track_buffer_sec": 1.2}),
                    },
                ),
                self._post(
                    "/wook-analysis/v2/parking",
                    {
                        "session_id": s2,
                        "parking_engine": "geometry",
                        "context": json.dumps(context),
                        "options": json.dumps({"track_interval_sec": 0.2, "entry_confirm_sec": 0.4, "relink_limit_sec": 3.0, "track_buffer_sec": 3.0}),
                    },
                ),
            )
        self.assertEqual(len(r1.events[-1]["data"]["vehicles"]), 2)
        self.assertEqual(len(r2.events[-1]["data"]["vehicles"]), 1)

        # 잘못된 유지 시간 옵션은 명확한 INVALID_OPTIONS 오류 반환
        for bad in ({"relink_limit_sec": 0.0}, {"track_buffer_sec": 9.0}, {"relink_limit_sec": True}):
            res_bad = await self._post(
                "/wook-analysis/v2/parking",
                {
                    "session_id": str(uuid4()),
                    "parking_engine": "geometry",
                    "context": json.dumps(context),
                    "options": json.dumps(bad),
                },
            )
            self.assertEqual(res_bad.events[-1]["type"], "error")
            self.assertEqual(res_bad.events[-1]["data"]["code"], "INVALID_OPTIONS")

    async def test_v2_parking_long_retention_separates_consecutive_moving_vehicles(self):
        # 빠르게 주행하던 차량 A가 사라진 자리에 1.4초 뒤 차량 B가 반대로 진입해도 3.0초 유지 시간으로 합치지 않는다.
        frame_count = 70
        dets: dict[int, list[VehicleBoxDetection]] = {}
        for i in range(frame_count):
            t = i / 10.0
            if i <= 14:
                x = 120.0 + t * 90.0
                dets[i] = [VehicleBoxDetection((x, 380.0, x + 180.0, 500.0), 0.94, 0)]
            elif i >= 28:
                dt_b = t - 2.8
                x = max(120.0, 246.0 - dt_b * 70.0) if dt_b < 1.2 else 162.0
                dets[i] = [VehicleBoxDetection((x, 380.0, x + 180.0, 500.0), 0.94, 0)]
            else:
                dets[i] = []

        fake_veh = SimpleNamespace(
            device="cpu",
            provider="CPUExecutionProvider",
            detect_vehicles=lambda f, conf_threshold=0.10: dets[_frame_index(f)],
        )
        sid = str(uuid4())
        with (
            patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
            patch.object(wook_parking_analyzer_v2, "open_video", return_value=_mock_capture(frame_count, fps=10.0)),
        ):
            res = await self._post(
                "/wook-analysis/v2/parking",
                {
                    "session_id": sid,
                    "parking_engine": "geometry",
                    "context": json.dumps(_sample_context(with_layout=True)),
                    "options": json.dumps(
                        {
                            "track_interval_sec": 0.2,
                            "entry_confirm_sec": 0.4,
                            "parking_confirm_sec": 2.0,
                            "relink_limit_sec": 3.0,
                            "track_buffer_sec": 3.0,
                        }
                    ),
                },
            )
        self._assert_v2_envelope(res, sid, "parking")
        vehicles = res.events[-1]["data"]["vehicles"]
        self.assertEqual(len(vehicles), 2)
        self.assertEqual([v["entry_order"] for v in vehicles], [1, 2])
        # 유지 시간 3.0초가 정차 판정 시간(parking_confirm_sec=2.0)을 바꾸지 않음을 확인
        self.assertEqual(res.events[-1]["data"]["options"]["parking_confirm_sec"], 2.0)

    async def test_plate_frame_options_defaults_validation_and_priority_over_legacy_intervals(self):
        # 1) 기본값 검증 (미입력 시 frame 모드, step=2, lost=15, max_ocr_runs=12)
        default_opts = wook_analysis_service_v2.PlateOptionsV2.from_raw(None)
        self.assertEqual(default_opts.scheduling_mode, "frame")
        self.assertEqual(default_opts.plate_frame_step, 2)
        self.assertEqual(default_opts.plate_lost_frames, 15)
        self.assertEqual(default_opts.max_ocr_runs, 12)

        # 2) 범위 밖/잘못된 형식은 명확한 INVALID_OPTIONS 오류
        for bad_opts in (
            {"plate_frame_step": 0},
            {"plate_frame_step": 31},
            {"plate_frame_step": 2.5},
            {"plate_frame_step": True},
            {"plate_frame_step": "2"},
            {"plate_lost_frames": 0},
            {"plate_lost_frames": 121},
            {"plate_lost_frames": False},
            {"max_ocr_runs": 0},
            {"max_ocr_runs": 61},
            {"max_ocr_runs": 1.5},
        ):
            sid = str(uuid4())
            res_bad = await self._post(
                "/wook-analysis/v2/plate",
                {"session_id": sid, "options": json.dumps(bad_opts)},
            )
            self._assert_v2_envelope(res_bad, sid, "plate")
            self.assertEqual(res_bad.events[-1]["type"], "error")
            self.assertEqual(res_bad.events[-1]["data"]["code"], "INVALID_OPTIONS")
            self.assertFalse(any(e["type"] == "source_complete" for e in res_bad.events))

        # 3) frame_step별 실제 처리 프레임 번호 + 기존 시간 간격 옵션과 중복 스킵 금지 확인
        for step, expected_frames in (
            (1, list(range(0, 12, 1))),
            (2, list(range(0, 12, 2))),
            (3, list(range(0, 12, 3))),
        ):
            seen_frames: list[int] = []
            plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
            plate_model.device = "cpu"

            def find_plates(frame, bucket=seen_frames):
                bucket.append(_frame_index(frame))
                return [([200.0, 300.0, 300.0, 340.0], 0.95)]

            plate_model.find_plates = find_plates
            plate_model.read_plate = lambda f, b: ("12가3456", True)

            sid = str(uuid4())
            # 의도적으로 큰 detect_interval_sec/ocr_interval_sec(0.5s)를 함께 보내도 frame_step이 우선해야 함
            opts = {
                "plate_frame_step": step,
                "plate_lost_frames": 15,
                "max_ocr_runs": 12,
                "detect_interval_sec": 0.5,
                "ocr_interval_sec": 0.5,
                "enable_entrance_vehicle_check": False,
            }
            with (
                patch.object(wook_analysis_service_v2, "get_plate_model", return_value=(plate_model, False)),
                patch.object(wook_analysis_service_v2, "get_vehicle_detector", return_value=(None, False)),
                patch.object(wook_analysis_service_v2, "open_video", return_value=_mock_capture(12, fps=10.0)),
            ):
                res = await self._post(
                    "/wook-analysis/v2/plate",
                    {"session_id": sid, "options": json.dumps(opts)},
                )
            self._assert_v2_envelope(res, sid, "plate")
            self.assertEqual(seen_frames, expected_frames, msg=f"step={step}")
            self.assertEqual(res.events[-1]["data"]["options"]["scheduling_mode"], "frame")
            self.assertEqual(res.events[-1]["data"]["options"]["plate_frame_step"], step)

    async def test_plate_lost_frames_original_frame_basis_and_per_vehicle_max_ocr_runs(self):
        # plate_frame_step=3, plate_lost_frames=15, max_ocr_runs=4:
        # - Car 1 (frames 0..33): 번호판 박스는 계속 보이나 OCR 실패 -> 정확히 4회만 OCR 시도 후 OCR_ERROR 확정,
        #   이후 박스가 계속 보여도 추가 OCR·중복 차량 생성 없음.
        # - frames 34..50 (17프레임 공백 >= 15): Car 1 유실 종료 (close_reason="lost_frames").
        # - Car 2 (frames 51..57, 처리 프레임 51, 54, 57): 1표만 얻고(미확정) 사라짐.
        #   마지막 관측 프레임 57 -> frame 69(차이 12 < 15)에는 아직 미종료, frame 72(차이 15 >= 15)에 정확히 종료!
        # - Car 3 (frames 75..93): Car 1/2와 독립된 max_ocr_runs=4 예산을 새로 받아 정상 확정.
        frame_count = 96
        plate_dets: dict[int, list] = {}
        for i in range(frame_count):
            if 0 <= i <= 33:
                plate_dets[i] = [([150.0, 300.0, 250.0, 340.0], 0.95)]
            elif 51 <= i <= 57:
                plate_dets[i] = [([450.0, 300.0, 550.0, 340.0], 0.95)]
            elif 75 <= i <= 93:
                plate_dets[i] = [([700.0, 300.0, 800.0, 340.0], 0.95)]
            else:
                plate_dets[i] = []

        ocr_calls = {"car1": 0, "car2": 0, "car3": 0}
        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: plate_dets[_frame_index(f)]

        def fake_read(frame, box):
            if box[0] < 300:
                ocr_calls["car1"] += 1
                return "BAD", False
            if box[0] < 600:
                ocr_calls["car2"] += 1
                # 1회만 유효 문자열 반환 -> 3표 미만 미확정 상태로 유실 대기
                return ("22나2222", True) if ocr_calls["car2"] == 1 else ("?", False)
            ocr_calls["car3"] += 1
            return "33다3333", True

        plate_model.read_plate = fake_read

        sid = str(uuid4())
        opts = {
            "plate_frame_step": 3,
            "plate_lost_frames": 15,
            "max_ocr_runs": 4,
            "start_hits": 2,
            "early_confirm_votes": 3,
            "enable_entrance_vehicle_check": False,
        }
        with (
            patch.object(wook_analysis_service_v2, "get_plate_model", return_value=(plate_model, False)),
            patch.object(wook_analysis_service_v2, "get_vehicle_detector", return_value=(None, False)),
            patch.object(wook_analysis_service_v2, "open_video", return_value=_mock_capture(frame_count, fps=10.0)),
        ):
            res = await self._post(
                "/wook-analysis/v2/plate",
                {"session_id": sid, "options": json.dumps(opts)},
            )

        self._assert_v2_envelope(res, sid, "plate")
        plate_events = [e["data"] for e in res.events if e["type"] == "plate_result"]
        self.assertEqual(len(plate_events), 3)

        # Car 1: 박스는 계속 보였지만 OCR 실패 -> max_ocr_runs=4에서 중단
        self.assertEqual(ocr_calls["car1"], 4)
        self.assertEqual(plate_events[0]["entry_order"], 1)
        self.assertEqual(plate_events[0]["ocr_status"], "OCR_ERROR")
        self.assertEqual(plate_events[0]["ocr_runs"], 4)
        self.assertEqual(plate_events[0]["ocr_failed_runs"], 4)
        self.assertEqual(plate_events[0]["failure_reason"], "MAX_OCR_RUNS_REACHED")

        # Car 2: 마지막 관측 프레임 57 + plate_lost_frames 15 = 정확히 원본 프레임 72에서 유실 종료
        self.assertEqual(plate_events[1]["entry_order"], 2)
        self.assertEqual(plate_events[1]["ocr_status"], "OCR_ERROR")
        self.assertEqual(plate_events[1]["confirmed_frame"], 72)
        self.assertEqual(plate_events[1]["close_reason"], "lost_frames")

        # Car 3: 독립된 max_ocr_runs 예산으로 3표 정상 확정
        self.assertEqual(plate_events[2]["entry_order"], 3)
        self.assertEqual(plate_events[2]["plate"], "33다3333")
        self.assertEqual(plate_events[2]["ocr_status"], "OK")
        self.assertEqual(ocr_calls["car3"], 3)

    async def test_plate_half_width_boundary_separation_ambiguity_and_same_location_follow_up(self):
        # 1) match_plate_box_v2 경계 단위 검증 (직전 유효 번호판 폭 W=100, 영상 폭 1000 무관)
        prev_box = [200.0, 300.0, 300.0, 340.0]  # W=100, center=(250, 320), 0.5*W=50
        # 0.5배 미만 (49px) -> 동일 차량 연결
        m_less = wook_analysis_service_v2.match_plate_box_v2(prev_box, [([249.0, 300.0, 349.0, 340.0], 0.9)])
        self.assertEqual(m_less.status, "matched")
        # 정확히 0.5배 (50px) -> "이상" 규칙으로 연결 차단
        m_exact = wook_analysis_service_v2.match_plate_box_v2(prev_box, [([250.0, 300.0, 350.0, 340.0], 0.9)])
        self.assertEqual(m_exact.status, "separated")
        self.assertIsNone(m_exact.matched)
        # 0.5배 초과 (51px) -> 연결 차단
        m_more = wook_analysis_service_v2.match_plate_box_v2(prev_box, [([251.0, 300.0, 351.0, 340.0], 0.9)])
        self.assertEqual(m_more.status, "separated")
        # 대각선 중심 거리 정확히 50px (dx=30, dy=40) -> 중심 거리 기준 차단
        m_diag_exact = wook_analysis_service_v2.match_plate_box_v2(prev_box, [([230.0, 340.0, 330.0, 380.0], 0.9)])
        self.assertEqual(m_diag_exact.status, "separated")
        # 대각선 중심 거리 0.5배 미만 (dx=30, dy=39 -> 49.20px) -> 연결
        m_diag_less = wook_analysis_service_v2.match_plate_box_v2(prev_box, [([230.0, 339.0, 330.0, 379.0], 0.9)])
        self.assertEqual(m_diag_less.status, "matched")
        # 다중 후보 모호성 (동일 거리 25px 양쪽 후보) -> 임의 연결 금지
        m_ambig = wook_analysis_service_v2.match_plate_box_v2(
            prev_box,
            [([175.0, 300.0, 275.0, 340.0], 0.9), ([225.0, 300.0, 325.0, 340.0], 0.9)],
        )
        self.assertEqual(m_ambig.status, "ambiguous")
        self.assertIsNone(m_ambig.matched)

        # 공용 plate_recognizer.follow는 기존 동작(dist > pw * 0.5)을 손상시키지 않았는지 확인
        from Service import plate_recognizer
        self.assertIsNotNone(plate_recognizer.follow(prev_box, [([250.0, 300.0, 350.0, 340.0], 0.9)]))

        # 2) 스트림 E2E: 앞차(미확정 2표) 직후 정확히 0.5*W 이동한 뒤차 등장 + 유실 후 같은 위치에 3번째 차량 등장
        # frame_step=2, plate_lost_frames=14, start_hits=2:
        # - frames 0,2,4: Car 1 at [200,300,300,340] (W=100), OCR 2회("11가1111") -> 아직 3표 미만 미확정
        # - frames 6,8,10,12: Car 2 at [250,300,350,340] (정확히 50px = 0.5*W 이동!) -> Car 1과 분리, "22나2222" 3표 확정
        # - frames 14..26: 공백 (26 - 12 = 14 >= plate_lost_frames) -> Car 2 유실 종료
        # - frames 28,30,32,34: Car 3 at [250,300,350,340] (Car 2와 완전히 같은 위치!) -> last_departed_box 차단 없이 "33다3333" 확정
        frame_count = 38
        plate_dets: dict[int, list] = {}
        for i in range(frame_count):
            if i <= 4:
                plate_dets[i] = [([200.0, 300.0, 300.0, 340.0], 0.95)]
            elif 6 <= i <= 12:
                plate_dets[i] = [([250.0, 300.0, 350.0, 340.0], 0.95)]
            elif 28 <= i <= 34:
                plate_dets[i] = [([250.0, 300.0, 350.0, 340.0], 0.95)]
            else:
                plate_dets[i] = []

        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: plate_dets[_frame_index(f)]

        def fake_read(frame, box):
            idx = _frame_index(frame)
            if idx <= 4:
                return "11가1111", True
            if idx <= 12:
                return "22나2222", True
            return "33다3333", True

        plate_model.read_plate = fake_read

        sid = str(uuid4())
        opts = {
            "plate_frame_step": 2,
            "plate_lost_frames": 14,
            "max_ocr_runs": 12,
            "start_hits": 2,
            "early_confirm_votes": 3,
            "enable_entrance_vehicle_check": False,
        }
        with (
            patch.object(wook_analysis_service_v2, "get_plate_model", return_value=(plate_model, False)),
            patch.object(wook_analysis_service_v2, "get_vehicle_detector", return_value=(None, False)),
            patch.object(wook_analysis_service_v2, "open_video", return_value=_mock_capture(frame_count, fps=10.0)),
        ):
            res = await self._post(
                "/wook-analysis/v2/plate",
                {"session_id": sid, "options": json.dumps(opts)},
            )

        self._assert_v2_envelope(res, sid, "plate")
        results = [e["data"] for e in res.events if e["type"] == "plate_result"]
        self.assertEqual(
            [(r["entry_order"], r["plate"], r["ocr_status"]) for r in results],
            [
                (1, None, "OCR_ERROR"),      # Car 1은 2표만 얻고 분리되어 실패 자리 보존 (Car 2 번호판으로 채우지 않음)
                (2, "22나2222", "OK"),        # Car 2는 Car 1 투표/횟수 미상속, 독립 확정
                (3, "33다3333", "OK"),        # Car 3는 Car 2와 동일 위치라도 last_departed_box에 막히지 않음
            ],
        )
        self.assertEqual(results[0]["votes"], 2)
        self.assertEqual(results[0]["ocr_candidate"], "11가1111")
        self.assertEqual(results[0]["failure_reason"], "VEHICLE_SEPARATED")
        self.assertTrue(results[1]["separated_from_previous"])
        self.assertEqual(results[1]["votes"], 3)
        self.assertEqual(results[1]["ocr_runs"], 3)
        self.assertEqual(results[2]["votes"], 3)

    async def test_plate_large_frame_step_normal_motion_split_and_abnormal_fps_safety(self):
        # 1) 정상 차량이 프레임당 8px 이동 (번호판 폭 W=100, 임계 50px):
        # - plate_frame_step=2: 스텝당 16px (< 50px) -> 1대로 정상 유지
        # - plate_frame_step=8: 스텝당 64px (>= 50px) -> 폭 절반 규칙에 의해 동일 차량이 분리되는 한계 검증
        frame_count = 40
        moving_dets = {
            i: [([100.0 + i * 8.0, 300.0, 200.0 + i * 8.0, 340.0], 0.95)]
            for i in range(frame_count)
        }

        async def run_motion(step: int, *, fps: float = 10.0):
            plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
            plate_model.device = "cpu"
            plate_model.find_plates = lambda f: moving_dets[_frame_index(f)]
            plate_model.read_plate = lambda f, b: ("44라4444", True)

            cap = _mock_capture(frame_count, fps=fps if isfinite(fps) and fps > 0 else 10.0)
            if not isfinite(fps) or fps <= 0:
                orig_get = cap.get.side_effect
                cap.get.side_effect = lambda prop: fps if prop == cv2.CAP_PROP_FPS else orig_get(prop)

            sid = str(uuid4())
            opts = {
                "plate_frame_step": step,
                "plate_lost_frames": 15,
                "max_ocr_runs": 12,
                "start_hits": 2,
                "early_confirm_votes": 3,
                "enable_entrance_vehicle_check": False,
            }
            with (
                patch.object(wook_analysis_service_v2, "get_plate_model", return_value=(plate_model, False)),
                patch.object(wook_analysis_service_v2, "get_vehicle_detector", return_value=(None, False)),
                patch.object(wook_analysis_service_v2, "open_video", return_value=cap),
            ):
                return await self._post(
                    "/wook-analysis/v2/plate",
                    {"session_id": sid, "options": json.dumps(opts)},
                )

        res_step2 = await run_motion(2)
        self.assertEqual(len([e for e in res_step2.events if e["type"] == "plate_result"]), 1)

        res_step8 = await run_motion(8)
        # step=8에서는 매 처리 프레임마다 64px >= 50px 이동해 같은 차가 연결되지 못하고 후보가 리셋된다.
        self.assertEqual(len([e for e in res_step8.events if e["type"] == "plate_result"]), 0)

        # 2) 비정상 FPS(0.0, NaN)에서도 예외 없이 안전한 정책으로 처리하고 fps_valid=False로 표시
        for bad_fps in (0.0, float("nan")):
            res_bad_fps = await run_motion(2, fps=bad_fps)
            self.assertEqual(res_bad_fps.events[-1]["type"], "source_complete")
            video_meta = res_bad_fps.events[-1]["data"]["metrics"]["video"]
            self.assertFalse(video_meta["fps_valid"])
            self.assertIsNone(video_meta["reported_fps"])
            self.assertEqual(len([e for e in res_bad_fps.events if e["type"] == "plate_result"]), 1)

    async def test_v2_confidence_fields_preserve_event_time_scores_without_mixing_or_fabrication(self):
        # 1) 번호판 V2 신뢰도 검증:
        # - Car 1 (frames 0..16): 4회 OCR 중 1회 오판("99허9999", score=0.51), 3회 정답("12가3456", scores=0.80,0.88,0.90)
        #   -> plate_detection은 정답 후보 박스 평균 (0.80+0.88+0.90)/3 = 0.86 (오판 후보 0.51 혼합 금지!)
        #   -> ocr_vote_agreement = 3/4 = 0.75, vehicle_detection = None
        #   -> 확정 후 프레임(12..16)의 다른 score(0.42)가 과거 결과를 덮어쓰지 않아야 함
        # - Car 2 (frames 36..54): 입구 차량 보조 통과(score=0.91), 번호판/OCR 없음
        #   -> vehicle_detection=0.91, plate_detection=None, ocr_vote_agreement=None
        # - Car 3 (frames 74..92): 번호판 탐지(score=0.77)되나 OCR 4회 전부 실패
        #   -> vehicle_detection=None, plate_detection=0.77, ocr_vote_agreement=0.0
        frame_count = 96
        plate_dets: dict[int, list] = {}
        veh_dets: dict[int, list[VehicleBoxDetection]] = {}
        car1_scores = {0: 0.80, 2: 0.80, 4: 0.51, 6: 0.88, 8: 0.90, 10: 0.42, 12: 0.42, 14: 0.42}
        for i in range(frame_count):
            if i in car1_scores:
                plate_dets[i] = [([200.0, 300.0, 320.0, 340.0], car1_scores[i])]
            elif 36 <= i <= 54:
                plate_dets[i] = []
                veh_dets[i] = [VehicleBoxDetection((250.0, 180.0, 750.0, 520.0), 0.91, 2)]
            elif 74 <= i <= 92:
                plate_dets[i] = [([450.0, 300.0, 570.0, 340.0], 0.77)]
            else:
                plate_dets[i] = []

        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: plate_dets.get(_frame_index(f), [])

        def fake_read(frame, box):
            idx = _frame_index(frame)
            if idx == 4:
                return "99허9999", True
            if idx <= 16:
                return "12가3456", True
            return "???", False

        plate_model.read_plate = fake_read
        fake_ent = SimpleNamespace(
            device="cpu",
            provider="CPUExecutionProvider",
            detect_vehicles=lambda f, conf_threshold=0.35: veh_dets.get(_frame_index(f), []),
        )
        sid = str(uuid4())
        with (
            patch.object(wook_analysis_service_v2, "get_plate_model", return_value=(plate_model, False)),
            patch.object(wook_analysis_service_v2, "get_vehicle_detector", return_value=(fake_ent, False)),
            patch.object(wook_analysis_service_v2, "open_video", return_value=_mock_capture(frame_count, fps=10.0)),
        ):
            res_plate = await self._post(
                "/wook-analysis/v2/plate",
                {
                    "session_id": sid,
                    "options": json.dumps(
                        {
                            "plate_frame_step": 2,
                            "plate_lost_frames": 15,
                            "max_ocr_runs": 4,
                            "start_hits": 2,
                            "early_confirm_votes": 3,
                            "entrance_min_presence_sec": 0.5,
                            "entrance_check_interval_sec": 0.2,
                        }
                    ),
                },
            )
        self._assert_v2_envelope(res_plate, sid, "plate")
        plate_events = [e["data"] for e in res_plate.events if e["type"] == "plate_result"]
        self.assertEqual(len(plate_events), 3)
        self.assertEqual(
            plate_events[0]["confidence"],
            {"vehicle_detection": None, "plate_detection": 0.86, "ocr_vote_agreement": 0.75},
        )
        self.assertEqual(
            plate_events[1]["confidence"],
            {"vehicle_detection": 0.91, "plate_detection": None, "ocr_vote_agreement": None},
        )
        self.assertEqual(
            plate_events[2]["confidence"],
            {"vehicle_detection": None, "plate_detection": 0.77, "ocr_vote_agreement": 0.0},
        )
        # source_complete.results도 확정 시점 신뢰도를 그대로 유지한다.
        summary_results = res_plate.events[-1]["data"]["results"]
        self.assertEqual(summary_results[0]["confidence"], plate_events[0]["confidence"])

        # 2) 주차 V2 신뢰도 검증:
        # - 진입 확정 시점 score=0.82, 주차 확정 시점 score=0.94, 이후 프레임 score=0.61 -> 과거 이벤트 덮어쓰기 금지!
        p_frames = 45
        p_dets = {}
        for i in range(p_frames):
            t = i / 10.0
            if t < 1.0:
                score = 0.82
            elif t <= 2.6:
                score = 0.94
            else:
                score = 0.61
            p_dets[i] = [VehicleBoxDetection((130.0, 390.0, 310.0, 500.0), score, 0)]
        fake_veh = SimpleNamespace(
            device="cpu",
            provider="CPUExecutionProvider",
            detect_vehicles=lambda f, conf_threshold=0.10: p_dets[_frame_index(f)],
        )
        p_sid = str(uuid4())
        with (
            patch.object(wook_parking_analyzer_v2, "get_parking_vehicle_detector", return_value=(fake_veh, False)),
            patch.object(wook_parking_analyzer_v2, "open_video", return_value=_mock_capture(p_frames, fps=10.0)),
        ):
            res_park = await self._post(
                "/wook-analysis/v2/parking",
                {
                    "session_id": p_sid,
                    "parking_engine": "geometry",
                    "context": json.dumps(_sample_context(with_layout=True)),
                    "options": json.dumps(
                        {
                            "track_interval_sec": 0.2,
                            "parking_check_interval_sec": 0.4,
                            "entry_confirm_sec": 0.5,
                            "parking_confirm_sec": 2.0,
                        }
                    ),
                },
            )
        self._assert_v2_envelope(res_park, p_sid, "parking")
        entered = [e["data"] for e in res_park.events if e["type"] == "vehicle_entered"]
        changed = [e["data"] for e in res_park.events if e["type"] == "parking_changed"]
        final_v = res_park.events[-1]["data"]["vehicles"][0]
        self.assertEqual(
            entered[0]["confidence"],
            {"vehicle_detection": 0.82, "plate_detection": None, "ocr_vote_agreement": None},
        )
        self.assertEqual(
            changed[0]["confidence"],
            {"vehicle_detection": 0.94, "plate_detection": None, "ocr_vote_agreement": None},
        )
        # 이후 프레임 score(0.61)가 확정 결과(0.94)를 덮어쓰지 않아야 함
        self.assertEqual(final_v["confidence"], changed[0]["confidence"])

        # 범위 외·비유한 값은 None으로 처리 (임의 생성 금지)
        self.assertIsNone(wook_analysis_service_v2.sanitize_confidence_score(1.5))
        self.assertIsNone(wook_analysis_service_v2.sanitize_confidence_score(-0.1))
        self.assertIsNone(wook_analysis_service_v2.sanitize_confidence_score(float("nan")))
        self.assertIsNone(wook_analysis_service_v2.sanitize_confidence_score(True))


if __name__ == "__main__":
    unittest.main()
