import asyncio
import json
from threading import Barrier, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import cv2
from fastapi import FastAPI
import numpy as np

import AppStart
from Controller import wook_analysis_controller_v2
from Controller.admin import wook_parking_only_controller
from Service import wook_analysis_service_v2, wook_parking_analyzer_v2
from Service.admin import wook_parking_only_analyzer
from Service.admin.wook_parking_only_analyzer import WookParkingOnlyError
from Service.plate_recognizer import PlateRecognizerOnnx
from Service.plate_video_io import stage_video
from Service.wook_analysis_service_v2 import VehicleBoxDetection


def _build_multipart(
    fields: dict[str, str],
    *,
    file_bytes: bytes = b"mock-parking-video",
    filename: str = "parking.mp4",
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


def _mock_capture(frame_count: int, *, fps: float = 10.0, width: int = 1000, height: int = 600):
    timestamps_ms = iter(i * 1000.0 / fps for i in range(frame_count))
    frames = []
    for i in range(frame_count):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[0, 0, 0] = i % 256
        frame[0, 0, 1] = i // 256
        frames.append(frame)
    capture = Mock()
    capture.read.side_effect = [(True, f) for f in frames] + [(False, None)]

    def _get(prop):
        if prop == cv2.CAP_PROP_FPS:
            return fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return frame_count
        return next(timestamps_ms, frame_count * 1000.0 / fps)

    capture.get.side_effect = _get
    return capture


def _frame_index(frame: np.ndarray) -> int:
    return int(frame[0, 0, 0]) + int(frame[0, 0, 1]) * 256


def _sample_context(*, with_layout: bool = False) -> dict:
    layout = None
    if with_layout:
        layout = {
            "zone_id": 12,
            "reference_width": 1280,
            "reference_height": 720,
            "seats": [
                {
                    "seat_id": 133,
                    "seat_no": "A-05",
                    "canonical_no": "05",
                    "polygon": [[0.10, 0.60], [0.35, 0.60], [0.35, 0.90], [0.10, 0.90]],
                },
                {
                    "seat_id": 134,
                    "seat_no": "A-06",
                    "canonical_no": "06",
                    "polygon": [[0.10, 0.15], [0.35, 0.15], [0.35, 0.45], [0.10, 0.45]],
                },
            ],
        }
    return {
        "zone_id": 12,
        "seats": [
            {"seat_id": 133, "seat_no": "A-05", "canonical_no": "05"},
            {"seat_id": 134, "seat_no": "A-06", "canonical_no": "06"},
        ],
        "layout": layout,
    }


class WookParkingOnlyTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(wook_parking_only_controller.router)
        self.app.include_router(wook_analysis_controller_v2.router)

    async def _post(
        self,
        fields: dict[str, str],
        *,
        path: str = "/admin/wook-parking-only/analyze",
        file_bytes: bytes = b"mock-parking-video",
        filename: str = "parking.mp4",
        on_event=None,
    ):
        body = _build_multipart(fields, file_bytes=file_bytes, filename=filename)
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
        await asyncio.wait_for(self.app(scope, incoming.get, send), timeout=10)
        return response

    def _assert_ndjson_envelope(self, response, session_id: str):
        self.assertEqual(response.status, 200)
        self.assertEqual(response.content_type, b"application/x-ndjson")
        self.assertGreater(len(response.events), 0)
        for line, event in zip(response.lines, response.events, strict=True):
            self.assertEqual(line.count(b"\n"), 1)
            self.assertTrue(line.endswith(b"\n"))
            self.assertEqual(set(event.keys()), {"session_id", "type", "data"})
            self.assertEqual(event["session_id"], session_id)

    async def test_parking_only_video_uses_dedicated_analyzer_and_preserves_real_seats(self):
        session_id = str(uuid4())
        raw_context = json.dumps(_sample_context(with_layout=False))
        raw_options = json.dumps({"track_interval_sec": 0.2})
        captured: dict = {}
        loop_thread = get_ident()

        def fake_analyze(
            sid, file_stream, filename, parking_engine, context_str, options_str, emitter, *, parsed_options=None
        ):
            captured["session_id"] = sid
            captured["file_bytes"] = file_stream.read()
            captured["filename"] = filename
            captured["parking_engine"] = parking_engine
            captured["context"] = context_str
            captured["options"] = options_str
            captured["parsed_options"] = parsed_options
            captured["worker_thread"] = get_ident()

            emitter.emit(
                "layout_ready",
                {
                    "zone_id": 12,
                    "seats": [
                        {"seat_id": 133, "seat_no": "A-05", "canonical_no": "05", "polygon": []},
                        {"seat_id": 134, "seat_no": "A-06", "canonical_no": "06", "polygon": []},
                    ],
                },
                video_time_sec=0.0,
            )
            emitter.emit(
                "vehicle_entered",
                {"analysis_vehicle_id": "v-1", "initial_track_id": 1},
                video_time_sec=0.5,
            )
            emitter.emit(
                "metrics",
                {"video": {"processed_video_sec": 2.0}, "counts": {"frames_read": 20, "vehicles_entered": 1}},
                video_time_sec=2.0,
            )
            emitter.emit(
                "metrics",
                {
                    "video": {"processed_video_sec": 4.0, "duration_sec": 8.0},
                    "counts": {"frames_read": 40, "vehicles_entered": 2},
                },
                video_time_sec=4.0,
            )
            emitter.emit(
                "source_complete",
                {
                    "session_id": sid,
                    "source": "parking_only",
                    "parking_engine": parking_engine,
                    "zone_id": 12,
                    "options": parsed_options.to_dict() if parsed_options else {},
                    "vehicles": [
                        {
                            "analysis_vehicle_id": "v-1",
                            "parking_status": "PARKED",
                            "seat_ids": [133],
                            "seat_nos": ["A-05"],
                        },
                        {
                            "analysis_vehicle_id": "v-2",
                            "parking_status": "WRONG_PARKING",
                            "seat_ids": [133, 134],
                            "seat_nos": ["A-05", "A-06"],
                        },
                        {
                            "analysis_vehicle_id": "v-3",
                            "parking_status": "NOT_PARKED",
                            "seat_ids": [],
                            "seat_nos": [],
                        },
                    ],
                },
                video_time_sec=8.0,
            )

        with (
            patch.object(
                wook_parking_only_analyzer,
                "analyze_wook_parking_only_video",
                side_effect=fake_analyze,
            ),
            patch.object(
                wook_parking_analyzer_v2,
                "analyze_parking_video_v2",
                side_effect=AssertionError("주차하기는 V2 주차 분석 함수를 호출하면 안 됨"),
            ),
        ):
            res = await self._post(
                {
                    "session_id": session_id,
                    "parking_engine": "slot",
                    "context": raw_context,
                    "options": raw_options,
                },
                file_bytes=b"parking-video-payload",
                filename="zone_a.mp4",
            )

        self._assert_ndjson_envelope(res, session_id)
        self.assertEqual(captured["session_id"], session_id)
        self.assertEqual(captured["file_bytes"], b"parking-video-payload")
        self.assertEqual(captured["filename"], "zone_a.mp4")
        self.assertEqual(captured["parking_engine"], "slot")
        self.assertEqual(captured["context"], raw_context)
        self.assertEqual(captured["options"], raw_options)
        self.assertNotEqual(captured["worker_thread"], loop_thread)

        # started 규격 (유효 옵션 기본 1.2초 포함)
        self.assertEqual(res.events[0]["type"], "started")
        self.assertEqual(res.events[0]["data"]["stage"], "ANALYZING")
        self.assertEqual(res.events[0]["data"]["message"], "주차 분석 시작")
        self.assertEqual(res.events[0]["data"]["options"]["relink_limit_sec"], 1.2)
        self.assertEqual(res.events[0]["data"]["options"]["track_buffer_sec"], 1.2)

        # progress 규격
        progress_events = [e for e in res.events if e["type"] == "progress"]
        self.assertEqual(len(progress_events), 4)
        for ev in progress_events:
            self.assertEqual(set(ev["data"].keys()), {"stage", "message", "progress"})
            self.assertEqual(ev["data"]["stage"], "ANALYZING")
            self.assertTrue(ev["data"]["message"])
        self.assertIsNone(progress_events[0]["data"]["progress"])
        self.assertIsNone(progress_events[1]["data"]["progress"])
        self.assertIsNone(progress_events[2]["data"]["progress"])
        self.assertEqual(progress_events[3]["data"]["progress"], 50)

        # completed 규격 및 원래 주차 상태·실제 seat_id 보존 + 유효 옵션 포함
        self.assertEqual(res.events[-1]["type"], "completed")
        self.assertEqual(
            res.events[-1]["data"]["results"],
            [
                {
                    "analysis_vehicle_id": "v-1",
                    "parking_status": "PARKED",
                    "seat_ids": [133],
                    "seat_nos": ["A-05"],
                },
                {
                    "analysis_vehicle_id": "v-2",
                    "parking_status": "WRONG_PARKING",
                    "seat_ids": [133, 134],
                    "seat_nos": ["A-05", "A-06"],
                },
                {
                    "analysis_vehicle_id": "v-3",
                    "parking_status": "NOT_PARKED",
                    "seat_ids": [],
                    "seat_nos": [],
                },
            ],
        )
        self.assertEqual(res.events[-1]["data"]["options"]["relink_limit_sec"], 1.2)
        self.assertEqual(res.events[-1]["data"]["options"]["track_buffer_sec"], 1.2)

    async def test_default_parking_engine_is_geometry_and_empty_results_complete_cleanly(self):
        session_id = str(uuid4())
        received_engines: list[str] = []

        def fake_analyze(
            sid, file_stream, filename, parking_engine, context_str, options_str, emitter, *, parsed_options=None
        ):
            received_engines.append(parking_engine)
            emitter.emit(
                "source_complete",
                {
                    "session_id": sid,
                    "source": "parking_only",
                    "options": parsed_options.to_dict() if parsed_options else {},
                    "vehicles": [],
                },
                video_time_sec=1.0,
            )

        with patch.object(
            wook_parking_only_analyzer, "analyze_wook_parking_only_video", side_effect=fake_analyze
        ):
            res = await self._post(
                {"session_id": session_id, "context": json.dumps(_sample_context(with_layout=True))}
            )

        self._assert_ndjson_envelope(res, session_id)
        self.assertEqual(received_engines, ["geometry"])
        self.assertEqual([e["type"] for e in res.events], ["started", "completed"])
        self.assertEqual(res.events[-1]["data"]["results"], [])
        self.assertEqual(res.events[-1]["data"]["options"]["relink_limit_sec"], 1.2)
        self.assertEqual(res.events[-1]["data"]["options"]["track_buffer_sec"], 1.2)

    async def test_deduplicates_vehicle_results_and_follows_final_state(self):
        session_id = str(uuid4())

        def fake_analyze(
            sid, file_stream, filename, parking_engine, context_str, options_str, emitter, *, parsed_options=None
        ):
            emitter.emit(
                "parking_changed",
                {
                    "analysis_vehicle_id": "v-1",
                    "version": 1,
                    "parking_status": "PARKED",
                    "seat_ids": [133],
                    "seat_nos": ["A-05"],
                },
                video_time_sec=2.0,
            )
            emitter.emit(
                "parking_changed",
                {
                    "analysis_vehicle_id": "v-1",
                    "version": 2,
                    "parking_status": "NOT_PARKED",
                    "seat_ids": [],
                    "seat_nos": [],
                },
                video_time_sec=5.0,
            )
            emitter.emit(
                "source_complete",
                {
                    "session_id": sid,
                    "source": "parking_only",
                    "vehicles": [
                        {
                            "analysis_vehicle_id": "v-1",
                            "parking_status": "PARKED",
                            "seat_ids": [133],
                            "seat_nos": ["A-05"],
                        },
                        {
                            "analysis_vehicle_id": "v-1",
                            "parking_status": "NOT_PARKED",
                            "seat_ids": [],
                            "seat_nos": [],
                        },
                    ],
                },
                video_time_sec=6.0,
            )
            emitter.emit(
                "source_complete",
                {"session_id": sid, "source": "parking_only", "vehicles": []},
                video_time_sec=6.5,
            )

        with patch.object(
            wook_parking_only_analyzer, "analyze_wook_parking_only_video", side_effect=fake_analyze
        ):
            res = await self._post(
                {"session_id": session_id, "context": json.dumps(_sample_context(with_layout=True))}
            )

        self._assert_ndjson_envelope(res, session_id)
        completes = [e for e in res.events if e["type"] == "completed"]
        self.assertEqual(len(completes), 1)
        self.assertEqual(
            completes[0]["data"]["results"],
            [
                {
                    "analysis_vehicle_id": "v-1",
                    "parking_status": "NOT_PARKED",
                    "seat_ids": [],
                    "seat_nos": [],
                }
            ],
        )

    async def test_failure_never_emits_completed(self):
        # 1) 전용 엔진 예외 (WookParkingOnlyError)
        s1 = str(uuid4())
        with patch.object(
            wook_parking_only_analyzer,
            "analyze_wook_parking_only_video",
            side_effect=WookParkingOnlyError(stage="layout", code="SEAT_MISMATCH", message="주차면 불일치", fatal=True),
        ):
            res1 = await self._post({"session_id": s1, "context": json.dumps(_sample_context())})
        self._assert_ndjson_envelope(res1, s1)
        self.assertEqual([e["type"] for e in res1.events], ["started", "error"])
        self.assertEqual(res1.events[-1]["data"], {"code": "SEAT_MISMATCH", "message": "주차면 불일치"})

        # 2) fatal error emit 후 source_complete 호출해도 completed 미발행
        s2 = str(uuid4())

        def fatal_then_complete(
            sid, file_stream, filename, parking_engine, context_str, options_str, emitter, *, parsed_options=None
        ):
            emitter.emit(
                "error",
                {"stage": "decode", "code": "INVALID_VIDEO", "message": "손상된 영상", "fatal": True},
                video_time_sec=0.2,
            )
            emitter.emit(
                "source_complete",
                {"session_id": sid, "source": "parking_only", "vehicles": []},
                video_time_sec=0.3,
            )

        with patch.object(
            wook_parking_only_analyzer, "analyze_wook_parking_only_video", side_effect=fatal_then_complete
        ):
            res2 = await self._post({"session_id": s2, "context": json.dumps(_sample_context())})
        self._assert_ndjson_envelope(res2, s2)
        self.assertEqual([e["type"] for e in res2.events], ["started", "error"])
        self.assertEqual(res2.events[-1]["data"], {"code": "INVALID_VIDEO", "message": "손상된 영상"})

        # 3) source_complete 없이 종료 시 가짜 completed 미발행 -> error
        s3 = str(uuid4())
        with patch.object(wook_parking_only_analyzer, "analyze_wook_parking_only_video", return_value=None):
            res3 = await self._post({"session_id": s3, "context": json.dumps(_sample_context())})
        self._assert_ndjson_envelope(res3, s3)
        self.assertEqual([e["type"] for e in res3.events], ["started", "error"])
        self.assertEqual(res3.events[-1]["data"]["code"], "INCOMPLETE_ANALYSIS")

        # 4) 빈 session_id -> INVALID_REQUEST
        res4 = await self._post({"session_id": "   ", "context": json.dumps(_sample_context())})
        self.assertEqual(res4.status, 200)
        self.assertEqual([e["type"] for e in res4.events], ["error"])
        self.assertEqual(res4.events[0]["data"]["code"], "INVALID_REQUEST")

        # 5) 잘못된 유지 시간 옵션 -> INVALID_OPTIONS
        for bad_opts in (
            {"relink_limit_sec": True, "track_buffer_sec": 1.2},
            {"relink_limit_sec": 0.0, "track_buffer_sec": 1.2},
            {"relink_limit_sec": 1.2, "track_buffer_sec": 9.0},
            {"relink_limit_sec": "not-a-number"},
        ):
            s_bad = str(uuid4())
            res_bad = await self._post(
                {
                    "session_id": s_bad,
                    "context": json.dumps(_sample_context(with_layout=True)),
                    "options": json.dumps(bad_opts),
                }
            )
            self._assert_ndjson_envelope(res_bad, s_bad)
            self.assertEqual([e["type"] for e in res_bad.events], ["error"])
            self.assertEqual(res_bad.events[0]["data"]["code"], "INVALID_OPTIONS")

    async def test_concurrent_sessions_isolated_and_disconnect_cleans_staged_video(self):
        barrier = Barrier(2, timeout=5.0)
        s1, s2 = str(uuid4()), str(uuid4())

        def concurrent_analyze(
            sid, file_stream, filename, parking_engine, context_str, options_str, emitter, *, parsed_options=None
        ):
            barrier.wait()
            seat_id = 133 if sid == s1 else 134
            seat_no = "A-05" if sid == s1 else "A-06"
            emitter.emit(
                "source_complete",
                {
                    "session_id": sid,
                    "source": "parking_only",
                    "options": parsed_options.to_dict() if parsed_options else {},
                    "vehicles": [
                        {
                            "analysis_vehicle_id": "v-1",
                            "parking_status": "PARKED",
                            "seat_ids": [seat_id],
                            "seat_nos": [seat_no],
                        }
                    ],
                },
                video_time_sec=1.0,
            )

        with patch.object(
            wook_parking_only_analyzer, "analyze_wook_parking_only_video", side_effect=concurrent_analyze
        ):
            r1, r2 = await asyncio.gather(
                self._post({"session_id": s1, "context": json.dumps(_sample_context())}),
                self._post({"session_id": s2, "context": json.dumps(_sample_context())}),
            )

        self.assertEqual(r1.events[-1]["data"]["results"][0]["seat_ids"], [133])
        self.assertEqual(r2.events[-1]["data"]["results"][0]["seat_ids"], [134])

        # 연결 해제 시 임시 영상 정리 및 completed 미발행
        staged_paths = []

        def disconnect_analyze(
            sid, file_stream, filename, parking_engine, context_str, options_str, emitter, *, parsed_options=None
        ):
            with stage_video(file_stream, filename, checkpoint=emitter.checkpoint) as video_path:
                staged_paths.append(video_path)
                emitter.emit(
                    "metrics",
                    {"video": {"processed_video_sec": 1.0}, "counts": {"vehicles_entered": 0}},
                    video_time_sec=1.0,
                )
                for _ in range(100):
                    emitter.checkpoint()
                    emitter.emit(
                        "metrics",
                        {"video": {"processed_video_sec": 2.0}, "counts": {"vehicles_entered": 0}},
                        video_time_sec=2.0,
                    )

        with patch.object(
            wook_parking_only_analyzer, "analyze_wook_parking_only_video", side_effect=disconnect_analyze
        ):
            res_disc = await self._post(
                {"session_id": str(uuid4()), "context": json.dumps(_sample_context())},
                on_event=lambda ev: ev["type"] == "progress",
            )
        self.assertEqual(len(staged_paths), 1)
        self.assertFalse(staged_paths[0].exists())
        self.assertFalse(any(e["type"] == "completed" for e in res_disc.events))

    async def test_parking_only_retention_time_applied_to_tracker_and_relink_end_to_end(self):
        # 10fps, 80프레임(8.0초):
        # 정차 차량이 t=1.2s~3.0s (1.8초 가림) 동안 사라졌다가 동일 자리(seat 133)에 재등장.
        # - 기본 1.2초: 가림 시간 1.8s > 1.2s -> 기존 track/vehicle 만료 -> 새 차량(v-2) 생성
        # - 2.4초 설정: 가림 시간 1.8s <= 2.4s -> 동일 차량(v-1) 유지
        # t=1.2s~3.8s (2.6초 가림):
        # - 2.4초 설정: 2.6s > 2.4s -> 분리
        # - 3.0초 설정: 2.6s <= 3.0s -> 동일 차량(v-1) 유지
        box_in_seat = VehicleBoxDetection((120.0, 380.0, 330.0, 520.0), 0.94, 0)
        context = _sample_context(with_layout=True)

        async def run_scenario(gap_start_idx: int, gap_end_idx: int, retention: float | None):
            frame_count = 85
            dets = {
                i: ([] if gap_start_idx <= i <= gap_end_idx else [box_in_seat])
                for i in range(frame_count)
            }
            fake_veh = SimpleNamespace(
                device="cpu",
                provider="CPUExecutionProvider",
                detect_vehicles=lambda f, conf_threshold=0.10: dets[_frame_index(f)],
            )
            tracker_buffers: list[float] = []
            orig_tracker = wook_parking_only_analyzer.WookParkingOnlyByteTracker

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
                patch.object(
                    wook_parking_only_analyzer,
                    "get_parking_only_vehicle_detector",
                    return_value=(fake_veh, False),
                ),
                patch.object(
                    wook_parking_only_analyzer,
                    "open_video",
                    return_value=_mock_capture(frame_count, fps=10.0),
                ),
                patch.object(
                    wook_parking_only_analyzer,
                    "WookParkingOnlyByteTracker",
                    side_effect=spy_tracker,
                ),
                patch.object(
                    wook_parking_analyzer_v2,
                    "analyze_parking_video_v2",
                    side_effect=AssertionError("V2 엔진 호출 금지"),
                ),
            ):
                res = await self._post(
                    {
                        "session_id": sid,
                        "parking_engine": "geometry",
                        "context": json.dumps(context),
                        "options": json.dumps(opts_dict),
                    }
                )
            self._assert_ndjson_envelope(res, sid)
            return res, tracker_buffers

        # 1.8초 가림 (frames 12..30: t=1.2..3.0, 마지막 관측 t=1.0 -> 복귀 t=3.2 => gap=2.2s, or 12..28 => gap=1.8s)
        res_default, buf_default = await run_scenario(12, 28, None)
        res_24, buf_24 = await run_scenario(12, 28, 2.4)
        self.assertEqual(buf_default, [1.2])
        self.assertEqual(buf_24, [2.4])
        self.assertEqual(res_default.events[0]["data"]["options"]["relink_limit_sec"], 1.2)
        self.assertEqual(res_default.events[-1]["data"]["options"]["track_buffer_sec"], 1.2)
        self.assertEqual(res_24.events[0]["data"]["options"]["relink_limit_sec"], 2.4)
        self.assertEqual(res_24.events[-1]["data"]["options"]["track_buffer_sec"], 2.4)
        # 1.2초 기본값에서는 1.8초 가림 후 다른 차량으로 분리, 2.4초에서는 동일 차량 유지
        self.assertEqual(len(res_default.events[-1]["data"]["results"]), 2)
        self.assertEqual(len(res_24.events[-1]["data"]["results"]), 1)
        self.assertEqual(res_24.events[-1]["data"]["results"][0]["analysis_vehicle_id"], "v-1")
        self.assertEqual(res_24.events[-1]["data"]["results"][0]["parking_status"], "PARKED")

        # 2.7초 가림 (frames 12..38) -> 2.4초에서는 분리, 3.0초에서는 동일 차량 유지
        res_24_long, _ = await run_scenario(12, 38, 2.4)
        res_30_long, buf_30 = await run_scenario(12, 38, 3.0)
        self.assertEqual(buf_30, [3.0])
        self.assertEqual(len(res_24_long.events[-1]["data"]["results"]), 2)
        self.assertEqual(len(res_30_long.events[-1]["data"]["results"]), 1)

    async def test_parking_only_long_retention_does_not_merge_consecutive_moving_vehicles(self):
        # 10fps, 70프레임(7.0초):
        # 차량 A가 입구 통로를 빠르게 주행(vx=+90px/s)하다가 t=1.4s에 사라지고,
        # 1.4초 뒤(t=2.8s) 차량 B가 차량 A의 마지막 위치 부근에 새로 진입해 반대로 이동.
        # 유지 시간이 3.0초로 길어도 이동·방향 보호 조건으로 서로 다른 두 차량으로 분리되어야 한다.
        frame_count = 70
        dets: dict[int, list[VehicleBoxDetection]] = {}
        for i in range(frame_count):
            t = i / 10.0
            if i <= 14:
                x = 120.0 + t * 90.0  # t=1.4 -> x=246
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
            patch.object(
                wook_parking_only_analyzer,
                "get_parking_only_vehicle_detector",
                return_value=(fake_veh, False),
            ),
            patch.object(
                wook_parking_only_analyzer,
                "open_video",
                return_value=_mock_capture(frame_count, fps=10.0),
            ),
        ):
            res = await self._post(
                {
                    "session_id": sid,
                    "parking_engine": "geometry",
                    "context": json.dumps(_sample_context(with_layout=True)),
                    "options": json.dumps(
                        {
                            "track_interval_sec": 0.2,
                            "entry_confirm_sec": 0.4,
                            "relink_limit_sec": 3.0,
                            "track_buffer_sec": 3.0,
                        }
                    ),
                }
            )
        self._assert_ndjson_envelope(res, sid)
        results = res.events[-1]["data"]["results"]
        self.assertEqual(len(results), 2)
        self.assertNotEqual(results[0]["analysis_vehicle_id"], results[1]["analysis_vehicle_id"])

    async def test_parking_only_and_v2_run_concurrently_with_isolated_options_and_trackers(self):
        # 주차하기(1.2초)와 V2 주차(3.0초) + V2 번호판을 동시에 실행해도 옵션·트래커·ID가 섞이지 않는다.
        barrier = Barrier(2, timeout=5.0)
        box = VehicleBoxDetection((120.0, 380.0, 330.0, 520.0), 0.94, 0)
        frame_count = 75
        dets_with_gap = {i: ([] if 12 <= i <= 28 else [box]) for i in range(frame_count)}

        def make_detector():
            def detect(f, conf_threshold=0.10):
                if _frame_index(f) == 0:
                    barrier.wait()
                return dets_with_gap[_frame_index(f)]

            return SimpleNamespace(device="cpu", provider="CPUExecutionProvider", detect_vehicles=detect)

        plate_model = PlateRecognizerOnnx.__new__(PlateRecognizerOnnx)
        plate_model.device = "cpu"
        plate_model.find_plates = lambda f: [([200.0, 300.0, 300.0, 340.0], 0.95)]
        plate_model.read_plate = lambda f, b: ("12가3456", True)

        s_only = str(uuid4())
        s_v2 = str(uuid4())
        context_str = json.dumps(_sample_context(with_layout=True))
        with (
            patch.object(
                wook_parking_only_analyzer,
                "get_parking_only_vehicle_detector",
                return_value=(make_detector(), False),
            ),
            patch.object(
                wook_parking_only_analyzer,
                "open_video",
                return_value=_mock_capture(frame_count, fps=10.0),
            ),
            patch.object(
                wook_parking_analyzer_v2,
                "get_parking_vehicle_detector",
                return_value=(make_detector(), False),
            ),
            patch.object(
                wook_parking_analyzer_v2,
                "open_video",
                return_value=_mock_capture(frame_count, fps=10.0),
            ),
            patch.object(wook_analysis_service_v2, "get_plate_model", return_value=(plate_model, False)),
            patch.object(wook_analysis_service_v2, "get_vehicle_detector", return_value=(None, False)),
            patch.object(wook_analysis_service_v2, "open_video", return_value=_mock_capture(20, fps=10.0)),
        ):
            r_only, r_v2_park, r_v2_plate = await asyncio.gather(
                self._post(
                    {
                        "session_id": s_only,
                        "parking_engine": "geometry",
                        "context": context_str,
                        "options": json.dumps(
                            {
                                "track_interval_sec": 0.2,
                                "entry_confirm_sec": 0.4,
                                "parking_confirm_sec": 1.2,
                                "relink_limit_sec": 1.2,
                                "track_buffer_sec": 1.2,
                            }
                        ),
                    },
                    path="/admin/wook-parking-only/analyze",
                ),
                self._post(
                    {
                        "session_id": s_v2,
                        "parking_engine": "geometry",
                        "context": context_str,
                        "options": json.dumps(
                            {
                                "track_interval_sec": 0.2,
                                "entry_confirm_sec": 0.4,
                                "parking_confirm_sec": 1.2,
                                "relink_limit_sec": 3.0,
                                "track_buffer_sec": 3.0,
                            }
                        ),
                    },
                    path="/wook-analysis/v2/parking",
                ),
                self._post(
                    {
                        "session_id": s_v2,
                        "options": json.dumps(
                            {
                                "plate_frame_step": 2,
                                "plate_lost_frames": 15,
                                "max_ocr_runs": 12,
                                "enable_entrance_vehicle_check": False,
                            }
                        ),
                    },
                    path="/wook-analysis/v2/plate",
                ),
            )

        self._assert_ndjson_envelope(r_only, s_only)
        # 주차하기(1.2s) -> 1.8초 가림으로 2개 ID 분리, 번호판/entry_order 필드 없음
        self.assertEqual(r_only.events[-1]["data"]["options"]["relink_limit_sec"], 1.2)
        self.assertEqual(len(r_only.events[-1]["data"]["results"]), 2)
        self.assertNotIn("entry_order", r_only.events[-1]["data"]["results"][0])

        # V2 주차(3.0s) -> 1.8초 가림에서도 1개 ID 유지, 세션 ID 격리
        self.assertEqual(r_v2_park.events[-1]["session_id"], s_v2)
        self.assertEqual(r_v2_park.events[-1]["type"], "source_complete")
        self.assertEqual(r_v2_park.events[-1]["data"]["options"]["relink_limit_sec"], 3.0)
        self.assertEqual(len(r_v2_park.events[-1]["data"]["vehicles"]), 1)

        # V2 번호판 -> 정상 완료
        self.assertEqual(r_v2_plate.events[-1]["session_id"], s_v2)
        self.assertEqual(r_v2_plate.events[-1]["type"], "source_complete")
        self.assertEqual(r_v2_plate.events[-1]["data"]["results"][0]["plate"], "12가3456")

    def test_app_start_registers_admin_parking_only_and_v2_routes(self):
        app = AppStart.create_app()
        openapi_paths = app.openapi()["paths"]
        self.assertIn("/admin/wook-parking-only/analyze", openapi_paths)
        self.assertIn("post", openapi_paths["/admin/wook-parking-only/analyze"])
        self.assertIn("/wook-analysis/v2/parking", openapi_paths)
        self.assertIn("/wook-analysis/v2/plate", openapi_paths)
        self.assertIn("/parkseat", openapi_paths)
        self.assertIn("/check", openapi_paths)
        self.assertIn("/plate/video", openapi_paths)


if __name__ == "__main__":
    unittest.main()
