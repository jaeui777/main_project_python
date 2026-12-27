"""나가기(Nagagi) POST /nagagi/v1/plate/stream 컨트롤러 통합 테스트 (외부 ONNX 모델 미사용)."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi import FastAPI
import numpy as np

import AppStart
import NagagiAppStart
from Controller import nagagi_controller
from Service import nagagi_plate_service
from Service.nagagi_models import NagagiError, NagagiPlateConfig
from Service.wook_live_models import WookLiveError
from Service.wook_live_video_io import LiveVideoFrame


def _build_multipart(
    *,
    session_id: str | None = "sess-1",
    file_bytes: bytes | None = b"\x00\x00\x00\x18ftypmp42mockvideo",
    filename: str = "exit.mp4",
    content_type: str = "video/mp4",
) -> bytes:
    parts: list[bytes] = []
    if session_id is not None:
        parts.append(
            f'--boundary\r\nContent-Disposition: form-data; name="sessionId"\r\n\r\n{session_id}\r\n'.encode("utf-8")
        )
    if file_bytes is not None:
        parts.append(
            (
                f'--boundary\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8")
            + file_bytes
            + b"\r\n"
        )
    parts.append(b"--boundary--\r\n")
    return b"".join(parts)


def _encode_frame(index: int) -> np.ndarray:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[0, 0, 0] = index % 256
    frame[0, 0, 1] = index // 256
    return frame


def _decode_frame_index(frame: np.ndarray) -> int:
    return int(frame[0, 0, 0]) + int(frame[0, 0, 1]) * 256


class _FakeVideoReader:
    def __init__(self, pts_ms_list: list[int], *, fail_at_frame: int | None = None) -> None:
        self._pts = pts_ms_list
        self._fail_at = fail_at_frame
        self.total_frames = len(pts_ms_list)
        self.frames_yielded = 0
        self.closed = False

    def iter_frames(self, *, checkpoint=None):
        for idx, pts_ms in enumerate(self._pts):
            if checkpoint is not None:
                checkpoint()
            if self._fail_at is not None and idx == self._fail_at:
                raise WookLiveError(code="INVALID_VIDEO", message="중간 프레임 디코딩 손상", fatal=True)
            self.frames_yielded += 1
            yield LiveVideoFrame(
                frame_index=idx,
                pts_ms=pts_ms,
                width=640,
                height=360,
                _decode_bgr=lambda i=idx: _encode_frame(i),
            )

    def close(self) -> None:
        self.closed = True


class _FakeRecognizer:
    def __init__(self, plate_text: str = "12가3456", valid: bool = True, box: list[float] | None = None) -> None:
        self._plate_text = plate_text
        self._valid = valid
        self._box = box or [200.0, 140.0, 320.0, 180.0]

    def fit_frame(self, bgr: np.ndarray) -> np.ndarray:
        return bgr

    def detect_plates(self, frame: np.ndarray, *, target_box=None, adaptive_tiling=True):
        return [(list(self._box), 0.91)]

    def read_plate(self, frame: np.ndarray, box: list[float]):
        return (self._plate_text, self._valid, None)


class NagagiControllerTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.app = FastAPI()
        self.app.include_router(nagagi_controller.router)

    async def _post(
        self,
        *,
        session_id: str | None = "sess-1",
        file_bytes: bytes | None = b"\x00\x00\x00\x18ftypmp42mockvideo",
        filename: str = "exit.mp4",
        content_type: str = "video/mp4",
        on_event=None,
    ):
        body = _build_multipart(
            session_id=session_id,
            file_bytes=file_bytes,
            filename=filename,
            content_type=content_type,
        )
        incoming: asyncio.Queue[dict] = asyncio.Queue()
        incoming.put_nowait({"type": "http.request", "body": body, "more_body": False})
        response = SimpleNamespace(status=None, headers={}, content_type=None, lines=[], events=[], body=b"")

        async def send(message):
            if message["type"] == "http.response.start":
                response.status = message["status"]
                response.headers = {k.lower(): v for k, v in message["headers"]}
                response.content_type = response.headers.get(b"content-type", b"").split(b";")[0].strip()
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
            "path": "/nagagi/v1/plate/stream",
            "query_string": b"",
            "headers": [(b"content-type", b"multipart/form-data; boundary=boundary")],
        }
        await asyncio.wait_for(self.app(scope, incoming.get, send), timeout=15)
        return response

    def _assert_ndjson_contract(self, res, expected_session_id: str) -> None:
        self.assertEqual(res.status, 200)
        self.assertEqual(res.content_type, b"application/x-ndjson")
        self.assertEqual(res.headers.get(b"x-accel-buffering"), b"no")
        self.assertIn(b"no-cache", res.headers.get(b"cache-control", b""))
        self.assertGreater(len(res.events), 0)
        for idx, (line, event) in enumerate(zip(res.lines, res.events, strict=True), start=1):
            self.assertEqual(line.count(b"\n"), 1)
            self.assertTrue(line.endswith(b"\n"))
            self.assertEqual(set(event.keys()), {"schemaVersion", "sessionId", "seq", "type", "data"})
            self.assertEqual(event["schemaVersion"], 1)
            self.assertEqual(event["sessionId"], expected_session_id)
            self.assertEqual(event["seq"], idx)

    # ------------------------------------------------------------------
    # 1. 정상 NDJSON 스트리밍 형식, seq 증가, 즉시 송신, 종료 요약
    # ------------------------------------------------------------------
    async def test_ndjson_stream_format_seq_and_immediate_plate_confirm(self):
        pts = [i * 100 for i in range(12)]
        reader = _FakeVideoReader(pts)
        recognizer = _FakeRecognizer("12가3456", True)
        yielded_at_confirm: list[int] = []

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        def observe(ev):
            if ev["type"] == "plate_confirmed":
                yielded_at_confirm.append(reader.frames_yielded)
            return False

        sid = f"nagagi-{uuid4().hex[:8]}"
        with (
            patch.object(nagagi_plate_service, "load_shared_plate_recognizer", return_value=recognizer),
            patch.object(nagagi_plate_service, "open_nagagi_video", side_effect=fake_open),
            patch.object(
                nagagi_controller,
                "DEFAULT_NAGAGI_PLATE_CONFIG",
                NagagiPlateConfig(frame_step=1, start_hits=2, min_votes=3, progress_min_frame_step=4, progress_min_interval_sec=0.0),
            ),
            patch.object(
                nagagi_controller,
                "stream_nagagi_plate_analysis",
                wraps=nagagi_controller.stream_nagagi_plate_analysis,
            ),
        ):
            # NagagiPlateStreamResponse 기본 config 인자도 패치하기 위해 인스턴스화 시 주입
            orig_resp = nagagi_controller.NagagiPlateStreamResponse
            fast_cfg = NagagiPlateConfig(frame_step=1, start_hits=2, min_votes=3, progress_min_frame_step=4, progress_min_interval_sec=0.0)
            with patch.object(
                nagagi_controller,
                "NagagiPlateStreamResponse",
                side_effect=lambda **kw: orig_resp(**{**kw, "config": fast_cfg}),
            ):
                res = await self._post(session_id=sid, on_event=observe)

        self._assert_ndjson_contract(res, sid)
        self.assertTrue(reader.closed)
        self.assertEqual(res.events[0]["type"], "started")
        self.assertEqual(res.events[-1]["type"], "completed")
        self.assertEqual(
            res.events[-1]["data"],
            {"detectedVehicleCount": 1, "confirmedCount": 1, "unreadableCount": 0},
        )
        confirmed = [e for e in res.events if e["type"] == "plate_confirmed"]
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(confirmed[0]["data"]["plateNumber"], "12가3456")
        self.assertEqual(confirmed[0]["data"]["videoTimeMs"], 300)
        self.assertIsNone(confirmed[0]["data"]["confidence"])
        # 전체 12프레임 종료 전에 즉시 전송됨
        self.assertEqual(yielded_at_confirm, [4])

    # ------------------------------------------------------------------
    # 2. 스트리밍 시작 전 오류 (HTTP 4xx/5xx JSON {code, message, details?})
    # ------------------------------------------------------------------
    async def test_pre_stream_errors_return_http_json(self):
        # 2-1) sessionId 누락 -> 400 INVALID_SESSION_ID
        res_sid = await self._post(session_id="   ")
        self.assertEqual(res_sid.status, 400)
        self.assertEqual(res_sid.content_type, b"application/json")
        self.assertEqual(json.loads(res_sid.body)["code"], "INVALID_SESSION_ID")

        # 2-2) 파일 누락 -> 400 MISSING_VIDEO_FILE
        res_nofile = await self._post(session_id="s1", file_bytes=None)
        self.assertEqual(res_nofile.status, 400)
        self.assertEqual(json.loads(res_nofile.body)["code"], "MISSING_VIDEO_FILE")

        # 2-3) 빈 파일 -> 400 EMPTY_VIDEO_FILE
        res_empty = await self._post(session_id="s1", file_bytes=b"")
        self.assertEqual(res_empty.status, 400)
        self.assertEqual(json.loads(res_empty.body)["code"], "EMPTY_VIDEO_FILE")

        # 2-4) 지원하지 않는 형식 -> 415 UNSUPPORTED_VIDEO_FORMAT + details
        res_ext = await self._post(session_id="s1", file_bytes=b"plain text", filename="doc.txt", content_type="text/plain")
        self.assertEqual(res_ext.status, 415)
        body_ext = json.loads(res_ext.body)
        self.assertEqual(body_ext["code"], "UNSUPPORTED_VIDEO_FORMAT")
        self.assertEqual(body_ext["details"]["extension"], ".txt")

        # 2-5) 모델 로딩 실패 -> 503 MODEL_UNAVAILABLE
        with patch.object(
            nagagi_plate_service,
            "load_shared_plate_recognizer",
            side_effect=NagagiError(status_code=503, code="MODEL_UNAVAILABLE", message="ONNX 모델 파일 없음"),
        ):
            res_model = await self._post(session_id="s1")
        self.assertEqual(res_model.status, 503)
        self.assertEqual(json.loads(res_model.body)["code"], "MODEL_UNAVAILABLE")

        # 2-6) 영상 열기 실패 -> 400 VIDEO_OPEN_FAILED + 임시 파일 정리
        staged: list[Path] = []
        orig_stage = nagagi_plate_service.stage_nagagi_video

        @contextmanager
        def track_stage(*args, **kwargs):
            with orig_stage(*args, **kwargs) as p:
                staged.append(p)
                yield p

        with (
            patch.object(nagagi_plate_service, "stage_nagagi_video", side_effect=track_stage),
            patch.object(nagagi_plate_service, "load_shared_plate_recognizer", return_value=_FakeRecognizer()),
            patch.object(
                nagagi_plate_service,
                "open_nagagi_video",
                side_effect=NagagiError(status_code=400, code="VIDEO_OPEN_FAILED", message="손상된 컨테이너"),
            ),
        ):
            res_open = await self._post(session_id="s1")
        self.assertEqual(res_open.status, 400)
        self.assertEqual(json.loads(res_open.body)["code"], "VIDEO_OPEN_FAILED")
        self.assertEqual(len(staged), 1)
        self.assertFalse(staged[0].exists())

    # ------------------------------------------------------------------
    # 3. 스트리밍 시작 후 디코딩 오류 -> error NDJSON 송신, completed 미송신, 자원 정리
    # ------------------------------------------------------------------
    async def test_mid_stream_error_emits_error_event_without_completed_and_cleans_up(self):
        reader = _FakeVideoReader([0, 100, 200, 300, 400], fail_at_frame=3)
        staged: list[Path] = []
        orig_stage = nagagi_plate_service.stage_nagagi_video

        @contextmanager
        def track_stage(*args, **kwargs):
            with orig_stage(*args, **kwargs) as p:
                staged.append(p)
                yield p

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        with (
            patch.object(nagagi_plate_service, "stage_nagagi_video", side_effect=track_stage),
            patch.object(nagagi_plate_service, "load_shared_plate_recognizer", return_value=_FakeRecognizer()),
            patch.object(nagagi_plate_service, "open_nagagi_video", side_effect=fake_open),
        ):
            res = await self._post(session_id="sess-mid-err")

        self._assert_ndjson_contract(res, "sess-mid-err")
        self.assertEqual(res.events[0]["type"], "started")
        self.assertEqual(res.events[-1]["type"], "error")
        self.assertTrue(res.events[-1]["data"]["fatal"])
        self.assertEqual([e for e in res.events if e["type"] == "completed"], [])
        self.assertTrue(reader.closed)
        self.assertEqual(len(staged), 1)
        self.assertFalse(staged[0].exists())

    # ------------------------------------------------------------------
    # 4. 동시 요청 상태 격리 (seq, sessionId, detectionId, 번호판, 임시 파일 분리)
    # ------------------------------------------------------------------
    async def test_concurrent_requests_isolate_state_and_temp_files(self):
        staged_by_session: dict[str, Path] = {}
        orig_stage = nagagi_plate_service.stage_nagagi_video
        pts = [i * 100 for i in range(10)]
        readers = {"sess-A": _FakeVideoReader(pts), "sess-B": _FakeVideoReader(pts)}
        recognizers = {
            "sess-A": _FakeRecognizer("11가1111", True),
            "sess-B": _FakeRecognizer("22나2222", True),
        }

        async def run_req(sid: str):
            app = FastAPI()
            app.include_router(nagagi_controller.router)
            fast_cfg = NagagiPlateConfig(frame_step=1, start_hits=2, min_votes=3)
            orig_resp = nagagi_controller.NagagiPlateStreamResponse

            @contextmanager
            def fake_open(path):
                staged_by_session[sid] = path
                r = readers[sid]
                try:
                    yield r
                finally:
                    r.close()

            resp_obj = orig_resp(
                session_id=sid,
                upload_file=SimpleNamespace(
                    file=__import__("io").BytesIO(b"\x00\x00\x00\x18ftypmp42data"),
                    filename="car.mp4",
                    content_type="video/mp4",
                    close=lambda: asyncio.sleep(0),
                ),
                config=fast_cfg,
                recognizer_factory=lambda: recognizers[sid],
                video_opener=fake_open,
            )
            incoming: asyncio.Queue[dict] = asyncio.Queue()
            out_events: list[dict] = []

            async def send(msg):
                if msg.get("body"):
                    for line in msg["body"].splitlines():
                        out_events.append(json.loads(line.decode("utf-8")))

            await resp_obj({"type": "http"}, incoming.get, send)
            return out_events

        ev_a, ev_b = await asyncio.gather(run_req("sess-A"), run_req("sess-B"))

        self.assertEqual([e["seq"] for e in ev_a], list(range(1, len(ev_a) + 1)))
        self.assertEqual([e["seq"] for e in ev_b], list(range(1, len(ev_b) + 1)))
        self.assertTrue(all(e["sessionId"] == "sess-A" for e in ev_a))
        self.assertTrue(all(e["sessionId"] == "sess-B" for e in ev_b))

        plate_a = next(e["data"]["plateNumber"] for e in ev_a if e["type"] == "plate_confirmed")
        plate_b = next(e["data"]["plateNumber"] for e in ev_b if e["type"] == "plate_confirmed")
        self.assertEqual(plate_a, "11가1111")
        self.assertEqual(plate_b, "22나2222")

        # 서로 다른 임시 경로를 사용했고 모두 정리됨
        self.assertNotEqual(staged_by_session["sess-A"], staged_by_session["sess-B"])
        self.assertFalse(staged_by_session["sess-A"].exists())
        self.assertFalse(staged_by_session["sess-B"].exists())
        self.assertTrue(readers["sess-A"].closed)
        self.assertTrue(readers["sess-B"].closed)

    # ------------------------------------------------------------------
    # 5. Spring 연결 종료(명시적 취소) 시 체크포인트 중단 및 리소스 정리
    # ------------------------------------------------------------------
    async def test_disconnect_cancels_at_checkpoint_and_cleans_resources(self):
        reader = _FakeVideoReader([i * 100 for i in range(80)])
        staged: list[Path] = []
        captured: list[nagagi_controller.NagagiPlateStreamResponse] = []
        orig_stage = nagagi_plate_service.stage_nagagi_video
        orig_resp = nagagi_controller.NagagiPlateStreamResponse
        fast_cfg = NagagiPlateConfig(frame_step=1, start_hits=2, min_votes=3)

        @contextmanager
        def track_stage(*args, **kwargs):
            with orig_stage(*args, **kwargs) as p:
                staged.append(p)
                self.assertTrue(p.is_file())
                yield p

        @contextmanager
        def fake_open(_path):
            try:
                yield reader
            finally:
                reader.close()

        def wrap_resp(**kw):
            r = orig_resp(**{**kw, "config": fast_cfg})
            captured.append(r)
            return r

        with (
            patch.object(nagagi_plate_service, "stage_nagagi_video", side_effect=track_stage),
            patch.object(nagagi_plate_service, "load_shared_plate_recognizer", return_value=_FakeRecognizer()),
            patch.object(nagagi_plate_service, "open_nagagi_video", side_effect=fake_open),
            patch.object(nagagi_controller, "NagagiPlateStreamResponse", side_effect=wrap_resp),
        ):
            res = await self._post(
                session_id="sess-cancel",
                on_event=lambda ev: ev["type"] == "plate_confirmed",
            )

        self.assertTrue(reader.closed)
        self.assertLess(reader.frames_yielded, 80)
        self.assertEqual([e for e in res.events if e["type"] == "completed"], [])
        self.assertEqual(len(staged), 1)
        self.assertFalse(staged[0].exists())
        self.assertFalse(staged[0].parent.exists())
        emitter = captured[0].last_emitter
        assert emitter is not None
        self.assertTrue(emitter.cancelled)
        self.assertFalse(emitter.completed)

    # ------------------------------------------------------------------
    # 6. 기본/호환 진입점에서 출구 번호판 API 등록 및 단독 실행 범위 확인
    # ------------------------------------------------------------------
    def test_nagagi_standalone_entrypoint_does_not_mutate_existing_app_start(self):
        existing_paths = set(AppStart.app.openapi().get("paths", {}).keys())
        self.assertIn("/nagagi/v1/plate/stream", existing_paths)
        self.assertIn("/plate/video/stream", existing_paths)

        nagagi_app = NagagiAppStart.create_nagagi_app()
        nagagi_paths = set(nagagi_app.openapi().get("paths", {}).keys())
        self.assertIn("/nagagi/v1/plate/stream", nagagi_paths)
        self.assertIn("/plate/video/stream", nagagi_paths)
        self.assertEqual(set(AppStart.app.openapi().get("paths", {}).keys()), existing_paths)

        hoonseok_paths = AppStart.create_app(hoonseok_only=True).openapi().get("paths", {})
        self.assertNotIn("/nagagi/v1/plate/stream", hoonseok_paths)

        only_app = NagagiAppStart.create_nagagi_app(nagagi_only=True)
        only_paths = set(only_app.openapi().get("paths", {}).keys())
        self.assertIn("/nagagi/v1/plate/stream", only_paths)
        self.assertNotIn("/plate/video/stream", only_paths)


if __name__ == "__main__":
    unittest.main()
