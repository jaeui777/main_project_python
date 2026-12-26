"""나가기(출구 영상 번호판 분석) 전용 NDJSON 스트리밍 API 컨트롤러."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack
import json
import logging
from pathlib import Path
from threading import Event
from typing import Annotated, Any

from anyio import BrokenResourceError, ClosedResourceError, create_task_group, from_thread
from anyio.lowlevel import checkpoint as async_checkpoint
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from starlette.responses import Response
from starlette.types import Message, Receive, Scope, Send

from Service import nagagi_plate_service
from Service.nagagi_models import (
    DEFAULT_NAGAGI_PLATE_CONFIG,
    NAGAGI_SCHEMA_VERSION,
    NagagiDisconnected,
    NagagiError,
    NagagiPlateConfig,
    validate_session_id,
)
from Service.nagagi_plate_service import NagagiPlateRecognizer
from Service.wook_live_video_io import LiveVideoReader

router = APIRouter(prefix="/nagagi/v1", tags=["나가기 출구 번호판 분석"])
_logger = logging.getLogger(__name__)


class NagagiStreamEmitter:
    """요청별 독립 seq(1부터 증가)·중복 방지·즉시 송신을 관리하는 나가기 NDJSON 송신기."""

    def __init__(
        self,
        *,
        session_id: str,
        send: Send,
        stopped: Event,
        headers: list[tuple[bytes, bytes]],
    ) -> None:
        self.session_id = session_id
        self._send = send
        self._stopped = stopped
        self._headers = headers
        self._started_http = False
        self._closed = False
        self._completed = False
        self._cancelled = False
        self._failed = False
        self._seq = 0

        # 요청 내부 전용 중복 발행 방지 가드 (타 요청과 절대 공유하지 않음)
        self._started_emitted = False
        self._emitted_detection_ids: set[str] = set()

    @property
    def stream_started(self) -> bool:
        return self._started_http

    @property
    def completed(self) -> bool:
        return self._completed

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def failed(self) -> bool:
        return self._failed

    def mark_cancelled(self) -> None:
        if not self._completed and not self._failed:
            self._cancelled = True

    def checkpoint(self) -> None:
        if self._completed:
            return
        if self._stopped.is_set():
            raise NagagiDisconnected

    def _deliver(self, message: Message, *, allow_post_complete_disconnect: bool = False) -> None:
        if not allow_post_complete_disconnect:
            self.checkpoint()
        try:
            from_thread.run(self._send, message)
        except BaseException:
            if allow_post_complete_disconnect:
                return
            self.checkpoint()
            raise

    def start_http_stream(self) -> None:
        if self._started_http:
            return
        self._deliver({"type": "http.response.start", "status": 200, "headers": self._headers})
        self._started_http = True

    def send_http_error(self, *, status_code: int, body: dict[str, Any]) -> None:
        """스트리밍 시작 전 오류를 HTTP 상태 코드 + JSON {code, message, details?}로 반환한다."""
        if self._started_http or self._closed or self._stopped.is_set():
            return
        self._failed = True
        self._closed = True
        raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers = [
            (b"content-type", b"application/json; charset=utf-8"),
            (b"content-length", str(len(raw)).encode("ascii")),
            (b"cache-control", b"no-cache, no-store"),
            (b"x-content-type-options", b"nosniff"),
        ]
        try:
            self._deliver({"type": "http.response.start", "status": int(status_code), "headers": headers})
            self._deliver({"type": "http.response.body", "body": raw, "more_body": False})
        except NagagiDisconnected:
            self.mark_cancelled()

    def emit(self, event_type: str, data: dict[str, Any]) -> None:
        self.checkpoint()
        if self._closed or self._stopped.is_set():
            return

        payload = dict(data) if isinstance(data, dict) else {}

        if event_type == "started":
            if self._started_emitted:
                return
            self._started_emitted = True
        elif event_type in {"plate_confirmed", "plate_unreadable"}:
            raw_det_id = payload.get("detectionId")
            det_id = raw_det_id.strip() if isinstance(raw_det_id, str) else ""
            if not det_id or det_id in self._emitted_detection_ids:
                return
            self._emitted_detection_ids.add(det_id)
        elif event_type == "completed":
            if self._completed or self._failed:
                return
        elif event_type == "error":
            payload = {
                "code": str(payload.get("code") or "ANALYSIS_ERROR"),
                "message": str(payload.get("message") or "출구 영상 분석 중 오류가 발생했습니다."),
                "fatal": bool(payload.get("fatal", True)),
            }

        if not self._started_http:
            self.start_http_stream()

        self._seq += 1
        envelope = {
            "schemaVersion": NAGAGI_SCHEMA_VERSION,
            "sessionId": self.session_id,
            "seq": self._seq,
            "type": event_type,
            "data": payload,
        }
        body = (json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")

        is_fatal_error = event_type == "error" and bool(payload.get("fatal", True))
        is_complete = event_type == "completed"
        is_final = is_complete or is_fatal_error

        if is_complete:
            self._completed = True
            self._closed = True
        elif is_fatal_error:
            self._failed = True
            self._closed = True

        self._deliver(
            {"type": "http.response.body", "body": body, "more_body": not is_final},
            allow_post_complete_disconnect=is_complete,
        )

    def close_if_open(self) -> None:
        if self._started_http and not self._closed and not self._stopped.is_set():
            self._closed = True
            self._deliver(
                {"type": "http.response.body", "body": b"", "more_body": False},
                allow_post_complete_disconnect=self._completed,
            )


class NagagiPlateStreamResponse(Response):
    """사전 검증 실패는 HTTP JSON으로, 스트리밍 시작 이후에는 NDJSON으로 즉시 전달하는 응답."""

    media_type = "application/x-ndjson"

    def __init__(
        self,
        *,
        session_id: str | None,
        upload_file: UploadFile | None,
        config: NagagiPlateConfig = DEFAULT_NAGAGI_PLATE_CONFIG,
        recognizer_factory: Callable[[], NagagiPlateRecognizer] | None = None,
        video_opener: Callable[[Path], AbstractContextManager[LiveVideoReader]] | None = None,
    ) -> None:
        super().__init__(
            content=b"",
            status_code=200,
            media_type="application/x-ndjson",
            headers={
                "Content-Type": "application/x-ndjson; charset=utf-8",
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )
        # 스트림 길이는 미리 알 수 없다. Response가 빈 초기 본문으로 만든
        # Content-Length: 0을 제거해 실제 HTTP 클라이언트가 이벤트를 끝까지 읽게 한다.
        del self.headers["content-length"]
        self._raw_session_id = session_id
        self._upload_file = upload_file
        self._config = config
        self._recognizer_factory = recognizer_factory
        self._video_opener = video_opener
        self.last_emitter: NagagiStreamEmitter | None = None

    def _run(self, emitter: NagagiStreamEmitter) -> None:
        try:
            emitter.checkpoint()

            # 1) 스트리밍 시작 전 검증 (실패 시 적절한 HTTP 상태 + JSON {code, message, details?})
            clean_session_id = validate_session_id(self._raw_session_id)
            emitter.session_id = clean_session_id

            if self._upload_file is None:
                raise NagagiError(
                    status_code=400,
                    code="MISSING_VIDEO_FILE",
                    message="영상 파일(file)이 필요합니다.",
                )

            with ExitStack() as resources:
                video_path = resources.enter_context(
                    nagagi_plate_service.stage_nagagi_video(
                        self._upload_file.file,
                        self._upload_file.filename,
                        content_type=self._upload_file.content_type,
                        max_video_bytes=self._config.max_video_bytes,
                        checkpoint=emitter.checkpoint,
                    )
                )
                emitter.checkpoint()

                recognizer = (
                    self._recognizer_factory()
                    if self._recognizer_factory is not None
                    else nagagi_plate_service.load_shared_plate_recognizer()
                )
                emitter.checkpoint()

                opener = (
                    self._video_opener
                    if self._video_opener is not None
                    else nagagi_plate_service.open_nagagi_video
                )
                reader = resources.enter_context(opener(video_path))
                emitter.checkpoint()

                # 2) 모든 준비 완료 → NDJSON 스트리밍 시작 및 즉시 이벤트 송신
                nagagi_plate_service.analyze_nagagi_video_reader(
                    session_id=clean_session_id,
                    reader=reader,
                    recognizer=recognizer,
                    emitter=emitter,
                    config=self._config,
                )
                emitter.close_if_open()
        except NagagiDisconnected:
            emitter.mark_cancelled()
        except NagagiError as error:
            if not emitter.stream_started:
                emitter.send_http_error(status_code=error.status_code, body=error.to_http_body())
            elif not emitter.completed:
                try:
                    emitter.emit("error", error.to_event_data())
                except NagagiDisconnected:
                    emitter.mark_cancelled()
        except Exception:
            _logger.exception("나가기 출구 번호판 분석 실패 (sessionId=%s)", self._raw_session_id)
            if not emitter.stream_started:
                emitter.send_http_error(
                    status_code=500,
                    body={
                        "code": "ANALYSIS_ERROR",
                        "message": "출구 영상 분석 준비 중 예기치 않은 오류가 발생했습니다.",
                    },
                )
            elif not emitter.completed:
                try:
                    emitter.emit(
                        "error",
                        {
                            "code": "ANALYSIS_ERROR",
                            "message": "출구 영상 분석 중 예기치 않은 오류가 발생했습니다.",
                            "fatal": True,
                        },
                    )
                except NagagiDisconnected:
                    emitter.mark_cancelled()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        stopped = Event()
        try:
            async with create_task_group() as tasks:
                async def listen_for_disconnect() -> None:
                    try:
                        while (await receive())["type"] != "http.disconnect":
                            pass
                    except (OSError, ClosedResourceError, BrokenResourceError):
                        pass
                    stopped.set()

                async def deliver(message: Message) -> None:
                    try:
                        await send(message)
                    except (OSError, ClosedResourceError, BrokenResourceError) as exc:
                        stopped.set()
                        raise NagagiDisconnected from exc
                    if message.get("type") != "http.response.body" or message.get("more_body", True):
                        await async_checkpoint()

                tasks.start_soon(listen_for_disconnect)
                emitter = NagagiStreamEmitter(
                    session_id=(self._raw_session_id or "").strip(),
                    send=deliver,
                    stopped=stopped,
                    headers=self.raw_headers,
                )
                self.last_emitter = emitter
                try:
                    await run_in_threadpool(self._run, emitter)
                finally:
                    stopped.set()
                    tasks.cancel_scope.cancel()
        finally:
            if self._upload_file is not None:
                await self._upload_file.close()
        if self.background is not None:
            await self.background()


@router.post(
    "/plate/stream",
    summary="나가기 출구 영상 번호판 분석 (NDJSON 스트림)",
    response_class=NagagiPlateStreamResponse,
    status_code=200,
)
def stream_nagagi_plate_analysis(
    file: Annotated[UploadFile | None, File(description="출구 차량 번호판 영상 파일")] = None,
    sessionId: Annotated[str | None, Form(description="Spring에서 발급한 세션 ID")] = None,
) -> NagagiPlateStreamResponse:
    return NagagiPlateStreamResponse(
        session_id=sessionId,
        upload_file=file,
    )
