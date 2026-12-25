"""Wook 출차하기 전용 영상 분석 NDJSON 스트리밍 API 컨트롤러."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import json
import logging
from threading import Event
from typing import Annotated, Any

from anyio import BrokenResourceError, ClosedResourceError, create_task_group, from_thread
from anyio.lowlevel import checkpoint
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from starlette.types import Message, Receive, Scope, Send

from Service import wook_exit_analysis_service
from Service.wook_exit_analysis_service import WookExitEmitter
from Service.wook_exit_models import WookExitDisconnected, WookExitError

router = APIRouter(prefix="/wook-exit/v1", tags=["Wook 출차 영상 분석"])
_logger = logging.getLogger(__name__)


class WookExitStreamEmitter:
    """요청별 독립 seq(1부터 증가)·중복 방지·송신 역압을 관리하며 출차 NDJSON을 즉시 송신한다."""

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
        self._started = False
        self._closed = False
        self._completed = False
        self._cancelled = False
        self._failed = False
        self._seq = 0

        # 요청 내부에서만 유지되는 이벤트 계약 가드
        self._initial_validated = False
        self._departed_vehicle_ids: set[str] = set()
        self._departed_record_ids: set[int] = set()
        self._disappeared_vehicle_ids: set[str] = set()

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
            raise WookExitDisconnected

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

    def start(self) -> None:
        if self._started:
            return
        self._deliver({"type": "http.response.start", "status": 200, "headers": self._headers})
        self._started = True

    def emit(
        self,
        event_type: str,
        data: dict[str, Any],
        *,
        video_time_ms: int | None = None,
    ) -> None:
        self.checkpoint()
        if self._closed or self._stopped.is_set():
            return

        payload = dict(data) if isinstance(data, dict) else {}

        if event_type == "initial_validated":
            if self._initial_validated:
                return
            self._initial_validated = True

        elif event_type == "seat_departed":
            if not self._initial_validated:
                return
            raw_vid = payload.get("analysis_vehicle_id")
            vid = raw_vid.strip() if isinstance(raw_vid, str) else ""
            raw_rid = payload.get("parking_record_id")
            rid = raw_rid if isinstance(raw_rid, int) and not isinstance(raw_rid, bool) else None
            if not vid or vid in self._departed_vehicle_ids:
                return
            if rid is not None and rid in self._departed_record_ids:
                return
            self._departed_vehicle_ids.add(vid)
            if rid is not None:
                self._departed_record_ids.add(rid)

        elif event_type == "track_disappeared":
            if not self._initial_validated:
                return
            raw_vid = payload.get("analysis_vehicle_id")
            vid = raw_vid.strip() if isinstance(raw_vid, str) else ""
            if not vid or vid in self._disappeared_vehicle_ids:
                return
            self._disappeared_vehicle_ids.add(vid)

        elif event_type == "error":
            error_payload: dict[str, Any] = {
                "code": str(payload.get("code") or "ANALYSIS_ERROR"),
                "message": str(payload.get("message") or "출차 영상 분석 중 오류가 발생했습니다."),
                "fatal": bool(payload.get("fatal", True)),
            }
            if isinstance(payload.get("details"), dict) and payload["details"]:
                error_payload["details"] = payload["details"]
            payload = error_payload

        if not self._started:
            self.start()

        self._seq += 1
        # event_seq는 Spring이 부여하므로 Python은 해당 요청 내 seq(1부터 증가)만 생성한다.
        envelope = {
            "session_id": self.session_id,
            "seq": self._seq,
            "type": event_type,
            "video_time_ms": None if video_time_ms is None else max(0, int(video_time_ms)),
            "data": payload,
        }
        body = (json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")

        is_fatal_error = event_type == "error" and bool(payload.get("fatal", True))
        is_complete = event_type == "source_complete"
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
        if self._started and not self._closed and not self._stopped.is_set():
            self._closed = True
            self._deliver(
                {"type": "http.response.body", "body": b"", "more_body": False},
                allow_post_complete_disconnect=self._completed,
            )


class WookExitNdjsonResponse(StreamingResponse):
    """출차 영상 분석을 작업 스레드에서 실행하고 NDJSON 이벤트를 즉시 스트리밍한다."""

    media_type = "application/x-ndjson"

    def __init__(
        self,
        *,
        session_id: str,
        worker: Callable[[WookExitEmitter], None],
        upload_file: UploadFile | None = None,
    ) -> None:
        super().__init__(
            (),
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )
        self.session_id = session_id
        self._worker = worker
        self._upload_file = upload_file
        self.last_emitter: WookExitStreamEmitter | None = None

    def _run(self, emitter: WookExitStreamEmitter) -> None:
        try:
            emitter.checkpoint()
            emitter.start()
            if not self.session_id or not self.session_id.strip():
                raise WookExitError(
                    code="INVALID_REQUEST",
                    message="session_id는 비어 있을 수 없습니다.",
                    fatal=True,
                )
            self._worker(emitter)
            emitter.close_if_open()
        except WookExitDisconnected:
            emitter.mark_cancelled()
        except WookExitError as error:
            if not emitter.completed:
                try:
                    emitter.emit(
                        "error",
                        error.to_event_data(),
                        video_time_ms=None,
                    )
                except WookExitDisconnected:
                    emitter.mark_cancelled()
        except Exception:
            if not emitter.completed:
                _logger.exception("Wook 출차 영상 분석 실패 (session_id=%s)", self.session_id)
                try:
                    emitter.emit(
                        "error",
                        {
                            "code": "ANALYSIS_ERROR",
                            "message": "출차 영상 분석 중 예기치 않은 오류가 발생했습니다.",
                            "fatal": True,
                        },
                        video_time_ms=None,
                    )
                except WookExitDisconnected:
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
                    tasks.cancel_scope.cancel()

                async def deliver(message: Message) -> None:
                    try:
                        await send(message)
                    except (OSError, ClosedResourceError, BrokenResourceError) as exc:
                        stopped.set()
                        raise WookExitDisconnected from exc
                    if message.get("type") != "http.response.body" or message.get("more_body", True):
                        await checkpoint()

                tasks.start_soon(listen_for_disconnect)
                emitter = WookExitStreamEmitter(
                    session_id=self.session_id,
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
    "/analyze/stream",
    summary="출차 영상 전용 실시간 분석 (NDJSON 스트림)",
    response_class=WookExitNdjsonResponse,
    status_code=200,
)
def stream_exit_analysis(
    session_id: Annotated[str, Form(description="분석 세션 ID")],
    file: Annotated[UploadFile, File(description="출차 영상 파일 (바이너리 업로드)")],
    exit_context: Annotated[
        str | None,
        Form(description="구역 전체 주차면 및 초기 DB 점유 차량 컨텍스트 JSON 문자열"),
    ] = None,
) -> WookExitNdjsonResponse:
    return WookExitNdjsonResponse(
        session_id=session_id,
        upload_file=file,
        worker=partial(
            wook_exit_analysis_service.analyze_exit_video,
            session_id,
            file.file,
            file.filename,
            exit_context,
        ),
    )
