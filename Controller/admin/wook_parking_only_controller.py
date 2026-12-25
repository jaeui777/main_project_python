"""Admin 주차하기 전용 분석 NDJSON 스트리밍 API 컨트롤러."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import json
import logging
from threading import Event
from typing import Annotated, Any, Literal

from anyio import BrokenResourceError, ClosedResourceError, create_task_group, from_thread
from anyio.lowlevel import checkpoint
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from starlette.types import Message, Receive, Scope, Send

from Service.admin import wook_parking_only_service
from Service.admin.wook_parking_only_analyzer import WookParkingOnlyError
from Service.admin.wook_parking_only_service import WookParkingOnlyStreamAdapter

router = APIRouter(prefix="/admin/wook-parking-only", tags=["Admin Wook 주차 전용 분석"])
_logger = logging.getLogger(__name__)


class _WookParkingOnlyDisconnected(Exception):
    """클라이언트 연결 종료 시 분석 작업을 즉시 중단하기 위한 내부 예외."""


class _WookParkingOnlyNdjsonSink:
    """작업 스레드에서 admin 주차 전용 NDJSON 이벤트를 한 줄씩 즉시 송신한다."""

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

    def checkpoint(self) -> None:
        if self._stopped.is_set():
            raise _WookParkingOnlyDisconnected

    def _deliver(self, message: Message) -> None:
        self.checkpoint()
        try:
            from_thread.run(self._send, message)
        except BaseException:
            self.checkpoint()
            raise

    def start(self) -> None:
        if self._started:
            return
        self._deliver({"type": "http.response.start", "status": 200, "headers": self._headers})
        self._started = True

    def emit_event(self, event_type: str, data: dict[str, Any], *, final: bool = False) -> None:
        if self._closed or self._stopped.is_set():
            return
        if not self._started:
            self.start()
        envelope = {
            "session_id": self.session_id,
            "type": event_type,
            "data": data,
        }
        body = (json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        self._deliver({"type": "http.response.body", "body": body, "more_body": not final})
        if final:
            self._closed = True

    def close_if_open(self) -> None:
        if self._started and not self._closed and not self._stopped.is_set():
            self._deliver({"type": "http.response.body", "body": b"", "more_body": False})
            self._closed = True


class WookParkingOnlyStream(StreamingResponse):
    """주차 분석 추론을 작업 스레드에서 실행하고 NDJSON 스트림을 즉시 반환한다."""

    media_type = "application/x-ndjson"

    def __init__(
        self,
        *,
        session_id: str,
        upload_file: UploadFile,
        worker: Callable[[WookParkingOnlyStreamAdapter], None],
    ) -> None:
        super().__init__(
            (),
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
        self.session_id = session_id
        self._upload_file = upload_file
        self._worker = worker

    def _run(self, sink: _WookParkingOnlyNdjsonSink) -> None:
        adapter = WookParkingOnlyStreamAdapter(sink)
        try:
            adapter.checkpoint()
            sink.start()
            self._worker(adapter)
            sink.close_if_open()
        except _WookParkingOnlyDisconnected:
            pass
        except WookParkingOnlyError as error:
            try:
                adapter.emit_fatal_error(code=error.code, message=error.message)
            except _WookParkingOnlyDisconnected:
                pass
        except Exception:
            _logger.exception("Admin Wook 주차 전용 분석 실패 (session_id=%s)", self.session_id)
            try:
                adapter.emit_fatal_error(
                    code="ANALYSIS_ERROR",
                    message="주차 영상 분석 중 예기치 않은 오류가 발생했습니다.",
                )
            except _WookParkingOnlyDisconnected:
                pass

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
                        raise _WookParkingOnlyDisconnected from exc
                    await checkpoint()

                tasks.start_soon(listen_for_disconnect)
                sink = _WookParkingOnlyNdjsonSink(
                    session_id=self.session_id,
                    send=deliver,
                    stopped=stopped,
                    headers=self.raw_headers,
                )
                try:
                    await run_in_threadpool(self._run, sink)
                finally:
                    stopped.set()
                    tasks.cancel_scope.cancel()
        finally:
            await self._upload_file.close()
        if self.background is not None:
            await self.background()


@router.post(
    "/analyze",
    summary="주차 영상 단독 분석 (Admin NDJSON 스트림)",
    response_class=WookParkingOnlyStream,
    status_code=200,
)
def analyze_wook_parking_only(
    file: Annotated[UploadFile, File(description="주차 영상 파일 (바이너리 업로드)")],
    session_id: Annotated[str, Form(description="Spring에서 발급한 분석 세션 ID")],
    parking_engine: Annotated[
        Literal["geometry", "slot"],
        Form(description="주차 판정 엔진 (geometry 또는 slot)"),
    ] = "geometry",
    context: Annotated[str | None, Form(description="구역·주차면·배치 컨텍스트 JSON 문자열")] = None,
    options: Annotated[str | None, Form(description="주차 분석 옵션 JSON 문자열")] = None,
) -> WookParkingOnlyStream:
    return WookParkingOnlyStream(
        session_id=session_id,
        upload_file=file,
        worker=partial(
            wook_parking_only_service.run_wook_parking_only_analysis,
            session_id,
            file.file,
            file.filename,
            parking_engine,
            context,
            options,
        ),
    )
