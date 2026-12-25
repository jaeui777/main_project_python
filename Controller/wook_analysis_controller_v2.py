"""Wook V2 독립 번호판·주차 영상 NDJSON 스트리밍 API 컨트롤러."""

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

from Controller.wook_stream_adapter_v2 import WookStreamAdapterV2
from Service import wook_analysis_service_v2, wook_parking_analyzer_v2
from Service.wook_analysis_service_v2 import SourceType, StreamEmitter, V2AnalysisError

router = APIRouter(prefix="/wook-analysis/v2", tags=["Wook V2 독립 영상 분석"])
_logger = logging.getLogger(__name__)


class _Disconnected(Exception):
    """클라이언트 연결 종료 시 분석 루프를 즉시 중단하기 위한 내부 예외."""


class _V2StreamEmitter:
    """작업 스레드에서 NDJSON 이벤트를 한 줄씩 즉시 전송하고 송신 역압을 유지한다."""

    def __init__(
        self,
        *,
        session_id: str,
        source: SourceType,
        send: Send,
        stopped: Event,
        headers: list[tuple[bytes, bytes]],
    ) -> None:
        self.session_id = session_id
        self.source = source
        self._send = send
        self._stopped = stopped
        self._headers = headers
        self._started = False
        self._closed = False
        self._seq = 0

    def checkpoint(self) -> None:
        if self._stopped.is_set():
            raise _Disconnected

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

    def emit(
        self,
        event_type: str,
        data: dict[str, Any],
        *,
        video_time_sec: float = 0.0,
        final: bool = False,
    ) -> None:
        if self._closed or self._stopped.is_set():
            return
        if not self._started:
            self.start()
        self._seq += 1
        # event_seq는 Spring이 부여하므로 Python은 스트림 내 seq(1부터 증가)만 생성한다.
        envelope = {
            "session_id": self.session_id,
            "source": self.source,
            "seq": self._seq,
            "type": event_type,
            "video_time_sec": round(float(video_time_sec), 3),
            "data": data,
        }
        body = (json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        # 복구 가능한 error(fatal=False)는 스트림을 닫지 않고, 치명 오류/source_complete/final만 종료한다.
        is_fatal_error = event_type == "error" and bool(data.get("fatal", True))
        is_final = final or event_type == "source_complete" or is_fatal_error
        self._deliver({"type": "http.response.body", "body": body, "more_body": not is_final})
        if is_final:
            self._closed = True

    def close_if_open(self) -> None:
        if self._started and not self._closed and not self._stopped.is_set():
            self._deliver({"type": "http.response.body", "body": b"", "more_body": False})
            self._closed = True


class WookAnalysisStreamV2(StreamingResponse):
    """무거운 영상 분석을 작업 스레드에서 실행하고 결과를 즉시 NDJSON으로 전송한다."""

    media_type = "application/x-ndjson"

    def __init__(
        self,
        *,
        source: SourceType,
        session_id: str,
        worker: Callable[[StreamEmitter], None],
        upload_file: UploadFile | None = None,
    ) -> None:
        super().__init__(
            (),
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
        self.source = source
        self.session_id = session_id
        self.worker = worker
        self._upload_file = upload_file

    def _run(self, emitter: _V2StreamEmitter) -> None:
        adapter = WookStreamAdapterV2(source=self.source, sink=emitter)
        try:
            adapter.checkpoint()
            emitter.start()
            if not self.session_id or not self.session_id.strip():
                raise V2AnalysisError(
                    stage="request",
                    code="INVALID_REQUEST",
                    message="session_id는 비어 있을 수 없습니다.",
                    fatal=True,
                )
            self.worker(adapter)
            emitter.close_if_open()
        except _Disconnected:
            pass
        except V2AnalysisError as error:
            try:
                # 분석 엔진에서 예외가 탈출한 경우 이 소스는 더 진행할 수 없으므로 치명 오류로 종료한다.
                adapter.emit("error", {**error.to_event_data(), "fatal": True}, video_time_sec=0.0)
            except _Disconnected:
                pass
        except Exception:
            _logger.exception("Wook V2 %s 스트리밍 분석 실패 (session_id=%s)", self.source, self.session_id)
            try:
                adapter.emit(
                    "error",
                    {
                        "stage": "analysis",
                        "code": "ANALYSIS_ERROR",
                        "message": "영상 분석 중 예기치 않은 오류가 발생했습니다.",
                        "fatal": True,
                    },
                    video_time_sec=0.0,
                )
            except _Disconnected:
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
                        raise _Disconnected from exc
                    await checkpoint()

                tasks.start_soon(listen_for_disconnect)
                emitter = _V2StreamEmitter(
                    session_id=self.session_id,
                    source=self.source,
                    send=deliver,
                    stopped=stopped,
                    headers=self.raw_headers,
                )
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
    "/plate",
    summary="번호판 영상 독립 분석 (V2 NDJSON 스트림)",
    response_class=WookAnalysisStreamV2,
    status_code=200,
)
def analyze_plate_v2(
    file: Annotated[UploadFile, File(description="번호판 영상 파일 (바이너리 업로드)")],
    session_id: Annotated[str, Form(description="분석 세션 ID")],
    options: Annotated[str | None, Form(description="번호판 분석 옵션 JSON 문자열")] = None,
) -> WookAnalysisStreamV2:
    return WookAnalysisStreamV2(
        source="plate",
        session_id=session_id,
        upload_file=file,
        worker=partial(
            wook_analysis_service_v2.analyze_plate_video_v2,
            session_id,
            file.file,
            file.filename,
            options,
        ),
    )


@router.post(
    "/parking",
    summary="주차 영상 독립 분석 (V2 NDJSON 스트림)",
    response_class=WookAnalysisStreamV2,
    status_code=200,
)
def analyze_parking_v2(
    file: Annotated[UploadFile, File(description="주차 영상 파일 (바이너리 업로드)")],
    session_id: Annotated[str, Form(description="분석 세션 ID")],
    parking_engine: Annotated[
        Literal["geometry", "slot"],
        Form(description="주차 판정 엔진 (geometry 또는 slot)"),
    ] = "geometry",
    context: Annotated[str | None, Form(description="구역·주차면·배치 컨텍스트 JSON 문자열")] = None,
    options: Annotated[str | None, Form(description="주차 분석 옵션 JSON 문자열")] = None,
) -> WookAnalysisStreamV2:
    return WookAnalysisStreamV2(
        source="parking",
        session_id=session_id,
        upload_file=file,
        worker=partial(
            wook_parking_analyzer_v2.analyze_parking_video_v2,
            session_id,
            file.file,
            file.filename,
            parking_engine,
            context,
            options,
        ),
    )
