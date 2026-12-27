"""Wook 실시간 주차분석 결과 영상(MP4) 생성·조회·삭제 API 컨트롤러."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import json
import logging
from threading import Event
from typing import Annotated, Any

from anyio import BrokenResourceError, ClosedResourceError, create_task_group, from_thread
from anyio.lowlevel import checkpoint
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.types import Message, Receive, Scope, Send

from Service import wook_live_parking_video_service
from Service.wook_live_parking_models import (
    ProgressStage,
    WookLiveParkingDisconnected,
    WookLiveParkingError,
)
from Service.wook_live_parking_video_io import LiveParkingResultStore, get_result_store

router = APIRouter(prefix="/wook-live-parking/v1", tags=["Wook 실시간 주차분석 결과 영상"])
_logger = logging.getLogger(__name__)


class _LiveParkingNdjsonEmitter:
    """요청별 독립 seq(1부터 증가)로 progress/ready/error NDJSON을 즉시 송신한다."""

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
        self._seq = 0

    def checkpoint(self) -> None:
        if self._stopped.is_set():
            raise WookLiveParkingDisconnected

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

    def _emit(self, event_type: str, data: dict[str, Any], *, final: bool) -> None:
        self.checkpoint()
        if self._closed or self._stopped.is_set():
            return
        if not self._started:
            self.start()
        self._seq += 1
        envelope = {
            "session_id": self.session_id,
            "seq": self._seq,
            "type": event_type,
            "data": data,
        }
        body = (json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        self._deliver({"type": "http.response.body", "body": body, "more_body": not final})
        if final:
            self._closed = True

    def emit_progress(self, stage: ProgressStage, processed_frames: int, total_frames: int | None) -> None:
        self._emit(
            "progress",
            {
                "stage": stage,
                "processed_frames": max(0, int(processed_frames)),
                "total_frames": None if total_frames is None else max(0, int(total_frames)),
            },
            final=False,
        )

    def emit_ready(
        self,
        *,
        result_id: str,
        width: int,
        height: int,
        duration_ms: int,
        mime_type: str = "video/mp4",
    ) -> None:
        self._emit(
            "ready",
            {
                "result_id": result_id,
                "width": int(width),
                "height": int(height),
                "duration_ms": int(duration_ms),
                "mime_type": mime_type,
            },
            final=True,
        )

    def emit_error(self, *, code: str, message: str) -> None:
        self._emit(
            "error",
            {
                "code": code or "ANALYSIS_ERROR",
                "message": message or "실시간 주차분석 중 오류가 발생했습니다.",
            },
            final=True,
        )

    def close_if_open(self) -> None:
        if self._started and not self._closed and not self._stopped.is_set():
            self._deliver({"type": "http.response.body", "body": b"", "more_body": False})
            self._closed = True


class WookLiveParkingAnalyzeResponse(StreamingResponse):
    """무거운 영상 분석·인코딩을 작업 스레드에서 실행하고 NDJSON 진행·완료 이벤트를 즉시 송신한다."""

    media_type = "application/x-ndjson"

    def __init__(
        self,
        *,
        session_id: str,
        worker: Callable[[_LiveParkingNdjsonEmitter], None],
        upload_files: tuple[UploadFile, ...],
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
        self._upload_files = upload_files

    def _run(self, emitter: _LiveParkingNdjsonEmitter) -> None:
        try:
            emitter.checkpoint()
            emitter.start()
            self._worker(emitter)
            emitter.close_if_open()
        except WookLiveParkingDisconnected:
            pass
        except WookLiveParkingError as error:
            try:
                emitter.emit_error(code=error.code, message=error.message)
            except WookLiveParkingDisconnected:
                pass
        except Exception:
            _logger.exception("Wook 실시간 주차분석 결과 영상 생성 실패 (session_id=%s)", self.session_id)
            try:
                emitter.emit_error(
                    code="ANALYSIS_ERROR",
                    message="실시간 주차분석 결과 영상 생성 중 예기치 않은 오류가 발생했습니다.",
                )
            except WookLiveParkingDisconnected:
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
                        raise WookLiveParkingDisconnected from exc
                    await checkpoint()

                tasks.start_soon(listen_for_disconnect)
                emitter = _LiveParkingNdjsonEmitter(
                    session_id=self.session_id,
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
            for upload in self._upload_files:
                await upload.close()
        if self.background is not None:
            await self.background()


@router.post(
    "/analyze",
    summary="실시간 주차분석 결과 영상 생성 (NDJSON 진행/완료 스트림)",
    response_class=WookLiveParkingAnalyzeResponse,
    status_code=200,
)
def analyze_wook_live_parking(
    session_id: Annotated[str, Form(description="분석 세션 ID")],
    plate_video: Annotated[UploadFile, File(description="번호판 영상 파일")],
    parking_video: Annotated[UploadFile, File(description="주차 영상 파일")],
    parking_context: Annotated[
        str | None,
        Form(description="구역·주차면 정규화 배치 컨텍스트 JSON 문자열"),
    ] = None,
) -> WookLiveParkingAnalyzeResponse:
    return WookLiveParkingAnalyzeResponse(
        session_id=session_id,
        upload_files=(plate_video, parking_video),
        worker=partial(
            wook_live_parking_video_service.analyze_and_render_live_parking,
            session_id,
            plate_video.file,
            plate_video.filename,
            parking_video.file,
            parking_video.filename,
            parking_context,
        ),
    )


@router.get(
    "/results/{resultId}/video",
    summary="완성된 실시간 주차분석 결과 MP4 다운로드/재생",
)
def get_wook_live_parking_video(resultId: str) -> FileResponse:
    path = get_result_store().get_video_path(resultId)
    if path is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "RESULT_NOT_FOUND", "message": "완성된 결과 영상을 찾을 수 없거나 만료되었습니다."},
        )
    return FileResponse(
        path=path,
        media_type="video/mp4",
        filename=f"{resultId}.mp4",
        headers={"Cache-Control": "private, max-age=60"},
    )


@router.delete(
    "/results/{resultId}",
    summary="실시간 주차분석 결과 영상 파일 정리",
)
def delete_wook_live_parking_result(resultId: str) -> JSONResponse:
    valid_id = LiveParkingResultStore.validate_result_id(resultId)
    if valid_id is None:
        return JSONResponse(
            status_code=400,
            content={"code": "INVALID_RESULT_ID", "message": "유효하지 않은 result_id 형식입니다."},
        )
    deleted = get_result_store().delete_result(valid_id)
    return JSONResponse(
        status_code=200,
        content={"result_id": valid_id, "deleted": deleted},
    )
