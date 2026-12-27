"""확정된 분석 타임라인(entry/exit)을 원본 영상에 합성해 MP4로 반환하는 API 컨트롤러."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import tempfile
from threading import Event
from typing import Annotated

from anyio import BrokenResourceError, ClosedResourceError, create_task_group
from anyio.lowlevel import checkpoint as async_checkpoint
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from starlette.responses import Response
from starlette.types import Receive, Scope, Send

from Service.analysis_video_export_service import (
    AnalysisVideoExportConfig,
    AnalysisVideoExportDisconnected,
    AnalysisVideoExportError,
    ExportConcurrencyLimiter,
    get_export_concurrency_limiter,
    parse_analysis_type,
    render_analysis_video_to_path,
)

router = APIRouter(prefix="/analysis-video-export/v1", tags=["분석 영상 MP4 내보내기"])
_logger = logging.getLogger(__name__)
_STREAM_CHUNK_BYTES = 64 * 1024


async def _send_json_error(send: Send, *, status_code: int, code: str, message: str) -> None:
    body = json.dumps({"code": code, "message": message}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    headers = [
        (b"content-type", b"application/json; charset=utf-8"),
        (b"content-length", str(len(body)).encode("ascii")),
        (b"cache-control", b"private, no-store"),
        (b"x-content-type-options", b"nosniff"),
    ]
    try:
        await send({"type": "http.response.start", "status": int(status_code), "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})
    except (OSError, ClosedResourceError, BrokenResourceError):
        pass


async def _stream_mp4_response(
    *,
    output_path: Path,
    analysis_type: str,
    send: Send,
    stopped: Event,
) -> None:
    file_size = output_path.stat().st_size
    filename = f"analysis-{analysis_type}.mp4"
    headers = [
        (b"content-type", b"video/mp4"),
        (b"content-length", str(file_size).encode("ascii")),
        (b"content-disposition", f'attachment; filename="{filename}"'.encode("ascii")),
        (b"cache-control", b"private, no-store"),
        (b"x-content-type-options", b"nosniff"),
    ]
    try:
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        with output_path.open("rb") as fp:
            while True:
                if stopped.is_set():
                    return
                chunk = await run_in_threadpool(fp.read, _STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
                await async_checkpoint()
        await send({"type": "http.response.body", "body": b"", "more_body": False})
    except (OSError, ClosedResourceError, BrokenResourceError):
        stopped.set()


class AnalysisVideoExportResponse(Response):
    """요청별 격리 임시 폴더에서 MP4를 완성·검증한 뒤 반환하고, 종료·실패·취소 시 즉시 정리한다."""

    def __init__(
        self,
        *,
        video: UploadFile | None,
        timeline: UploadFile | None,
        analysis_type: str | None,
        limiter: ExportConcurrencyLimiter | None = None,
        config: AnalysisVideoExportConfig | None = None,
    ) -> None:
        super().__init__(content=b"", status_code=200, media_type="video/mp4")
        self._video = video
        self._timeline = timeline
        self._analysis_type = analysis_type
        self._limiter = limiter or get_export_concurrency_limiter()
        self._config = config

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        stopped = Event()
        slot_acquired = False
        work_dir: tempfile.TemporaryDirectory[str] | None = None

        try:
            if self._video is None or self._timeline is None:
                await _send_json_error(
                    send,
                    status_code=400,
                    code="INVALID_REQUEST",
                    message="video 파일과 timeline JSON 파일이 모두 필요합니다.",
                )
                return

            try:
                resolved_type = parse_analysis_type(self._analysis_type)
            except AnalysisVideoExportError as exc:
                await _send_json_error(send, status_code=exc.status_code, code=exc.code, message=exc.message)
                return

            if not self._limiter.try_acquire():
                await _send_json_error(
                    send,
                    status_code=429,
                    code="CONCURRENCY_LIMIT_EXCEEDED",
                    message="동시 분석 영상 생성 작업 한도를 초과했습니다. 잠시 후 다시 시도해 주세요.",
                )
                return
            slot_acquired = True

            work_dir = tempfile.TemporaryDirectory(prefix="analysis_video_export_")
            work_path = Path(work_dir.name)

            def sync_checkpoint() -> None:
                if stopped.is_set():
                    raise AnalysisVideoExportDisconnected

            def run_render() -> Path:
                assert self._video is not None
                assert self._timeline is not None
                output_path, _ = render_analysis_video_to_path(
                    video_stream=self._video.file,
                    video_filename=self._video.filename,
                    timeline_stream=self._timeline.file,
                    analysis_type=resolved_type,
                    work_dir=work_path,
                    checkpoint=sync_checkpoint,
                    config=self._config,
                )
                return output_path

            async with create_task_group() as tasks:
                async def listen_for_disconnect() -> None:
                    try:
                        while (await receive())["type"] != "http.disconnect":
                            pass
                    except (OSError, ClosedResourceError, BrokenResourceError):
                        pass
                    stopped.set()

                tasks.start_soon(listen_for_disconnect)
                try:
                    output_path = await run_in_threadpool(run_render)
                    if stopped.is_set():
                        return
                    await _stream_mp4_response(
                        output_path=output_path,
                        analysis_type=resolved_type,
                        send=send,
                        stopped=stopped,
                    )
                except AnalysisVideoExportDisconnected:
                    return
                except AnalysisVideoExportError as exc:
                    if not stopped.is_set():
                        await _send_json_error(
                            send,
                            status_code=exc.status_code,
                            code=exc.code,
                            message=exc.message,
                        )
                    return
                except Exception:
                    _logger.exception("분석 영상 MP4 내보내기 중 예기치 않은 오류 (analysis_type=%s)", resolved_type)
                    if not stopped.is_set():
                        await _send_json_error(
                            send,
                            status_code=500,
                            code="EXPORT_ERROR",
                            message="분석 영상 MP4 생성 중 예기치 않은 오류가 발생했습니다.",
                        )
                    return
                finally:
                    stopped.set()
                    tasks.cancel_scope.cancel()
        finally:
            if self._video is not None:
                await self._video.close()
            if self._timeline is not None:
                await self._timeline.close()
            if work_dir is not None:
                try:
                    work_dir.cleanup()
                except OSError:
                    _logger.warning("분석 영상 임시 디렉터리 정리에 실패했습니다: %s", work_dir.name)
            if slot_acquired:
                self._limiter.release()


@router.post(
    "/render",
    summary="확정된 분석 타임라인을 원본 영상에 합성해 MP4로 반환",
    responses={
        200: {"content": {"video/mp4": {}}, "description": "합성 완료된 브라우저 재생 가능 H.264 MP4 영상"},
        400: {"description": "입력 파라미터·타임라인·영상 형식 오류 ({code, message})"},
        413: {"description": "영상 또는 타임라인 크기 한도 초과 ({code, message})"},
        429: {"description": "동시 생성 작업 한도 초과 ({code, message})"},
        503: {"description": "H.264 인코더 또는 한글 폰트 미지원 ({code, message})"},
    },
    status_code=200,
)
def render_analysis_video(
    video: Annotated[UploadFile | None, File(description="원본 영상 파일")] = None,
    timeline: Annotated[UploadFile | None, File(description="해당 세션의 확정된 타임라인 JSON 파일")] = None,
    analysis_type: Annotated[
        str | None,
        Form(description="분석 유형 ('entry' 또는 'exit')"),
    ] = None,
) -> AnalysisVideoExportResponse:
    return AnalysisVideoExportResponse(
        video=video,
        timeline=timeline,
        analysis_type=analysis_type,
    )
