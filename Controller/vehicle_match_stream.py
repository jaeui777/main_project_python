"""차량 매칭 분석을 작업 스레드에서 실행하고 NDJSON을 전송한다."""

import json
import logging
from collections.abc import Callable
from threading import Event
from typing import Literal

from anyio import create_task_group, from_thread
from anyio.lowlevel import checkpoint
from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from starlette.types import Message, Receive, Scope, Send

from Service.plate_video_io import VideoProgress

_logger = logging.getLogger(__name__)
_ANALYSIS_ERROR = "영상 분석 중 오류가 났어요."


class _Disconnected(Exception):
    """연결이 종료되어 분석 중인 세션을 되돌린다."""


class _StreamProgress:
    def __init__(self, stage: str, session_id: str, send: Send, stopped: Event, headers: list[tuple[bytes, bytes]]):
        self.stage = stage
        self.session_id = session_id
        self.send = send
        self.stopped = stopped
        self.headers = headers
        self.started = False

    def checkpoint(self) -> None:
        if self.stopped.is_set():
            raise _Disconnected

    def _send(self, message: Message) -> None:
        self.checkpoint()
        try:
            from_thread.run(self.send, message)
        except BaseException:
            self.checkpoint()
            raise

    def ready(self) -> None:
        self._send({"type": "http.response.start", "status": 200, "headers": self.headers})
        self.started = True

    def vehicle(self, vehicle: BaseModel, result: str) -> None:
        self.event(f"{self.stage}_vehicle", {"vehicle": vehicle.model_dump(mode="json"), "result": result})

    def event(self, event_type: str, data: dict, *, final: bool = False) -> None:
        payload = {"type": event_type, "session_id": self.session_id, "data": data}
        body = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        self._send({"type": "http.response.body", "body": body, "more_body": not final})

    def error(self, error: HTTPException) -> None:
        if not self.started:
            response = JSONResponse({"detail": error.detail}, status_code=error.status_code, headers=error.headers)
            self._send({"type": "http.response.start", "status": response.status_code, "headers": response.raw_headers})
            self._send({"type": "http.response.body", "body": response.body})
            return

        data = {
            "stage": self.stage,
            "status": error.status_code,
            "message": error.detail if isinstance(error.detail, str) else _ANALYSIS_ERROR,
        }
        if not isinstance(error.detail, str):
            data["detail"] = error.detail
        self.event("error", data, final=True)


class VehicleMatchStream(StreamingResponse):
    media_type = "application/x-ndjson"

    def __init__(
        self, stage: Literal["scan", "parking"], session_id: str, analyze: Callable[[VideoProgress], BaseModel],
    ):
        super().__init__(())
        self.stage = stage
        self.session_id = session_id
        self.analyze = analyze

    def _run(self, progress: _StreamProgress) -> None:
        try:
            try:
                progress.checkpoint()
                report = self.analyze(progress)
            except _Disconnected:
                raise
            except HTTPException as error:
                progress.error(error)
            except Exception:
                _logger.exception("%s 영상 스트리밍 분석 실패", self.stage)
                progress.error(HTTPException(500, _ANALYSIS_ERROR))
            else:
                progress.event(f"{self.stage}_complete", report.model_dump(mode="json"), final=True)
        except _Disconnected:
            pass

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        stopped = Event()
        async with create_task_group() as tasks:
            async def listen_for_disconnect() -> None:
                while (await receive())["type"] != "http.disconnect":
                    pass
                stopped.set()
                tasks.cancel_scope.cancel()

            async def deliver(message: Message) -> None:
                try:
                    await send(message)
                except OSError as error:
                    stopped.set()
                    raise _Disconnected from error
                # 추론을 재개하기 전에 수신 태스크가 연결 종료를 처리할 기회를 준다.
                await checkpoint()

            tasks.start_soon(listen_for_disconnect)
            progress = _StreamProgress(self.stage, self.session_id, deliver, stopped, self.raw_headers)
            try:
                # 업로드 복사부터 세션 종료까지 작업 스레드에서 실행한다.
                await run_in_threadpool(self._run, progress)
            finally:
                stopped.set()
                tasks.cancel_scope.cancel()
        if self.background is not None:
            await self.background()
