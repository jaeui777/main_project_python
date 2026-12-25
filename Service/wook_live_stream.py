"""Wook 실시간 분석 전용 NDJSON 스트림 송신기 및 StreamingResponse 래퍼."""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
from threading import Event
from typing import Any, Protocol

from anyio import BrokenResourceError, ClosedResourceError, create_task_group, from_thread
from anyio.lowlevel import checkpoint
from fastapi import UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from starlette.types import Message, Receive, Scope, Send

from Service.wook_live_models import SourceType, WookLiveDisconnected, WookLiveError

_logger = logging.getLogger(__name__)


class WookLiveEmitter(Protocol):
    """실시간 분석 서비스가 NDJSON 이벤트를 즉시 송신하고 연결 종료를 점검하는 인터페이스."""

    def checkpoint(self) -> None: ...

    def emit(
        self,
        event_type: str,
        data: dict[str, Any],
        *,
        video_time_ms: int | None = None,
    ) -> None: ...


class WookLiveStreamEmitter:
    """요청 단위로 독립된 seq·중복 방지·송신 역압을 관리하며 NDJSON을 한 줄씩 즉시 전송한다."""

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
        self._completed = False
        self._cancelled = False
        self._failed = False
        self._seq = 0

        # 요청(스트림) 내부에서만 유지되는 식별자 가드 (타 요청과 절대 공유하지 않음)
        self._emitted_plate_orders: set[int] = set()
        self._entered_vehicle_ids: set[str] = set()
        self._last_parking_version: dict[str, int] = {}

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
            raise WookLiveDisconnected

    def _deliver(self, message: Message, *, allow_post_complete_disconnect: bool = False) -> None:
        if not allow_post_complete_disconnect:
            self.checkpoint()
        try:
            from_thread.run(self._send, message)
        except BaseException:
            if allow_post_complete_disconnect:
                # source_complete 최종 청크 전송 직후 클라이언트가 연결을 닫아도 정상 완료로 유지한다.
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

        if self.source == "plate" and event_type == "plate_result":
            entry_order = payload.get("entry_order")
            if isinstance(entry_order, bool) or not isinstance(entry_order, int) or entry_order < 1:
                return
            if entry_order in self._emitted_plate_orders:
                return
            raw_status = str(payload.get("ocr_status") or "").strip().upper()
            raw_plate = payload.get("plate")
            cleaned_plate = raw_plate.strip() if isinstance(raw_plate, str) else None
            if raw_status == "OK" and cleaned_plate:
                payload["ocr_status"] = "OK"
                payload["plate"] = cleaned_plate
            else:
                payload["ocr_status"] = "OCR_ERROR"
                payload["plate"] = None
            self._emitted_plate_orders.add(entry_order)

        elif self.source == "parking" and event_type == "vehicle_entered":
            raw_vid = payload.get("analysis_vehicle_id")
            vid = raw_vid.strip() if isinstance(raw_vid, str) else ""
            if not vid or vid in self._entered_vehicle_ids:
                return
            self._entered_vehicle_ids.add(vid)

        elif self.source == "parking" and event_type == "parking_changed":
            raw_vid = payload.get("analysis_vehicle_id")
            vid = raw_vid.strip() if isinstance(raw_vid, str) else ""
            version = payload.get("version")
            if not vid or isinstance(version, bool) or not isinstance(version, int) or version < 1:
                return
            if version <= self._last_parking_version.get(vid, 0):
                return
            self._last_parking_version[vid] = version

        elif event_type == "error":
            payload = {
                "code": str(payload.get("code") or "ANALYSIS_ERROR"),
                "message": str(payload.get("message") or "영상 분석 중 오류가 발생했습니다."),
                "fatal": bool(payload.get("fatal", True)),
            }

        if not self._started:
            self.start()

        self._seq += 1
        # event_seq는 Spring이 전체 세션 단위로 부여하므로 Python은 요청 내 seq(1부터 증가)만 만든다.
        envelope = {
            "session_id": self.session_id,
            "seq": self._seq,
            "source": self.source,
            "type": event_type,
            "video_time_ms": None if video_time_ms is None else max(0, int(video_time_ms)),
            "data": payload,
        }
        body = (json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        is_fatal_error = event_type == "error" and bool(payload.get("fatal", True))
        is_complete = event_type == "source_complete"
        is_final = is_complete or is_fatal_error
        if is_complete:
            # source_complete 전송을 시작하면 정상 완료 단계로 확정해 직후 연결 종료와 혼동하지 않는다.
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


class WookLiveNdjsonResponse(StreamingResponse):
    """무거운 실시간 영상 분석을 작업 스레드에서 실행하고 NDJSON으로 즉시 스트리밍한다."""

    media_type = "application/x-ndjson"

    def __init__(
        self,
        *,
        source: SourceType,
        session_id: str,
        worker: Callable[[WookLiveEmitter], None],
        upload_file: UploadFile | None = None,
    ) -> None:
        super().__init__(
            (),
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )
        self.source = source
        self.session_id = session_id
        self._worker = worker
        self._upload_file = upload_file

    def _run(self, emitter: WookLiveStreamEmitter) -> None:
        try:
            emitter.checkpoint()
            emitter.start()
            if not self.session_id or not self.session_id.strip():
                raise WookLiveError(
                    code="INVALID_REQUEST",
                    message="session_id는 비어 있을 수 없습니다.",
                    fatal=True,
                )
            self._worker(emitter)
            emitter.close_if_open()
        except WookLiveDisconnected:
            # 정상 완료(source_complete) 이후 연결 종료는 취소가 아니므로 미완료로 오해하지 않는다.
            emitter.mark_cancelled()
        except WookLiveError as error:
            if not emitter.completed:
                try:
                    emitter.emit(
                        "error",
                        {
                            "code": error.code,
                            "message": error.message,
                            "fatal": True,
                        },
                        video_time_ms=None,
                    )
                except WookLiveDisconnected:
                    emitter.mark_cancelled()
        except Exception:
            if not emitter.completed:
                _logger.exception("Wook 실시간 %s 분석 실패 (session_id=%s)", self.source, self.session_id)
                try:
                    emitter.emit(
                        "error",
                        {
                            "code": "ANALYSIS_ERROR",
                            "message": "영상 분석 중 예기치 않은 오류가 발생했습니다.",
                            "fatal": True,
                        },
                        video_time_ms=None,
                    )
                except WookLiveDisconnected:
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
                        raise WookLiveDisconnected from exc
                    if message.get("type") != "http.response.body" or message.get("more_body", True):
                        await checkpoint()

                tasks.start_soon(listen_for_disconnect)
                emitter = WookLiveStreamEmitter(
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
