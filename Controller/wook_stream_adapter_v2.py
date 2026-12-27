"""Wook V2 독립 스트림 어댑터 계층.

보호된 분석·판단 엔진(wook_analysis_service_v2, wook_parking_analyzer_v2)을 수정하지 않고
요청 단위로 이벤트 계약, 동일 탐지 1회 발행, 복구 가능/치명 오류 구분, 종료 상태를 보장한다.
"""

from __future__ import annotations

from typing import Any, Protocol

from Service.wook_analysis_service_v2 import SourceType


class StreamTransport(Protocol):
    def checkpoint(self) -> None: ...

    def emit(
        self,
        event_type: str,
        data: dict[str, Any],
        *,
        video_time_sec: float = 0.0,
        final: bool = False,
    ) -> None: ...


class WookStreamAdapterV2:
    """요청별 격리 상태를 유지하며 NDJSON 이벤트 전달 규칙을 적용한다."""

    def __init__(self, *, source: SourceType, sink: StreamTransport) -> None:
        self.source = source
        self._sink = sink
        self._closed = False
        self._fatal_sent = False
        self._complete_sent = False

        # 요청(스트림) 내부에서만 유지되는 식별자 상태 (타 세션/타 소스와 절대 공유하지 않음)
        self._emitted_plate_orders: set[int] = set()
        self._entered_vehicle_ids: set[str] = set()
        self._last_parking_version: dict[str, int] = {}

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def fatal_sent(self) -> bool:
        return self._fatal_sent

    @property
    def complete_sent(self) -> bool:
        return self._complete_sent

    def checkpoint(self) -> None:
        self._sink.checkpoint()

    def emit(self, event_type: str, data: dict[str, Any], *, video_time_sec: float = 0.0) -> None:
        # 연결 종료/치명 오류/정상 완료 이후에는 어떤 추가 이벤트도 송신하지 않는다.
        self._sink.checkpoint()
        if self._closed or self._fatal_sent or self._complete_sent:
            return

        payload = dict(data) if isinstance(data, dict) else {}

        if event_type == "error":
            self._emit_error(payload, video_time_sec=video_time_sec)
            return

        if event_type == "source_complete":
            self._complete_sent = True
            self._closed = True
            # source_complete는 요약 이벤트로 한 번만 전달하며 실패 항목을 plate_result로 재발행하지 않는다.
            self._sink.emit("source_complete", payload, video_time_sec=video_time_sec, final=True)
            return

        if self.source == "plate" and event_type == "plate_result":
            self._emit_plate_result(payload, video_time_sec=video_time_sec)
            return

        if self.source == "parking" and event_type == "vehicle_entered":
            self._emit_vehicle_entered(payload, video_time_sec=video_time_sec)
            return

        if self.source == "parking" and event_type == "parking_changed":
            self._emit_parking_changed(payload, video_time_sec=video_time_sec)
            return

        # layout_ready, metrics 등 나머지 이벤트는 원본 값을 보존해 즉시 전달한다.
        self._sink.emit(event_type, payload, video_time_sec=video_time_sec, final=False)

    def _emit_plate_result(self, payload: dict[str, Any], *, video_time_sec: float) -> None:
        entry_order = payload.get("entry_order")
        if isinstance(entry_order, bool) or not isinstance(entry_order, int) or entry_order < 1:
            return
        # 동일 세션·동일 탐지(entry_order)의 최종 결과(OK 또는 OCR_ERROR)는 한 번만 전달한다.
        # 서로 다른 entry_order의 실패나 같은 번호판 문자열은 임의로 합치지 않는다.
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
        self._sink.emit("plate_result", payload, video_time_sec=video_time_sec, final=False)

    def _emit_vehicle_entered(self, payload: dict[str, Any], *, video_time_sec: float) -> None:
        raw_vid = payload.get("analysis_vehicle_id")
        vehicle_id = raw_vid.strip() if isinstance(raw_vid, str) else ""
        if not vehicle_id:
            return
        # 차량 단위 최초 진입 이벤트는 동일 analysis_vehicle_id에 대해 한 번만 전달한다.
        if vehicle_id in self._entered_vehicle_ids:
            return
        self._entered_vehicle_ids.add(vehicle_id)
        self._sink.emit("vehicle_entered", payload, video_time_sec=video_time_sec, final=False)

    def _emit_parking_changed(self, payload: dict[str, Any], *, video_time_sec: float) -> None:
        raw_vid = payload.get("analysis_vehicle_id")
        vehicle_id = raw_vid.strip() if isinstance(raw_vid, str) else ""
        version = payload.get("version")
        if not vehicle_id or isinstance(version, bool) or not isinstance(version, int) or version < 1:
            return
        # 동일 차량의 주차 상태 변경은 단조 증가하는 version만 전달하며 seat_ids/seat_nos는 원본 그대로 유지한다.
        if version <= self._last_parking_version.get(vehicle_id, 0):
            return
        self._last_parking_version[vehicle_id] = version
        self._sink.emit("parking_changed", payload, video_time_sec=video_time_sec, final=False)

    def _emit_error(self, payload: dict[str, Any], *, video_time_sec: float) -> None:
        is_fatal = bool(payload.get("fatal", True))
        normalized = {
            **payload,
            "stage": str(payload.get("stage") or self.source),
            "code": str(payload.get("code") or "ANALYSIS_ERROR"),
            "message": str(payload.get("message") or "영상 분석 중 오류가 발생했습니다."),
            "fatal": is_fatal,
        }
        if is_fatal:
            self._fatal_sent = True
            self._closed = True
            self._sink.emit("error", normalized, video_time_sec=video_time_sec, final=True)
            return
        # 복구 가능한 항목 오류(fatal=False)는 스트림을 닫지 않고 다음 결과 전달을 계속 허용한다.
        self._sink.emit("error", normalized, video_time_sec=video_time_sec, final=False)
