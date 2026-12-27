"""Admin 주차하기 전용 분석 어댑터 서비스.

주차하기 전용 독립 엔진(Service/admin/wook_parking_only_analyzer.py)을 호출하여
주차 영상 단독 분석 결과를 admin NDJSON 계약(started/progress/completed/error)으로 변환한다.
"""

from __future__ import annotations

from math import isfinite
from typing import Any, BinaryIO, Literal, Protocol

from Service.admin import wook_parking_only_analyzer
from Service.admin.wook_parking_only_analyzer import WookParkingOnlyError, WookParkingOnlyOptions

ParkingOnlyEngine = Literal["geometry", "slot"]
WOOK_PARKING_ONLY_STAGE = "ANALYZING"
WOOK_PARKING_ONLY_START_MESSAGE = "주차 분석 시작"


class WookParkingOnlyEventSink(Protocol):
    """요청별 NDJSON 이벤트를 즉시 송신하고 연결 종료 여부를 점검한다."""

    def checkpoint(self) -> None: ...

    def emit_event(self, event_type: str, data: dict[str, Any], *, final: bool = False) -> None: ...


def _calculate_wook_parking_only_progress(metrics_data: dict[str, Any]) -> int | None:
    """실제 전체 길이/프레임 수가 제공된 경우에만 0~100 진행률을 계산한다."""
    video = metrics_data.get("video")
    if isinstance(video, dict):
        processed = video.get("processed_video_sec")
        total = video.get("total_video_sec")
        if total is None:
            total = video.get("duration_sec")
        if (
            isinstance(processed, (int, float))
            and not isinstance(processed, bool)
            and isinstance(total, (int, float))
            and not isinstance(total, bool)
            and isfinite(processed)
            and isfinite(total)
            and total > 0.0
        ):
            return max(0, min(100, int(round((processed / total) * 100.0))))

    counts = metrics_data.get("counts")
    if isinstance(counts, dict):
        frames_read = counts.get("frames_read")
        total_frames = counts.get("total_frames")
        if (
            isinstance(frames_read, int)
            and not isinstance(frames_read, bool)
            and isinstance(total_frames, int)
            and not isinstance(total_frames, bool)
            and total_frames > 0
        ):
            return max(0, min(100, int(round((frames_read / total_frames) * 100.0))))

    return None


def _build_wook_parking_only_progress(event_type: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """기존 엔진의 실제 이벤트를 admin 진행 이벤트 payload로 변환한다."""
    if event_type == "layout_ready":
        seats = payload.get("seats")
        seat_count = len(seats) if isinstance(seats, list) else 0
        message = f"주차면 배치 인식 완료 ({seat_count}면)" if seat_count > 0 else "주차면 배치 인식 완료"
        return {
            "stage": WOOK_PARKING_ONLY_STAGE,
            "message": message,
            "progress": None,
        }

    if event_type == "metrics":
        video = payload.get("video") if isinstance(payload.get("video"), dict) else {}
        counts = payload.get("counts") if isinstance(payload.get("counts"), dict) else {}
        processed_sec = video.get("processed_video_sec")
        vehicles_entered = counts.get("vehicles_entered")
        parts: list[str] = []
        if isinstance(processed_sec, (int, float)) and not isinstance(processed_sec, bool) and isfinite(processed_sec):
            parts.append(f"{processed_sec:.1f}초 처리")
        if isinstance(vehicles_entered, int) and not isinstance(vehicles_entered, bool):
            parts.append(f"감지 차량 {vehicles_entered}대")
        message = f"주차 영상 분석 중 ({', '.join(parts)})" if parts else "주차 영상 분석 중"
        return {
            "stage": WOOK_PARKING_ONLY_STAGE,
            "message": message,
            "progress": _calculate_wook_parking_only_progress(payload),
        }

    if event_type == "vehicle_entered":
        vid = str(payload.get("analysis_vehicle_id") or "").strip()
        message = f"차량 감지 ({vid})" if vid else "차량 감지"
        return {
            "stage": WOOK_PARKING_ONLY_STAGE,
            "message": message,
            "progress": None,
        }

    if event_type == "parking_changed":
        vid = str(payload.get("analysis_vehicle_id") or "").strip()
        status = str(payload.get("parking_status") or "").strip()
        raw_seat_nos = payload.get("seat_nos")
        seat_nos = (
            [sno.strip() for sno in raw_seat_nos if isinstance(sno, str) and sno.strip()]
            if isinstance(raw_seat_nos, list)
            else []
        )
        details = [part for part in (vid, status) if part]
        if seat_nos:
            details.append(", ".join(seat_nos))
        message = f"주차 상태 갱신 ({' / '.join(details)})" if details else "주차 상태 갱신"
        return {
            "stage": WOOK_PARKING_ONLY_STAGE,
            "message": message,
            "progress": None,
        }

    return None


def build_wook_parking_only_results(vehicles: Any) -> list[dict[str, Any]]:
    """source_complete.data.vehicles에서 차량별 최종 결과를 중복 없이 구성한다.

    원래 parking_status, 실제 seat_ids/seat_nos 배열(빈 배열·복수 배열 포함)을 변경 없이 보존한다.
    """
    if not isinstance(vehicles, list):
        return []

    deduped: dict[str, dict[str, Any]] = {}
    for item in vehicles:
        if not isinstance(item, dict):
            continue
        raw_vid = item.get("analysis_vehicle_id")
        analysis_vehicle_id = raw_vid.strip() if isinstance(raw_vid, str) else ""
        if not analysis_vehicle_id:
            continue

        raw_status = item.get("parking_status")
        parking_status = raw_status.strip() if isinstance(raw_status, str) and raw_status.strip() else "NOT_PARKED"

        raw_seat_ids = item.get("seat_ids")
        seat_ids = (
            [sid for sid in raw_seat_ids if isinstance(sid, int) and not isinstance(sid, bool)]
            if isinstance(raw_seat_ids, list)
            else []
        )

        raw_seat_nos = item.get("seat_nos")
        seat_nos = (
            [sno for sno in raw_seat_nos if isinstance(sno, str)]
            if isinstance(raw_seat_nos, list)
            else []
        )

        # 동일 analysis_vehicle_id가 반복되면 마지막(최종) 상태로 덮어써 중복 행을 만들지 않는다.
        deduped[analysis_vehicle_id] = {
            "analysis_vehicle_id": analysis_vehicle_id,
            "parking_status": parking_status,
            "seat_ids": seat_ids,
            "seat_nos": seat_nos,
        }

    return list(deduped.values())


class WookParkingOnlyStreamAdapter:
    """기존 V2 StreamEmitter 규격을 구현해 admin 주차 전용 NDJSON 이벤트로 중계한다."""

    def __init__(self, sink: WookParkingOnlyEventSink) -> None:
        self._sink = sink
        self._closed = False
        self._fatal_sent = False
        self._completed_sent = False

    @property
    def completed_sent(self) -> bool:
        return self._completed_sent

    @property
    def fatal_sent(self) -> bool:
        return self._fatal_sent

    def checkpoint(self) -> None:
        self._sink.checkpoint()

    def emit_started(self, *, options: dict[str, Any] | None = None) -> None:
        self._sink.checkpoint()
        if self._closed or self._fatal_sent or self._completed_sent:
            return
        data: dict[str, Any] = {
            "stage": WOOK_PARKING_ONLY_STAGE,
            "message": WOOK_PARKING_ONLY_START_MESSAGE,
        }
        if options is not None:
            data["options"] = options
        self._sink.emit_event("started", data, final=False)

    def emit_fatal_error(self, *, code: str, message: str) -> None:
        self._sink.checkpoint()
        if self._closed or self._fatal_sent or self._completed_sent:
            return
        self._fatal_sent = True
        self._closed = True
        self._sink.emit_event(
            "error",
            {
                "code": code or "ANALYSIS_ERROR",
                "message": message or "주차 영상 분석 중 오류가 발생했습니다.",
            },
            final=True,
        )

    def emit(self, event_type: str, data: dict[str, Any], *, video_time_sec: float = 0.0) -> None:
        del video_time_sec
        self._sink.checkpoint()
        if self._closed or self._fatal_sent or self._completed_sent:
            return

        payload = data if isinstance(data, dict) else {}

        if event_type == "error":
            if bool(payload.get("fatal", True)):
                self.emit_fatal_error(
                    code=str(payload.get("code") or "ANALYSIS_ERROR"),
                    message=str(payload.get("message") or "주차 영상 분석 중 오류가 발생했습니다."),
                )
            else:
                self._sink.emit_event(
                    "progress",
                    {
                        "stage": WOOK_PARKING_ONLY_STAGE,
                        "message": str(payload.get("message") or "주차 영상 분석 중 경고 발생"),
                        "progress": None,
                    },
                    final=False,
                )
            return

        if event_type == "source_complete":
            self._completed_sent = True
            self._closed = True
            results = build_wook_parking_only_results(payload.get("vehicles"))
            completed_data: dict[str, Any] = {"results": results}
            if isinstance(payload.get("options"), dict):
                completed_data["options"] = payload["options"]
            self._sink.emit_event("completed", completed_data, final=True)
            return

        progress_payload = _build_wook_parking_only_progress(event_type, payload)
        if progress_payload is not None:
            self._sink.emit_event("progress", progress_payload, final=False)


def run_wook_parking_only_analysis(
    session_id: str,
    file_stream: BinaryIO,
    filename: str | None,
    parking_engine: ParkingOnlyEngine,
    raw_context: str | None,
    raw_options: str | None,
    adapter: WookParkingOnlyStreamAdapter,
) -> None:
    """주차하기 전용 독립 엔진을 실행하고 정상 완료 여부를 검증한다."""
    adapter.checkpoint()
    if not session_id or not session_id.strip():
        raise WookParkingOnlyError(
            stage="request",
            code="INVALID_REQUEST",
            message="session_id는 비어 있을 수 없습니다.",
            fatal=True,
        )

    opts = WookParkingOnlyOptions.from_raw(raw_options)
    adapter.emit_started(options=opts.to_dict())
    wook_parking_only_analyzer.analyze_wook_parking_only_video(
        session_id,
        file_stream,
        filename,
        parking_engine,
        raw_context,
        raw_options,
        adapter,
        parsed_options=opts,
    )

    # 정상 완료 이벤트 없이 엔진이 종료된 경우 가짜 completed를 만들지 않고 오류로 종료한다.
    if not adapter.completed_sent and not adapter.fatal_sent:
        adapter.emit_fatal_error(
            code="INCOMPLETE_ANALYSIS",
            message="주차 분석 완료 결과를 수신하지 못했습니다.",
        )
