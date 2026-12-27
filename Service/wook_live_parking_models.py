"""Wook 실시간 주차분석 결과 영상 전용 설정, 데이터 모델, 배치 검증 유틸."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from typing import Any, Literal

import numpy as np

from Service import hoonseok_service

ParkingStatus = Literal["NOT_PARKED", "PARKED", "WRONG_PARKING"]
ProgressStage = Literal["PLATE", "PARKING", "ENCODING"]
Box = tuple[float, float, float, float]
Point = tuple[float, float]

DEFAULT_PARKING_PROCESS_INTERVAL_MS = 200
DEFAULT_PARKING_CHECK_INTERVAL_MS = 400
DEFAULT_OVERLAY_STALE_HOLD_MS = 400
EPS = 1e-6


class WookLiveParkingError(RuntimeError):
    """실시간 주차분석 결과 영상 파이프라인의 구조화된 오류."""

    def __init__(self, *, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def to_event_data(self) -> dict[str, str]:
        return {
            "code": self.code,
            "message": self.message,
        }


class WookLiveParkingDisconnected(Exception):
    """클라이언트 연결 종료 시 분석·인코딩을 즉시 중단하기 위한 내부 예외."""


def sanitize_score(value: Any) -> float | None:
    """실제 모델 score·비율을 0~1 유한 실수로 검증하고 근거가 없으면 None을 반환한다."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(num) or not (0.0 <= num <= 1.0):
        return None
    return round(num, 4)


@dataclass(frozen=True)
class LiveParkingRenderConfig:
    """실시간 주차분석 결과 영상 파이프라인 기본 기준 (V2 판정 기준 유지)."""

    # 번호판 분석 기준 (V2 기본값 유지)
    plate_frame_step: int = 2
    plate_lost_frames: int = 15
    max_ocr_runs: int = 12
    plate_start_hits: int = 2
    plate_early_confirm_votes: int = 3
    plate_vote_ratio: float = 0.30
    plate_adaptive_tiling: bool = True
    enable_entrance_vehicle_check: bool = True
    entrance_roi: tuple[float, float, float, float] = (0.15, 0.20, 0.85, 0.98)
    entrance_min_presence_ms: int = 500
    entrance_min_area_ratio: float = 0.04
    entrance_check_interval_ms: int = 350

    # 주차 분석 기준 (처리 간격 0.2초, 진입 0.5초, 주차 정지 2.0초, 이탈 0.8초 유지)
    process_interval_ms: int = DEFAULT_PARKING_PROCESS_INTERVAL_MS
    parking_check_interval_ms: int = DEFAULT_PARKING_CHECK_INTERVAL_MS
    entry_confirm_sec: float = 0.50
    parking_confirm_sec: float = 2.00
    leave_confirm_sec: float = 0.80
    lost_grace_sec: float = 0.40
    relink_limit_sec: float = 1.20
    candidate_expire_sec: float = 0.40
    track_buffer_sec: float = 1.20
    overlay_stale_hold_ms: int = DEFAULT_OVERLAY_STALE_HOLD_MS
    move_px: float = 12.0
    min_overlap: float = hoonseok_service.MIN_OVERLAP
    two_slot_overlap: float = hoonseok_service.TWO_SLOT_OVERLAP
    overline_ratio: float = hoonseok_service.OVERLINE_RATIO
    vehicle_conf_high: float = 0.25
    vehicle_conf_low: float = 0.10
    vehicle_conf_new: float = 0.40
    duplicate_track_iou: float = 0.75

    # progress 이벤트 송신 제한 (매 프레임 전송 금지)
    progress_min_interval_sec: float = 0.25
    progress_min_frame_step: int = 10


DEFAULT_LIVE_PARKING_RENDER_CONFIG = LiveParkingRenderConfig()


@dataclass(frozen=True)
class PlateQueueItem:
    """신규 결과 영상 파이프라인 전용 번호판 FIFO 큐 항목."""

    entry_order: int
    plate: str | None
    ocr_status: Literal["OK", "OCR_ERROR"]
    plate_detection: float | None = None
    ocr_vote_agreement: float | None = None


@dataclass(frozen=True)
class OverlayTrackSnapshot:
    """특정 시점까지 확정된 실제 관측 차량의 오버레이 렌더링 스냅샷."""

    analysis_vehicle_id: str
    track_id: str
    box_px: Box
    vehicle_detection: float | None
    parking_status: ParkingStatus
    seat_ids: tuple[int, ...]
    seat_nos: tuple[str, ...]
    matched_plate: str | None
    plate_detection: float | None
    ocr_vote_agreement: float | None
    observed_at_ms: int


@dataclass(frozen=True)
class LiveParkingContextSeat:
    seat_id: int
    seat_no: str
    polygon_norm: list[list[float]]


@dataclass(frozen=True)
class LiveParkingContext:
    zone_id: int
    reference_width: float | None
    reference_height: float | None
    seats: tuple[LiveParkingContextSeat, ...]


@dataclass(frozen=True)
class LiveParkingResolvedSeat:
    seat_id: int
    seat_no: str
    polygon_px: np.ndarray
    polygon_norm: list[list[float]]
    box_px: Box
    area_px: float


@dataclass(frozen=True)
class EncodedVideoArtifact:
    result_id: str
    path: Path
    width: int
    height: int
    duration_ms: int
    mime_type: str = "video/mp4"


def parse_parking_context(raw: str | None) -> LiveParkingContext:
    """parking_context JSON을 엄격 검증한다. 배치가 없거나 잘못되면 즉시 오류를 반환한다."""
    if raw is None or not raw.strip():
        raise WookLiveParkingError(
            code="INVALID_LAYOUT",
            message="주차 영상 분석에는 parking_context JSON이 필요합니다.",
        )
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise WookLiveParkingError(
            code="INVALID_LAYOUT",
            message=f"parking_context JSON 형식이 올바르지 않습니다: {exc.msg}",
        ) from exc
    if not isinstance(data, dict):
        raise WookLiveParkingError(
            code="INVALID_LAYOUT",
            message="parking_context는 JSON 객체여야 합니다.",
        )

    zone_id = data.get("zone_id")
    if isinstance(zone_id, bool) or not isinstance(zone_id, int) or zone_id <= 0:
        raise WookLiveParkingError(
            code="INVALID_LAYOUT",
            message="parking_context.zone_id는 양의 정수여야 합니다.",
        )

    ref_w = _validate_optional_positive_number(data.get("reference_width"), "reference_width")
    ref_h = _validate_optional_positive_number(data.get("reference_height"), "reference_height")

    raw_seats = data.get("seats")
    if not isinstance(raw_seats, list) or not raw_seats:
        raise WookLiveParkingError(
            code="INVALID_LAYOUT",
            message="parking_context.seats는 비어 있지 않은 주차면 목록이어야 합니다.",
        )

    seats: list[LiveParkingContextSeat] = []
    seen_ids: set[int] = set()
    seen_seat_nos: set[str] = set()
    for item in raw_seats:
        if not isinstance(item, dict):
            raise WookLiveParkingError(
                code="INVALID_LAYOUT",
                message="parking_context.seats 항목은 객체여야 합니다.",
            )
        sid = item.get("seat_id")
        if isinstance(sid, bool) or not isinstance(sid, int) or sid <= 0:
            raise WookLiveParkingError(
                code="INVALID_LAYOUT",
                message="parking_context.seats[].seat_id는 양의 정수여야 합니다.",
            )
        if sid in seen_ids:
            raise WookLiveParkingError(
                code="LAYOUT_MISMATCH",
                message=f"parking_context.seats에 중복된 seat_id({sid})가 있습니다.",
            )

        raw_seat_no = item.get("seat_no")
        if not isinstance(raw_seat_no, str) or not raw_seat_no.strip():
            raise WookLiveParkingError(
                code="INVALID_LAYOUT",
                message=f"seat_id={sid}의 seat_no가 비어 있습니다.",
            )
        seat_no = raw_seat_no.strip()
        if seat_no in seen_seat_nos:
            raise WookLiveParkingError(
                code="LAYOUT_MISMATCH",
                message=f"parking_context.seats에 중복된 seat_no({seat_no})가 있습니다.",
            )

        seat_zone_id = item.get("zone_id")
        if seat_zone_id is not None:
            if isinstance(seat_zone_id, bool) or not isinstance(seat_zone_id, int) or seat_zone_id != zone_id:
                raise WookLiveParkingError(
                    code="LAYOUT_MISMATCH",
                    message=f"seat_id={sid}의 zone_id({seat_zone_id})가 parking_context.zone_id({zone_id})와 일치하지 않습니다.",
                )

        poly_norm = _parse_normalized_polygon(item.get("polygon"), seat_id=sid)
        seen_ids.add(sid)
        seen_seat_nos.add(seat_no)
        seats.append(
            LiveParkingContextSeat(
                seat_id=sid,
                seat_no=seat_no,
                polygon_norm=poly_norm,
            )
        )

    return LiveParkingContext(
        zone_id=zone_id,
        reference_width=ref_w,
        reference_height=ref_h,
        seats=tuple(seats),
    )


def _validate_optional_positive_number(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WookLiveParkingError(
            code="INVALID_LAYOUT",
            message=f"parking_context.{field_name}는 양수여야 합니다.",
        )
    num = float(value)
    if not isfinite(num) or num <= 0.0:
        raise WookLiveParkingError(
            code="INVALID_LAYOUT",
            message=f"parking_context.{field_name}는 유한한 양수여야 합니다.",
        )
    return num


def _parse_normalized_polygon(raw_poly: Any, *, seat_id: int) -> list[list[float]]:
    if not isinstance(raw_poly, list) or len(raw_poly) < 3:
        raise WookLiveParkingError(
            code="INVALID_LAYOUT",
            message=f"seat_id={seat_id}의 polygon은 최소 3개의 꼭짓점이 필요합니다.",
        )
    norm_poly: list[list[float]] = []
    for pt in raw_poly:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise WookLiveParkingError(
                code="INVALID_LAYOUT",
                message=f"seat_id={seat_id}의 polygon 꼭짓점 형식이 올바르지 않습니다.",
            )
        if isinstance(pt[0], bool) or isinstance(pt[1], bool):
            raise WookLiveParkingError(
                code="INVALID_LAYOUT",
                message=f"seat_id={seat_id}의 polygon 좌표는 숫자여야 합니다.",
            )
        try:
            nx, ny = float(pt[0]), float(pt[1])
        except (TypeError, ValueError) as exc:
            raise WookLiveParkingError(
                code="INVALID_LAYOUT",
                message=f"seat_id={seat_id}의 polygon 좌표는 숫자여야 합니다.",
            ) from exc
        if not (isfinite(nx) and isfinite(ny)) or not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            raise WookLiveParkingError(
                code="INVALID_LAYOUT",
                message=f"seat_id={seat_id}의 polygon은 [0, 1] 범위의 정규화 좌표여야 합니다.",
            )
        norm_poly.append([round(nx, 6), round(ny, 6)])
    return norm_poly


def resolve_parking_seats(
    context: LiveParkingContext,
    width: int,
    height: int,
) -> list[LiveParkingResolvedSeat]:
    """등록된 정규화 좌표를 실제 주차 영상 해상도로 변환하고 다각형 면적을 검증한다."""
    if width <= 0 or height <= 0:
        raise WookLiveParkingError(
            code="INVALID_VIDEO",
            message="주차 영상 해상도가 유효하지 않습니다.",
        )
    resolved: list[LiveParkingResolvedSeat] = []
    for seat in context.seats:
        pts_px = np.array(
            [[pt[0] * width, pt[1] * height] for pt in seat.polygon_norm],
            dtype=np.float32,
        )
        area = float(hoonseok_service.area_of(pts_px))
        if area <= 1.0:
            raise WookLiveParkingError(
                code="INVALID_LAYOUT",
                message=f"seat_id={seat.seat_id}({seat.seat_no}) 다각형 면적이 유효하지 않습니다.",
            )
        x1, y1, x2, y2 = (float(v) for v in hoonseok_service.bounds(pts_px))
        resolved.append(
            LiveParkingResolvedSeat(
                seat_id=seat.seat_id,
                seat_no=seat.seat_no,
                polygon_px=pts_px,
                polygon_norm=[list(pt) for pt in seat.polygon_norm],
                box_px=(x1, y1, x2, y2),
                area_px=area,
            )
        )
    return resolved
