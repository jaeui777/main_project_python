"""Wook 실시간 분석 전용 설정, 오류, 주차 컨텍스트 검증 및 좌표 정규화 유틸."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import isfinite
from typing import Any, Literal

import numpy as np

from Service import hoonseok_service

SourceType = Literal["plate", "parking"]
ParkingStatus = Literal["NOT_PARKED", "PARKED", "WRONG_PARKING", "PARKING_ERROR"]
Box = tuple[float, float, float, float]
Point = tuple[float, float]

# 주차 실시간 분석 기본 처리 간격 (영상 시간 약 0.2초, 단일 관리 지점)
DEFAULT_PARKING_PROCESS_INTERVAL_MS = 200
DEFAULT_PARKING_CHECK_INTERVAL_MS = 400
EPS = 1e-6


class WookLiveError(RuntimeError):
    """실시간 분석 NDJSON 스트림에서 구조화된 error 이벤트로 전달할 예외."""

    def __init__(self, *, code: str, message: str, fatal: bool = True) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fatal = fatal

    def to_event_data(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "fatal": self.fatal,
        }


class WookLiveDisconnected(Exception):
    """클라이언트 연결 종료 시 분석 루프를 즉시 중단하기 위한 내부 예외."""


@dataclass(frozen=True)
class LivePlateConfig:
    """실시간 번호판 분석 기본 기준 (기존 V2 차량 통과·OCR 투표·조기 확정 기준 유지)."""

    plate_frame_step: int = 2
    plate_lost_frames: int = 15
    max_ocr_runs: int = 12
    start_hits: int = 2
    early_confirm_votes: int = 3
    vote_ratio: float = 0.30
    adaptive_tiling: bool = True
    enable_entrance_vehicle_check: bool = True
    entrance_roi: tuple[float, float, float, float] = (0.15, 0.20, 0.85, 0.98)
    entrance_min_presence_ms: int = 500
    entrance_min_area_ratio: float = 0.04
    entrance_check_interval_ms: int = 350


@dataclass(frozen=True)
class LiveParkingConfig:
    """실시간 주차 분석 기본 기준 (처리 간격 0.2초, 진입 0.5초, 주차 정지 2.0초 유지)."""

    process_interval_ms: int = DEFAULT_PARKING_PROCESS_INTERVAL_MS
    parking_check_interval_ms: int = DEFAULT_PARKING_CHECK_INTERVAL_MS
    entry_confirm_sec: float = 0.50
    parking_confirm_sec: float = 2.00
    leave_confirm_sec: float = 0.80
    lost_grace_sec: float = 0.40
    relink_limit_sec: float = 1.20
    candidate_expire_sec: float = 0.40
    track_buffer_sec: float = 1.20
    move_px: float = 12.0
    min_overlap: float = hoonseok_service.MIN_OVERLAP
    two_slot_overlap: float = hoonseok_service.TWO_SLOT_OVERLAP
    overline_ratio: float = hoonseok_service.OVERLINE_RATIO
    vehicle_conf_high: float = 0.25
    vehicle_conf_low: float = 0.10
    vehicle_conf_new: float = 0.40
    duplicate_track_iou: float = 0.75
    # 주차면을 하나로 확정해야 하는 분석에서는 다중 면 걸침을 배정 오류로 분리한다.
    reject_multi_seat_assignment: bool = False


DEFAULT_LIVE_PLATE_CONFIG = LivePlateConfig()
DEFAULT_LIVE_PARKING_CONFIG = LiveParkingConfig()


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
class LiveResolvedSeat:
    seat_id: int
    seat_no: str
    polygon_px: np.ndarray  # (N, 2) float32 현재 영상 픽셀 좌표
    polygon_norm: list[list[float]]  # [[x_norm, y_norm], ...] 0~1 정규화 좌표
    box_px: Box
    area_px: float


def parse_live_parking_context(raw: str | None) -> LiveParkingContext:
    """parking_context JSON 문자열을 검증하고 정규화된 배치 컨텍스트를 반환한다.

    배치가 비어 있거나 유효하지 않으면 자동 재탐지나 임의 좌표를 만들지 않고 오류를 발생시킨다.
    """
    if raw is None or not raw.strip():
        raise WookLiveError(
            code="INVALID_LAYOUT",
            message="주차 영상 분석에는 parking_context JSON이 필요합니다.",
            fatal=True,
        )
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise WookLiveError(
            code="INVALID_LAYOUT",
            message=f"parking_context JSON 형식이 올바르지 않습니다: {exc.msg}",
            fatal=True,
        ) from exc
    if not isinstance(data, dict):
        raise WookLiveError(
            code="INVALID_LAYOUT",
            message="parking_context는 JSON 객체여야 합니다.",
            fatal=True,
        )

    zone_id = data.get("zone_id")
    if isinstance(zone_id, bool) or not isinstance(zone_id, int) or zone_id <= 0:
        raise WookLiveError(
            code="INVALID_LAYOUT",
            message="parking_context.zone_id는 양의 정수여야 합니다.",
            fatal=True,
        )

    ref_w = _validate_optional_positive_number(data.get("reference_width"), field_name="reference_width")
    ref_h = _validate_optional_positive_number(data.get("reference_height"), field_name="reference_height")

    raw_seats = data.get("seats")
    if not isinstance(raw_seats, list) or not raw_seats:
        raise WookLiveError(
            code="INVALID_LAYOUT",
            message="parking_context.seats는 비어 있지 않은 주차면 목록이어야 합니다.",
            fatal=True,
        )

    seats: list[LiveParkingContextSeat] = []
    seen_ids: set[int] = set()
    seen_seat_nos: set[str] = set()
    for item in raw_seats:
        if not isinstance(item, dict):
            raise WookLiveError(
                code="INVALID_LAYOUT",
                message="parking_context.seats 항목은 객체여야 합니다.",
                fatal=True,
            )
        sid = item.get("seat_id")
        if isinstance(sid, bool) or not isinstance(sid, int) or sid <= 0:
            raise WookLiveError(
                code="INVALID_LAYOUT",
                message="parking_context.seats[].seat_id는 양의 정수여야 합니다.",
                fatal=True,
            )
        if sid in seen_ids:
            raise WookLiveError(
                code="LAYOUT_MISMATCH",
                message=f"parking_context.seats에 중복된 seat_id({sid})가 있습니다.",
                fatal=True,
            )

        raw_seat_no = item.get("seat_no")
        if not isinstance(raw_seat_no, str) or not raw_seat_no.strip():
            raise WookLiveError(
                code="INVALID_LAYOUT",
                message=f"seat_id={sid}의 seat_no가 비어 있습니다.",
                fatal=True,
            )
        seat_no = raw_seat_no.strip()
        if seat_no in seen_seat_nos:
            raise WookLiveError(
                code="LAYOUT_MISMATCH",
                message=f"parking_context.seats에 중복된 seat_no({seat_no})가 있습니다.",
                fatal=True,
            )

        seat_zone_id = item.get("zone_id")
        if seat_zone_id is not None:
            if isinstance(seat_zone_id, bool) or not isinstance(seat_zone_id, int) or seat_zone_id != zone_id:
                raise WookLiveError(
                    code="LAYOUT_MISMATCH",
                    message=f"seat_id={sid}의 zone_id({seat_zone_id})가 parking_context.zone_id({zone_id})와 일치하지 않습니다.",
                    fatal=True,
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


def _validate_optional_positive_number(value: Any, *, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WookLiveError(
            code="INVALID_LAYOUT",
            message=f"parking_context.{field_name}는 양수여야 합니다.",
            fatal=True,
        )
    num = float(value)
    if not isfinite(num) or num <= 0.0:
        raise WookLiveError(
            code="INVALID_LAYOUT",
            message=f"parking_context.{field_name}는 유한한 양수여야 합니다.",
            fatal=True,
        )
    return num


def _parse_normalized_polygon(raw_poly: Any, *, seat_id: int) -> list[list[float]]:
    if not isinstance(raw_poly, list) or len(raw_poly) < 3:
        raise WookLiveError(
            code="INVALID_LAYOUT",
            message=f"seat_id={seat_id}의 polygon은 최소 3개의 꼭짓점이 필요합니다.",
            fatal=True,
        )
    norm_poly: list[list[float]] = []
    for pt in raw_poly:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise WookLiveError(
                code="INVALID_LAYOUT",
                message=f"seat_id={seat_id}의 polygon 꼭짓점 형식이 올바르지 않습니다.",
                fatal=True,
            )
        if isinstance(pt[0], bool) or isinstance(pt[1], bool):
            raise WookLiveError(
                code="INVALID_LAYOUT",
                message=f"seat_id={seat_id}의 polygon 좌표는 숫자여야 합니다.",
                fatal=True,
            )
        try:
            nx, ny = float(pt[0]), float(pt[1])
        except (TypeError, ValueError) as exc:
            raise WookLiveError(
                code="INVALID_LAYOUT",
                message=f"seat_id={seat_id}의 polygon 좌표는 숫자여야 합니다.",
                fatal=True,
            ) from exc
        if not (isfinite(nx) and isfinite(ny)) or not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            raise WookLiveError(
                code="INVALID_LAYOUT",
                message=f"seat_id={seat_id}의 polygon은 [0, 1] 범위의 정규화 좌표여야 합니다.",
                fatal=True,
            )
        norm_poly.append([round(nx, 6), round(ny, 6)])
    return norm_poly


def resolve_live_parking_seats(
    context: LiveParkingContext,
    source_width: int,
    source_height: int,
) -> list[LiveResolvedSeat]:
    """정규화 주차면 좌표를 현재 영상 해상도로 변환하고 다각형 유효성을 검증한다."""
    if source_width <= 0 or source_height <= 0:
        raise WookLiveError(
            code="INVALID_VIDEO",
            message="영상 해상도가 올바르지 않습니다.",
            fatal=True,
        )
    resolved: list[LiveResolvedSeat] = []
    for seat in context.seats:
        pts_px = np.array(
            [[pt[0] * source_width, pt[1] * source_height] for pt in seat.polygon_norm],
            dtype=np.float32,
        )
        area = float(hoonseok_service.area_of(pts_px))
        if area <= 1.0:
            raise WookLiveError(
                code="INVALID_LAYOUT",
                message=f"seat_id={seat.seat_id}({seat.seat_no}) 다각형 면적이 유효하지 않습니다.",
                fatal=True,
            )
        x1, y1, x2, y2 = (float(v) for v in hoonseok_service.bounds(pts_px))
        resolved.append(
            LiveResolvedSeat(
                seat_id=seat.seat_id,
                seat_no=seat.seat_no,
                polygon_px=pts_px,
                polygon_norm=[list(pt) for pt in seat.polygon_norm],
                box_px=(x1, y1, x2, y2),
                area_px=area,
            )
        )
    return resolved


def normalize_bbox(box: Box, width: int, height: int) -> list[float]:
    """원본 픽셀 박스 [x1, y1, x2, y2]를 0~1 정규화 좌표로 변환한다."""
    w = float(max(1, width))
    h = float(max(1, height))
    x1 = max(0.0, min(1.0, float(box[0]) / w))
    y1 = max(0.0, min(1.0, float(box[1]) / h))
    x2 = max(x1, min(1.0, float(box[2]) / w))
    y2 = max(y1, min(1.0, float(box[3]) / h))
    return [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)]


def sanitize_live_score(value: Any) -> float | None:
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


def build_live_confidence(
    *,
    vehicle_detection: Any = None,
    plate_detection: Any = None,
    ocr_vote_agreement: Any = None,
) -> dict[str, float | None]:
    """실제 관측 근거만 구분해 담는 confidence 객체를 생성한다 (근거 없으면 None)."""
    return {
        "vehicle_detection": sanitize_live_score(vehicle_detection),
        "plate_detection": sanitize_live_score(plate_detection),
        "ocr_vote_agreement": sanitize_live_score(ocr_vote_agreement),
    }
