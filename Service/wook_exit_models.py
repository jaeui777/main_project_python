"""Wook 출차하기 전용 설정, 오류, exit_context 검증, 단일 겹침률 계산 및 좌표·신뢰도 유틸."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import isfinite
from typing import Any, Literal

import numpy as np

from Service import hoonseok_service
from Service.wook_live_models import normalize_bbox, sanitize_live_score

ExitAnalysisStatus = Literal["PARKED", "EXITING"]
OccupancyStatus = Literal["OCCUPIED", "EMPTY"]
Box = tuple[float, float, float, float]
Point = tuple[float, float]

EPS = 1e-6

# 초기 DB-영상 불일치/모호성 및 점유 상태 초기화 오류 계약
INITIAL_STATE_MISMATCH_CODE = "INITIAL_STATE_MISMATCH"
INITIAL_STATE_MISMATCH_MESSAGE = "출차영상을 확인해주세요"
OCCUPANCY_INIT_REQUIRED_CODE = "OCCUPANCY_INIT_REQUIRED"

# 출차 영상 처리 기본 간격 (기존 실시간 주차 분석과 동일한 CPU 부하 수준)
DEFAULT_EXIT_PROCESS_INTERVAL_MS = 200
DEFAULT_EXIT_PROGRESS_INTERVAL_MS = 1000


class WookExitError(RuntimeError):
    """출차 분석 NDJSON 스트림에서 구조화된 error 이벤트로 전달할 예외."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        fatal: bool = True,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fatal = fatal
        self.details = details

    def to_event_data(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "fatal": self.fatal,
        }
        if self.details:
            payload["details"] = self.details
        return payload


class WookExitDisconnected(Exception):
    """Spring upstream 연결 종료(명시적 취소 등) 시 체크포인트에서 분석을 즉시 중단하기 위한 예외."""


@dataclass(frozen=True)
class WookExitConfig:
    """출차하기 전용 초기 검증·추적·재연결·완전 이탈 기준의 단일 관리 설정."""

    # 영상 처리·진행률 보고 간격
    process_interval_ms: int = DEFAULT_EXIT_PROCESS_INTERVAL_MS
    progress_interval_ms: int = DEFAULT_EXIT_PROGRESS_INTERVAL_MS

    # 초기 검증 구간 (짧고 제한된 초기 관측 프레임 수 + 단일 프레임 오탐 억제 기준)
    initial_validation_frames: int = 3
    initial_min_presence_frames: int = 2
    initial_match_min_overlap: float = 0.50
    initial_ambiguous_seat_overlap: float = 0.20
    initial_empty_seat_max_overlap: float = 0.20

    # 완전 이탈 기준: 기존 30% 돌출 기준이 아닌, 원래 주차면과의 교차가 없는 상태(수치 연산 epsilon만 허용)
    departure_overlap_epsilon: float = 1e-4

    # 추적·보수적 재연결·소멸 기준
    lost_grace_sec: float = 0.60
    relink_limit_sec: float = 1.50
    parked_seat_relink_limit_sec: float = 3.00
    track_disappear_sec: float = 1.20
    track_buffer_sec: float = 1.20
    move_px: float = 12.0
    max_track_jump_scale: float = 2.50

    # 차량 탐지 및 중복 트랙 억제 (car_seg.onnx + SessionByteTracker 요청별 독립 파라미터)
    vehicle_conf_high: float = 0.25
    vehicle_conf_low: float = 0.10
    vehicle_conf_new: float = 0.40
    duplicate_track_iou: float = 0.75


DEFAULT_WOOK_EXIT_CONFIG = WookExitConfig()


@dataclass(frozen=True)
class ExitContextSeat:
    seat_id: int
    seat_no: str
    polygon_norm: list[list[float]]
    occupancy_status: OccupancyStatus
    parking_record_id: int | None
    vehicle_id: int | None
    plate: str | None
    record_status: str | None


@dataclass(frozen=True)
class WookExitContext:
    zone_id: int
    reference_width: float | None
    reference_height: float | None
    seats: tuple[ExitContextSeat, ...]


@dataclass(frozen=True)
class ResolvedExitSeat:
    seat_id: int
    seat_no: str
    polygon_px: np.ndarray  # (N, 2) float32 현재 영상 픽셀 좌표
    polygon_norm: list[list[float]]  # [[x_norm, y_norm], ...] 0~1 정규화 좌표
    box_px: Box
    area_px: float
    occupancy_status: OccupancyStatus
    parking_record_id: int | None
    vehicle_id: int | None
    plate: str | None
    record_status: str | None

    @property
    def is_occupied(self) -> bool:
        return self.occupancy_status == "OCCUPIED"


@dataclass(frozen=True)
class SeatOverlapResult:
    """단일 겹침률 정의 결과: overlap_ratio = 교차 면적 / 차량 관측 박스 면적."""

    intersection_area_px: float
    vehicle_area_px: float
    overlap_ratio: float


def compute_seat_overlap(
    vehicle_box_px: Box,
    seat: ResolvedExitSeat,
    source_width: int,
    source_height: int,
) -> SeatOverlapResult:
    """실제 관측 차량 박스(화면 경계 클리핑)와 원래 주차면 다각형의 교차 면적 및 겹침률을 계산한다.

    겹침률 정의(단일 기준):
        overlap_ratio = intersection_area(vehicle_box_clipped, seat.polygon_px) / area(vehicle_box_clipped)
    좌표 기준:
        현재 영상 해상도(source_width x source_height)의 픽셀 좌표로 통일한다.
    """
    vx1 = max(0.0, min(float(source_width), float(vehicle_box_px[0])))
    vy1 = max(0.0, min(float(source_height), float(vehicle_box_px[1])))
    vx2 = max(0.0, min(float(source_width), float(vehicle_box_px[2])))
    vy2 = max(0.0, min(float(source_height), float(vehicle_box_px[3])))
    vehicle_area = max(0.0, vx2 - vx1) * max(0.0, vy2 - vy1)
    if vehicle_area <= EPS or seat.area_px <= EPS:
        return SeatOverlapResult(0.0, vehicle_area, 0.0)

    sx1, sy1, sx2, sy2 = seat.box_px
    if vx2 <= sx1 or sx2 <= vx1 or vy2 <= sy1 or sy2 <= vy1:
        return SeatOverlapResult(0.0, vehicle_area, 0.0)

    clipped = hoonseok_service.clip_polygon(seat.polygon_px, (vx1, vy1, vx2, vy2))
    inter_area = min(max(0.0, float(hoonseok_service.area_of(clipped))), vehicle_area, seat.area_px)
    if inter_area <= 0.0:
        return SeatOverlapResult(0.0, vehicle_area, 0.0)

    ratio = max(0.0, min(1.0, inter_area / vehicle_area))
    return SeatOverlapResult(inter_area, vehicle_area, ratio)


def _validate_positive_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise WookExitError(
            code="INVALID_CONTEXT",
            message=f"{field_name}는 양의 정수여야 합니다.",
            fatal=True,
        )
    return value


def _validate_optional_positive_number(value: Any, *, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WookExitError(
            code="INVALID_CONTEXT",
            message=f"exit_context.{field_name}는 양수여야 합니다.",
            fatal=True,
        )
    num = float(value)
    if not isfinite(num) or num <= 0.0:
        raise WookExitError(
            code="INVALID_CONTEXT",
            message=f"exit_context.{field_name}는 유한한 양수여야 합니다.",
            fatal=True,
        )
    return num


def _parse_normalized_polygon(raw_poly: Any, *, seat_id: int) -> list[list[float]]:
    if not isinstance(raw_poly, list) or len(raw_poly) < 3:
        raise WookExitError(
            code="INVALID_CONTEXT",
            message=f"seat_id={seat_id}의 polygon은 최소 3개의 꼭짓점이 필요합니다.",
            fatal=True,
        )
    norm_poly: list[list[float]] = []
    for pt in raw_poly:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise WookExitError(
                code="INVALID_CONTEXT",
                message=f"seat_id={seat_id}의 polygon 꼭짓점 형식이 올바르지 않습니다.",
                fatal=True,
            )
        if isinstance(pt[0], bool) or isinstance(pt[1], bool):
            raise WookExitError(
                code="INVALID_CONTEXT",
                message=f"seat_id={seat_id}의 polygon 좌표는 숫자여야 합니다.",
                fatal=True,
            )
        try:
            nx, ny = float(pt[0]), float(pt[1])
        except (TypeError, ValueError) as exc:
            raise WookExitError(
                code="INVALID_CONTEXT",
                message=f"seat_id={seat_id}의 polygon 좌표는 숫자여야 합니다.",
                fatal=True,
            ) from exc
        if not (isfinite(nx) and isfinite(ny)) or not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            raise WookExitError(
                code="INVALID_CONTEXT",
                message=f"seat_id={seat_id}의 polygon은 [0, 1] 범위의 정규화 좌표여야 합니다.",
                fatal=True,
            )
        norm_poly.append([round(nx, 6), round(ny, 6)])
    return norm_poly


def parse_exit_context(raw: str | None) -> WookExitContext:
    """exit_context JSON 문자열을 엄격히 검증한다.

    중복 ID, 잘못된 정규화 좌표, 점유/빈 면 관계 누락·모순이 있으면 치명 오류를 발생시킨다.
    임의 주차면이나 가짜 번호판은 생성하지 않는다.
    """
    if raw is None or not raw.strip():
        raise WookExitError(
            code="INVALID_CONTEXT",
            message="출차 영상 분석에는 exit_context JSON이 필요합니다.",
            fatal=True,
        )
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise WookExitError(
            code="INVALID_CONTEXT",
            message=f"exit_context JSON 형식이 올바르지 않습니다: {exc.msg}",
            fatal=True,
        ) from exc
    if not isinstance(data, dict):
        raise WookExitError(
            code="INVALID_CONTEXT",
            message="exit_context는 JSON 객체여야 합니다.",
            fatal=True,
        )

    zone_id = _validate_positive_int(data.get("zone_id"), field_name="exit_context.zone_id")
    ref_w = _validate_optional_positive_number(data.get("reference_width"), field_name="reference_width")
    ref_h = _validate_optional_positive_number(data.get("reference_height"), field_name="reference_height")

    raw_seats = data.get("seats")
    if not isinstance(raw_seats, list) or not raw_seats:
        raise WookExitError(
            code="INVALID_CONTEXT",
            message="exit_context.seats는 비어 있지 않은 전체 주차면 목록이어야 합니다.",
            fatal=True,
        )

    seats: list[ExitContextSeat] = []
    unknown_seats: list[dict[str, Any]] = []
    seen_seat_ids: set[int] = set()
    seen_seat_nos: set[str] = set()
    seen_record_ids: set[int] = set()
    seen_vehicle_ids: set[int] = set()
    seen_plates: set[str] = set()

    for item in raw_seats:
        if not isinstance(item, dict):
            raise WookExitError(
                code="INVALID_CONTEXT",
                message="exit_context.seats 항목은 객체여야 합니다.",
                fatal=True,
            )

        sid = _validate_positive_int(item.get("seat_id"), field_name="exit_context.seats[].seat_id")
        if sid in seen_seat_ids:
            raise WookExitError(
                code="INVALID_CONTEXT",
                message=f"exit_context.seats에 중복된 seat_id({sid})가 있습니다.",
                fatal=True,
            )

        raw_seat_no = item.get("seat_no")
        if not isinstance(raw_seat_no, str) or not raw_seat_no.strip():
            raise WookExitError(
                code="INVALID_CONTEXT",
                message=f"seat_id={sid}의 seat_no가 비어 있습니다.",
                fatal=True,
            )
        seat_no = raw_seat_no.strip()
        if seat_no in seen_seat_nos:
            raise WookExitError(
                code="INVALID_CONTEXT",
                message=f"exit_context.seats에 중복된 seat_no({seat_no})가 있습니다.",
                fatal=True,
            )

        seat_zone_id = item.get("zone_id")
        if seat_zone_id is not None:
            if isinstance(seat_zone_id, bool) or not isinstance(seat_zone_id, int) or seat_zone_id != zone_id:
                raise WookExitError(
                    code="INVALID_CONTEXT",
                    message=f"seat_id={sid}의 zone_id({seat_zone_id})가 exit_context.zone_id({zone_id})와 일치하지 않습니다.",
                    fatal=True,
                )

        poly_norm = _parse_normalized_polygon(item.get("polygon"), seat_id=sid)

        raw_occ = item.get("occupancy_status")
        if not isinstance(raw_occ, str) or not raw_occ.strip():
            raise WookExitError(
                code="INVALID_CONTEXT",
                message=f"seat_id={sid}의 occupancy_status가 비어 있습니다.",
                fatal=True,
            )
        occ_norm = raw_occ.strip().upper()
        if occ_norm == "UNKNOWN":
            seen_seat_ids.add(sid)
            seen_seat_nos.add(seat_no)
            unknown_seats.append(
                {
                    "seat_id": sid,
                    "seat_no": seat_no,
                    "occupancy_status": "UNKNOWN",
                }
            )
            continue
        if occ_norm == "OCCUPIED":
            occupancy_status: OccupancyStatus = "OCCUPIED"
        elif occ_norm in {"EMPTY", "AVAILABLE"}:
            occupancy_status = "EMPTY"
        else:
            raise WookExitError(
                code="INVALID_CONTEXT",
                message=f"seat_id={sid}의 occupancy_status({raw_occ})가 유효하지 않습니다.",
                fatal=True,
            )

        raw_record_id = item.get("parking_record_id")
        raw_vehicle_id = item.get("vehicle_id")
        raw_plate = item.get("plate")
        raw_record_status = item.get("record_status")

        if occupancy_status == "OCCUPIED":
            record_id = _validate_positive_int(
                raw_record_id,
                field_name=f"seat_id={sid}.parking_record_id",
            )
            vehicle_id = _validate_positive_int(
                raw_vehicle_id,
                field_name=f"seat_id={sid}.vehicle_id",
            )
            if not isinstance(raw_plate, str) or not raw_plate.strip():
                raise WookExitError(
                    code="INVALID_CONTEXT",
                    message=f"점유 면 seat_id={sid}의 plate가 누락되었습니다.",
                    fatal=True,
                )
            plate = raw_plate.strip()

            if not isinstance(raw_record_status, str) or raw_record_status.strip().upper() != "PARKED":
                raise WookExitError(
                    code="INVALID_CONTEXT",
                    message=f"점유 면 seat_id={sid}의 record_status는 PARKED여야 합니다.",
                    fatal=True,
                )
            record_status = "PARKED"

            if record_id in seen_record_ids:
                raise WookExitError(
                    code="INVALID_CONTEXT",
                    message=f"exit_context.seats에 중복된 parking_record_id({record_id})가 있습니다.",
                    fatal=True,
                )
            if vehicle_id in seen_vehicle_ids:
                raise WookExitError(
                    code="INVALID_CONTEXT",
                    message=f"exit_context.seats에 중복된 vehicle_id({vehicle_id})가 있습니다.",
                    fatal=True,
                )
            if plate in seen_plates:
                raise WookExitError(
                    code="INVALID_CONTEXT",
                    message=f"exit_context.seats에 중복된 plate({plate})가 있습니다.",
                    fatal=True,
                )
            seen_record_ids.add(record_id)
            seen_vehicle_ids.add(vehicle_id)
            seen_plates.add(plate)
        else:
            if (
                raw_record_id is not None
                or raw_vehicle_id is not None
                or raw_plate is not None
                or raw_record_status is not None
            ):
                raise WookExitError(
                    code="INVALID_CONTEXT",
                    message=f"빈 면 seat_id={sid}의 parking_record_id·vehicle_id·plate·record_status는 null이어야 합니다.",
                    fatal=True,
                )
            record_id = None
            vehicle_id = None
            plate = None
            record_status = None

        seen_seat_ids.add(sid)
        seen_seat_nos.add(seat_no)
        seats.append(
            ExitContextSeat(
                seat_id=sid,
                seat_no=seat_no,
                polygon_norm=poly_norm,
                occupancy_status=occupancy_status,
                parking_record_id=record_id,
                vehicle_id=vehicle_id,
                plate=plate,
                record_status=record_status,
            )
        )

    if unknown_seats:
        seat_labels = ", ".join(f"{entry['seat_no']}(seat_id={entry['seat_id']})" for entry in unknown_seats)
        raise WookExitError(
            code=OCCUPANCY_INIT_REQUIRED_CODE,
            message=(
                f"점유 상태 초기화가 필요한 주차면이 있어 출차 분석을 시작할 수 없습니다"
                f"(occupancy_status=UNKNOWN): {seat_labels}"
            ),
            fatal=True,
            details={
                "zone_id": zone_id,
                "unknown_seats": unknown_seats,
            },
        )

    return WookExitContext(
        zone_id=zone_id,
        reference_width=ref_w,
        reference_height=ref_h,
        seats=tuple(seats),
    )


def resolve_exit_seats(
    context: WookExitContext,
    source_width: int,
    source_height: int,
) -> list[ResolvedExitSeat]:
    """정규화 주차면 좌표를 현재 영상 해상도로 변환하고 다각형 면적 유효성을 검증한다."""
    if source_width <= 0 or source_height <= 0:
        raise WookExitError(
            code="INVALID_VIDEO",
            message="영상 해상도가 올바르지 않습니다.",
            fatal=True,
        )
    resolved: list[ResolvedExitSeat] = []
    for seat in context.seats:
        pts_px = np.array(
            [[pt[0] * source_width, pt[1] * source_height] for pt in seat.polygon_norm],
            dtype=np.float32,
        )
        area = float(hoonseok_service.area_of(pts_px))
        if area <= 1.0:
            raise WookExitError(
                code="INVALID_CONTEXT",
                message=f"seat_id={seat.seat_id}({seat.seat_no}) 다각형 면적이 유효하지 않습니다.",
                fatal=True,
            )
        x1, y1, x2, y2 = (float(v) for v in hoonseok_service.bounds(pts_px))
        resolved.append(
            ResolvedExitSeat(
                seat_id=seat.seat_id,
                seat_no=seat.seat_no,
                polygon_px=pts_px,
                polygon_norm=[list(pt) for pt in seat.polygon_norm],
                box_px=(x1, y1, x2, y2),
                area_px=area,
                occupancy_status=seat.occupancy_status,
                parking_record_id=seat.parking_record_id,
                vehicle_id=seat.vehicle_id,
                plate=seat.plate,
                record_status=seat.record_status,
            )
        )
    return resolved


def build_exit_confidence(
    *,
    vehicle_detection: Any,
    initial_seat_overlap: Any,
    current_seat_overlap: Any,
) -> dict[str, float | None]:
    """실제 관측 값만 담는 출차 confidence 객체 (OCR 신뢰도·가짜 정확도 미생성)."""
    return {
        "vehicle_detection": sanitize_live_score(vehicle_detection),
        "initial_seat_overlap": sanitize_live_score(initial_seat_overlap),
        "current_seat_overlap": sanitize_live_score(current_seat_overlap),
    }


def build_initial_binding_confidence(
    *,
    vehicle_detection: Any,
    initial_seat_overlap: Any,
) -> dict[str, float | None]:
    """초기 연결 검증 bindings용 실제 관측 confidence 객체."""
    return {
        "vehicle_detection": sanitize_live_score(vehicle_detection),
        "initial_seat_overlap": sanitize_live_score(initial_seat_overlap),
    }


__all__ = [
    "Box",
    "DEFAULT_EXIT_PROCESS_INTERVAL_MS",
    "DEFAULT_EXIT_PROGRESS_INTERVAL_MS",
    "DEFAULT_WOOK_EXIT_CONFIG",
    "EPS",
    "ExitAnalysisStatus",
    "ExitContextSeat",
    "INITIAL_STATE_MISMATCH_CODE",
    "INITIAL_STATE_MISMATCH_MESSAGE",
    "OCCUPANCY_INIT_REQUIRED_CODE",
    "OccupancyStatus",
    "Point",
    "ResolvedExitSeat",
    "SeatOverlapResult",
    "WookExitConfig",
    "WookExitContext",
    "WookExitDisconnected",
    "WookExitError",
    "build_exit_confidence",
    "build_initial_binding_confidence",
    "compute_seat_overlap",
    "normalize_bbox",
    "parse_exit_context",
    "resolve_exit_seats",
    "sanitize_live_score",
]
