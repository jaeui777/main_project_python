"""Admin 주차하기 전용 독립 영상 분석 엔진.

번호판 매칭 + 주차하기(V2) 분석 흐름과 핵심 실행 루프, 옵션, 트래커, 차량 상태를 분리하여
요청별로 완전 격리된 주차 영상 분석을 수행한다.
모델 캐시 로더·영상 입출력·기하학 계산 같은 저수준 유틸만 재사용한다.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
from math import dist, hypot, isfinite
import time
from typing import Any, BinaryIO, Literal, Protocol

import cv2
import lap
import numpy as np

from Service import hoonseok_service, parking_seat_service
from Service.plate_video_io import InvalidVideoError, open_video, stage_video
from Service.wook_analysis_service_v2 import (
    ParkingEngine,
    V2AnalysisError,
    VehicleBoxDetection,
    get_slot_model as _shared_get_slot_model,
    model_device_info_from_session,
)
from Service.wook_parking_analyzer_v2 import (
    get_parking_vehicle_detector as _shared_get_parking_vehicle_detector,
)

ParkingOnlyStatus = Literal["NOT_PARKED", "PARKED", "WRONG_PARKING"]
Box = tuple[float, float, float, float]
Point = tuple[float, float]
EPS = 1e-6

DEFAULT_VEHICLE_RETENTION_SEC = 1.2
MIN_LOW_LEVEL_RETENTION_SEC = 0.3
MAX_LOW_LEVEL_RETENTION_SEC = 5.0


class WookParkingOnlyError(RuntimeError):
    """주차하기 전용 분석에서 구조화된 오류 이벤트로 전달할 예외."""

    def __init__(self, *, stage: str, code: str, message: str, fatal: bool = True) -> None:
        super().__init__(message)
        self.stage = stage
        self.code = code
        self.message = message
        self.fatal = fatal

    def to_event_data(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "code": self.code,
            "message": self.message,
            "fatal": self.fatal,
        }


class ParkingOnlyEventEmitter(Protocol):
    """주차하기 전용 엔진이 어댑터로 이벤트를 전달하는 인터페이스."""

    def checkpoint(self) -> None: ...

    def emit(self, event_type: str, data: dict[str, Any], *, video_time_sec: float = 0.0) -> None: ...


# =====================================================================
# 저수준 모델 로더 래퍼 (공용 ONNX 캐시만 안전하게 재사용)
# =====================================================================
def get_parking_only_vehicle_detector() -> tuple[Any, bool]:
    """car_seg.onnx 공용 캐시를 재사용하되 실패 시 전용 오류로 변환한다."""
    try:
        return _shared_get_parking_vehicle_detector()
    except V2AnalysisError as exc:
        raise WookParkingOnlyError(
            stage=exc.stage,
            code=exc.code,
            message=exc.message,
            fatal=exc.fatal,
        ) from exc


def get_parking_only_slot_model() -> tuple[hoonseok_service.Model, bool]:
    """slot.onnx 공용 캐시를 재사용하되 실패 시 전용 오류로 변환한다."""
    try:
        return _shared_get_slot_model()
    except V2AnalysisError as exc:
        raise WookParkingOnlyError(
            stage=exc.stage,
            code=exc.code,
            message=exc.message,
            fatal=exc.fatal,
        ) from exc


# =====================================================================
# 주차하기 전용 옵션 파서 및 검증
# =====================================================================
def _parse_json_object(raw: str | None, *, field_name: str, error_code: str) -> dict[str, Any]:
    if raw is None or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise WookParkingOnlyError(
            stage="request",
            code=error_code,
            message=f"{field_name} JSON 형식이 올바르지 않습니다: {exc.msg}",
            fatal=True,
        ) from exc
    if not isinstance(parsed, dict):
        raise WookParkingOnlyError(
            stage="request",
            code=error_code,
            message=f"{field_name}는 JSON 객체여야 합니다.",
            fatal=True,
        )
    return parsed


def _parse_float_option(
    options: dict[str, Any],
    key: str,
    default: float,
    lo: float,
    hi: float,
    *,
    strict_bounds: bool = False,
) -> float:
    value = options.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool):
        raise WookParkingOnlyError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 숫자여야 합니다.",
            fatal=True,
        )
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise WookParkingOnlyError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 숫자여야 합니다.",
            fatal=True,
        ) from exc
    if not isfinite(num):
        raise WookParkingOnlyError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 유한한 숫자여야 합니다.",
            fatal=True,
        )
    if strict_bounds and (num < lo or num > hi):
        raise WookParkingOnlyError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 {lo}~{hi} 범위여야 합니다.",
            fatal=True,
        )
    return max(lo, min(hi, num))


def _parse_int_option(options: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    value = options.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool) or isinstance(value, float):
        raise WookParkingOnlyError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 정수여야 합니다.",
            fatal=True,
        )
    try:
        num = int(value)
    except (TypeError, ValueError) as exc:
        raise WookParkingOnlyError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 정수여야 합니다.",
            fatal=True,
        ) from exc
    return max(lo, min(hi, num))


@dataclass(frozen=True)
class WookParkingOnlyOptions:
    """주차하기 전용 옵션. 번호판 프레임 옵션은 받지 않으며 차량 유지 시간만 반영한다."""

    track_interval_sec: float = 0.20
    parking_check_interval_sec: float = 0.40
    entry_confirm_sec: float = 0.50
    parking_confirm_sec: float = 2.00
    leave_confirm_sec: float = 0.80
    lost_grace_sec: float = 0.40
    relink_limit_sec: float = DEFAULT_VEHICLE_RETENTION_SEC
    candidate_expire_sec: float = 0.40
    track_buffer_sec: float = DEFAULT_VEHICLE_RETENTION_SEC
    move_px: float = 12.0
    min_overlap: float = hoonseok_service.MIN_OVERLAP
    two_slot_overlap: float = hoonseok_service.TWO_SLOT_OVERLAP
    overline_ratio: float = hoonseok_service.OVERLINE_RATIO
    layout_scan_frames: int = 3
    vehicle_conf_high: float = 0.25
    vehicle_conf_low: float = 0.10
    vehicle_conf_new: float = 0.40
    metrics_interval_sec: float = 2.0

    @classmethod
    def from_raw(cls, raw: str | None) -> WookParkingOnlyOptions:
        data = _parse_json_object(raw, field_name="options", error_code="INVALID_OPTIONS")
        confirm_key = "parking_confirm_sec" if "parking_confirm_sec" in data else "stop_confirm_sec"
        return cls(
            track_interval_sec=_parse_float_option(data, "track_interval_sec", cls.track_interval_sec, 0.03, 1.0),
            parking_check_interval_sec=_parse_float_option(
                data, "parking_check_interval_sec", cls.parking_check_interval_sec, 0.10, 2.0
            ),
            entry_confirm_sec=_parse_float_option(data, "entry_confirm_sec", cls.entry_confirm_sec, 0.10, 3.0),
            parking_confirm_sec=_parse_float_option(data, confirm_key, cls.parking_confirm_sec, 0.40, 10.0),
            leave_confirm_sec=_parse_float_option(data, "leave_confirm_sec", cls.leave_confirm_sec, 0.20, 5.0),
            lost_grace_sec=_parse_float_option(data, "lost_grace_sec", cls.lost_grace_sec, 0.10, 3.0),
            relink_limit_sec=_parse_float_option(
                data,
                "relink_limit_sec",
                cls.relink_limit_sec,
                MIN_LOW_LEVEL_RETENTION_SEC,
                MAX_LOW_LEVEL_RETENTION_SEC,
                strict_bounds=True,
            ),
            candidate_expire_sec=_parse_float_option(
                data, "candidate_expire_sec", cls.candidate_expire_sec, 0.10, 3.0
            ),
            track_buffer_sec=_parse_float_option(
                data,
                "track_buffer_sec",
                cls.track_buffer_sec,
                MIN_LOW_LEVEL_RETENTION_SEC,
                MAX_LOW_LEVEL_RETENTION_SEC,
                strict_bounds=True,
            ),
            move_px=_parse_float_option(data, "move_px", cls.move_px, 2.0, 80.0),
            min_overlap=_parse_float_option(data, "min_overlap", cls.min_overlap, 0.03, 0.50),
            two_slot_overlap=_parse_float_option(data, "two_slot_overlap", cls.two_slot_overlap, 0.10, 0.50),
            overline_ratio=_parse_float_option(data, "overline_ratio", cls.overline_ratio, 0.10, 0.70),
            layout_scan_frames=_parse_int_option(data, "layout_scan_frames", cls.layout_scan_frames, 1, 8),
            vehicle_conf_high=_parse_float_option(data, "vehicle_conf_high", cls.vehicle_conf_high, 0.10, 0.90),
            vehicle_conf_low=_parse_float_option(data, "vehicle_conf_low", cls.vehicle_conf_low, 0.05, 0.50),
            vehicle_conf_new=_parse_float_option(data, "vehicle_conf_new", cls.vehicle_conf_new, 0.10, 0.90),
            metrics_interval_sec=_parse_float_option(data, "metrics_interval_sec", cls.metrics_interval_sec, 0.50, 30.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_interval_sec": self.track_interval_sec,
            "parking_check_interval_sec": self.parking_check_interval_sec,
            "entry_confirm_sec": self.entry_confirm_sec,
            "parking_confirm_sec": self.parking_confirm_sec,
            "stop_confirm_sec": self.parking_confirm_sec,
            "leave_confirm_sec": self.leave_confirm_sec,
            "lost_grace_sec": self.lost_grace_sec,
            "relink_limit_sec": self.relink_limit_sec,
            "candidate_expire_sec": self.candidate_expire_sec,
            "track_buffer_sec": self.track_buffer_sec,
            "move_px": self.move_px,
            "min_overlap": self.min_overlap,
            "two_slot_overlap": self.two_slot_overlap,
            "overline_ratio": self.overline_ratio,
            "layout_scan_frames": self.layout_scan_frames,
            "vehicle_conf_high": self.vehicle_conf_high,
            "vehicle_conf_low": self.vehicle_conf_low,
            "vehicle_conf_new": self.vehicle_conf_new,
            "metrics_interval_sec": self.metrics_interval_sec,
        }


# =====================================================================
# 주차하기 전용 컨텍스트 및 배치 해석
# =====================================================================
@dataclass(frozen=True)
class WookParkingOnlyContextSeat:
    seat_id: int
    seat_no: str
    canonical_no: str
    canonical_key: str


@dataclass(frozen=True)
class WookParkingOnlyResolvedSeat:
    seat_id: int
    seat_no: str
    canonical_no: str
    polygon_px: np.ndarray
    polygon_norm: list[list[float]]
    box_px: Box
    area_px: float


@dataclass(frozen=True)
class WookParkingOnlyContext:
    zone_id: int
    seats: tuple[WookParkingOnlyContextSeat, ...]
    layout: dict[str, Any] | None


def _normalize_canonical_no(value: Any) -> str:
    text = str(value).strip()
    if not text:
        return ""
    if text.isdigit():
        return f"{int(text):02d}"
    return text.upper()


def parse_wook_parking_only_context(raw: str | None) -> WookParkingOnlyContext:
    if raw is None or not raw.strip():
        raise WookParkingOnlyError(
            stage="request",
            code="INVALID_CONTEXT",
            message="주차 분석에는 context JSON이 필요합니다.",
            fatal=True,
        )
    data = _parse_json_object(raw, field_name="context", error_code="INVALID_CONTEXT")
    zone_id = data.get("zone_id")
    if isinstance(zone_id, bool) or not isinstance(zone_id, int):
        raise WookParkingOnlyError(
            stage="request",
            code="INVALID_CONTEXT",
            message="context.zone_id는 정수여야 합니다.",
            fatal=True,
        )
    raw_seats = data.get("seats")
    if not isinstance(raw_seats, list) or not raw_seats:
        raise WookParkingOnlyError(
            stage="request",
            code="INVALID_CONTEXT",
            message="context.seats는 비어 있지 않은 주차면 목록이어야 합니다.",
            fatal=True,
        )

    seats: list[WookParkingOnlyContextSeat] = []
    seen_ids: set[int] = set()
    seen_canonical: set[str] = set()
    for item in raw_seats:
        if not isinstance(item, dict):
            raise WookParkingOnlyError(
                stage="request",
                code="INVALID_CONTEXT",
                message="context.seats 항목은 객체여야 합니다.",
                fatal=True,
            )
        sid = item.get("seat_id")
        seat_no = item.get("seat_no")
        canonical_no = item.get("canonical_no")
        if isinstance(sid, bool) or not isinstance(sid, int) or sid <= 0:
            raise WookParkingOnlyError(
                stage="request",
                code="INVALID_CONTEXT",
                message="context.seats[].seat_id는 양의 정수여야 합니다.",
                fatal=True,
            )
        if not isinstance(seat_no, str) or not seat_no.strip():
            raise WookParkingOnlyError(
                stage="request",
                code="INVALID_CONTEXT",
                message=f"seat_id={sid}의 seat_no가 비어 있습니다.",
                fatal=True,
            )
        canonical_key = _normalize_canonical_no(canonical_no)
        if not canonical_key:
            raise WookParkingOnlyError(
                stage="request",
                code="INVALID_CONTEXT",
                message=f"seat_id={sid}의 canonical_no가 비어 있습니다.",
                fatal=True,
            )
        if sid in seen_ids:
            raise WookParkingOnlyError(
                stage="request",
                code="INVALID_CONTEXT",
                message=f"context.seats에 중복된 seat_id({sid})가 있습니다.",
                fatal=True,
            )
        if canonical_key in seen_canonical:
            raise WookParkingOnlyError(
                stage="request",
                code="INVALID_CONTEXT",
                message=f"context.seats에 중복된 canonical_no({canonical_no})가 있습니다.",
                fatal=True,
            )
        seen_ids.add(sid)
        seen_canonical.add(canonical_key)
        seats.append(
            WookParkingOnlyContextSeat(
                seat_id=sid,
                seat_no=seat_no.strip(),
                canonical_no=str(canonical_no).strip(),
                canonical_key=canonical_key,
            )
        )

    layout = data.get("layout")
    if layout is not None and not isinstance(layout, dict):
        raise WookParkingOnlyError(
            stage="request",
            code="INVALID_LAYOUT",
            message="context.layout은 객체 또는 null이어야 합니다.",
            fatal=True,
        )
    return WookParkingOnlyContext(zone_id=zone_id, seats=tuple(seats), layout=layout)


def _make_resolved_seat(
    seat: WookParkingOnlyContextSeat,
    poly_norm: list[list[float]],
    width: int,
    height: int,
) -> WookParkingOnlyResolvedSeat:
    pts_px = np.array([[pt[0] * width, pt[1] * height] for pt in poly_norm], dtype=np.float32)
    area = float(hoonseok_service.area_of(pts_px))
    if area <= 1.0:
        raise WookParkingOnlyError(
            stage="layout",
            code="INVALID_LAYOUT",
            message=f"seat_id={seat.seat_id}({seat.seat_no}) 다각형 면적이 유효하지 않습니다.",
            fatal=True,
        )
    x1, y1, x2, y2 = (float(v) for v in hoonseok_service.bounds(pts_px))
    return WookParkingOnlyResolvedSeat(
        seat_id=seat.seat_id,
        seat_no=seat.seat_no,
        canonical_no=seat.canonical_no,
        polygon_px=pts_px,
        polygon_norm=poly_norm,
        box_px=(x1, y1, x2, y2),
        area_px=area,
    )


def _validate_and_scale_layout(
    context: WookParkingOnlyContext,
    frame_width: int,
    frame_height: int,
) -> list[WookParkingOnlyResolvedSeat]:
    layout = context.layout
    assert layout is not None
    layout_zone_id = layout.get("zone_id")
    if layout_zone_id is not None:
        if isinstance(layout_zone_id, bool) or not isinstance(layout_zone_id, int) or layout_zone_id != context.zone_id:
            raise WookParkingOnlyError(
                stage="layout",
                code="SEAT_MISMATCH",
                message=f"layout.zone_id({layout_zone_id})가 context.zone_id({context.zone_id})와 일치하지 않습니다.",
                fatal=True,
            )
    ref_w = layout.get("reference_width")
    ref_h = layout.get("reference_height")
    if ref_w is not None and (
        isinstance(ref_w, bool) or not isinstance(ref_w, (int, float)) or not isfinite(ref_w) or ref_w <= 0
    ):
        raise WookParkingOnlyError(
            stage="layout",
            code="INVALID_LAYOUT",
            message="layout.reference_width가 유효하지 않습니다.",
            fatal=True,
        )
    if ref_h is not None and (
        isinstance(ref_h, bool) or not isinstance(ref_h, (int, float)) or not isfinite(ref_h) or ref_h <= 0
    ):
        raise WookParkingOnlyError(
            stage="layout",
            code="INVALID_LAYOUT",
            message="layout.reference_height가 유효하지 않습니다.",
            fatal=True,
        )

    layout_seats = layout.get("seats")
    if not isinstance(layout_seats, list) or not layout_seats:
        raise WookParkingOnlyError(
            stage="layout",
            code="INVALID_LAYOUT",
            message="layout.seats가 비어 있거나 리스트가 아닙니다.",
            fatal=True,
        )

    expected_by_id = {seat.seat_id: seat for seat in context.seats}
    resolved: list[WookParkingOnlyResolvedSeat] = []
    seen_ids: set[int] = set()

    for item in layout_seats:
        if not isinstance(item, dict):
            raise WookParkingOnlyError(
                stage="layout",
                code="INVALID_LAYOUT",
                message="layout.seats 항목은 객체여야 합니다.",
                fatal=True,
            )
        sid = item.get("seat_id")
        if isinstance(sid, bool) or not isinstance(sid, int) or sid not in expected_by_id:
            raise WookParkingOnlyError(
                stage="layout",
                code="SEAT_MISMATCH",
                message=f"layout에 context.seats에 없는 seat_id({sid})가 포함되어 있습니다.",
                fatal=True,
            )
        if sid in seen_ids:
            raise WookParkingOnlyError(
                stage="layout",
                code="SEAT_MISMATCH",
                message=f"layout에 중복된 seat_id({sid})가 포함되어 있습니다.",
                fatal=True,
            )
        expected_seat = expected_by_id[sid]
        layout_seat_no = item.get("seat_no")
        if layout_seat_no is not None:
            if not isinstance(layout_seat_no, str) or layout_seat_no.strip() != expected_seat.seat_no:
                raise WookParkingOnlyError(
                    stage="layout",
                    code="SEAT_MISMATCH",
                    message=(
                        f"seat_id={sid}의 seat_no가 일치하지 않습니다 "
                        f"(context={expected_seat.seat_no}, layout={layout_seat_no})."
                    ),
                    fatal=True,
                )
        layout_canonical = _normalize_canonical_no(item.get("canonical_no"))
        if layout_canonical and layout_canonical != expected_seat.canonical_key:
            raise WookParkingOnlyError(
                stage="layout",
                code="SEAT_MISMATCH",
                message=(
                    f"seat_id={sid}의 canonical_no가 일치하지 않습니다 "
                    f"(context={expected_seat.canonical_no}, layout={item.get('canonical_no')})."
                ),
                fatal=True,
            )

        raw_poly = item.get("polygon")
        if not isinstance(raw_poly, list) or len(raw_poly) < 3:
            raise WookParkingOnlyError(
                stage="layout",
                code="INVALID_LAYOUT",
                message=f"seat_id={sid}의 polygon은 최소 3개의 꼭짓점이 필요합니다.",
                fatal=True,
            )
        norm_poly: list[list[float]] = []
        for pt in raw_poly:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise WookParkingOnlyError(
                    stage="layout",
                    code="INVALID_LAYOUT",
                    message=f"seat_id={sid}의 polygon 꼭짓점 형식이 올바르지 않습니다.",
                    fatal=True,
                )
            try:
                nx, ny = float(pt[0]), float(pt[1])
            except (TypeError, ValueError) as exc:
                raise WookParkingOnlyError(
                    stage="layout",
                    code="INVALID_LAYOUT",
                    message=f"seat_id={sid}의 polygon 좌표는 숫자여야 합니다.",
                    fatal=True,
                ) from exc
            if not (isfinite(nx) and isfinite(ny)) or not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
                raise WookParkingOnlyError(
                    stage="layout",
                    code="INVALID_LAYOUT",
                    message=f"seat_id={sid}의 polygon은 [0, 1] 범위의 정규화 좌표여야 합니다.",
                    fatal=True,
                )
            norm_poly.append([round(nx, 6), round(ny, 6)])

        seen_ids.add(sid)
        resolved.append(_make_resolved_seat(expected_seat, norm_poly, frame_width, frame_height))

    if len(seen_ids) != len(expected_by_id):
        missing = sorted(set(expected_by_id) - seen_ids)
        raise WookParkingOnlyError(
            stage="layout",
            code="SEAT_MISMATCH",
            message=f"layout과 context.seats 개수가 일치하지 않습니다 (누락 seat_id={missing}).",
            fatal=True,
        )

    order = {seat.seat_id: idx for idx, seat in enumerate(context.seats)}
    resolved.sort(key=lambda item: order[item.seat_id])
    return resolved


def _assign_canonical_polygons(
    detections: list[hoonseok_service.Detection],
    width: int,
    height: int,
    *,
    apply_aisle_margin_filter: bool = True,
) -> dict[str, np.ndarray]:
    center_x = width / 2.0
    aisle_half = width * parking_seat_service.AISLE_HALF_WIDTH_FRACTION
    bottom_limit = height * (1.0 - parking_seat_service.BOTTOM_MARGIN_FRACTION)

    side_items: dict[str, list[tuple[float, float, np.ndarray]]] = {"left": [], "right": []}
    for det in sorted(detections, key=lambda item: item.score, reverse=True):
        pts = np.asarray(det.polygon, dtype=np.float32).reshape(-1, 2)
        if len(pts) < 3:
            continue
        poly = cv2.convexHull(pts).reshape(-1, 2)
        moments = cv2.moments(poly)
        area = float(moments["m00"])
        if area <= 0.0:
            continue
        cx = float(moments["m10"] / area)
        cy = float(moments["m01"] / area)

        if apply_aisle_margin_filter:
            if abs(cx - center_x) < aisle_half or float(pts[:, 1].max()) >= bottom_limit:
                continue

        side = "left" if cx < center_x else "right"
        existing_list = side_items[side]
        duplicate = any(
            cv2.intersectConvexConvex(poly, ex_poly)[0]
            >= parking_seat_service.DUPLICATE_OVERLAP * min(area, ex_area)
            for _, ex_area, ex_poly in existing_list
        )
        if not duplicate:
            existing_list.append((cy, area, poly))

    canonical_map: dict[str, np.ndarray] = {}
    for side, first_id in (("left", 1), ("right", parking_seat_service.MAX_BAYS_PER_SIDE + 1)):
        chosen = side_items[side][: parking_seat_service.MAX_BAYS_PER_SIDE]
        chosen.sort(key=lambda item: item[0], reverse=True)
        for bay_id, (_, _, poly) in enumerate(chosen, start=first_id):
            canonical_map[f"{bay_id:02d}"] = poly
    return canonical_map


def _detect_slot_halves(
    frame: np.ndarray,
    slot_model: hoonseok_service.Model,
) -> list[hoonseok_service.Detection]:
    height, width = frame.shape[:2]
    mid = width // 2
    combined: list[hoonseok_service.Detection] = []
    for start_x, stop_x in ((0, mid), (mid, width)):
        crop = frame[:, start_x:stop_x]
        if crop.size == 0:
            continue
        _, dets = hoonseok_service.detect(crop, "slot", slot_model)
        offset = np.array([start_x, 0.0], dtype=np.float32)
        box_offset = np.array([start_x, 0.0, start_x, 0.0], dtype=np.float32)
        for det in dets:
            combined.append(
                hoonseok_service.Detection(
                    source=det.source,
                    label=det.label,
                    score=det.score,
                    box=det.box + box_offset,
                    polygon=det.polygon + offset,
                )
            )
    return hoonseok_service.remove_duplicate_spaces(combined)


def _match_canonical_to_context(
    canonical_map: dict[str, np.ndarray],
    context: WookParkingOnlyContext,
    width: int,
    height: int,
) -> list[WookParkingOnlyResolvedSeat] | None:
    expected_keys = {seat.canonical_key for seat in context.seats}
    if set(canonical_map.keys()) != expected_keys:
        return None
    resolved: list[WookParkingOnlyResolvedSeat] = []
    for seat in context.seats:
        poly_px = canonical_map[seat.canonical_key]
        poly_norm = [
            [
                round(min(1.0, max(0.0, float(x) / width)), 6),
                round(min(1.0, max(0.0, float(y) / height)), 6),
            ]
            for x, y in poly_px
        ]
        resolved.append(_make_resolved_seat(seat, poly_norm, width, height))
    return resolved


def _detect_layout_from_frames(
    frames: list[np.ndarray],
    slot_model: hoonseok_service.Model,
    context: WookParkingOnlyContext,
) -> tuple[list[WookParkingOnlyResolvedSeat], float]:
    if not frames:
        raise WookParkingOnlyError(
            stage="layout",
            code="INVALID_VIDEO",
            message="주차면 배치를 검출할 프레임이 없습니다.",
            fatal=True,
        )
    height, width = frames[0].shape[:2]
    infer_elapsed = 0.0

    pooled_full: list[hoonseok_service.Detection] = []
    last_detected_keys: list[str] = []
    for frame in frames:
        t0 = time.perf_counter()
        _, dets = hoonseok_service.detect(frame, "slot", slot_model)
        infer_elapsed += time.perf_counter() - t0
        pooled_full.extend(dets)
        merged = hoonseok_service.remove_duplicate_spaces(pooled_full)
        for use_filter in (True, False):
            canonical_map = _assign_canonical_polygons(merged, width, height, apply_aisle_margin_filter=use_filter)
            last_detected_keys = sorted(canonical_map.keys())
            matched = _match_canonical_to_context(canonical_map, context, width, height)
            if matched is not None:
                return matched, infer_elapsed

    pooled_halves: list[hoonseok_service.Detection] = []
    for frame in frames:
        t0 = time.perf_counter()
        dets = _detect_slot_halves(frame, slot_model)
        infer_elapsed += time.perf_counter() - t0
        pooled_halves.extend(dets)
        merged = hoonseok_service.remove_duplicate_spaces(pooled_halves)
        for use_filter in (True, False):
            canonical_map = _assign_canonical_polygons(merged, width, height, apply_aisle_margin_filter=use_filter)
            last_detected_keys = sorted(canonical_map.keys())
            matched = _match_canonical_to_context(canonical_map, context, width, height)
            if matched is not None:
                return matched, infer_elapsed

    expected_keys = sorted(seat.canonical_key for seat in context.seats)
    raise WookParkingOnlyError(
        stage="layout",
        code="SEAT_MISMATCH",
        message=(
            f"검출된 주차면과 DB 주차면(canonical_no)이 일치하지 않습니다 "
            f"(기대={expected_keys}, 검출={last_detected_keys})."
        ),
        fatal=True,
    )


# =====================================================================
# 주차하기 전용 요청별 격리 ByteTrack
# =====================================================================
def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def _linear_assignment(cost_matrix: np.ndarray, thresh: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))
    _, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
    matches = [(ix, int(mx)) for ix, mx in enumerate(x) if mx >= 0]
    unmatched_a = [ix for ix, mx in enumerate(x) if mx < 0]
    unmatched_b = [iy for iy, my in enumerate(y) if my < 0]
    return matches, unmatched_a, unmatched_b


def _xyxy_to_xyah(box: np.ndarray) -> np.ndarray:
    w = max(1.0, float(box[2] - box[0]))
    h = max(1.0, float(box[3] - box[1]))
    cx = float(box[0] + box[2]) / 2.0
    cy = float(box[1] + box[3]) / 2.0
    return np.array([cx, cy, w / h, h], dtype=np.float32)


def _xyah_to_xyxy(mean: np.ndarray) -> np.ndarray:
    cx, cy, a, h = float(mean[0]), float(mean[1]), float(mean[2]), max(1.0, float(mean[3]))
    w = max(1.0, a * h)
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=np.float32)


class _ParkingOnlyKalmanXYAH:
    """주차하기 전용 8상태(cx, cy, a, h, vx, vy, va, vh) 칼만 필터."""

    def __init__(self) -> None:
        self._motion = np.eye(8, dtype=np.float32)
        for i in range(4):
            self._motion[i, i + 4] = 1.0
        self._update = np.eye(4, 8, dtype=np.float32)
        self._std_pos = 1.0 / 20.0
        self._std_vel = 1.0 / 160.0

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.concatenate([measurement, np.zeros(4, dtype=np.float32)])
        h = max(1.0, float(measurement[3]))
        std = np.array(
            [
                2 * self._std_pos * h,
                2 * self._std_pos * h,
                1e-2,
                2 * self._std_pos * h,
                10 * self._std_vel * h,
                10 * self._std_vel * h,
                1e-5,
                10 * self._std_vel * h,
            ],
            dtype=np.float32,
        )
        return mean, np.diag(np.square(std))

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = max(1.0, float(mean[3]))
        std = np.array(
            [
                self._std_pos * h,
                self._std_pos * h,
                1e-2,
                self._std_pos * h,
                self._std_vel * h,
                self._std_vel * h,
                1e-5,
                self._std_vel * h,
            ],
            dtype=np.float32,
        )
        motion_cov = np.diag(np.square(std))
        mean = self._motion @ mean
        cov = self._motion @ cov @ self._motion.T + motion_cov
        return mean, cov

    def update(self, mean: np.ndarray, cov: np.ndarray, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = max(1.0, float(mean[3]))
        std = np.array([self._std_pos * h, self._std_pos * h, 1e-1, self._std_pos * h], dtype=np.float32)
        innov_cov = self._update @ cov @ self._update.T + np.diag(np.square(std))
        proj_mean = self._update @ mean
        kalman_gain = np.linalg.solve(innov_cov, (cov @ self._update.T).T).T
        new_mean = mean + kalman_gain @ (measurement - proj_mean)
        new_cov = cov - kalman_gain @ innov_cov @ kalman_gain.T
        return new_mean.astype(np.float32), new_cov.astype(np.float32)


@dataclass
class _ParkingOnlyTrackItem:
    track_id: int
    mean: np.ndarray
    cov: np.ndarray
    score: float
    class_id: int
    last_box: np.ndarray
    start_sec: float
    last_seen_sec: float
    activated: bool = False
    state: Literal["tracked", "lost", "removed"] = "tracked"

    @property
    def predicted_box(self) -> np.ndarray:
        return _xyah_to_xyxy(self.mean)


class WookParkingOnlyByteTracker:
    """주차하기 요청별 독립 ByteTrack 인스턴스. V2 트래커와 상태·카운터를 공유하지 않는다."""

    def __init__(
        self,
        *,
        track_high_thresh: float = 0.25,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.40,
        match_thresh: float = 0.80,
        track_buffer_sec: float = DEFAULT_VEHICLE_RETENTION_SEC,
    ) -> None:
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh
        self.track_buffer_sec = track_buffer_sec
        self._kf = _ParkingOnlyKalmanXYAH()
        self._next_id = 0
        self._step = 0
        self._tracked: list[_ParkingOnlyTrackItem] = []
        self._lost: list[_ParkingOnlyTrackItem] = []

    def _alloc_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def _association_ious(self, tracks: list[_ParkingOnlyTrackItem], det_boxes: np.ndarray) -> np.ndarray:
        predicted = np.stack([t.predicted_box for t in tracks], axis=0)
        ious = _box_iou_matrix(predicted, det_boxes)
        active_rows = [i for i, t in enumerate(tracks) if t.state == "tracked"]
        if active_rows:
            observed = np.stack([tracks[i].last_box for i in active_rows], axis=0)
            ious[active_rows] = np.maximum(ious[active_rows], _box_iou_matrix(observed, det_boxes))
        return ious

    def update(self, detections: list[VehicleBoxDetection], video_time_sec: float) -> list[tuple[int, Box, float, float]]:
        self._step += 1
        high_dets = [d for d in detections if d.score >= self.track_high_thresh]
        low_dets = [d for d in detections if self.track_low_thresh <= d.score < self.track_high_thresh]

        confirmed_tracked = [t for t in self._tracked if t.activated]
        unconfirmed = [t for t in self._tracked if not t.activated]
        pool = confirmed_tracked + self._lost

        for track in pool:
            if track.state != "tracked":
                track.mean[7] = 0.0
            track.mean, track.cov = self._kf.predict(track.mean, track.cov)

        activated_now: list[_ParkingOnlyTrackItem] = []
        refind_now: list[_ParkingOnlyTrackItem] = []
        lost_now: list[_ParkingOnlyTrackItem] = []

        if pool and high_dets:
            det_boxes = np.stack([np.array(d.box, dtype=np.float32) for d in high_dets], axis=0)
            ious = self._association_ious(pool, det_boxes)
            det_scores = np.array([d.score for d in high_dets], dtype=np.float32)[None, :]
            cost = 1.0 - (ious * det_scores)
            matches, u_pool, u_high = _linear_assignment(cost, self.match_thresh)
        else:
            matches, u_pool, u_high = [], list(range(len(pool))), list(range(len(high_dets)))

        for ip, idet in matches:
            track = pool[ip]
            det = high_dets[idet]
            det_arr = np.array(det.box, dtype=np.float32)
            track.mean, track.cov = self._kf.update(track.mean, track.cov, _xyxy_to_xyah(det_arr))
            track.score = det.score
            track.class_id = det.class_id
            track.last_box = det_arr
            track.last_seen_sec = video_time_sec
            track.activated = True
            if track.state == "tracked":
                activated_now.append(track)
            else:
                track.state = "tracked"
                refind_now.append(track)

        r_tracked = [pool[i] for i in u_pool if pool[i].state == "tracked"]
        if r_tracked and low_dets:
            low_boxes = np.stack([np.array(d.box, dtype=np.float32) for d in low_dets], axis=0)
            cost2 = 1.0 - self._association_ious(r_tracked, low_boxes)
            matches2, u_rtracked, _ = _linear_assignment(cost2, 0.50)
        else:
            matches2, u_rtracked = [], list(range(len(r_tracked)))

        for ir, ilow in matches2:
            track = r_tracked[ir]
            det = low_dets[ilow]
            det_arr = np.array(det.box, dtype=np.float32)
            track.mean, track.cov = self._kf.update(track.mean, track.cov, _xyxy_to_xyah(det_arr))
            track.score = det.score
            track.last_box = det_arr
            track.last_seen_sec = video_time_sec
            track.activated = True
            track.state = "tracked"
            activated_now.append(track)

        for ir in u_rtracked:
            track = r_tracked[ir]
            if track.state != "lost":
                track.state = "lost"
                lost_now.append(track)

        rem_high = [high_dets[i] for i in u_high]
        if unconfirmed and rem_high:
            u_boxes = np.stack([t.predicted_box for t in unconfirmed], axis=0)
            rem_boxes = np.stack([np.array(d.box, dtype=np.float32) for d in rem_high], axis=0)
            cost3 = 1.0 - _box_iou_matrix(u_boxes, rem_boxes)
            matches3, u_unconf, u_rem = _linear_assignment(cost3, 0.70)
        else:
            matches3, u_unconf, u_rem = [], list(range(len(unconfirmed))), list(range(len(rem_high)))

        for iu, ir in matches3:
            track = unconfirmed[iu]
            det = rem_high[ir]
            det_arr = np.array(det.box, dtype=np.float32)
            track.mean, track.cov = self._kf.update(track.mean, track.cov, _xyxy_to_xyah(det_arr))
            track.score = det.score
            track.last_box = det_arr
            track.last_seen_sec = video_time_sec
            track.activated = True
            track.state = "tracked"
            activated_now.append(track)

        for iu in u_unconf:
            unconfirmed[iu].state = "removed"

        for ir in u_rem:
            det = rem_high[ir]
            if det.score < self.new_track_thresh:
                continue
            det_arr = np.array(det.box, dtype=np.float32)
            mean, cov = self._kf.initiate(_xyxy_to_xyah(det_arr))
            new_track = _ParkingOnlyTrackItem(
                track_id=self._alloc_id(),
                mean=mean,
                cov=cov,
                score=det.score,
                class_id=det.class_id,
                last_box=det_arr,
                start_sec=video_time_sec,
                last_seen_sec=video_time_sec,
                activated=(self._step == 1),
                state="tracked",
            )
            activated_now.append(new_track)

        active_ids = {t.track_id for t in activated_now} | {t.track_id for t in refind_now}
        self._tracked = activated_now + refind_now
        next_lost = [
            t
            for t in self._lost
            if t.track_id not in active_ids and video_time_sec - t.last_seen_sec <= self.track_buffer_sec + EPS
        ]
        next_lost.extend(t for t in lost_now if t.track_id not in active_ids)
        self._lost = next_lost

        return [
            (t.track_id, tuple(float(v) for v in t.last_box.tolist()), t.score, t.start_sec)
            for t in self._tracked
            if t.activated
        ]


# =====================================================================
# 주차하기 전용 차량 상태·재연결 보호·주차 판정
# =====================================================================
def _box_iou(a: Box, b: Box) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (
        max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        - inter
    )
    return inter / area if area > 0.0 else 0.0


def _box_center(box: Box) -> Point:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _box_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


@dataclass
class _WookParkingOnlyVehicle:
    analysis_vehicle_id: str
    initial_track_id: int
    current_track_id: int
    first_seen_sec: float
    last_seen_sec: float
    last_box: Box
    linked_track_ids: list[int] = field(default_factory=list)
    observed_sec: float = 0.0
    velocity_px_per_sec: Point = (0.0, 0.0)
    entered_emitted: bool = False
    missing_since: float | None = None

    candidate_status: ParkingOnlyStatus = "NOT_PARKED"
    candidate_seat_ids: tuple[int, ...] = ()
    anchor_center: Point = (0.0, 0.0)
    still_since: float = 0.0
    confirmed_status: ParkingOnlyStatus = "NOT_PARKED"
    confirmed_seat_ids: tuple[int, ...] = ()
    version: int = 0
    parking_state_dirty: bool = False


def _evaluate_vehicle_overlaps(
    box: Box,
    seats: list[WookParkingOnlyResolvedSeat],
    width: int,
    height: int,
) -> list[tuple[WookParkingOnlyResolvedSeat, float, float]]:
    vx1 = max(0.0, min(float(width), box[0]))
    vy1 = max(0.0, min(float(height), box[1]))
    vx2 = max(0.0, min(float(width), box[2]))
    vy2 = max(0.0, min(float(height), box[3]))
    veh_area = max(0.0, vx2 - vx1) * max(0.0, vy2 - vy1)
    if veh_area <= 1.0:
        return []
    clip_box = (vx1, vy1, vx2, vy2)

    overlaps: list[tuple[WookParkingOnlyResolvedSeat, float, float]] = []
    for seat in seats:
        sx1, sy1, sx2, sy2 = seat.box_px
        if vx2 <= sx1 or sx2 <= vx1 or vy2 <= sy1 or sy2 <= vy1:
            continue
        clipped = hoonseok_service.clip_polygon(seat.polygon_px, clip_box)
        inter = min(float(hoonseok_service.area_of(clipped)), veh_area, seat.area_px)
        if inter > 0.0:
            overlaps.append((seat, inter / veh_area, inter / seat.area_px))
    overlaps.sort(key=lambda item: item[1], reverse=True)
    return overlaps


def _map_slot_detections_to_seats(
    slot_dets: list[hoonseok_service.Detection],
    seats: list[WookParkingOnlyResolvedSeat],
) -> tuple[dict[int, Literal["empty", "occupied"]], int, int]:
    best_per_seat: dict[int, tuple[float, float, Literal["empty", "occupied"]]] = {}
    empty_count = sum(1 for d in slot_dets if d.label == "empty")
    occupied_count = sum(1 for d in slot_dets if d.label == "occupied")

    for det in slot_dets:
        if det.label not in {"empty", "occupied"}:
            continue
        det_poly = np.asarray(det.polygon, dtype=np.float32).reshape(-1, 2)
        if len(det_poly) < 3:
            continue
        det_hull = cv2.convexHull(det_poly).reshape(-1, 2)
        best_seat: WookParkingOnlyResolvedSeat | None = None
        best_metric = 0.0
        for seat in seats:
            seat_hull = cv2.convexHull(seat.polygon_px).reshape(-1, 2)
            iou, ios = hoonseok_service.polygon_overlap(det_hull, seat_hull)
            metric = max(iou, ios * 0.9)
            if (iou >= 0.25 or ios >= 0.45) and metric > best_metric:
                best_metric = metric
                best_seat = seat
        if best_seat is not None:
            prev = best_per_seat.get(best_seat.seat_id)
            if prev is None or (best_metric, det.score) > (prev[0], prev[1]):
                best_per_seat[best_seat.seat_id] = (best_metric, det.score, det.label)  # type: ignore[assignment]

    return {sid: val[2] for sid, val in best_per_seat.items()}, empty_count, occupied_count


def _decide_parking_candidate(
    box: Box,
    seats: list[WookParkingOnlyResolvedSeat],
    width: int,
    height: int,
    opts: WookParkingOnlyOptions,
    *,
    engine: ParkingEngine,
    slot_states: dict[int, Literal["empty", "occupied"]] | None = None,
) -> tuple[ParkingOnlyStatus, tuple[int, ...]]:
    overlaps = _evaluate_vehicle_overlaps(box, seats, width, height)
    if not overlaps:
        return "NOT_PARKED", ()

    relevant = [item for item in overlaps if item[1] >= opts.min_overlap]
    if not relevant:
        return "NOT_PARKED", ()

    straddled = [item for item in relevant if item[1] >= opts.two_slot_overlap]
    if len(straddled) >= 2:
        return "WRONG_PARKING", tuple(sorted(item[0].seat_id for item in straddled))

    best_seat, best_containment, _ = relevant[0]
    outside = 1.0 - best_containment
    if outside >= opts.overline_ratio:
        return "WRONG_PARKING", tuple(sorted(item[0].seat_id for item in relevant))

    if engine == "slot" and slot_states is not None:
        if slot_states.get(best_seat.seat_id) == "empty":
            return "NOT_PARKED", ()

    return "PARKED", (best_seat.seat_id,)


def _update_vehicle_parking_state(
    vehicle: _WookParkingOnlyVehicle,
    cand_status: ParkingOnlyStatus,
    cand_seat_ids: tuple[int, ...],
    video_time_sec: float,
    opts: WookParkingOnlyOptions,
) -> bool:
    center = _box_center(vehicle.last_box)
    diag = dist((vehicle.last_box[0], vehicle.last_box[1]), (vehicle.last_box[2], vehicle.last_box[3]))
    move_limit = max(opts.move_px, 0.06 * diag)

    if cand_status != vehicle.candidate_status or cand_seat_ids != vehicle.candidate_seat_ids:
        vehicle.candidate_status = cand_status
        vehicle.candidate_seat_ids = cand_seat_ids
        vehicle.anchor_center = center
        vehicle.still_since = video_time_sec
        return False

    if cand_status in {"PARKED", "WRONG_PARKING"}:
        if dist(center, vehicle.anchor_center) >= move_limit:
            vehicle.anchor_center = center
            vehicle.still_since = video_time_sec
            return False
        if video_time_sec - vehicle.still_since < opts.parking_confirm_sec - EPS:
            return False
        if vehicle.confirmed_status != cand_status or vehicle.confirmed_seat_ids != cand_seat_ids:
            vehicle.confirmed_status = cand_status
            vehicle.confirmed_seat_ids = cand_seat_ids
            vehicle.parking_state_dirty = True
            return True
        return False

    if vehicle.confirmed_status != "NOT_PARKED":
        if video_time_sec - vehicle.still_since >= opts.leave_confirm_sec - EPS:
            vehicle.confirmed_status = "NOT_PARKED"
            vehicle.confirmed_seat_ids = ()
            vehicle.parking_state_dirty = True
            return True
    return False


def _relink_parking_only_candidates(
    box: Box,
    lost_vehicles: dict[str, _WookParkingOnlyVehicle],
    video_time_sec: float,
    opts: WookParkingOnlyOptions,
) -> list[str]:
    """유지 시간 내 재등장 차량만 위치·크기·이동 방향 보호 조건으로 보수적으로 재연결한다."""
    center = _box_center(box)
    cand_area = _box_area(box)
    short: list[str] = []
    long_match: list[str] = []

    for vid, veh in lost_vehicles.items():
        missing_since = veh.missing_since if veh.missing_since is not None else veh.last_seen_sec
        gap = video_time_sec - missing_since
        if gap > opts.relink_limit_sec + EPS:
            continue

        ox1, oy1, ox2, oy2 = veh.last_box
        scale = max(1.0, max(ox2 - ox1, oy2 - oy1))
        old_area = _box_area(veh.last_box)
        if old_area > 0.0 and cand_area > 0.0:
            area_ratio = cand_area / old_area
            if area_ratio < 0.50 or area_ratio > 2.00:
                continue

        old_center = _box_center(veh.last_box)
        dx = center[0] - old_center[0]
        dy = center[1] - old_center[1]
        d = hypot(dx, dy)
        iou = _box_iou(box, veh.last_box)

        vx, vy = veh.velocity_px_per_sec
        speed = hypot(vx, vy)
        # 기존 차량이 빠르게 이동하던 중 반대 방향으로 나타난 후보는 다른 차량으로 간주한다.
        if speed >= max(opts.move_px * 1.5, 0.15 * scale) and d > opts.move_px:
            cos_sim = (vx * dx + vy * dy) / (speed * d)
            if cos_sim < -0.20:
                continue

        if gap <= opts.lost_grace_sec + EPS:
            if d <= max(opts.move_px, 0.35 * scale) and iou >= 0.25:
                short.append(vid)
        else:
            # 장시간 가림 후 복구는 정지/저속 차량의 동일 위치 재등장만 허용한다.
            # 빠르게 주행하던 차량이 사라진 자리에 뒤차가 새로 들어오는 경우를 합치지 않는다.
            if speed >= max(opts.move_px * 2.0, 0.25 * scale):
                continue
            if iou >= 0.60 and d <= max(opts.move_px * 1.5, 0.25 * scale):
                long_match.append(vid)

    return short or long_match


# =====================================================================
# 주차하기 전용 분석 진입점 및 실행 루프
# =====================================================================
def analyze_wook_parking_only_video(
    session_id: str,
    file_stream: BinaryIO,
    filename: str | None,
    parking_engine: ParkingEngine,
    raw_context: str | None,
    raw_options: str | None,
    emitter: ParkingOnlyEventEmitter,
    *,
    parsed_options: WookParkingOnlyOptions | None = None,
    vehicle_detector_factory: Any = None,
    slot_model_factory: Any = None,
) -> None:
    """주차하기 전용 영상을 독립 엔진으로 분석하고 결과를 어댑터로 송신한다."""
    total_start = time.perf_counter()
    if parking_engine not in {"geometry", "slot"}:
        raise WookParkingOnlyError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"지원하지 않는 parking_engine입니다: {parking_engine}",
            fatal=True,
        )
    context = parse_wook_parking_only_context(raw_context)
    opts = parsed_options if parsed_options is not None else WookParkingOnlyOptions.from_raw(raw_options)

    stage_start = time.perf_counter()
    try:
        with stage_video(file_stream, filename, checkpoint=emitter.checkpoint) as video_path:
            _analyze_staged_parking_only_video(
                session_id=session_id,
                video_path=video_path,
                parking_engine=parking_engine,
                context=context,
                opts=opts,
                emitter=emitter,
                total_start=total_start,
                upload_stage_ms=(time.perf_counter() - stage_start) * 1000.0,
                vehicle_detector_factory=vehicle_detector_factory,
                slot_model_factory=slot_model_factory,
            )
    except InvalidVideoError as exc:
        raise WookParkingOnlyError(stage="upload", code="INVALID_VIDEO", message=str(exc), fatal=True) from exc


def _analyze_staged_parking_only_video(
    *,
    session_id: str,
    video_path: Any,
    parking_engine: ParkingEngine,
    context: WookParkingOnlyContext,
    opts: WookParkingOnlyOptions,
    emitter: ParkingOnlyEventEmitter,
    total_start: float,
    upload_stage_ms: float,
    vehicle_detector_factory: Any = None,
    slot_model_factory: Any = None,
) -> None:
    emitter.checkpoint()

    model_start = time.perf_counter()
    if vehicle_detector_factory is not None:
        vehicle_detector, veh_cold = vehicle_detector_factory()
    else:
        vehicle_detector, veh_cold = get_parking_only_vehicle_detector()
    assert vehicle_detector is not None

    need_slot_model = (parking_engine == "slot") or (context.layout is None)
    slot_model: hoonseok_service.Model | None = None
    slot_cold = False
    if need_slot_model:
        if slot_model_factory is not None:
            slot_model, slot_cold = slot_model_factory()
        else:
            slot_model, slot_cold = get_parking_only_slot_model()
    model_prepare_ms = (time.perf_counter() - model_start) * 1000.0
    cold_model_load = veh_cold or slot_cold
    emitter.checkpoint()

    execution_devices: dict[str, dict[str, str]] = {
        "vehicle_detector": {
            "device": getattr(vehicle_detector, "device", "cpu"),
            "provider": getattr(vehicle_detector, "provider", "mock"),
        }
    }
    if slot_model is not None:
        execution_devices["slot_detector"] = model_device_info_from_session(slot_model.session)

    try:
        cap = open_video(video_path)
    except InvalidVideoError as exc:
        raise WookParkingOnlyError(stage="decode", code="INVALID_VIDEO", message=str(exc), fatal=True) from exc

    try:
        _run_wook_parking_only_loop(
            session_id=session_id,
            cap=cap,
            parking_engine=parking_engine,
            context=context,
            opts=opts,
            emitter=emitter,
            vehicle_detector=vehicle_detector,
            slot_model=slot_model,
            execution_devices=execution_devices,
            cold_model_load=cold_model_load,
            total_start=total_start,
            upload_stage_ms=upload_stage_ms,
            model_prepare_ms=model_prepare_ms,
        )
    finally:
        cap.release()


def _run_wook_parking_only_loop(
    *,
    session_id: str,
    cap: Any,
    parking_engine: ParkingEngine,
    context: WookParkingOnlyContext,
    opts: WookParkingOnlyOptions,
    emitter: ParkingOnlyEventEmitter,
    vehicle_detector: Any,
    slot_model: hoonseok_service.Model | None,
    execution_devices: dict[str, dict[str, str]],
    cold_model_load: bool,
    total_start: float,
    upload_stage_ms: float,
    model_prepare_ms: float,
) -> None:
    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = raw_fps if (isfinite(raw_fps) and raw_fps > 0.0) else 25.0
    dt = 1.0 / fps

    raw_total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    total_frames = (
        int(raw_total_frames)
        if isinstance(raw_total_frames, (int, float))
        and not isinstance(raw_total_frames, bool)
        and isfinite(raw_total_frames)
        and raw_total_frames > 0
        else None
    )

    decode_sec = 0.0
    t_dec = time.perf_counter()
    try:
        ok, first_frame = cap.read()
    except cv2.error as exc:
        raise WookParkingOnlyError(
            stage="decode",
            code="INVALID_VIDEO",
            message="영상 프레임을 읽을 수 없습니다.",
            fatal=True,
        ) from exc
    decode_sec += time.perf_counter() - t_dec

    if not ok or first_frame is None:
        raise WookParkingOnlyError(
            stage="decode",
            code="INVALID_VIDEO",
            message="읽을 수 있는 영상 프레임이 없습니다.",
            fatal=True,
        )

    frame_height, frame_width = first_frame.shape[:2]

    layout_start = time.perf_counter()
    layout_reused = context.layout is not None
    layout_slot_infer_sec = 0.0
    buffered_frames: list[tuple[np.ndarray, float]] = [(first_frame, 0.0)]

    if layout_reused:
        seats = _validate_and_scale_layout(context, frame_width, frame_height)
    else:
        assert slot_model is not None
        scan_frames = [first_frame]
        try:
            seats, inf_s = _detect_layout_from_frames(scan_frames, slot_model, context)
            layout_slot_infer_sec += inf_s
        except WookParkingOnlyError as first_err:
            if opts.layout_scan_frames <= 1:
                raise first_err
            extra_stride = max(1, int(round(fps * 0.5)))
            next_target_idx = extra_stride
            read_idx = 1
            while len(scan_frames) < opts.layout_scan_frames:
                emitter.checkpoint()
                t_d = time.perf_counter()
                ok_more, f_more = cap.read()
                decode_sec += time.perf_counter() - t_d
                if not ok_more or f_more is None:
                    break
                ts_more = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
                t_val = (
                    ts_more
                    if isfinite(ts_more) and ts_more > buffered_frames[-1][1]
                    else buffered_frames[-1][1] + dt
                )
                buffered_frames.append((f_more, t_val))
                if read_idx >= next_target_idx:
                    scan_frames.append(f_more)
                    next_target_idx += extra_stride
                read_idx += 1
            seats, inf_s = _detect_layout_from_frames(scan_frames, slot_model, context)
            layout_slot_infer_sec += inf_s

        emitter.emit(
            "layout_ready",
            {
                "zone_id": context.zone_id,
                "reference_width": frame_width,
                "reference_height": frame_height,
                "seats": [
                    {
                        "seat_id": seat.seat_id,
                        "seat_no": seat.seat_no,
                        "canonical_no": seat.canonical_no,
                        "polygon": seat.polygon_norm,
                    }
                    for seat in seats
                ],
            },
            video_time_sec=0.0,
        )
    layout_detect_ms = (time.perf_counter() - layout_start) * 1000.0
    seat_no_by_id = {seat.seat_id: seat.seat_no for seat in seats}

    # 요청별 독립 주차하기 트래커 생성 (track_buffer_sec 직접 적용)
    tracker = WookParkingOnlyByteTracker(
        track_high_thresh=opts.vehicle_conf_high,
        track_low_thresh=opts.vehicle_conf_low,
        new_track_thresh=max(opts.vehicle_conf_high, opts.vehicle_conf_new),
        match_thresh=0.80,
        track_buffer_sec=opts.track_buffer_sec,
    )

    vehicles: dict[str, _WookParkingOnlyVehicle] = {}
    track_to_vehicle: dict[int, str] = {}
    detected_order: list[str] = []

    detect_infer_sec = 0.0
    slot_infer_sec = 0.0
    tracking_sec = 0.0
    parking_eval_sec = 0.0

    frames_read = 0
    frames_ai_processed = 0
    parking_checks = 0
    slot_inference_runs = 0
    last_slot_summary = {"empty": 0, "occupied": 0}

    last_track_sec = -1e9
    last_parking_check_sec = -1e9
    last_metrics_sec = 0.0
    video_time_sec = 0.0
    loop_start = time.perf_counter()
    parking_event_count = 0

    def emit_parking_change(veh: _WookParkingOnlyVehicle, at_sec: float) -> None:
        nonlocal parking_event_count
        if not veh.entered_emitted or not veh.parking_state_dirty:
            return
        veh.parking_state_dirty = False
        veh.version += 1
        parking_event_count += 1
        seat_ids = list(veh.confirmed_seat_ids)
        seat_nos = [seat_no_by_id[sid] for sid in seat_ids if sid in seat_no_by_id]
        emitter.emit(
            "parking_changed",
            {
                "analysis_vehicle_id": veh.analysis_vehicle_id,
                "version": veh.version,
                "parking_status": veh.confirmed_status,
                "seat_ids": seat_ids,
                "seat_nos": seat_nos,
            },
            video_time_sec=round(at_sec, 3),
        )

    def flush_confirmed_vehicles(at_sec: float, *, final: bool = False) -> None:
        pending = [v for v in vehicles.values() if not v.entered_emitted]
        pending.sort(key=lambda v: (v.first_seen_sec, v.initial_track_id))

        for veh in pending:
            qualified = veh.observed_sec >= opts.entry_confirm_sec - EPS
            if qualified:
                veh.entered_emitted = True
                detected_order.append(veh.analysis_vehicle_id)
                emitter.emit(
                    "vehicle_entered",
                    {
                        "analysis_vehicle_id": veh.analysis_vehicle_id,
                        "initial_track_id": veh.initial_track_id,
                        "first_seen_sec": round(veh.first_seen_sec, 3),
                        "observed_sec": round(veh.observed_sec, 3),
                    },
                    video_time_sec=round(at_sec, 3),
                )
                if veh.parking_state_dirty:
                    emit_parking_change(veh, at_sec)
                continue

            expired = (
                final
                or (
                    veh.missing_since is not None
                    and at_sec - veh.missing_since > opts.candidate_expire_sec + EPS
                )
            )
            if expired:
                continue
            break

    def build_metrics_payload(current_video_sec: float) -> dict[str, Any]:
        now = time.perf_counter()
        total_ms = max(0.0, (now - total_start) * 1000.0)
        loop_ms = max(0.0, (now - loop_start) * 1000.0)
        counts: dict[str, Any] = {
            "frames_read": frames_read,
            "frames_ai_processed": frames_ai_processed,
            "parking_checks": parking_checks,
            "slot_inference_runs": slot_inference_runs,
            "vehicles_entered": len(detected_order),
            "parking_changes": parking_event_count,
            "registered_seats": len(seats),
        }
        if total_frames is not None:
            counts["total_frames"] = total_frames
        video_info: dict[str, Any] = {
            "fps": round(fps, 3),
            "width": frame_width,
            "height": frame_height,
            "processed_video_sec": round(max(0.0, current_video_sec), 3),
        }
        if total_frames is not None and fps > 0.0:
            video_info["total_video_sec"] = round(total_frames / fps, 3)
        return {
            "parking_engine": parking_engine,
            "cold_model_load": cold_model_load,
            "layout_reused": layout_reused,
            "execution_devices": execution_devices,
            "options": opts.to_dict(),
            "video": video_info,
            "counts": counts,
            "breakdown_ms": {
                "upload_stage_ms": round(max(0.0, upload_stage_ms), 2),
                "model_prepare_ms": round(max(0.0, model_prepare_ms), 2),
                "layout_detect_ms": round(max(0.0, layout_detect_ms), 2),
                "layout_slot_inference_ms": round(max(0.0, layout_slot_infer_sec * 1000.0), 2),
                "decode_ms": round(max(0.0, decode_sec * 1000.0), 2),
                "vehicle_inference_ms": round(max(0.0, detect_infer_sec * 1000.0), 2),
                "slot_inference_ms": round(max(0.0, slot_infer_sec * 1000.0), 2),
                "tracking_ms": round(max(0.0, tracking_sec * 1000.0), 2),
                "parking_eval_ms": round(max(0.0, parking_eval_sec * 1000.0), 2),
            },
            "milestones_ms": {
                "total_elapsed_ms": round(total_ms, 2),
                "analysis_loop_ms": round(loop_ms, 2),
            },
            "slot_diagnostics": last_slot_summary if parking_engine == "slot" else None,
        }

    def iter_frames():
        for buffered_frame, buffered_ts in buffered_frames:
            yield buffered_frame, buffered_ts
        buffered_frames.clear()
        prev_ts = video_time_sec
        while True:
            emitter.checkpoint()
            t_d = time.perf_counter()
            try:
                ok_next, next_frame = cap.read()
            except cv2.error as exc:
                raise WookParkingOnlyError(
                    stage="decode",
                    code="INVALID_VIDEO",
                    message="영상 프레임을 읽을 수 없습니다.",
                    fatal=True,
                ) from exc
            nonlocal decode_sec
            decode_sec += time.perf_counter() - t_d
            if not ok_next or next_frame is None:
                break
            ts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            ts_sec = ts_ms / 1000.0
            cur_ts = ts_sec if isfinite(ts_sec) and ts_sec > prev_ts else prev_ts + dt
            prev_ts = cur_ts
            yield next_frame, cur_ts

    for frame, ts_sec in iter_frames():
        emitter.checkpoint()
        frames_read += 1
        video_time_sec = ts_sec

        if video_time_sec - last_track_sec < opts.track_interval_sec - EPS:
            continue
        step_dt = video_time_sec - last_track_sec if last_track_sec >= 0 else 0.0
        last_track_sec = video_time_sec
        frames_ai_processed += 1

        t_inf = time.perf_counter()
        raw_dets = vehicle_detector.detect_vehicles(frame, conf_threshold=opts.vehicle_conf_low)
        detect_infer_sec += time.perf_counter() - t_inf

        t_trk = time.perf_counter()
        tracked_items = tracker.update(raw_dets, video_time_sec)

        active_by_vid: dict[str, tuple[int, Box, float, float]] = {}
        unmapped: list[tuple[int, Box, float, float]] = []
        for tid, box, score, start_sec in tracked_items:
            mapped_vid = track_to_vehicle.get(tid)
            if mapped_vid is None:
                unmapped.append((tid, box, score, start_sec))
            elif mapped_vid not in active_by_vid or vehicles[mapped_vid].current_track_id == tid:
                active_by_vid[mapped_vid] = (tid, box, score, start_sec)

        representatives = list(active_by_vid.values())
        for item in unmapped:
            if not any(_box_iou(item[1], ex[1]) >= 0.75 for ex in representatives):
                representatives.append(item)

        seen_vids = set(active_by_vid.keys())
        lost_pool = {
            vid: veh
            for vid, veh in vehicles.items()
            if vid not in seen_vids
            and (veh.missing_since is None or video_time_sec - veh.missing_since <= opts.relink_limit_sec + EPS)
        }

        relink_map: dict[int, list[str]] = {}
        for tid, box, _, _ in representatives:
            if tid not in track_to_vehicle:
                relink_map[tid] = _relink_parking_only_candidates(box, lost_pool, video_time_sec, opts)
        relink_counts = Counter(vid for cands in relink_map.values() for vid in cands)

        currently_seen_vids: set[str] = set()
        for tid, box, _, start_sec in sorted(representatives, key=lambda item: (item[3], item[0])):
            vid = track_to_vehicle.get(tid)
            if vid is None:
                cands = relink_map.get(tid, [])
                if len(cands) == 1 and relink_counts[cands[0]] == 1:
                    vid = cands[0]
                    track_to_vehicle[tid] = vid
                else:
                    vid = f"v-{tid}"
                    track_to_vehicle[tid] = vid
                    vehicles[vid] = _WookParkingOnlyVehicle(
                        analysis_vehicle_id=vid,
                        initial_track_id=tid,
                        current_track_id=tid,
                        first_seen_sec=start_sec,
                        last_seen_sec=video_time_sec,
                        last_box=box,
                        linked_track_ids=[tid],
                        observed_sec=max(0.0, video_time_sec - start_sec),
                        anchor_center=_box_center(box),
                        still_since=video_time_sec,
                    )

            veh = vehicles[vid]
            if vid in currently_seen_vids:
                continue
            currently_seen_vids.add(vid)

            if veh.missing_since is not None:
                gap = video_time_sec - veh.missing_since
                if gap <= opts.lost_grace_sec + EPS:
                    veh.still_since += gap
                else:
                    veh.candidate_status = "NOT_PARKED"
                    veh.candidate_seat_ids = ()
                    veh.anchor_center = _box_center(box)
                    veh.still_since = video_time_sec
                veh.missing_since = None
            elif veh.last_seen_sec < video_time_sec:
                dt_obs = video_time_sec - veh.last_seen_sec
                veh.observed_sec += max(0.0, min(dt_obs, max(step_dt, opts.track_interval_sec) * 2.0))
                if dt_obs > EPS:
                    prev_c = _box_center(veh.last_box)
                    cur_c = _box_center(box)
                    inst_vx = (cur_c[0] - prev_c[0]) / dt_obs
                    inst_vy = (cur_c[1] - prev_c[1]) / dt_obs
                    old_vx, old_vy = veh.velocity_px_per_sec
                    veh.velocity_px_per_sec = (0.5 * old_vx + 0.5 * inst_vx, 0.5 * old_vy + 0.5 * inst_vy)

            if tid != veh.current_track_id:
                veh.current_track_id = tid
                if tid not in veh.linked_track_ids:
                    veh.linked_track_ids.append(tid)
            veh.last_seen_sec = video_time_sec
            veh.last_box = box

        for vid, veh in vehicles.items():
            if vid not in currently_seen_vids and veh.missing_since is None:
                veh.missing_since = video_time_sec

        tracking_sec += time.perf_counter() - t_trk

        flush_confirmed_vehicles(video_time_sec, final=False)

        if video_time_sec - last_parking_check_sec >= opts.parking_check_interval_sec - EPS:
            last_parking_check_sec = video_time_sec
            parking_checks += 1

            slot_states: dict[int, Literal["empty", "occupied"]] | None = None
            if parking_engine == "slot":
                assert slot_model is not None
                t_slot = time.perf_counter()
                _, raw_slots = hoonseok_service.detect(frame, "slot", slot_model)
                clean_slots = hoonseok_service.remove_duplicate_spaces(raw_slots)
                slot_infer_sec += time.perf_counter() - t_slot
                slot_inference_runs += 1
                t_pe = time.perf_counter()
                slot_states, empty_cnt, occ_cnt = _map_slot_detections_to_seats(clean_slots, seats)
                last_slot_summary = {"empty": empty_cnt, "occupied": occ_cnt}
            else:
                t_pe = time.perf_counter()

            for vid in sorted(currently_seen_vids):
                veh = vehicles[vid]
                cand_status, cand_seats = _decide_parking_candidate(
                    veh.last_box,
                    seats,
                    frame_width,
                    frame_height,
                    opts,
                    engine=parking_engine,
                    slot_states=slot_states,
                )
                changed = _update_vehicle_parking_state(veh, cand_status, cand_seats, video_time_sec, opts)
                if changed and veh.entered_emitted:
                    emit_parking_change(veh, video_time_sec)
            parking_eval_sec += time.perf_counter() - t_pe

        if video_time_sec - last_metrics_sec >= opts.metrics_interval_sec - EPS:
            last_metrics_sec = video_time_sec
            emitter.emit("metrics", build_metrics_payload(video_time_sec), video_time_sec=round(video_time_sec, 3))

    final_video_sec = round(max(0.0, video_time_sec), 3)
    flush_confirmed_vehicles(final_video_sec, final=True)

    final_vehicles = [vehicles[vid] for vid in detected_order if vid in vehicles]
    final_metrics = build_metrics_payload(final_video_sec)
    emitter.emit("metrics", final_metrics, video_time_sec=final_video_sec)
    emitter.emit(
        "source_complete",
        {
            "session_id": session_id,
            "source": "parking_only",
            "parking_engine": parking_engine,
            "zone_id": context.zone_id,
            "layout_reused": layout_reused,
            "options": opts.to_dict(),
            "vehicles": [
                {
                    "analysis_vehicle_id": v.analysis_vehicle_id,
                    "initial_track_id": v.initial_track_id,
                    "version": v.version,
                    "parking_status": v.confirmed_status,
                    "seat_ids": list(v.confirmed_seat_ids),
                    "seat_nos": [seat_no_by_id[sid] for sid in v.confirmed_seat_ids if sid in seat_no_by_id],
                }
                for v in final_vehicles
            ],
            "metrics": final_metrics,
        },
        video_time_sec=final_video_sec,
    )
