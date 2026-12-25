"""Wook V2 독립 주차 영상 분석기 (배치 정규화, 세션 분리 ByteTrack, geometry/slot 엔진)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from math import dist, hypot, isfinite
from threading import Lock
import time
from typing import Any, BinaryIO, Literal

import cv2
import lap
import numpy as np

from Service import hoonseok_service, parking_seat_service
from Service.plate_video_io import InvalidVideoError, open_video, stage_video
from Service.wook_analysis_service_v2 import (
    ParkingEngine,
    StreamEmitter,
    V2AnalysisError,
    VehicleBoxDetection,
    _clamp_float,
    _clamp_int,
    build_confidence_payload,
    get_slot_model,
    model_device_info_from_session,
    parse_json_object,
    sanitize_confidence_score,
)

ParkingStatus = Literal["NOT_PARKED", "PARKED", "WRONG_PARKING"]
Box = tuple[float, float, float, float]
Point = tuple[float, float]
EPS = 1e-6


# =====================================================================
# V2 주차 전용 car_seg.onnx 차량 탐지 어댑터 및 스레드 안전 캐시
# =====================================================================
class CarSegVehicleDetector:
    """hoonseok_service의 car_seg.onnx(입력 1280, 단일 클래스 0='car')를 V2 주차 추적용으로 어댑트한다."""

    model_name = "car_seg"

    def __init__(self, model: hoonseok_service.Model) -> None:
        self._model = model
        info = model_device_info_from_session(model.session)
        self.device = info["device"]
        self.provider = info["provider"]

    def detect_vehicles(
        self,
        frame: np.ndarray,
        *,
        conf_threshold: float | None = None,
    ) -> list[VehicleBoxDetection]:
        _, detections = hoonseok_service.detect(
            frame,
            "car_seg",
            self._model,
            conf_threshold=conf_threshold,
            include_masks=False,
        )
        results: list[VehicleBoxDetection] = []
        for det in detections:
            x1, y1, x2, y2 = (float(v) for v in det.box.tolist())
            if x2 - x1 >= 4.0 and y2 - y1 >= 4.0:
                results.append(VehicleBoxDetection((x1, y1, x2, y2), float(det.score), 0))
        return results


_parking_car_seg_cache: CarSegVehicleDetector | None = None
_parking_car_seg_lock = Lock()


def get_parking_vehicle_detector() -> tuple[CarSegVehicleDetector, bool]:
    """V2 주차 전용 car_seg.onnx 탐지기를 스레드 안전하게 캐시해 반환한다.

    로드 실패 시 다른 모델로 대체하지 않고 MODEL_UNAVAILABLE 치명 오류를 발생시킨다.
    """
    global _parking_car_seg_cache
    if _parking_car_seg_cache is not None:
        return _parking_car_seg_cache, False
    with _parking_car_seg_lock:
        if _parking_car_seg_cache is not None:
            return _parking_car_seg_cache, False
        try:
            model = hoonseok_service.load_model("car_seg")
            _parking_car_seg_cache = CarSegVehicleDetector(model)
        except FileNotFoundError as exc:
            raise V2AnalysisError(
                stage="model_load",
                code="MODEL_UNAVAILABLE",
                message=str(exc),
                fatal=True,
            ) from exc
        except Exception as exc:
            raise V2AnalysisError(
                stage="model_load",
                code="MODEL_UNAVAILABLE",
                message=f"주차 차량 탐지 모델(car_seg.onnx)을 불러올 수 없습니다: {exc}",
                fatal=True,
            ) from exc
        return _parking_car_seg_cache, True


DEFAULT_VEHICLE_RETENTION_SEC = 1.20
MIN_LOW_LEVEL_RETENTION_SEC = 0.30
MAX_LOW_LEVEL_RETENTION_SEC = 5.00


def _validate_retention_float(
    options: dict[str, Any],
    key: str,
    default: float,
    lo: float = MIN_LOW_LEVEL_RETENTION_SEC,
    hi: float = MAX_LOW_LEVEL_RETENTION_SEC,
) -> float:
    value = options.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool):
        raise V2AnalysisError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 숫자여야 합니다.",
            fatal=True,
        )
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise V2AnalysisError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 숫자여야 합니다.",
            fatal=True,
        ) from exc
    if not isfinite(num):
        raise V2AnalysisError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 유한한 숫자여야 합니다.",
            fatal=True,
        )
    if num < lo or num > hi:
        raise V2AnalysisError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 {lo}~{hi} 범위여야 합니다.",
            fatal=True,
        )
    return num


# =====================================================================
# 주차 옵션 및 컨텍스트 검증
# =====================================================================
@dataclass(frozen=True)
class ParkingOptionsV2:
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
    def from_raw(cls, raw: str | None) -> ParkingOptionsV2:
        data = parse_json_object(raw, field_name="options", error_code="INVALID_OPTIONS")
        # Spring AnalysisOptions는 stop_confirm_sec 키를 보내므로 parking_confirm_sec 미지정 시 이를 수용한다.
        confirm_key = "parking_confirm_sec" if "parking_confirm_sec" in data else "stop_confirm_sec"
        return cls(
            track_interval_sec=_clamp_float(data, "track_interval_sec", cls.track_interval_sec, 0.03, 1.0),
            parking_check_interval_sec=_clamp_float(
                data, "parking_check_interval_sec", cls.parking_check_interval_sec, 0.10, 2.0
            ),
            entry_confirm_sec=_clamp_float(data, "entry_confirm_sec", cls.entry_confirm_sec, 0.10, 3.0),
            parking_confirm_sec=_clamp_float(data, confirm_key, cls.parking_confirm_sec, 0.40, 10.0),
            leave_confirm_sec=_clamp_float(data, "leave_confirm_sec", cls.leave_confirm_sec, 0.20, 5.0),
            lost_grace_sec=_clamp_float(data, "lost_grace_sec", cls.lost_grace_sec, 0.10, 3.0),
            relink_limit_sec=_validate_retention_float(data, "relink_limit_sec", cls.relink_limit_sec),
            candidate_expire_sec=_clamp_float(data, "candidate_expire_sec", cls.candidate_expire_sec, 0.10, 3.0),
            track_buffer_sec=_validate_retention_float(data, "track_buffer_sec", cls.track_buffer_sec),
            move_px=_clamp_float(data, "move_px", cls.move_px, 2.0, 80.0),
            min_overlap=_clamp_float(data, "min_overlap", cls.min_overlap, 0.03, 0.50),
            two_slot_overlap=_clamp_float(data, "two_slot_overlap", cls.two_slot_overlap, 0.10, 0.50),
            overline_ratio=_clamp_float(data, "overline_ratio", cls.overline_ratio, 0.10, 0.70),
            layout_scan_frames=_clamp_int(data, "layout_scan_frames", cls.layout_scan_frames, 1, 8),
            vehicle_conf_high=_clamp_float(data, "vehicle_conf_high", cls.vehicle_conf_high, 0.10, 0.90),
            vehicle_conf_low=_clamp_float(data, "vehicle_conf_low", cls.vehicle_conf_low, 0.05, 0.50),
            vehicle_conf_new=_clamp_float(data, "vehicle_conf_new", cls.vehicle_conf_new, 0.10, 0.90),
            metrics_interval_sec=_clamp_float(data, "metrics_interval_sec", cls.metrics_interval_sec, 0.50, 30.0),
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


@dataclass(frozen=True)
class ContextSeat:
    seat_id: int
    seat_no: str
    canonical_no: str
    canonical_key: str


@dataclass(frozen=True)
class ResolvedSeat:
    seat_id: int
    seat_no: str
    canonical_no: str
    polygon_px: np.ndarray  # (N, 2) float32 현재 영상 해상도 픽셀 좌표
    polygon_norm: list[list[float]]  # [[x_norm, y_norm], ...] 0~1 정규화 좌표
    box_px: Box
    area_px: float


@dataclass(frozen=True)
class ParkingContextV2:
    zone_id: int
    seats: tuple[ContextSeat, ...]
    layout: dict[str, Any] | None


def normalize_canonical_no(value: Any) -> str:
    text = str(value).strip()
    if not text:
        return ""
    if text.isdigit():
        return f"{int(text):02d}"
    return text.upper()


def parse_parking_context(raw: str | None) -> ParkingContextV2:
    if raw is None or not raw.strip():
        raise V2AnalysisError(
            stage="request",
            code="INVALID_CONTEXT",
            message="주차 분석에는 context JSON이 필요합니다.",
            fatal=True,
        )
    data = parse_json_object(raw, field_name="context", error_code="INVALID_CONTEXT")
    zone_id = data.get("zone_id")
    if isinstance(zone_id, bool) or not isinstance(zone_id, int):
        raise V2AnalysisError(
            stage="request",
            code="INVALID_CONTEXT",
            message="context.zone_id는 정수여야 합니다.",
            fatal=True,
        )
    raw_seats = data.get("seats")
    if not isinstance(raw_seats, list) or not raw_seats:
        raise V2AnalysisError(
            stage="request",
            code="INVALID_CONTEXT",
            message="context.seats는 비어 있지 않은 주차면 목록이어야 합니다.",
            fatal=True,
        )

    seats: list[ContextSeat] = []
    seen_ids: set[int] = set()
    seen_canonical: set[str] = set()
    for item in raw_seats:
        if not isinstance(item, dict):
            raise V2AnalysisError(
                stage="request",
                code="INVALID_CONTEXT",
                message="context.seats 항목은 객체여야 합니다.",
                fatal=True,
            )
        sid = item.get("seat_id")
        seat_no = item.get("seat_no")
        canonical_no = item.get("canonical_no")
        if isinstance(sid, bool) or not isinstance(sid, int) or sid <= 0:
            raise V2AnalysisError(
                stage="request",
                code="INVALID_CONTEXT",
                message="context.seats[].seat_id는 양의 정수여야 합니다.",
                fatal=True,
            )
        if not isinstance(seat_no, str) or not seat_no.strip():
            raise V2AnalysisError(
                stage="request",
                code="INVALID_CONTEXT",
                message=f"seat_id={sid}의 seat_no가 비어 있습니다.",
                fatal=True,
            )
        canonical_key = normalize_canonical_no(canonical_no)
        if not canonical_key:
            raise V2AnalysisError(
                stage="request",
                code="INVALID_CONTEXT",
                message=f"seat_id={sid}의 canonical_no가 비어 있습니다.",
                fatal=True,
            )
        if sid in seen_ids:
            raise V2AnalysisError(
                stage="request",
                code="INVALID_CONTEXT",
                message=f"context.seats에 중복된 seat_id({sid})가 있습니다.",
                fatal=True,
            )
        if canonical_key in seen_canonical:
            raise V2AnalysisError(
                stage="request",
                code="INVALID_CONTEXT",
                message=f"context.seats에 중복된 canonical_no({canonical_no})가 있습니다.",
                fatal=True,
            )
        seen_ids.add(sid)
        seen_canonical.add(canonical_key)
        seats.append(
            ContextSeat(
                seat_id=sid,
                seat_no=seat_no.strip(),
                canonical_no=str(canonical_no).strip(),
                canonical_key=canonical_key,
            )
        )

    layout = data.get("layout")
    if layout is not None and not isinstance(layout, dict):
        raise V2AnalysisError(
            stage="request",
            code="INVALID_LAYOUT",
            message="context.layout은 객체 또는 null이어야 합니다.",
            fatal=True,
        )
    return ParkingContextV2(zone_id=zone_id, seats=tuple(seats), layout=layout)


# =====================================================================
# 주차면 배치 해석 및 canonical_no 통일 (좌우별 아래→위 번호 부여)
# =====================================================================
def _make_resolved_seat(seat: ContextSeat, poly_norm: list[list[float]], width: int, height: int) -> ResolvedSeat:
    pts_px = np.array([[pt[0] * width, pt[1] * height] for pt in poly_norm], dtype=np.float32)
    area = float(hoonseok_service.area_of(pts_px))
    if area <= 1.0:
        raise V2AnalysisError(
            stage="layout",
            code="INVALID_LAYOUT",
            message=f"seat_id={seat.seat_id}({seat.seat_no}) 다각형 면적이 유효하지 않습니다.",
            fatal=True,
        )
    x1, y1, x2, y2 = (float(v) for v in hoonseok_service.bounds(pts_px))
    return ResolvedSeat(
        seat_id=seat.seat_id,
        seat_no=seat.seat_no,
        canonical_no=seat.canonical_no,
        polygon_px=pts_px,
        polygon_norm=poly_norm,
        box_px=(x1, y1, x2, y2),
        area_px=area,
    )


def _validate_and_scale_layout(
    context: ParkingContextV2,
    frame_width: int,
    frame_height: int,
) -> list[ResolvedSeat]:
    layout = context.layout
    assert layout is not None
    layout_zone_id = layout.get("zone_id")
    if layout_zone_id is not None:
        if isinstance(layout_zone_id, bool) or not isinstance(layout_zone_id, int) or layout_zone_id != context.zone_id:
            raise V2AnalysisError(
                stage="layout",
                code="SEAT_MISMATCH",
                message=f"layout.zone_id({layout_zone_id})가 context.zone_id({context.zone_id})와 일치하지 않습니다.",
                fatal=True,
            )
    ref_w = layout.get("reference_width")
    ref_h = layout.get("reference_height")
    if ref_w is not None and (isinstance(ref_w, bool) or not isinstance(ref_w, (int, float)) or not isfinite(ref_w) or ref_w <= 0):
        raise V2AnalysisError(
            stage="layout",
            code="INVALID_LAYOUT",
            message="layout.reference_width가 유효하지 않습니다.",
            fatal=True,
        )
    if ref_h is not None and (isinstance(ref_h, bool) or not isinstance(ref_h, (int, float)) or not isfinite(ref_h) or ref_h <= 0):
        raise V2AnalysisError(
            stage="layout",
            code="INVALID_LAYOUT",
            message="layout.reference_height가 유효하지 않습니다.",
            fatal=True,
        )

    layout_seats = layout.get("seats")
    if not isinstance(layout_seats, list) or not layout_seats:
        raise V2AnalysisError(
            stage="layout",
            code="INVALID_LAYOUT",
            message="layout.seats가 비어 있거나 리스트가 아닙니다.",
            fatal=True,
        )

    expected_by_id = {seat.seat_id: seat for seat in context.seats}
    resolved: list[ResolvedSeat] = []
    seen_ids: set[int] = set()

    for item in layout_seats:
        if not isinstance(item, dict):
            raise V2AnalysisError(
                stage="layout",
                code="INVALID_LAYOUT",
                message="layout.seats 항목은 객체여야 합니다.",
                fatal=True,
            )
        sid = item.get("seat_id")
        if isinstance(sid, bool) or not isinstance(sid, int) or sid not in expected_by_id:
            raise V2AnalysisError(
                stage="layout",
                code="SEAT_MISMATCH",
                message=f"layout에 context.seats에 없는 seat_id({sid})가 포함되어 있습니다.",
                fatal=True,
            )
        if sid in seen_ids:
            raise V2AnalysisError(
                stage="layout",
                code="SEAT_MISMATCH",
                message=f"layout에 중복된 seat_id({sid})가 포함되어 있습니다.",
                fatal=True,
            )
        expected_seat = expected_by_id[sid]
        layout_seat_no = item.get("seat_no")
        if layout_seat_no is not None:
            if not isinstance(layout_seat_no, str) or layout_seat_no.strip() != expected_seat.seat_no:
                raise V2AnalysisError(
                    stage="layout",
                    code="SEAT_MISMATCH",
                    message=(
                        f"seat_id={sid}의 seat_no가 일치하지 않습니다 "
                        f"(context={expected_seat.seat_no}, layout={layout_seat_no})."
                    ),
                    fatal=True,
                )
        layout_canonical = normalize_canonical_no(item.get("canonical_no"))
        if layout_canonical and layout_canonical != expected_seat.canonical_key:
            raise V2AnalysisError(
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
            raise V2AnalysisError(
                stage="layout",
                code="INVALID_LAYOUT",
                message=f"seat_id={sid}의 polygon은 최소 3개의 꼭짓점이 필요합니다.",
                fatal=True,
            )
        norm_poly: list[list[float]] = []
        for pt in raw_poly:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise V2AnalysisError(
                    stage="layout",
                    code="INVALID_LAYOUT",
                    message=f"seat_id={sid}의 polygon 꼭짓점 형식이 올바르지 않습니다.",
                    fatal=True,
                )
            try:
                nx, ny = float(pt[0]), float(pt[1])
            except (TypeError, ValueError) as exc:
                raise V2AnalysisError(
                    stage="layout",
                    code="INVALID_LAYOUT",
                    message=f"seat_id={sid}의 polygon 좌표는 숫자여야 합니다.",
                    fatal=True,
                ) from exc
            if not (isfinite(nx) and isfinite(ny)) or not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
                raise V2AnalysisError(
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
        raise V2AnalysisError(
            stage="layout",
            code="SEAT_MISMATCH",
            message=f"layout과 context.seats 개수가 일치하지 않습니다 (누락 seat_id={missing}).",
            fatal=True,
        )

    order = {seat.seat_id: idx for idx, seat in enumerate(context.seats)}
    resolved.sort(key=lambda item: order[item.seat_id])
    return resolved


def assign_canonical_polygons(
    detections: list[hoonseok_service.Detection],
    width: int,
    height: int,
    *,
    apply_aisle_margin_filter: bool = True,
) -> dict[str, np.ndarray]:
    """사진 등록(parking_seat_service)과 동일한 규칙으로 좌/우 아래쪽부터 canonical_no를 부여한다.

    - 좌측(cx < width / 2): 아래쪽부터 01, 02, ... (최대 10)
    - 우측(cx >= width / 2): 아래쪽부터 11, 12, ... (최대 20)
    - empty와 occupied 주차면을 모두 포함한다.
    """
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
    """parking_seat_service와 같은 좌우 분할 입력으로 empty/occupied를 모두 검출한다."""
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
    context: ParkingContextV2,
    width: int,
    height: int,
) -> list[ResolvedSeat] | None:
    expected_keys = {seat.canonical_key for seat in context.seats}
    detected_keys = set(canonical_map.keys())
    if detected_keys != expected_keys:
        return None

    resolved: list[ResolvedSeat] = []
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


def detect_layout_from_frames(
    frames: list[np.ndarray],
    slot_model: hoonseok_service.Model,
    context: ParkingContextV2,
) -> tuple[list[ResolvedSeat], float]:
    """초기 최소 프레임에서 empty/occupied를 모두 고려해 배치를 만들고 canonical_no로 매핑한다."""
    if not frames:
        raise V2AnalysisError(
            stage="layout",
            code="INVALID_VIDEO",
            message="주차면 배치를 검출할 프레임이 없습니다.",
            fatal=True,
        )
    height, width = frames[0].shape[:2]
    infer_elapsed = 0.0

    # 1) 전체 프레임 탐지 (hoonseok_service.detect 재사용, empty/occupied 모두 포함)
    pooled_full: list[hoonseok_service.Detection] = []
    last_detected_keys: list[str] = []
    for frame in frames:
        t0 = time.perf_counter()
        _, dets = hoonseok_service.detect(frame, "slot", slot_model)
        infer_elapsed += time.perf_counter() - t0
        pooled_full.extend(dets)
        merged = hoonseok_service.remove_duplicate_spaces(pooled_full)
        for use_filter in (True, False):
            canonical_map = assign_canonical_polygons(merged, width, height, apply_aisle_margin_filter=use_filter)
            last_detected_keys = sorted(canonical_map.keys())
            matched = _match_canonical_to_context(canonical_map, context, width, height)
            if matched is not None:
                return matched, infer_elapsed

    # 2) 좌우 분할 보완 탐지 (parking_seat_service와 동일 입력 형태, empty/occupied 모두 포함)
    pooled_halves: list[hoonseok_service.Detection] = []
    for frame in frames:
        t0 = time.perf_counter()
        dets = _detect_slot_halves(frame, slot_model)
        infer_elapsed += time.perf_counter() - t0
        pooled_halves.extend(dets)
        merged = hoonseok_service.remove_duplicate_spaces(pooled_halves)
        for use_filter in (True, False):
            canonical_map = assign_canonical_polygons(merged, width, height, apply_aisle_margin_filter=use_filter)
            last_detected_keys = sorted(canonical_map.keys())
            matched = _match_canonical_to_context(canonical_map, context, width, height)
            if matched is not None:
                return matched, infer_elapsed

    expected_keys = sorted(seat.canonical_key for seat in context.seats)
    raise V2AnalysisError(
        stage="layout",
        code="SEAT_MISMATCH",
        message=(
            f"검출된 주차면과 DB 주차면(canonical_no)이 일치하지 않습니다 "
            f"(기대={expected_keys}, 검출={last_detected_keys})."
        ),
        fatal=True,
    )


# =====================================================================
# 세션 격리 ByteTrack (전역 BaseTrack._count 미사용, ReID 미추가)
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


class _SimpleKalmanXYAH:
    """ByteTrack 표준 8상태(cx, cy, a, h, vx, vy, va, vh) 칼만 필터."""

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
            [2 * self._std_pos * h, 2 * self._std_pos * h, 1e-2, 2 * self._std_pos * h,
             10 * self._std_vel * h, 10 * self._std_vel * h, 1e-5, 10 * self._std_vel * h],
            dtype=np.float32,
        )
        return mean, np.diag(np.square(std))

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = max(1.0, float(mean[3]))
        std = np.array(
            [self._std_pos * h, self._std_pos * h, 1e-2, self._std_pos * h,
             self._std_vel * h, self._std_vel * h, 1e-5, self._std_vel * h],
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
class _ByteTrackItem:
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


class SessionByteTracker:
    """요청(세션)별 완전 격리된 ByteTrack 인스턴스. 전역 카운터/락을 사용하지 않는다."""

    def __init__(
        self,
        *,
        track_high_thresh: float = 0.25,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.25,
        match_thresh: float = 0.80,
        track_buffer_sec: float = 1.20,
    ) -> None:
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh
        self.track_buffer_sec = track_buffer_sec
        self._kf = _SimpleKalmanXYAH()
        self._next_id = 0
        self._step = 0
        self._tracked: list[_ByteTrackItem] = []
        self._lost: list[_ByteTrackItem] = []

    def _alloc_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def _association_ious(self, tracks: list[_ByteTrackItem], det_boxes: np.ndarray) -> np.ndarray:
        predicted = np.stack([t.predicted_box for t in tracks], axis=0)
        ious = _box_iou_matrix(predicted, det_boxes)
        # 회전/화면 경계 진입 때 종횡비가 급변하면 칼만 예측 박스가 실제 차보다 작아진다.
        # 직전까지 보이던 track에 한해 마지막 실측 박스도 사용한다. 유실 track은 예측만 사용한다.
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

        # Stage 1: high-confidence detections <-> tracked + lost pool
        activated_now: list[_ByteTrackItem] = []
        refind_now: list[_ByteTrackItem] = []
        lost_now: list[_ByteTrackItem] = []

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

        # Stage 2: remaining active tracks <-> low-confidence detections (ByteTrack 핵심)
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

        # Stage 3: unconfirmed tracks <-> remaining high-confidence detections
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

        # Stage 4: start new tracks
        for ir in u_rem:
            det = rem_high[ir]
            if det.score < self.new_track_thresh:
                continue
            det_arr = np.array(det.box, dtype=np.float32)
            mean, cov = self._kf.initiate(_xyxy_to_xyah(det_arr))
            new_track = _ByteTrackItem(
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

        # Stage 5: update tracked / lost pools using video-time expiry
        active_ids = {t.track_id for t in activated_now} | {t.track_id for t in refind_now}
        self._tracked = activated_now + refind_now
        next_lost = [
            t for t in self._lost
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
# 차량 상태, 기하학/slot 주차 판정, 등장 순서 및 이벤트 발행
# =====================================================================
def _box_iou(a: Box, b: Box) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / area if area > 0.0 else 0.0


def _box_center(box: Box) -> Point:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _box_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


@dataclass
class _TrackedVehicleV2:
    analysis_vehicle_id: str
    initial_track_id: int
    current_track_id: int
    first_seen_sec: float
    last_seen_sec: float
    last_box: Box
    linked_track_ids: list[int] = field(default_factory=list)
    observed_sec: float = 0.0
    velocity_px_per_sec: Point = (0.0, 0.0)
    entry_order: int | None = None
    entered_emitted: bool = False
    missing_since: float | None = None

    # 주차 판정 후보 및 확정 상태
    candidate_status: ParkingStatus = "NOT_PARKED"
    candidate_seat_ids: tuple[int, ...] = ()
    anchor_center: Point = (0.0, 0.0)
    still_since: float = 0.0
    confirmed_status: ParkingStatus = "NOT_PARKED"
    confirmed_seat_ids: tuple[int, ...] = ()
    version: int = 0
    parking_state_dirty: bool = False
    last_detection_score: float | None = None
    qualified_detection_score: float | None = None
    entered_detection_score: float | None = None
    confirmed_detection_score: float | None = None
    emitted_parking_detection_score: float | None = None


def _evaluate_vehicle_overlaps(
    box: Box,
    seats: list[ResolvedSeat],
    width: int,
    height: int,
) -> list[tuple[ResolvedSeat, float, float]]:
    """수직 시점 차량 전체 박스(화면 내 클리핑)와 각 등록 주차면의 겹침 비율을 계산한다."""
    vx1 = max(0.0, min(float(width), box[0]))
    vy1 = max(0.0, min(float(height), box[1]))
    vx2 = max(0.0, min(float(width), box[2]))
    vy2 = max(0.0, min(float(height), box[3]))
    veh_area = max(0.0, vx2 - vx1) * max(0.0, vy2 - vy1)
    if veh_area <= 1.0:
        return []
    clip_box = (vx1, vy1, vx2, vy2)

    overlaps: list[tuple[ResolvedSeat, float, float]] = []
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
    seats: list[ResolvedSeat],
) -> tuple[dict[int, Literal["empty", "occupied"]], int, int]:
    """slot.onnx의 empty/occupied 결과를 보존하여 등록된 실제 주차면(seat_id)에 연결한다."""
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
        best_seat: ResolvedSeat | None = None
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
    seats: list[ResolvedSeat],
    width: int,
    height: int,
    opts: ParkingOptionsV2,
    *,
    engine: ParkingEngine,
    slot_states: dict[int, Literal["empty", "occupied"]] | None = None,
) -> tuple[ParkingStatus, tuple[int, ...]]:
    overlaps = _evaluate_vehicle_overlaps(box, seats, width, height)
    if not overlaps:
        return "NOT_PARKED", ()

    relevant = [item for item in overlaps if item[1] >= opts.min_overlap]
    if not relevant:
        return "NOT_PARKED", ()

    straddled = [item for item in relevant if item[1] >= opts.two_slot_overlap]
    if len(straddled) >= 2:
        seat_ids = tuple(sorted(item[0].seat_id for item in straddled))
        return "WRONG_PARKING", seat_ids

    best_seat, best_containment, _ = relevant[0]
    outside = 1.0 - best_containment
    if outside >= opts.overline_ratio:
        seat_ids = tuple(sorted(item[0].seat_id for item in relevant))
        return "WRONG_PARKING", seat_ids

    if engine == "slot" and slot_states is not None:
        observed_slot_state = slot_states.get(best_seat.seat_id)
        if observed_slot_state == "empty":
            return "NOT_PARKED", ()

    return "PARKED", (best_seat.seat_id,)


def _update_vehicle_parking_state(
    vehicle: _TrackedVehicleV2,
    cand_status: ParkingStatus,
    cand_seat_ids: tuple[int, ...],
    video_time_sec: float,
    opts: ParkingOptionsV2,
) -> bool:
    """정지·이탈 시간 기준(영상 시각)으로 확정 주차 상태를 갱신한다. 변경 시 True."""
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

    # cand_status == "NOT_PARKED": 실제로 추적 중인 차량이 주차면을 벗어나 유지될 때만 NOT_PARKED 전환
    if vehicle.confirmed_status != "NOT_PARKED":
        if video_time_sec - vehicle.still_since >= opts.leave_confirm_sec - EPS:
            vehicle.confirmed_status = "NOT_PARKED"
            vehicle.confirmed_seat_ids = ()
            vehicle.parking_state_dirty = True
            return True
    return False


def _relink_vehicle_candidates(
    box: Box,
    lost_vehicles: dict[str, _TrackedVehicleV2],
    video_time_sec: float,
    opts: ParkingOptionsV2,
) -> list[str]:
    center = _box_center(box)
    cand_area = _box_area(box)
    short: list[str] = []
    long_match: list[str] = []
    for vid, veh in lost_vehicles.items():
        # 새 ID가 나온 프레임에서는 missing_since가 아직 설정되지 않았을 수 있다.
        # 이 경우에도 마지막 관측 시각부터의 간격으로 동일 차량 재연결을 검사한다.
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
        if speed >= max(opts.move_px * 1.5, 0.15 * scale) and d > opts.move_px:
            cos_sim = (vx * dx + vy * dy) / (speed * d)
            if cos_sim < -0.20:
                continue

        if gap <= opts.lost_grace_sec + EPS:
            if d <= max(opts.move_px, 0.35 * scale) and iou >= 0.25:
                short.append(vid)
        else:
            # 유지 시간이 길더라도 빠르게 이동하던 차량의 이전 자리에 새 차량이 들어오는 경우를 합치지 않는다.
            if speed >= max(opts.move_px * 2.0, 0.25 * scale):
                continue
            if iou >= 0.60 and d <= max(opts.move_px * 1.5, 0.25 * scale):
                long_match.append(vid)
    return short or long_match


def analyze_parking_video_v2(
    session_id: str,
    file_stream: BinaryIO,
    filename: str | None,
    parking_engine: ParkingEngine,
    raw_context: str | None,
    raw_options: str | None,
    emitter: StreamEmitter,
    *,
    vehicle_detector_factory: Any = None,
    slot_model_factory: Any = None,
) -> None:
    """주차 영상을 독립 분석하여 layout_ready, vehicle_entered, parking_changed, metrics, source_complete를 스트리밍한다."""
    total_start = time.perf_counter()
    if parking_engine not in {"geometry", "slot"}:
        raise V2AnalysisError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"지원하지 않는 parking_engine입니다: {parking_engine}",
            fatal=True,
        )
    context = parse_parking_context(raw_context)
    opts = ParkingOptionsV2.from_raw(raw_options)

    stage_start = time.perf_counter()
    try:
        with stage_video(file_stream, filename, checkpoint=emitter.checkpoint) as video_path:
            _analyze_staged_parking_video_v2(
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
        raise V2AnalysisError(stage="upload", code="INVALID_VIDEO", message=str(exc), fatal=True) from exc


def _analyze_staged_parking_video_v2(
    *,
    session_id: str,
    video_path: Any,
    parking_engine: ParkingEngine,
    context: ParkingContextV2,
    opts: ParkingOptionsV2,
    emitter: StreamEmitter,
    total_start: float,
    upload_stage_ms: float,
    vehicle_detector_factory: Any = None,
    slot_model_factory: Any = None,
) -> None:
    emitter.checkpoint()

    # 모델 준비 (필요한 최소 모델만 로드: 주차 차량 탐지는 car_seg.onnx 전용)
    model_start = time.perf_counter()
    if vehicle_detector_factory is not None:
        vehicle_detector, veh_cold = vehicle_detector_factory()
    else:
        vehicle_detector, veh_cold = get_parking_vehicle_detector()
    assert vehicle_detector is not None

    need_slot_model = (parking_engine == "slot") or (context.layout is None)
    slot_model: hoonseok_service.Model | None = None
    slot_cold = False
    if need_slot_model:
        if slot_model_factory is not None:
            slot_model, slot_cold = slot_model_factory()
        else:
            slot_model, slot_cold = get_slot_model()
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
        raise V2AnalysisError(stage="decode", code="INVALID_VIDEO", message=str(exc), fatal=True) from exc

    try:
        _run_parking_loop(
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


def _run_parking_loop(
    *,
    session_id: str,
    cap: Any,
    parking_engine: ParkingEngine,
    context: ParkingContextV2,
    opts: ParkingOptionsV2,
    emitter: StreamEmitter,
    vehicle_detector: Any,
    slot_model: hoonseok_service.Model | None,
    execution_devices: dict[str, dict[str, str]],
    cold_model_load: bool,
    total_start: float,
    upload_stage_ms: float,
    model_prepare_ms: float,
) -> None:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not isfinite(fps) or fps <= 0.0:
        fps = 25.0
    dt = 1.0 / fps

    decode_sec = 0.0
    t_dec = time.perf_counter()
    try:
        ok, first_frame = cap.read()
    except cv2.error as exc:
        raise V2AnalysisError(
            stage="decode",
            code="INVALID_VIDEO",
            message="영상 프레임을 읽을 수 없습니다.",
            fatal=True,
        ) from exc
    decode_sec += time.perf_counter() - t_dec

    if not ok or first_frame is None:
        raise V2AnalysisError(
            stage="decode",
            code="INVALID_VIDEO",
            message="읽을 수 있는 영상 프레임이 없습니다.",
            fatal=True,
        )

    frame_height, frame_width = first_frame.shape[:2]

    # 배치 준비: context.layout이 있으면 재탐지 생략, 없으면 초기 프레임에서 검출 후 layout_ready 송신
    layout_start = time.perf_counter()
    layout_reused = context.layout is not None
    layout_slot_infer_sec = 0.0
    buffered_frames: list[tuple[np.ndarray, float]] = [(first_frame, 0.0)]

    if layout_reused:
        seats = _validate_and_scale_layout(context, frame_width, frame_height)
    else:
        assert slot_model is not None
        scan_frames = [first_frame]
        # 최소 1장으로 우선 시도, 불일치 시 최대 layout_scan_frames장까지 추가 확보
        try:
            seats, inf_s = detect_layout_from_frames(scan_frames, slot_model, context)
            layout_slot_infer_sec += inf_s
        except V2AnalysisError as first_err:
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
                t_val = ts_more if isfinite(ts_more) and ts_more > buffered_frames[-1][1] else buffered_frames[-1][1] + dt
                buffered_frames.append((f_more, t_val))
                if read_idx >= next_target_idx:
                    scan_frames.append(f_more)
                    next_target_idx += extra_stride
                read_idx += 1
            seats, inf_s = detect_layout_from_frames(scan_frames, slot_model, context)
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

    # 세션 격리 ByteTrack 초기화
    tracker = SessionByteTracker(
        track_high_thresh=opts.vehicle_conf_high,
        track_low_thresh=opts.vehicle_conf_low,
        # 새 차량 생성은 추적 유지보다 강한 탐지 근거를 요구한다.
        new_track_thresh=max(opts.vehicle_conf_high, opts.vehicle_conf_new),
        match_thresh=0.80,
        track_buffer_sec=opts.track_buffer_sec,
    )

    vehicles: dict[str, _TrackedVehicleV2] = {}
    track_to_vehicle: dict[int, str] = {}
    next_entry_order = 1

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

    first_vehicle_elapsed_ms: float | None = None
    first_parking_elapsed_ms: float | None = None
    parking_event_count = 0

    def emit_parking_change(veh: _TrackedVehicleV2, at_sec: float) -> None:
        nonlocal first_parking_elapsed_ms, parking_event_count
        if not veh.entered_emitted or not veh.parking_state_dirty:
            return
        veh.parking_state_dirty = False
        veh.version += 1
        parking_event_count += 1
        if first_parking_elapsed_ms is None:
            first_parking_elapsed_ms = (time.perf_counter() - total_start) * 1000.0
        veh.emitted_parking_detection_score = veh.confirmed_detection_score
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
                "confidence": build_confidence_payload(
                    vehicle_detection=veh.emitted_parking_detection_score,
                ),
            },
            video_time_sec=round(at_sec, 3),
        )

    def flush_entered_vehicles(at_sec: float, *, final: bool = False) -> None:
        nonlocal next_entry_order, first_vehicle_elapsed_ms
        pending = [v for v in vehicles.values() if not v.entered_emitted]
        pending.sort(key=lambda v: (v.first_seen_sec, v.initial_track_id))

        for veh in pending:
            qualified = veh.observed_sec >= opts.entry_confirm_sec - EPS
            if qualified:
                veh.entry_order = next_entry_order
                next_entry_order += 1
                veh.entered_emitted = True
                if first_vehicle_elapsed_ms is None:
                    first_vehicle_elapsed_ms = (time.perf_counter() - total_start) * 1000.0
                entry_score = veh.last_detection_score if veh.missing_since is None else veh.qualified_detection_score
                veh.entered_detection_score = sanitize_confidence_score(entry_score)
                emitter.emit(
                    "vehicle_entered",
                    {
                        "entry_order": veh.entry_order,
                        "analysis_vehicle_id": veh.analysis_vehicle_id,
                        "initial_track_id": veh.initial_track_id,
                        "first_seen_sec": round(veh.first_seen_sec, 3),
                        "observed_sec": round(veh.observed_sec, 3),
                        "confidence": build_confidence_payload(
                            vehicle_detection=veh.entered_detection_score,
                        ),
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
        safe_upload_ms = max(0.0, upload_stage_ms)
        safe_model_ms = max(0.0, model_prepare_ms)
        safe_layout_ms = max(0.0, layout_detect_ms)
        safe_layout_slot_ms = max(0.0, layout_slot_infer_sec * 1000.0)
        decode_ms = max(0.0, decode_sec * 1000.0)
        vehicle_infer_ms = max(0.0, detect_infer_sec * 1000.0)
        slot_infer_ms = max(0.0, slot_infer_sec * 1000.0)
        inference_ms = vehicle_infer_ms + slot_infer_ms
        tracking_ms = max(0.0, tracking_sec * 1000.0)
        parking_eval_ms = max(0.0, parking_eval_sec * 1000.0)
        accounted = (
            safe_upload_ms
            + safe_model_ms
            + safe_layout_ms
            + decode_ms
            + inference_ms
            + tracking_ms
            + parking_eval_ms
        )
        other_ms = max(0.0, total_ms - accounted)
        entered_count = sum(1 for v in vehicles.values() if v.entered_emitted)
        return {
            "parking_engine": parking_engine,
            "cold_model_load": cold_model_load,
            "layout_reused": layout_reused,
            "execution_devices": execution_devices,
            "options": opts.to_dict(),
            "video": {
                "fps": round(fps, 3),
                "width": frame_width,
                "height": frame_height,
                "processed_video_sec": round(max(0.0, current_video_sec), 3),
            },
            "counts": {
                "frames_read": frames_read,
                "frames_ai_processed": frames_ai_processed,
                "parking_checks": parking_checks,
                "slot_inference_runs": slot_inference_runs,
                "vehicles_entered": entered_count,
                "parking_changes": parking_event_count,
                "registered_seats": len(seats),
            },
            "breakdown_ms": {
                "upload_stage_ms": round(safe_upload_ms, 2),
                "model_prepare_ms": round(safe_model_ms, 2),
                "layout_detect_ms": round(safe_layout_ms, 2),
                "layout_slot_inference_ms": round(safe_layout_slot_ms, 2),
                "decode_ms": round(decode_ms, 2),
                "inference_ms": round(inference_ms, 2),
                "vehicle_inference_ms": round(vehicle_infer_ms, 2),
                "slot_inference_ms": round(slot_infer_ms, 2),
                "tracking_ms": round(tracking_ms, 2),
                "parking_eval_ms": round(parking_eval_ms, 2),
                "other_ms": round(other_ms, 2),
            },
            "milestones_ms": {
                "total_elapsed_ms": round(total_ms, 2),
                "analysis_loop_ms": round(loop_ms, 2),
                "time_to_first_vehicle_ms": (
                    None if first_vehicle_elapsed_ms is None else round(max(0.0, first_vehicle_elapsed_ms), 2)
                ),
                "time_to_first_parking_ms": (
                    None if first_parking_elapsed_ms is None else round(max(0.0, first_parking_elapsed_ms), 2)
                ),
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
                raise V2AnalysisError(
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

    # 분석 시작 시 세션별 유효 옵션을 포함한 초기 metrics를 발행한다.
    emitter.emit("metrics", build_metrics_payload(0.0), video_time_sec=0.0)

    for frame, ts_sec in iter_frames():
        emitter.checkpoint()
        frames_read += 1
        video_time_sec = ts_sec

        if video_time_sec - last_track_sec < opts.track_interval_sec - EPS:
            continue
        step_dt = video_time_sec - last_track_sec if last_track_sec >= 0 else 0.0
        last_track_sec = video_time_sec
        frames_ai_processed += 1

        # 1) 차량 탐지
        t_inf = time.perf_counter()
        raw_dets = vehicle_detector.detect_vehicles(frame, conf_threshold=opts.vehicle_conf_low)
        detect_infer_sec += time.perf_counter() - t_inf

        # 2) 세션 격리 ByteTrack + 보수적 ID 연결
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
            vid: veh for vid, veh in vehicles.items()
            if vid not in seen_vids
            and (veh.missing_since is None or video_time_sec - veh.missing_since <= opts.relink_limit_sec + EPS)
        }

        relink_map: dict[int, list[str]] = {}
        for tid, box, _, _ in representatives:
            if tid not in track_to_vehicle:
                relink_map[tid] = _relink_vehicle_candidates(box, lost_pool, video_time_sec, opts)
        relink_counts = Counter(vid for cands in relink_map.values() for vid in cands)

        currently_seen_vids: set[str] = set()
        for tid, box, score, start_sec in sorted(representatives, key=lambda item: (item[3], item[0])):
            det_score = sanitize_confidence_score(score)
            vid = track_to_vehicle.get(tid)
            if vid is None:
                cands = relink_map.get(tid, [])
                if len(cands) == 1 and relink_counts[cands[0]] == 1:
                    vid = cands[0]
                    track_to_vehicle[tid] = vid
                else:
                    vid = f"v-{tid}"
                    track_to_vehicle[tid] = vid
                    vehicles[vid] = _TrackedVehicleV2(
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
                        last_detection_score=det_score,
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
            veh.last_detection_score = det_score
            if veh.qualified_detection_score is None and veh.observed_sec >= opts.entry_confirm_sec - EPS:
                veh.qualified_detection_score = det_score

        for vid, veh in vehicles.items():
            if vid not in currently_seen_vids and veh.missing_since is None:
                veh.missing_since = video_time_sec

        tracking_sec += time.perf_counter() - t_trk

        flush_entered_vehicles(video_time_sec, final=False)

        # 3) 주차 검사 간격 도달 시 geometry 또는 slot 엔진으로 주차 판정 수행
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
                if changed:
                    veh.confirmed_detection_score = veh.last_detection_score
                    if veh.entered_emitted:
                        emit_parking_change(veh, video_time_sec)
            parking_eval_sec += time.perf_counter() - t_pe

        if video_time_sec - last_metrics_sec >= opts.metrics_interval_sec - EPS:
            last_metrics_sec = video_time_sec
            emitter.emit("metrics", build_metrics_payload(video_time_sec), video_time_sec=round(video_time_sec, 3))

    final_video_sec = round(max(0.0, video_time_sec), 3)
    flush_entered_vehicles(final_video_sec, final=True)

    entered_vehicles = sorted(
        (v for v in vehicles.values() if v.entered_emitted),
        key=lambda v: v.entry_order or 0,
    )
    final_metrics = build_metrics_payload(final_video_sec)
    emitter.emit("metrics", final_metrics, video_time_sec=final_video_sec)
    emitter.emit(
        "source_complete",
        {
            "session_id": session_id,
            "source": "parking",
            "parking_engine": parking_engine,
            "zone_id": context.zone_id,
            "layout_reused": layout_reused,
            "options": opts.to_dict(),
            "vehicles": [
                {
                    "entry_order": v.entry_order,
                    "analysis_vehicle_id": v.analysis_vehicle_id,
                    "initial_track_id": v.initial_track_id,
                    "version": v.version,
                    "parking_status": v.confirmed_status,
                    "seat_ids": list(v.confirmed_seat_ids),
                    "seat_nos": [seat_no_by_id[sid] for sid in v.confirmed_seat_ids if sid in seat_no_by_id],
                    "confidence": build_confidence_payload(
                        vehicle_detection=(
                            v.emitted_parking_detection_score if v.version > 0 else v.entered_detection_score
                        ),
                    ),
                }
                for v in entered_vehicles
            ],
            "metrics": final_metrics,
        },
        video_time_sec=final_video_sec,
    )
