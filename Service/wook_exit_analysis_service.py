"""Wook 출차하기 전용 영상 분석 서비스.

기존 car_seg.onnx 탐지 로더·캐시(마스크 후처리 생략), SessionByteTracker,
실제 PTS 영상 IO(wook_live_video_io), 순수 다각형 기하학 계산을 읽기 전용으로 재사용하며,
요청마다 독립된 추적기·차량 상태로 초기 DB-영상 검증, 차량 추적·보수적 재연결,
원래 주차면 완전 이탈 감지 및 NDJSON 이벤트 송신을 수행한다.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from math import hypot
from pathlib import Path
from typing import Any, BinaryIO, Protocol

from Service import wook_parking_analyzer_v2
from Service.wook_analysis_service_v2 import V2AnalysisError
from Service.wook_exit_models import (
    DEFAULT_WOOK_EXIT_CONFIG,
    EPS,
    INITIAL_STATE_MISMATCH_CODE,
    INITIAL_STATE_MISMATCH_MESSAGE,
    Box,
    ExitAnalysisStatus,
    Point,
    ResolvedExitSeat,
    WookExitConfig,
    WookExitContext,
    WookExitDisconnected,
    WookExitError,
    build_exit_confidence,
    build_initial_binding_confidence,
    compute_seat_overlap,
    normalize_bbox,
    parse_exit_context,
    resolve_exit_seats,
    sanitize_live_score,
)
from Service.wook_live_models import WookLiveDisconnected, WookLiveError
from Service.wook_live_video_io import LiveVideoReader, open_live_video, stage_live_video
from Service.wook_parking_analyzer_v2 import SessionByteTracker


class WookExitEmitter(Protocol):
    """출차 분석 서비스가 NDJSON 이벤트를 즉시 송신하고 연결 종료를 점검하는 인터페이스."""

    def checkpoint(self) -> None: ...

    def emit(
        self,
        event_type: str,
        data: dict[str, Any],
        *,
        video_time_ms: int | None = None,
    ) -> None: ...


def _box_iou(a: Box, b: Box) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / area if area > 0.0 else 0.0


def _box_center(box: Box) -> Point:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _box_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _shift_box(box: Box, dx: float, dy: float) -> Box:
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def _resolve_reliable_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _resolve_reliable_duration_ms(
    reader: Any,
    *,
    last_pts_ms: int,
    last_frame_duration_ms: int | None,
) -> int | None:
    stream_dur = _resolve_reliable_int(getattr(reader, "duration_ms", None))
    if stream_dur is not None:
        return max(last_pts_ms, stream_dur)
    frame_dur = _resolve_reliable_int(last_frame_duration_ms)
    if frame_dur is not None:
        return last_pts_ms + frame_dur
    return None


def _compute_progress_ratio(
    *,
    processed_until_ms: int,
    duration_ms: int | None,
    frames_read: int,
    total_frames: int | None,
) -> float | None:
    """신뢰할 수 있는 전체 길이/프레임 수가 있을 때만 진행률을 계산한다 (임의 추정 금지)."""
    if duration_ms is not None and duration_ms > 0:
        return round(max(0.0, min(1.0, processed_until_ms / float(duration_ms))), 4)
    if total_frames is not None and total_frames > 0:
        return round(max(0.0, min(1.0, frames_read / float(total_frames))), 4)
    return None


@dataclass
class _InitialObservation:
    frame_index: int
    pts_ms: int
    track_id: int
    box: Box
    detection_score: float | None


@dataclass
class _InitialTrackCandidate:
    cand_id: int
    current_track_id: int
    last_box: Box
    last_seen_sec: float
    linked_track_ids: list[int] = field(default_factory=list)
    observations: list[_InitialObservation] = field(default_factory=list)
    missing_since: float | None = None
    velocity_px_per_sec: Point = (0.0, 0.0)


@dataclass
class _InitialFrameRecord:
    frame_index: int
    pts_ms: int
    frames_read: int
    frames_processed: int
    observations: list[tuple[int, int, Box, float | None]]  # (cand_id, raw_track_id, box, det_score)


@dataclass
class _BoundExitVehicle:
    analysis_vehicle_id: str
    parking_record_id: int
    vehicle_id: int
    plate: str
    original_seat: ResolvedExitSeat
    initial_seat_overlap: float
    current_track_id: int
    last_box: Box
    last_seen_sec: float
    last_seen_pts_ms: int
    linked_track_ids: list[int] = field(default_factory=list)
    last_detection_score: float | None = None
    missing_since: float | None = None
    velocity_px_per_sec: Point = (0.0, 0.0)
    analysis_status: ExitAnalysisStatus = "PARKED"
    departed_emitted: bool = False
    departed_video_time_ms: int | None = None
    disappeared_emitted: bool = False


def _load_exit_vehicle_detector() -> Any:
    """기존 car_seg.onnx 스레드 안전 캐시(마스크 후처리 생략)를 읽기 전용으로 재사용한다."""
    try:
        detector, _ = wook_parking_analyzer_v2.get_parking_vehicle_detector()
        return detector
    except V2AnalysisError as exc:
        raise WookExitError(code=exc.code, message=exc.message, fatal=True) from exc


def _create_exit_tracker(config: WookExitConfig) -> SessionByteTracker:
    return SessionByteTracker(
        track_high_thresh=config.vehicle_conf_high,
        track_low_thresh=config.vehicle_conf_low,
        new_track_thresh=max(config.vehicle_conf_high, config.vehicle_conf_new),
        match_thresh=0.80,
        track_buffer_sec=config.track_buffer_sec,
    )


def _is_spatially_plausible_continuation(
    last_box: Box,
    velocity_px_per_sec: Point,
    last_seen_sec: float,
    new_box: Box,
    video_time_sec: float,
    config: WookExitConfig,
) -> bool:
    """raw track_id가 같더라도 공간적으로 불가능한 점프(다른 차량으로 ID 전환)를 차단한다."""
    dt = max(0.0, video_time_sec - last_seen_sec)
    ox1, oy1, ox2, oy2 = last_box
    scale = max(1.0, max(ox2 - ox1, oy2 - oy1))
    old_area = _box_area(last_box)
    new_area = _box_area(new_box)
    if old_area > EPS and new_area > EPS:
        area_ratio = new_area / old_area
        if area_ratio < 0.25 or area_ratio > 4.0:
            return False

    iou_last = _box_iou(new_box, last_box)
    if iou_last > 0.05:
        return True

    vx, vy = velocity_px_per_sec
    pred_dt = min(dt, 1.0)
    pred_box = _shift_box(last_box, vx * pred_dt, vy * pred_dt)
    if _box_iou(new_box, pred_box) > 0.05:
        return True

    old_c = _box_center(last_box)
    pred_c = _box_center(pred_box)
    new_c = _box_center(new_box)
    d_last = hypot(new_c[0] - old_c[0], new_c[1] - old_c[1])
    d_pred = hypot(new_c[0] - pred_c[0], new_c[1] - pred_c[1])

    speed = hypot(vx, vy)
    max_jump = max(config.max_track_jump_scale * scale, config.move_px * 3.0) + max(scale * 2.5, speed * 2.0) * dt
    return min(d_last, d_pred) <= max_jump


def _update_velocity(
    prev_box: Box,
    new_box: Box,
    prev_vel: Point,
    dt_obs: float,
) -> Point:
    if dt_obs <= EPS:
        return prev_vel
    prev_c = _box_center(prev_box)
    cur_c = _box_center(new_box)
    inst_vx = (cur_c[0] - prev_c[0]) / dt_obs
    inst_vy = (cur_c[1] - prev_c[1]) / dt_obs
    old_vx, old_vy = prev_vel
    return (0.5 * old_vx + 0.5 * inst_vx, 0.5 * old_vy + 0.5 * inst_vy)


def _match_initial_relink_candidates(
    box: Box,
    lost_candidates: dict[int, _InitialTrackCandidate],
    video_time_sec: float,
    config: WookExitConfig,
) -> list[int]:
    center = _box_center(box)
    cand_area = _box_area(box)
    matches: list[int] = []
    for cid, cand in lost_candidates.items():
        missing_since = cand.missing_since if cand.missing_since is not None else cand.last_seen_sec
        gap = video_time_sec - missing_since
        if gap > config.relink_limit_sec + EPS:
            continue
        ox1, oy1, ox2, oy2 = cand.last_box
        scale = max(1.0, max(ox2 - ox1, oy2 - oy1))
        old_area = _box_area(cand.last_box)
        if old_area > EPS and cand_area > EPS:
            ratio = cand_area / old_area
            if ratio < 0.50 or ratio > 2.00:
                continue
        old_c = _box_center(cand.last_box)
        d = hypot(center[0] - old_c[0], center[1] - old_c[1])
        iou = _box_iou(box, cand.last_box)
        if iou >= 0.35 and d <= max(config.move_px * 1.5, 0.35 * scale):
            matches.append(cid)
    return matches


def _predict_vehicle_box(
    last_box: Box,
    velocity_px_per_sec: Point,
    last_seen_sec: float,
    video_time_sec: float,
) -> Box:
    dt = max(0.0, min(video_time_sec - last_seen_sec, 0.6))
    return _shift_box(last_box, velocity_px_per_sec[0] * dt, velocity_px_per_sec[1] * dt)


def _match_bound_relink_candidates(
    box: Box,
    lost_vehicles: dict[str, _BoundExitVehicle],
    video_time_sec: float,
    source_width: int,
    source_height: int,
    config: WookExitConfig,
) -> list[str]:
    """보수적 raw track_id 재연결 후보를 반환한다 (인접·모호 후보는 모두 포함해 호출부에서 거절)."""
    center = _box_center(box)
    cand_area = _box_area(box)
    short_matches: list[tuple[str, float]] = []
    medium_matches: list[tuple[str, float]] = []
    parked_seat_matches: list[tuple[str, float]] = []
    near_metrics: dict[str, tuple[float, float, float]] = {}  # vid -> (min_d, max_iou, scale)

    for vid, veh in lost_vehicles.items():
        if veh.disappeared_emitted:
            continue
        missing_since = veh.missing_since if veh.missing_since is not None else veh.last_seen_sec
        gap = video_time_sec - missing_since
        max_limit = (
            max(config.relink_limit_sec, config.parked_seat_relink_limit_sec)
            if veh.analysis_status == "PARKED"
            else config.relink_limit_sec
        )
        if gap > max_limit + EPS:
            continue

        ox1, oy1, ox2, oy2 = veh.last_box
        scale = max(1.0, max(ox2 - ox1, oy2 - oy1))
        old_area = _box_area(veh.last_box)
        if old_area > EPS and cand_area > EPS:
            area_ratio = cand_area / old_area
            if area_ratio < 0.50 or area_ratio > 2.00:
                continue

        old_c = _box_center(veh.last_box)
        dx = center[0] - old_c[0]
        dy = center[1] - old_c[1]
        d_last = hypot(dx, dy)
        iou_last = _box_iou(box, veh.last_box)

        vx, vy = veh.velocity_px_per_sec
        speed = hypot(vx, vy)
        pred_box = _predict_vehicle_box(veh.last_box, veh.velocity_px_per_sec, veh.last_seen_sec, video_time_sec)
        pred_c = _box_center(pred_box)
        d_pred = hypot(center[0] - pred_c[0], center[1] - pred_c[1])
        iou_pred = _box_iou(box, pred_box)
        min_d = min(d_last, d_pred)
        max_iou = max(iou_last, iou_pred)
        near_metrics[vid] = (min_d, max_iou, scale)

        if speed >= max(config.move_px * 1.5, 0.15 * scale) and d_last > config.move_px:
            cos_sim = (vx * dx + vy * dy) / (speed * d_last)
            if cos_sim < -0.20:
                continue

        if gap <= config.lost_grace_sec + EPS:
            if max_iou >= 0.25 and min_d <= max(config.move_px, 0.60 * scale):
                short_matches.append((vid, min_d))
                continue

        if gap <= config.relink_limit_sec + EPS:
            if speed < max(config.move_px * 2.0, 0.35 * scale):
                if iou_last >= 0.55 and d_last <= max(config.move_px * 1.5, 0.30 * scale):
                    medium_matches.append((vid, min_d))
                    continue

        if veh.analysis_status == "PARKED" and gap <= config.parked_seat_relink_limit_sec + EPS:
            seat_ov = compute_seat_overlap(box, veh.original_seat, source_width, source_height).overlap_ratio
            if seat_ov >= config.initial_match_min_overlap and iou_last >= 0.45:
                parked_seat_matches.append((vid, min_d))

    chosen = short_matches or medium_matches or parked_seat_matches
    if not chosen:
        return []

    chosen_ids = [vid for vid, _ in chosen]
    if len(chosen_ids) == 1:
        best_vid, best_d = chosen[0]
        # 다른 유실 차량도 비슷한 거리·겹침 범위에 있으면 모호한 재연결로 간주해 차단한다.
        for other_vid, (other_d, other_iou, other_scale) in near_metrics.items():
            if other_vid == best_vid:
                continue
            if (
                other_iou >= 0.15
                and other_d <= max(config.move_px * 1.5, best_d * 1.35)
                and other_d <= 0.85 * other_scale
            ):
                chosen_ids.append(other_vid)
    return chosen_ids


def _detach_swapped_active_tracks(
    *,
    active_by_vid: dict[str, tuple[int, Box, float, float]],
    vehicles: dict[str, _BoundExitVehicle],
    track_to_vehicle: dict[int, str],
    unmapped: list[tuple[int, Box, float, float]],
    video_time_sec: float,
    config: WookExitConfig,
) -> None:
    """차량끼리 근접·동시 출차할 때 raw track_id 교차/점프로 번호판 연결이 바뀌는 것을 방지한다."""
    pred_boxes: dict[str, Box] = {
        vid: _predict_vehicle_box(veh.last_box, veh.velocity_px_per_sec, veh.last_seen_sec, video_time_sec)
        for vid, veh in vehicles.items()
        if not veh.disappeared_emitted
    }
    pred_centers: dict[str, Point] = {vid: _box_center(box) for vid, box in pred_boxes.items()}

    detach_vids: set[str] = set()
    active_vids = list(active_by_vid.keys())

    # 1) 두 활성 차량 간 raw track_id 상호 교차(swap) 탐지
    for i in range(len(active_vids)):
        vid_a = active_vids[i]
        _, box_a, _, _ = active_by_vid[vid_a]
        c_a = _box_center(box_a)
        for j in range(i + 1, len(active_vids)):
            vid_b = active_vids[j]
            _, box_b, _, _ = active_by_vid[vid_b]
            c_b = _box_center(box_b)

            iou_keep = _box_iou(pred_boxes[vid_a], box_a) + _box_iou(pred_boxes[vid_b], box_b)
            iou_swap = _box_iou(pred_boxes[vid_a], box_b) + _box_iou(pred_boxes[vid_b], box_a)
            d_keep = hypot(pred_centers[vid_a][0] - c_a[0], pred_centers[vid_a][1] - c_a[1]) + hypot(
                pred_centers[vid_b][0] - c_b[0], pred_centers[vid_b][1] - c_b[1]
            )
            d_swap = hypot(pred_centers[vid_a][0] - c_b[0], pred_centers[vid_a][1] - c_b[1]) + hypot(
                pred_centers[vid_b][0] - c_a[0], pred_centers[vid_b][1] - c_a[1]
            )
            if iou_swap > iou_keep + 0.25 and d_swap < d_keep * 0.70:
                detach_vids.add(vid_a)
                detach_vids.add(vid_b)

    # 2) 단일 활성 트랙이 인접한 다른 유실 차량 위치로 넘어간 경우(ID hijacking) 차단
    for vid_a in active_vids:
        if vid_a in detach_vids:
            continue
        _, box_a, _, _ = active_by_vid[vid_a]
        veh_a = vehicles[vid_a]
        iou_self = max(_box_iou(box_a, veh_a.last_box), _box_iou(box_a, pred_boxes[vid_a]))
        for vid_b, veh_b in vehicles.items():
            if vid_b == vid_a or vid_b in active_by_vid or veh_b.disappeared_emitted:
                continue
            if (video_time_sec - veh_b.last_seen_sec) > config.relink_limit_sec + EPS:
                continue
            iou_other = max(_box_iou(box_a, veh_b.last_box), _box_iou(box_a, pred_boxes[vid_b]))
            if iou_other >= 0.45 and iou_self < 0.10:
                detach_vids.add(vid_a)
                break

    for vid in detach_vids:
        item = active_by_vid.pop(vid, None)
        if item is not None:
            tid = item[0]
            if track_to_vehicle.get(tid) == vid:
                del track_to_vehicle[tid]
            unmapped.append(item)


def _format_mismatch_message(reasons: list[dict[str, Any]]) -> str:
    if not reasons:
        return INITIAL_STATE_MISMATCH_MESSAGE
    short_parts: list[str] = []
    for reason in reasons:
        code = reason.get("reason_code")
        seat_no = reason.get("seat_no")
        plate = reason.get("plate")
        if code == "MISSING_OCCUPIED_VEHICLE":
            short_parts.append(f"{seat_no}({plate}) 미검출")
        elif code == "UNEXPECTED_VEHICLE_IN_EMPTY_SEAT":
            short_parts.append(f"{seat_no} 빈자리 예상 외 차량")
        elif code == "UNASSIGNED_EXTRA_VEHICLE":
            short_parts.append("주차면 외 추가 차량")
        elif code == "DUPLICATE_SEAT_MATCH":
            short_parts.append(f"{seat_no} 중복 차량 검출")
        elif code == "AMBIGUOUS_VEHICLE_SEAT_MATCH":
            cand_seats = reason.get("candidate_seats") or []
            if cand_seats:
                labels = "·".join(str(item.get("seat_no")) for item in cand_seats)
                short_parts.append(f"{labels} 모호한 위치")
            elif seat_no:
                short_parts.append(f"{seat_no} 위치 불명확")
            else:
                short_parts.append("모호한 차량 위치")
        elif code == "NO_OCCUPIED_SEATS_IN_DB":
            short_parts.append("DB 점유 차량 없음")
        else:
            short_parts.append(str(reason.get("message") or "초기 배치 불일치"))
    return f"{INITIAL_STATE_MISMATCH_MESSAGE} ({', '.join(short_parts)})"


def _evaluate_initial_matching(
    *,
    candidates: list[_InitialTrackCandidate],
    seats: list[ResolvedExitSeat],
    source_width: int,
    source_height: int,
    config: WookExitConfig,
) -> tuple[bool, dict[int, tuple[_InitialTrackCandidate, float]], list[dict[str, Any]]]:
    """영상의 차량 배치와 DB 점유 주차면의 일대일 대응을 검사하고, 불일치 시 위치별 사유를 모두 수집한다."""
    occupied_seats = [seat for seat in seats if seat.is_occupied]
    empty_seats = [seat for seat in seats if not seat.is_occupied]
    reasons: list[dict[str, Any]] = []

    if not occupied_seats:
        reasons.append(
            {
                "reason_code": "NO_OCCUPIED_SEATS_IN_DB",
                "seat_id": None,
                "seat_no": None,
                "parking_record_id": None,
                "vehicle_id": None,
                "plate": None,
                "track_ids": [],
                "bbox": None,
                "message": "DB에 출차 대상 점유(OCCUPIED) 주차면이 없습니다.",
            }
        )

    matches_by_seat: dict[int, list[tuple[_InitialTrackCandidate, float]]] = {}

    for cand in candidates:
        overlaps_by_seat: dict[int, float] = {}
        for seat in seats:
            ratios = [
                compute_seat_overlap(obs.box, seat, source_width, source_height).overlap_ratio
                for obs in cand.observations
            ]
            overlaps_by_seat[seat.seat_id] = sum(ratios) / float(len(ratios))

        bbox_norm = normalize_bbox(cand.observations[0].box, source_width, source_height)
        tid_str = str(cand.current_track_id)

        # 1) DB 빈자리(EMPTY)에 예상하지 못한 차량이 있는지 위치별로 기록
        hit_empty_seats = [
            seat
            for seat in empty_seats
            if overlaps_by_seat[seat.seat_id] >= config.initial_empty_seat_max_overlap
        ]
        for empty_seat in hit_empty_seats:
            ov = round(overlaps_by_seat[empty_seat.seat_id], 4)
            reasons.append(
                {
                    "reason_code": "UNEXPECTED_VEHICLE_IN_EMPTY_SEAT",
                    "seat_id": empty_seat.seat_id,
                    "seat_no": empty_seat.seat_no,
                    "parking_record_id": None,
                    "vehicle_id": None,
                    "plate": None,
                    "track_ids": [tid_str],
                    "bbox": bbox_norm,
                    "overlap": ov,
                    "message": f"DB 빈 주차면 {empty_seat.seat_no}에서 예상하지 못한 차량(track_id={tid_str})이 검출되었습니다.",
                }
            )

        # 2) 차량과 유의미하게 겹치는 주차면 확인 (추가 차량 / 다중 면 걸침 / 겹침 부족)
        significant_seats = [
            seat
            for seat in seats
            if overlaps_by_seat[seat.seat_id] >= config.initial_ambiguous_seat_overlap
        ]
        if not significant_seats:
            reasons.append(
                {
                    "reason_code": "UNASSIGNED_EXTRA_VEHICLE",
                    "seat_id": None,
                    "seat_no": None,
                    "parking_record_id": None,
                    "vehicle_id": None,
                    "plate": None,
                    "track_ids": [tid_str],
                    "bbox": bbox_norm,
                    "message": f"주차면 외부 위치에서 예상하지 못한 추가 차량(track_id={tid_str})이 검출되었습니다.",
                }
            )
            continue

        if len(significant_seats) >= 2:
            cand_seat_info = [
                {
                    "seat_id": seat.seat_id,
                    "seat_no": seat.seat_no,
                    "occupancy_status": seat.occupancy_status,
                    "overlap": round(overlaps_by_seat[seat.seat_id], 4),
                }
                for seat in significant_seats
            ]
            seat_names = ", ".join(seat.seat_no for seat in significant_seats)
            reasons.append(
                {
                    "reason_code": "AMBIGUOUS_VEHICLE_SEAT_MATCH",
                    "seat_id": None,
                    "seat_no": None,
                    "parking_record_id": None,
                    "vehicle_id": None,
                    "plate": None,
                    "track_ids": [tid_str],
                    "bbox": bbox_norm,
                    "candidate_seats": cand_seat_info,
                    "message": f"차량(track_id={tid_str})이 여러 주차면({seat_names})에 걸쳐 위치가 모호합니다.",
                }
            )
            continue

        matched_seat = significant_seats[0]
        if not matched_seat.is_occupied:
            # 빈 주차면 침범은 위에서 UNEXPECTED_VEHICLE_IN_EMPTY_SEAT로 이미 기록됨
            continue

        mean_overlap = overlaps_by_seat[matched_seat.seat_id]
        first_overlap = compute_seat_overlap(
            cand.observations[0].box,
            matched_seat,
            source_width,
            source_height,
        ).overlap_ratio
        if mean_overlap < config.initial_match_min_overlap or first_overlap < config.initial_match_min_overlap:
            reasons.append(
                {
                    "reason_code": "AMBIGUOUS_VEHICLE_SEAT_MATCH",
                    "seat_id": matched_seat.seat_id,
                    "seat_no": matched_seat.seat_no,
                    "parking_record_id": matched_seat.parking_record_id,
                    "vehicle_id": matched_seat.vehicle_id,
                    "plate": matched_seat.plate,
                    "track_ids": [tid_str],
                    "bbox": bbox_norm,
                    "overlap": round(mean_overlap, 4),
                    "message": (
                        f"주차면 {matched_seat.seat_no} 차량(track_id={tid_str})의 초기 겹침률"
                        f"({round(mean_overlap, 4)})이 기준({config.initial_match_min_overlap}) 미만입니다."
                    ),
                }
            )
            continue

        matches_by_seat.setdefault(matched_seat.seat_id, []).append((cand, mean_overlap))

    # 3) 한 주차면에 여러 차량이 중복 대응된 경우 기록
    seat_by_id = {seat.seat_id: seat for seat in seats}
    for sid, matched_list in matches_by_seat.items():
        if len(matched_list) > 1:
            seat = seat_by_id[sid]
            tids = [str(cand.current_track_id) for cand, _ in matched_list]
            reasons.append(
                {
                    "reason_code": "DUPLICATE_SEAT_MATCH",
                    "seat_id": seat.seat_id,
                    "seat_no": seat.seat_no,
                    "parking_record_id": seat.parking_record_id,
                    "vehicle_id": seat.vehicle_id,
                    "plate": seat.plate,
                    "track_ids": tids,
                    "bbox": None,
                    "message": f"주차면 {seat.seat_no}에 여러 차량(track_ids={','.join(tids)})이 중복 검출되었습니다.",
                }
            )

    # 4) DB 점유 주차면 중 영상에서 차량이 확인되지 않은 위치 기록
    for seat in occupied_seats:
        if seat.seat_id not in matches_by_seat:
            reasons.append(
                {
                    "reason_code": "MISSING_OCCUPIED_VEHICLE",
                    "seat_id": seat.seat_id,
                    "seat_no": seat.seat_no,
                    "parking_record_id": seat.parking_record_id,
                    "vehicle_id": seat.vehicle_id,
                    "plate": seat.plate,
                    "track_ids": [],
                    "bbox": None,
                    "message": f"DB 점유 주차면 {seat.seat_no}({seat.plate})에서 차량이 검출되지 않았습니다.",
                }
            )

    if reasons or len(matches_by_seat) != len(occupied_seats):
        return False, {}, reasons

    strict_matches = {sid: matched_list[0] for sid, matched_list in matches_by_seat.items()}
    return True, strict_matches, []


def _build_bound_vehicles(
    *,
    seat_to_match: dict[int, tuple[_InitialTrackCandidate, float]],
    seats: list[ResolvedExitSeat],
) -> tuple[dict[str, _BoundExitVehicle], dict[int, str], dict[int, str]]:
    occupied_seats = [seat for seat in seats if seat.is_occupied]
    vehicles: dict[str, _BoundExitVehicle] = {}
    track_to_vehicle: dict[int, str] = {}
    cand_to_vehicle: dict[int, str] = {}

    for seat in occupied_seats:
        cand, mean_overlap = seat_to_match[seat.seat_id]
        assert seat.parking_record_id is not None
        assert seat.vehicle_id is not None
        assert seat.plate is not None

        vid = f"exit-v-{seat.parking_record_id}"
        last_obs = cand.observations[-1]
        latest_score = next(
            (obs.detection_score for obs in reversed(cand.observations) if obs.detection_score is not None),
            None,
        )
        veh = _BoundExitVehicle(
            analysis_vehicle_id=vid,
            parking_record_id=seat.parking_record_id,
            vehicle_id=seat.vehicle_id,
            plate=seat.plate,
            original_seat=seat,
            initial_seat_overlap=round(mean_overlap, 4),
            current_track_id=cand.current_track_id,
            last_box=cand.last_box,
            last_seen_sec=cand.last_seen_sec,
            last_seen_pts_ms=last_obs.pts_ms,
            linked_track_ids=list(cand.linked_track_ids),
            last_detection_score=latest_score,
            missing_since=cand.missing_since,
            velocity_px_per_sec=cand.velocity_px_per_sec,
            analysis_status="PARKED",
        )
        vehicles[vid] = veh
        cand_to_vehicle[cand.cand_id] = vid
        for tid in cand.linked_track_ids:
            track_to_vehicle[tid] = vid

    return vehicles, track_to_vehicle, cand_to_vehicle


def _validate_and_bind_initial_state(
    *,
    init_candidates: dict[int, _InitialTrackCandidate],
    initial_frames: list[_InitialFrameRecord],
    seats: list[ResolvedExitSeat],
    zone_id: int,
    source_width: int,
    source_height: int,
    config: WookExitConfig,
    first_frame_fast_path: bool = False,
) -> tuple[dict[str, _BoundExitVehicle], dict[int, str], dict[int, str]] | None:
    """초기 영상(첫 프레임 우선, 불일치 시 짧은 관측 확인)과 DB 점유 주차면을 1:1 검증·연결한다.

    - first_frame_fast_path=True일 때: 첫 프레임에서 이미 완벽한 1:1 대응이 성립하면 즉시 연결을 반환하고,
      불일치하면 None을 반환해 짧은 초기 관측(단일 프레임 오탐 억제) 후 최종 판정한다.
    - 최종 검증에서도 불일치/모호성이 남으면 위치별 사유를 담아 INITIAL_STATE_MISMATCH를 발생시킨다.
    """
    if not initial_frames:
        raise WookExitError(
            code=INITIAL_STATE_MISMATCH_CODE,
            message=INITIAL_STATE_MISMATCH_MESSAGE,
            fatal=True,
        )

    if first_frame_fast_path:
        ok, seat_to_match, _ = _evaluate_initial_matching(
            candidates=list(init_candidates.values()),
            seats=seats,
            source_width=source_width,
            source_height=source_height,
            config=config,
        )
        if not ok:
            return None
        return _build_bound_vehicles(seat_to_match=seat_to_match, seats=seats)

    min_presence = min(config.initial_min_presence_frames, len(initial_frames))
    confirmed_candidates = [
        cand
        for cand in init_candidates.values()
        if len(cand.observations) >= min_presence
    ]
    ok, seat_to_match, reasons = _evaluate_initial_matching(
        candidates=confirmed_candidates,
        seats=seats,
        source_width=source_width,
        source_height=source_height,
        config=config,
    )
    if not ok:
        last_frame = initial_frames[-1]
        raise WookExitError(
            code=INITIAL_STATE_MISMATCH_CODE,
            message=_format_mismatch_message(reasons),
            fatal=True,
            details={
                "zone_id": zone_id,
                "frame_index": last_frame.frame_index,
                "pts_ms": last_frame.pts_ms,
                "expected_occupied_count": sum(1 for seat in seats if seat.is_occupied),
                "detected_vehicle_count": len(confirmed_candidates),
                "reasons": reasons,
            },
        )
    return _build_bound_vehicles(seat_to_match=seat_to_match, seats=seats)


def analyze_exit_video(
    session_id: str,
    file_stream: BinaryIO,
    filename: str | None,
    raw_exit_context: str | None,
    emitter: WookExitEmitter,
    *,
    config: WookExitConfig = DEFAULT_WOOK_EXIT_CONFIG,
    vehicle_detector_factory: Callable[[], Any] | None = None,
    tracker_factory: Callable[[WookExitConfig], Any] | None = None,
    video_opener: Callable[[Path], AbstractContextManager[LiveVideoReader]] | None = None,
) -> None:
    """출차 영상을 분석하여 초기 검증·추적·완전 이탈·소멸·진행·완료 NDJSON 이벤트를 스트리밍한다."""
    del session_id  # envelope.session_id는 스트림 emitter가 부여한다.
    emitter.checkpoint()
    context = parse_exit_context(raw_exit_context)

    try:
        with stage_live_video(file_stream, filename, checkpoint=emitter.checkpoint) as video_path:
            emitter.checkpoint()
            vehicle_detector = (
                vehicle_detector_factory()
                if vehicle_detector_factory is not None
                else _load_exit_vehicle_detector()
            )
            emitter.checkpoint()

            opener = video_opener if video_opener is not None else open_live_video
            with opener(video_path) as reader:
                _run_exit_analysis_loop(
                    reader=reader,
                    context=context,
                    config=config,
                    emitter=emitter,
                    vehicle_detector=vehicle_detector,
                    tracker_factory=tracker_factory,
                )
    except WookLiveDisconnected as exc:
        raise WookExitDisconnected from exc
    except WookLiveError as exc:
        raise WookExitError(code=exc.code, message=exc.message, fatal=exc.fatal) from exc


def _run_exit_analysis_loop(
    *,
    reader: LiveVideoReader,
    context: WookExitContext,
    config: WookExitConfig,
    emitter: WookExitEmitter,
    vehicle_detector: Any,
    tracker_factory: Callable[[WookExitConfig], Any] | None,
) -> None:
    tracker = tracker_factory(config) if tracker_factory is not None else _create_exit_tracker(config)

    seats: list[ResolvedExitSeat] | None = None
    source_width = 0
    source_height = 0

    total_frames = _resolve_reliable_int(getattr(reader, "total_frames", None))
    stream_duration_ms = _resolve_reliable_int(getattr(reader, "duration_ms", None))
    last_processed_pts_ms: int | None = None
    last_progress_pts_ms: int | None = None
    last_video_pts_ms = 0
    last_frame_duration_ms: int | None = None
    frames_seen = 0
    frames_processed = 0

    # 초기 검증 전용 제한 버퍼 (최대 initial_validation_frames개의 경량 메타데이터만 보관)
    validated = False
    next_init_cand_id = 1
    init_candidates: dict[int, _InitialTrackCandidate] = {}
    init_track_to_cand: dict[int, int] = {}
    initial_frames: list[_InitialFrameRecord] = []

    # 초기 검증 완료 후 요청별 독립 차량 상태
    vehicles: dict[str, _BoundExitVehicle] = {}
    track_to_vehicle: dict[int, str] = {}
    seat_order_index: dict[int, int] = {}

    def build_track_payload(
        veh: _BoundExitVehicle,
        raw_track_id: int,
        box: Box,
        det_score: float | None,
        current_overlap: float,
    ) -> dict[str, Any]:
        return {
            "analysis_vehicle_id": veh.analysis_vehicle_id,
            "track_id": str(raw_track_id),
            "parking_record_id": veh.parking_record_id,
            "vehicle_id": veh.vehicle_id,
            "plate": veh.plate,
            "original_seat_id": veh.original_seat.seat_id,
            "original_seat_no": veh.original_seat.seat_no,
            "bbox": normalize_bbox(box, source_width, source_height),
            "observed": True,
            "analysis_status": veh.analysis_status,
            "confidence": build_exit_confidence(
                vehicle_detection=det_score,
                initial_seat_overlap=veh.initial_seat_overlap,
                current_seat_overlap=current_overlap,
            ),
        }

    def maybe_emit_departure(
        veh: _BoundExitVehicle,
        raw_track_id: int,
        det_score: float | None,
        raw_overlap_ratio: float,
        at_pts_ms: int,
    ) -> None:
        if veh.analysis_status != "PARKED" or veh.departed_emitted:
            return
        if raw_overlap_ratio <= config.departure_overlap_epsilon:
            veh.analysis_status = "EXITING"
            veh.departed_emitted = True
            veh.departed_video_time_ms = at_pts_ms
            emitter.emit(
                "seat_departed",
                {
                    "analysis_vehicle_id": veh.analysis_vehicle_id,
                    "track_id": str(raw_track_id),
                    "parking_record_id": veh.parking_record_id,
                    "vehicle_id": veh.vehicle_id,
                    "seat_id": veh.original_seat.seat_id,
                    "detected_video_time_ms": at_pts_ms,
                    "confidence": build_exit_confidence(
                        vehicle_detection=det_score,
                        initial_seat_overlap=veh.initial_seat_overlap,
                        current_seat_overlap=round(raw_overlap_ratio, 4),
                    ),
                },
                video_time_ms=at_pts_ms,
            )

    def emit_progress(at_pts_ms: int, *, force: bool = False) -> None:
        nonlocal last_progress_pts_ms
        if (
            not force
            and last_progress_pts_ms is not None
            and (at_pts_ms - last_progress_pts_ms) < config.progress_interval_ms
        ):
            return
        last_progress_pts_ms = at_pts_ms
        ratio = _compute_progress_ratio(
            processed_until_ms=at_pts_ms,
            duration_ms=stream_duration_ms,
            frames_read=frames_seen,
            total_frames=total_frames,
        )
        emitter.emit(
            "progress",
            {
                "frames_read": frames_seen,
                "frames_processed": frames_processed,
                "processed_frames": frames_processed,
                "total_frames": total_frames,
                "processed_until_ms": at_pts_ms,
                "duration_ms": stream_duration_ms,
                "progress_ratio": ratio,
            },
            video_time_ms=at_pts_ms,
        )

    def finalize_initial_validation(*, first_frame_fast_path: bool = False) -> bool:
        nonlocal validated, vehicles, track_to_vehicle
        assert seats is not None
        bound = _validate_and_bind_initial_state(
            init_candidates=init_candidates,
            initial_frames=initial_frames,
            seats=seats,
            zone_id=context.zone_id,
            source_width=source_width,
            source_height=source_height,
            config=config,
            first_frame_fast_path=first_frame_fast_path,
        )
        if bound is None:
            return False
        vehicles, track_to_vehicle, cand_to_vehicle = bound
        validated = True

        last_init_frame = initial_frames[-1]
        bindings = [
            {
                "analysis_vehicle_id": veh.analysis_vehicle_id,
                "track_id": str(veh.current_track_id),
                "parking_record_id": veh.parking_record_id,
                "vehicle_id": veh.vehicle_id,
                "plate": veh.plate,
                "original_seat_id": veh.original_seat.seat_id,
                "original_seat_no": veh.original_seat.seat_no,
                "initial_seat_overlap": veh.initial_seat_overlap,
                "analysis_status": "PARKED",
                "confidence": build_initial_binding_confidence(
                    vehicle_detection=veh.last_detection_score,
                    initial_seat_overlap=veh.initial_seat_overlap,
                ),
            }
            for veh in sorted(vehicles.values(), key=lambda v: seat_order_index[v.original_seat.seat_id])
        ]
        emitter.emit(
            "initial_validated",
            {
                "zone_id": context.zone_id,
                "source_width": source_width,
                "source_height": source_height,
                "validated_frame_index": last_init_frame.frame_index,
                "validated_pts_ms": last_init_frame.pts_ms,
                "total_frames": total_frames,
                "duration_ms": stream_duration_ms,
                "seats": [
                    {
                        "seat_id": seat.seat_id,
                        "seat_no": seat.seat_no,
                        "polygon": seat.polygon_norm,
                        "occupancy_status": seat.occupancy_status,
                    }
                    for seat in seats
                ],
                "bindings": bindings,
            },
            video_time_ms=last_init_frame.pts_ms,
        )

        # 초기 검증에 사용한 소수의 과거 프레임을 각 시점의 실제 관측값 그대로 순서대로 송신한다.
        for frame_rec in initial_frames:
            frame_tracks: list[tuple[int, dict[str, Any]]] = []
            for cand_id, raw_tid, box, det_score in frame_rec.observations:
                vid = cand_to_vehicle.get(cand_id)
                if vid is None:
                    continue
                veh = vehicles[vid]
                ov_res = compute_seat_overlap(box, veh.original_seat, source_width, source_height)
                maybe_emit_departure(veh, raw_tid, det_score, ov_res.overlap_ratio, frame_rec.pts_ms)
                frame_tracks.append(
                    (
                        seat_order_index[veh.original_seat.seat_id],
                        build_track_payload(veh, raw_tid, box, det_score, round(ov_res.overlap_ratio, 4)),
                    )
                )
            frame_tracks.sort(key=lambda item: item[0])
            emitter.emit(
                "tracking_frame",
                {
                    "frame_index": frame_rec.frame_index,
                    "pts_ms": frame_rec.pts_ms,
                    "source_width": source_width,
                    "source_height": source_height,
                    "processed_until_ms": frame_rec.pts_ms,
                    "tracks": [payload for _, payload in frame_tracks],
                },
                video_time_ms=frame_rec.pts_ms,
            )

        initial_frames.clear()
        init_candidates.clear()
        init_track_to_cand.clear()
        emit_progress(last_init_frame.pts_ms, force=True)
        return True

    for video_frame in reader.iter_frames(checkpoint=emitter.checkpoint):
        emitter.checkpoint()
        frames_seen += 1
        pts_ms = video_frame.pts_ms
        last_video_pts_ms = pts_ms
        if video_frame.duration_ms is not None and video_frame.duration_ms > 0:
            last_frame_duration_ms = video_frame.duration_ms

        if seats is None:
            bgr = video_frame.to_bgr()
            source_height, source_width = int(bgr.shape[0]), int(bgr.shape[1])
            seats = resolve_exit_seats(context, source_width, source_height)
            seat_order_index = {seat.seat_id: idx for idx, seat in enumerate(seats)}
            last_processed_pts_ms = pts_ms
        else:
            assert last_processed_pts_ms is not None
            if (pts_ms - last_processed_pts_ms) < config.process_interval_ms:
                continue
            last_processed_pts_ms = pts_ms
            bgr = video_frame.to_bgr()

        frames_processed += 1
        video_time_sec = pts_ms / 1000.0
        emitter.checkpoint()

        # 1) car_seg.onnx 실제 차량 탐지 (마스크 후처리 생략)
        raw_dets = vehicle_detector.detect_vehicles(bgr, conf_threshold=config.vehicle_conf_low)
        # 2) 요청 격리 SessionByteTracker
        tracked_items = tracker.update(raw_dets, video_time_sec)

        if not validated:
            # --- 초기 검증 구간: 짧은 제한 프레임 동안만 후보 관측 수집 ---
            active_by_cid: dict[int, tuple[int, Box, float, float]] = {}
            unmapped_init: list[tuple[int, Box, float, float]] = []

            for tid, box, score, start_sec in tracked_items:
                mapped_cid = init_track_to_cand.get(tid)
                if mapped_cid is not None:
                    cand = init_candidates[mapped_cid]
                    if not _is_spatially_plausible_continuation(
                        cand.last_box,
                        cand.velocity_px_per_sec,
                        cand.last_seen_sec,
                        box,
                        video_time_sec,
                        config,
                    ):
                        del init_track_to_cand[tid]
                        unmapped_init.append((tid, box, score, start_sec))
                    elif mapped_cid not in active_by_cid or cand.current_track_id == tid:
                        active_by_cid[mapped_cid] = (tid, box, score, start_sec)
                else:
                    unmapped_init.append((tid, box, score, start_sec))

            reps_init = list(active_by_cid.values())
            for item in unmapped_init:
                if not any(_box_iou(item[1], ex[1]) >= config.duplicate_track_iou for ex in reps_init):
                    reps_init.append(item)

            seen_cids = set(active_by_cid.keys())
            lost_init_pool = {
                cid: cand
                for cid, cand in init_candidates.items()
                if cid not in seen_cids
            }
            relink_init_map: dict[int, list[int]] = {}
            for tid, box, _, _ in reps_init:
                if tid not in init_track_to_cand:
                    relink_init_map[tid] = _match_initial_relink_candidates(box, lost_init_pool, video_time_sec, config)
            relink_init_counts = Counter(cid for cids in relink_init_map.values() for cid in cids)

            currently_seen_cids: set[int] = set()
            frame_obs: list[tuple[int, int, Box, float | None]] = []

            for tid, box, score, _ in sorted(reps_init, key=lambda item: (item[3], item[0])):
                det_score = sanitize_live_score(score)
                cid = init_track_to_cand.get(tid)
                if cid is None:
                    cands = relink_init_map.get(tid, [])
                    if len(cands) == 1 and relink_init_counts[cands[0]] == 1:
                        cid = cands[0]
                        init_track_to_cand[tid] = cid
                    else:
                        cid = next_init_cand_id
                        next_init_cand_id += 1
                        init_track_to_cand[tid] = cid
                        init_candidates[cid] = _InitialTrackCandidate(
                            cand_id=cid,
                            current_track_id=tid,
                            last_box=box,
                            last_seen_sec=video_time_sec,
                            linked_track_ids=[tid],
                        )

                cand = init_candidates[cid]
                if cid in currently_seen_cids:
                    continue
                currently_seen_cids.add(cid)

                if cand.missing_since is not None:
                    cand.missing_since = None
                elif cand.last_seen_sec < video_time_sec:
                    cand.velocity_px_per_sec = _update_velocity(
                        cand.last_box,
                        box,
                        cand.velocity_px_per_sec,
                        video_time_sec - cand.last_seen_sec,
                    )

                if tid != cand.current_track_id:
                    cand.current_track_id = tid
                    if tid not in cand.linked_track_ids:
                        cand.linked_track_ids.append(tid)
                cand.last_seen_sec = video_time_sec
                cand.last_box = box
                cand.observations.append(
                    _InitialObservation(
                        frame_index=video_frame.frame_index,
                        pts_ms=pts_ms,
                        track_id=tid,
                        box=box,
                        detection_score=det_score,
                    )
                )
                frame_obs.append((cid, tid, box, det_score))

            for cid, cand in init_candidates.items():
                if cid not in currently_seen_cids and cand.missing_since is None:
                    cand.missing_since = video_time_sec

            initial_frames.append(
                _InitialFrameRecord(
                    frame_index=video_frame.frame_index,
                    pts_ms=pts_ms,
                    frames_read=frames_seen,
                    frames_processed=frames_processed,
                    observations=frame_obs,
                )
            )

            # 첫 프레임에서 이미 완벽한 1:1 대응이 성립하면 즉시 연결 확정 후 다음 프레임부터 본 추적을 진행한다.
            # 첫 프레임에 단일 프레임 오탐 등이 있을 때만 짧은 초기 관측 구간(최대 initial_validation_frames)으로 확인한다.
            if len(initial_frames) == 1 and config.initial_validation_frames > 1:
                finalize_initial_validation(first_frame_fast_path=True)
            elif len(initial_frames) >= config.initial_validation_frames:
                finalize_initial_validation(first_frame_fast_path=False)
            continue

        # --- 본 추적·완전 이탈 감지 구간 (초기 검증 통과 이후) ---
        active_by_vid: dict[str, tuple[int, Box, float, float]] = {}
        unmapped: list[tuple[int, Box, float, float]] = []

        for tid, box, score, start_sec in tracked_items:
            mapped_vid = track_to_vehicle.get(tid)
            if mapped_vid is not None:
                veh = vehicles[mapped_vid]
                if veh.disappeared_emitted or not _is_spatially_plausible_continuation(
                    veh.last_box,
                    veh.velocity_px_per_sec,
                    veh.last_seen_sec,
                    box,
                    video_time_sec,
                    config,
                ):
                    # 추적 ID 숫자만 같고 공간적으로 다른 차량이면 기존 DB 차량 연결을 넘기지 않는다.
                    del track_to_vehicle[tid]
                    unmapped.append((tid, box, score, start_sec))
                elif mapped_vid not in active_by_vid or veh.current_track_id == tid:
                    active_by_vid[mapped_vid] = (tid, box, score, start_sec)
            else:
                unmapped.append((tid, box, score, start_sec))

        _detach_swapped_active_tracks(
            active_by_vid=active_by_vid,
            vehicles=vehicles,
            track_to_vehicle=track_to_vehicle,
            unmapped=unmapped,
            video_time_sec=video_time_sec,
            config=config,
        )

        filtered_unmapped: list[tuple[int, Box, float, float]] = []
        existing_boxes = [item[1] for item in active_by_vid.values()]
        for item in unmapped:
            if not any(_box_iou(item[1], ex_box) >= config.duplicate_track_iou for ex_box in existing_boxes):
                filtered_unmapped.append(item)
                existing_boxes.append(item[1])

        seen_vids = set(active_by_vid.keys())
        lost_pool = {
            vid: veh
            for vid, veh in vehicles.items()
            if vid not in seen_vids and not veh.disappeared_emitted
        }

        relink_map: dict[int, list[str]] = {}
        for tid, box, _, _ in filtered_unmapped:
            relink_map[tid] = _match_bound_relink_candidates(
                box,
                lost_pool,
                video_time_sec,
                source_width,
                source_height,
                config,
            )
        relink_counts = Counter(vid for cands in relink_map.values() for vid in cands)

        observed_bindings: list[tuple[int, _BoundExitVehicle, Box, float | None]] = []
        currently_seen_vids: set[str] = set()

        # 1) 기존 연결 유지 트랙
        for vid, (tid, box, score, _) in active_by_vid.items():
            currently_seen_vids.add(vid)
            observed_bindings.append((tid, vehicles[vid], box, sanitize_live_score(score)))

        # 2) 확실한 1:1 보수적 재연결 트랙 (모호하거나 예상치 못한 새 차량은 연결하지 않음)
        for tid, box, score, _ in filtered_unmapped:
            cands = relink_map.get(tid, [])
            if len(cands) == 1 and relink_counts[cands[0]] == 1:
                vid = cands[0]
                if vid in currently_seen_vids:
                    continue
                track_to_vehicle[tid] = vid
                currently_seen_vids.add(vid)
                observed_bindings.append((tid, vehicles[vid], box, sanitize_live_score(score)))

        frame_tracks: list[tuple[int, dict[str, Any]]] = []
        for tid, veh, box, det_score in sorted(
            observed_bindings,
            key=lambda item: seat_order_index[item[1].original_seat.seat_id],
        ):
            if veh.missing_since is not None:
                veh.missing_since = None
            elif veh.last_seen_sec < video_time_sec:
                veh.velocity_px_per_sec = _update_velocity(
                    veh.last_box,
                    box,
                    veh.velocity_px_per_sec,
                    video_time_sec - veh.last_seen_sec,
                )

            if tid != veh.current_track_id:
                veh.current_track_id = tid
                if tid not in veh.linked_track_ids:
                    veh.linked_track_ids.append(tid)
            veh.last_seen_sec = video_time_sec
            veh.last_seen_pts_ms = pts_ms
            veh.last_box = box
            veh.last_detection_score = det_score

            # 실제 관측 박스와 원래 주차면 다각형의 교차 계산 -> 완전 이탈 시 즉시 seat_departed 1회 발행
            ov_res = compute_seat_overlap(box, veh.original_seat, source_width, source_height)
            maybe_emit_departure(veh, tid, det_score, ov_res.overlap_ratio, pts_ms)

            frame_tracks.append(
                (
                    seat_order_index[veh.original_seat.seat_id],
                    build_track_payload(veh, tid, box, det_score, round(ov_res.overlap_ratio, 4)),
                )
            )

        # 미관측 차량 상태 갱신 (PARKED 가림/유실은 이탈 확정 금지, EXITING 소멸만 track_disappeared 처리)
        for vid in sorted(vehicles.keys(), key=lambda key: seat_order_index[vehicles[key].original_seat.seat_id]):
            if vid in currently_seen_vids:
                continue
            veh = vehicles[vid]
            if veh.missing_since is None:
                veh.missing_since = video_time_sec
            if veh.analysis_status == "EXITING" and not veh.disappeared_emitted:
                if (video_time_sec - veh.missing_since) >= config.track_disappear_sec - EPS:
                    veh.disappeared_emitted = True
                    emitter.emit(
                        "track_disappeared",
                        {
                            "analysis_vehicle_id": veh.analysis_vehicle_id,
                            "track_id": str(veh.current_track_id),
                            "parking_record_id": veh.parking_record_id,
                            "vehicle_id": veh.vehicle_id,
                            "original_seat_id": veh.original_seat.seat_id,
                            "original_seat_no": veh.original_seat.seat_no,
                            "analysis_status": "EXITING",
                            "last_seen_video_time_ms": veh.last_seen_pts_ms,
                            "disappeared_video_time_ms": pts_ms,
                        },
                        video_time_ms=pts_ms,
                    )

        frame_tracks.sort(key=lambda item: item[0])
        emitter.emit(
            "tracking_frame",
            {
                "frame_index": video_frame.frame_index,
                "pts_ms": pts_ms,
                "source_width": source_width,
                "source_height": source_height,
                "processed_until_ms": pts_ms,
                "tracks": [payload for _, payload in frame_tracks],
            },
            video_time_ms=pts_ms,
        )
        emit_progress(pts_ms, force=False)

    if frames_seen == 0:
        raise WookExitError(
            code="INVALID_VIDEO",
            message="읽을 수 있는 영상 프레임이 없습니다.",
            fatal=True,
        )

    if not validated:
        finalize_initial_validation()

    # 이탈 확정(EXITING) 후 화면에서 사라진 채 영상이 끝난 차량은 방향 무관하게 track_disappeared를 송신한다.
    for vid in sorted(vehicles.keys(), key=lambda key: seat_order_index[vehicles[key].original_seat.seat_id]):
        veh = vehicles[vid]
        if veh.analysis_status == "EXITING" and veh.missing_since is not None and not veh.disappeared_emitted:
            veh.disappeared_emitted = True
            emitter.emit(
                "track_disappeared",
                {
                    "analysis_vehicle_id": veh.analysis_vehicle_id,
                    "track_id": str(veh.current_track_id),
                    "parking_record_id": veh.parking_record_id,
                    "vehicle_id": veh.vehicle_id,
                    "original_seat_id": veh.original_seat.seat_id,
                    "original_seat_no": veh.original_seat.seat_no,
                    "analysis_status": "EXITING",
                    "last_seen_video_time_ms": veh.last_seen_pts_ms,
                    "disappeared_video_time_ms": last_video_pts_ms,
                },
                video_time_ms=last_video_pts_ms,
            )

    if last_progress_pts_ms != last_video_pts_ms:
        emit_progress(last_video_pts_ms, force=True)

    final_duration_ms = _resolve_reliable_duration_ms(
        reader,
        last_pts_ms=last_video_pts_ms,
        last_frame_duration_ms=last_frame_duration_ms,
    )
    departed_count = sum(1 for veh in vehicles.values() if veh.departed_emitted)
    emitter.emit(
        "source_complete",
        {
            "status": "COMPLETED",
            "zone_id": context.zone_id,
            "processed_until_ms": last_video_pts_ms,
            "duration_ms": final_duration_ms,
            "frames_read": frames_seen,
            "frames_processed": frames_processed,
            "total_frames": total_frames,
            "departed_count": departed_count,
        },
        video_time_ms=last_video_pts_ms,
    )
