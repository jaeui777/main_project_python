"""Wook 실시간 분석 전용 주차 영상 NDJSON 스트리밍 서비스.

기존 car_seg.onnx 탐지기(마스크 후처리 생략), SessionByteTracker, geometry 기하학 계산을
읽기 전용 import로 재사용하되, 요청별로 완전히 독립된 추적기·차량 상태·실행 루프를 생성하여
layout_ready, tracking_frame, vehicle_entered, parking_changed, source_complete 이벤트를 즉시 스트리밍한다.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from math import dist, hypot
from pathlib import Path
from typing import Any, BinaryIO

from Service import hoonseok_service, wook_parking_analyzer_v2
from Service.wook_analysis_service_v2 import V2AnalysisError
from Service.wook_live_models import (
    DEFAULT_LIVE_PARKING_CONFIG,
    EPS,
    Box,
    LiveParkingConfig,
    LiveParkingContext,
    LiveResolvedSeat,
    ParkingStatus,
    Point,
    WookLiveError,
    build_live_confidence,
    normalize_bbox,
    parse_live_parking_context,
    resolve_live_parking_seats,
    sanitize_live_score,
)
from Service.wook_live_stream import WookLiveEmitter
from Service.wook_live_video_io import LiveVideoReader, open_live_video, stage_live_video
from Service.wook_parking_analyzer_v2 import SessionByteTracker


def _box_iou(a: Box, b: Box) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / area if area > 0.0 else 0.0


def _box_center(box: Box) -> Point:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _box_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


@dataclass
class _LiveTrackedVehicle:
    analysis_vehicle_id: str
    initial_track_id: int
    current_track_id: int
    first_seen_sec: float
    first_seen_ms: int
    last_seen_sec: float
    last_box: Box
    linked_track_ids: list[int] = field(default_factory=list)
    observed_sec: float = 0.0
    velocity_px_per_sec: Point = (0.0, 0.0)
    entry_order: int | None = None
    entered_emitted: bool = False
    missing_since: float | None = None
    last_detection_score: float | None = None
    qualified_detection_score: float | None = None
    entered_detection_score: float | None = None

    # geometry 주차 판정 후보 및 확정 상태
    candidate_status: ParkingStatus = "NOT_PARKED"
    candidate_seat_ids: tuple[int, ...] = ()
    anchor_center: Point = (0.0, 0.0)
    still_since: float = 0.0
    confirmed_status: ParkingStatus = "NOT_PARKED"
    confirmed_seat_ids: tuple[int, ...] = ()
    confirmed_at_ms: int | None = None
    confirmed_detection_score: float | None = None
    emitted_status: ParkingStatus = "NOT_PARKED"
    emitted_seat_ids: tuple[int, ...] = ()
    version: int = 0
    parking_state_dirty: bool = False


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


def _evaluate_vehicle_overlaps(
    box: Box,
    seats: list[LiveResolvedSeat],
    width: int,
    height: int,
) -> list[tuple[LiveResolvedSeat, float, float]]:
    vx1 = max(0.0, min(float(width), box[0]))
    vy1 = max(0.0, min(float(height), box[1]))
    vx2 = max(0.0, min(float(width), box[2]))
    vy2 = max(0.0, min(float(height), box[3]))
    veh_area = max(0.0, vx2 - vx1) * max(0.0, vy2 - vy1)
    if veh_area <= 1.0:
        return []
    clip_box = (vx1, vy1, vx2, vy2)

    overlaps: list[tuple[LiveResolvedSeat, float, float]] = []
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


def _decide_geometry_parking_candidate(
    box: Box,
    seats: list[LiveResolvedSeat],
    width: int,
    height: int,
    config: LiveParkingConfig,
) -> tuple[ParkingStatus, tuple[int, ...]]:
    overlaps = _evaluate_vehicle_overlaps(box, seats, width, height)
    if not overlaps:
        return "NOT_PARKED", ()

    relevant = [item for item in overlaps if item[1] >= config.min_overlap]
    if not relevant:
        return "NOT_PARKED", ()

    straddled = [item for item in relevant if item[1] >= config.two_slot_overlap]
    if len(straddled) >= 2:
        if config.reject_multi_seat_assignment:
            return "PARKING_ERROR", ()
        seat_ids = tuple(sorted(item[0].seat_id for item in straddled))
        return "WRONG_PARKING", seat_ids

    best_seat, best_containment, _ = relevant[0]
    outside = 1.0 - best_containment
    if outside >= config.overline_ratio:
        if config.reject_multi_seat_assignment and len(relevant) >= 2:
            return "PARKING_ERROR", ()
        seat_ids = tuple(sorted(item[0].seat_id for item in relevant))
        return "WRONG_PARKING", seat_ids

    return "PARKED", (best_seat.seat_id,)


def _update_vehicle_parking_state(
    vehicle: _LiveTrackedVehicle,
    cand_status: ParkingStatus,
    cand_seat_ids: tuple[int, ...],
    video_time_sec: float,
    config: LiveParkingConfig,
) -> bool:
    """영상 시각 기준 정지(2초)·이탈(0.8초) 확인으로 확정 주차 상태를 갱신한다."""
    center = _box_center(vehicle.last_box)
    diag = dist((vehicle.last_box[0], vehicle.last_box[1]), (vehicle.last_box[2], vehicle.last_box[3]))
    move_limit = max(config.move_px, 0.06 * diag)

    if cand_status != vehicle.candidate_status or cand_seat_ids != vehicle.candidate_seat_ids:
        vehicle.candidate_status = cand_status
        vehicle.candidate_seat_ids = cand_seat_ids
        vehicle.anchor_center = center
        vehicle.still_since = video_time_sec
        return False

    if cand_status in {"PARKED", "WRONG_PARKING", "PARKING_ERROR"}:
        if dist(center, vehicle.anchor_center) >= move_limit:
            vehicle.anchor_center = center
            vehicle.still_since = video_time_sec
            return False
        if video_time_sec - vehicle.still_since < config.parking_confirm_sec - EPS:
            return False
        if vehicle.confirmed_status != cand_status or vehicle.confirmed_seat_ids != cand_seat_ids:
            vehicle.confirmed_status = cand_status
            vehicle.confirmed_seat_ids = cand_seat_ids
            vehicle.parking_state_dirty = True
            return True
        return False

    # 실제 관측 차량이 주차면을 벗어나 leave_confirm_sec 이상 유지될 때만 NOT_PARKED로 전환한다.
    if vehicle.confirmed_status != "NOT_PARKED":
        if video_time_sec - vehicle.still_since >= config.leave_confirm_sec - EPS:
            vehicle.confirmed_status = "NOT_PARKED"
            vehicle.confirmed_seat_ids = ()
            vehicle.parking_state_dirty = True
            return True
    return False


def _relink_vehicle_candidates(
    box: Box,
    lost_vehicles: dict[str, _LiveTrackedVehicle],
    video_time_sec: float,
    config: LiveParkingConfig,
) -> list[str]:
    center = _box_center(box)
    cand_area = _box_area(box)
    short: list[str] = []
    long_match: list[str] = []

    for vid, veh in lost_vehicles.items():
        missing_since = veh.missing_since if veh.missing_since is not None else veh.last_seen_sec
        gap = video_time_sec - missing_since
        if gap > config.relink_limit_sec + EPS:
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
        if speed >= max(config.move_px * 1.5, 0.15 * scale) and d > config.move_px:
            cos_sim = (vx * dx + vy * dy) / (speed * d)
            if cos_sim < -0.20:
                continue

        if gap <= config.lost_grace_sec + EPS:
            if d <= max(config.move_px, 0.35 * scale) and iou >= 0.25:
                short.append(vid)
        else:
            if speed >= max(config.move_px * 2.0, 0.25 * scale):
                continue
            if iou >= 0.60 and d <= max(config.move_px * 1.5, 0.25 * scale):
                long_match.append(vid)

    return short or long_match


def _load_live_parking_detector() -> Any:
    """기존 car_seg.onnx 스레드 안전 캐시(마스크 후처리 생략)를 읽기 전용으로 재사용한다."""
    try:
        detector, _ = wook_parking_analyzer_v2.get_parking_vehicle_detector()
        return detector
    except V2AnalysisError as exc:
        raise WookLiveError(code=exc.code, message=exc.message, fatal=True) from exc


def analyze_live_parking_video(
    session_id: str,
    file_stream: BinaryIO,
    filename: str | None,
    raw_parking_context: str | None,
    emitter: WookLiveEmitter,
    *,
    config: LiveParkingConfig = DEFAULT_LIVE_PARKING_CONFIG,
    vehicle_detector_factory: Callable[[], Any] | None = None,
    tracker_factory: Callable[[LiveParkingConfig], Any] | None = None,
    video_opener: Callable[[Path], AbstractContextManager[LiveVideoReader]] | None = None,
) -> None:
    """주차 영상을 실시간 분석해 layout_ready, tracking_frame, vehicle_entered, parking_changed, source_complete를 스트리밍한다."""
    del session_id  # 요청 envelope의 session_id는 스트림 emitter가 부여한다.
    emitter.checkpoint()
    context = parse_live_parking_context(raw_parking_context)

    with stage_live_video(file_stream, filename, checkpoint=emitter.checkpoint) as video_path:
        emitter.checkpoint()
        vehicle_detector = (
            vehicle_detector_factory()
            if vehicle_detector_factory is not None
            else _load_live_parking_detector()
        )
        emitter.checkpoint()

        opener = video_opener if video_opener is not None else open_live_video
        with opener(video_path) as reader:
            _run_live_parking_loop(
                reader=reader,
                context=context,
                config=config,
                emitter=emitter,
                vehicle_detector=vehicle_detector,
                tracker_factory=tracker_factory,
            )


def _create_default_tracker(config: LiveParkingConfig) -> SessionByteTracker:
    return SessionByteTracker(
        track_high_thresh=config.vehicle_conf_high,
        track_low_thresh=config.vehicle_conf_low,
        new_track_thresh=max(config.vehicle_conf_high, config.vehicle_conf_new),
        match_thresh=0.80,
        track_buffer_sec=config.track_buffer_sec,
    )


def _run_live_parking_loop(
    *,
    reader: LiveVideoReader,
    context: LiveParkingContext,
    config: LiveParkingConfig,
    emitter: WookLiveEmitter,
    vehicle_detector: Any,
    tracker_factory: Callable[[LiveParkingConfig], Any] | None,
) -> None:
    tracker = tracker_factory(config) if tracker_factory is not None else _create_default_tracker(config)
    track_interval_sec = config.process_interval_ms / 1000.0

    vehicles: dict[str, _LiveTrackedVehicle] = {}
    track_to_vehicle: dict[int, str] = {}
    next_entry_order = 1

    seats: list[LiveResolvedSeat] | None = None
    seat_no_by_id: dict[int, str] = {}
    source_width = 0
    source_height = 0

    total_frames = _resolve_reliable_int(getattr(reader, "total_frames", None))
    stream_duration_ms = _resolve_reliable_int(getattr(reader, "duration_ms", None))
    last_processed_pts_ms: int | None = None
    last_parking_check_pts_ms: int | None = None
    last_video_pts_ms = 0
    last_frame_duration_ms: int | None = None
    frames_seen = 0
    frames_processed = 0

    def emit_parking_change(veh: _LiveTrackedVehicle, at_ms: int) -> None:
        if not veh.entered_emitted or not veh.parking_state_dirty:
            return
        veh.parking_state_dirty = False
        veh.version += 1
        veh.emitted_status = veh.confirmed_status
        veh.emitted_seat_ids = veh.confirmed_seat_ids
        decided_ms = veh.confirmed_at_ms if veh.confirmed_at_ms is not None else at_ms
        seat_ids = list(veh.emitted_seat_ids)
        seat_nos = [seat_no_by_id[sid] for sid in seat_ids if sid in seat_no_by_id]
        emitter.emit(
            "parking_changed",
            {
                "analysis_vehicle_id": veh.analysis_vehicle_id,
                "version": veh.version,
                "parking_status": veh.emitted_status,
                "seat_ids": seat_ids,
                "seat_nos": seat_nos,
                "decided_at_ms": decided_ms,
                **({
                    "parking_error_code": "AMBIGUOUS_PARKING_SEAT",
                    "parking_error_message": "여러 주차면에 걸쳐 주차면을 확정할 수 없어 오류 처리됨",
                } if veh.emitted_status == "PARKING_ERROR" else {}),
                "confidence": build_live_confidence(
                    vehicle_detection=veh.confirmed_detection_score,
                ),
            },
            video_time_ms=decided_ms,
        )

    def flush_entered_vehicles(at_ms: int, *, final: bool = False) -> None:
        nonlocal next_entry_order
        at_sec = at_ms / 1000.0
        pending = [v for v in vehicles.values() if not v.entered_emitted]
        pending.sort(key=lambda v: (v.first_seen_sec, v.initial_track_id))

        for veh in pending:
            qualified = veh.observed_sec >= config.entry_confirm_sec - EPS
            if qualified:
                veh.entry_order = next_entry_order
                next_entry_order += 1
                veh.entered_emitted = True
                entry_score = veh.last_detection_score if veh.missing_since is None else veh.qualified_detection_score
                veh.entered_detection_score = sanitize_live_score(entry_score)
                emitter.emit(
                    "vehicle_entered",
                    {
                        "analysis_vehicle_id": veh.analysis_vehicle_id,
                        "initial_track_id": str(veh.initial_track_id),
                        "entry_order": veh.entry_order,
                        "entered_at_ms": at_ms,
                        "first_seen_ms": veh.first_seen_ms,
                        "confidence": build_live_confidence(
                            vehicle_detection=veh.entered_detection_score,
                        ),
                    },
                    video_time_ms=at_ms,
                )
                if veh.parking_state_dirty:
                    emit_parking_change(veh, at_ms)
                continue

            expired = (
                final
                or (
                    veh.missing_since is not None
                    and at_sec - veh.missing_since > config.candidate_expire_sec + EPS
                )
            )
            if expired:
                continue
            break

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
            seats = resolve_live_parking_seats(context, source_width, source_height)
            seat_no_by_id = {seat.seat_id: seat.seat_no for seat in seats}
            emitter.emit(
                "layout_ready",
                {
                    "source_width": source_width,
                    "source_height": source_height,
                    "total_frames": total_frames,
                    "duration_ms": stream_duration_ms,
                    "seats": [
                        {
                            "seat_id": seat.seat_id,
                            "seat_no": seat.seat_no,
                            "polygon": seat.polygon_norm,
                        }
                        for seat in seats
                    ],
                },
                video_time_ms=None,
            )
            step_dt_sec = 0.0
            last_processed_pts_ms = pts_ms
        else:
            assert last_processed_pts_ms is not None
            if (pts_ms - last_processed_pts_ms) < config.process_interval_ms:
                continue
            step_dt_sec = (pts_ms - last_processed_pts_ms) / 1000.0
            last_processed_pts_ms = pts_ms
            bgr = video_frame.to_bgr()

        frames_processed += 1
        video_time_sec = pts_ms / 1000.0

        # 1) car_seg.onnx 실제 차량 탐지 (마스크 후처리 생략)
        raw_dets = vehicle_detector.detect_vehicles(bgr, conf_threshold=config.vehicle_conf_low)

        # 2) 요청 격리 SessionByteTracker + 보수적 ID 재연결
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
            if not any(_box_iou(item[1], ex[1]) >= config.duplicate_track_iou for ex in representatives):
                representatives.append(item)

        seen_vids = set(active_by_vid.keys())
        lost_pool = {
            vid: veh
            for vid, veh in vehicles.items()
            if vid not in seen_vids
            and (veh.missing_since is None or video_time_sec - veh.missing_since <= config.relink_limit_sec + EPS)
        }

        relink_map: dict[int, list[str]] = {}
        for tid, box, _, _ in representatives:
            if tid not in track_to_vehicle:
                relink_map[tid] = _relink_vehicle_candidates(box, lost_pool, video_time_sec, config)
        relink_counts = Counter(vid for cands in relink_map.values() for vid in cands)

        currently_seen_vids: set[str] = set()
        observed_frame_tracks: list[tuple[int, _LiveTrackedVehicle, Box, float | None]] = []

        for tid, box, score, start_sec in sorted(representatives, key=lambda item: (item[3], item[0])):
            det_score = sanitize_live_score(score)
            vid = track_to_vehicle.get(tid)
            if vid is None:
                cands = relink_map.get(tid, [])
                if len(cands) == 1 and relink_counts[cands[0]] == 1:
                    vid = cands[0]
                    track_to_vehicle[tid] = vid
                else:
                    # 최초 추적 객체 생성 시 analysis_vehicle_id를 발급하고 이후 모든 이벤트에서 유지한다.
                    vid = f"v-{tid}"
                    track_to_vehicle[tid] = vid
                    vehicles[vid] = _LiveTrackedVehicle(
                        analysis_vehicle_id=vid,
                        initial_track_id=tid,
                        current_track_id=tid,
                        first_seen_sec=start_sec,
                        first_seen_ms=max(0, int(round(start_sec * 1000.0))),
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
                if gap <= config.lost_grace_sec + EPS:
                    veh.still_since += gap
                else:
                    veh.candidate_status = "NOT_PARKED"
                    veh.candidate_seat_ids = ()
                    veh.anchor_center = _box_center(box)
                    veh.still_since = video_time_sec
                veh.missing_since = None
            elif veh.last_seen_sec < video_time_sec:
                dt_obs = video_time_sec - veh.last_seen_sec
                veh.observed_sec += max(0.0, min(dt_obs, max(step_dt_sec, track_interval_sec) * 2.0))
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
            if veh.qualified_detection_score is None and veh.observed_sec >= config.entry_confirm_sec - EPS:
                veh.qualified_detection_score = det_score
            observed_frame_tracks.append((tid, veh, box, det_score))

        for vid, veh in vehicles.items():
            if vid not in currently_seen_vids and veh.missing_since is None:
                veh.missing_since = video_time_sec

        # 3) 차량 진입 확정 (0.5초 기준 유지)
        flush_entered_vehicles(pts_ms, final=False)

        # 4) geometry 주차 판정 (정지 2초, 이탈 0.8초 기준 유지)
        if (
            last_parking_check_pts_ms is None
            or (pts_ms - last_parking_check_pts_ms) >= config.parking_check_interval_ms
        ):
            last_parking_check_pts_ms = pts_ms
            for vid in sorted(currently_seen_vids):
                veh = vehicles[vid]
                cand_status, cand_seats = _decide_geometry_parking_candidate(
                    veh.last_box,
                    seats,
                    source_width,
                    source_height,
                    config,
                )
                changed = _update_vehicle_parking_state(veh, cand_status, cand_seats, video_time_sec, config)
                if changed:
                    veh.confirmed_at_ms = pts_ms
                    veh.confirmed_detection_score = veh.last_detection_score
                    if veh.entered_emitted:
                        emit_parking_change(veh, pts_ms)

        # 5) 처리한 프레임마다 실제 관측 트랙 중심으로 tracking_frame 송신 (차량 없어도 tracks: [] 송신)
        observed_frame_tracks.sort(key=lambda item: (item[1].initial_track_id, item[1].analysis_vehicle_id))
        frame_tracks_payload = [
            {
                "track_id": str(tid),
                "analysis_vehicle_id": veh.analysis_vehicle_id,
                "bbox": normalize_bbox(box, source_width, source_height),
                "observed": True,
                "detection_score": det_score,
                "parking_status": veh.emitted_status,
                "seat_ids": list(veh.emitted_seat_ids),
                "seat_nos": [seat_no_by_id[sid] for sid in veh.emitted_seat_ids if sid in seat_no_by_id],
            }
            for tid, veh, box, det_score in observed_frame_tracks
        ]
        emitter.emit(
            "tracking_frame",
            {
                "frame_index": video_frame.frame_index,
                "pts_ms": pts_ms,
                "source_width": source_width,
                "source_height": source_height,
                "processed_until_ms": pts_ms,
                "frames_read": frames_seen,
                "frames_processed": frames_processed,
                "total_frames": total_frames,
                "tracks": frame_tracks_payload,
            },
            video_time_ms=pts_ms,
        )

    if frames_seen == 0:
        raise WookLiveError(
            code="INVALID_VIDEO",
            message="읽을 수 있는 영상 프레임이 없습니다.",
            fatal=True,
        )

    flush_entered_vehicles(last_video_pts_ms, final=True)
    final_duration_ms = _resolve_reliable_duration_ms(
        reader,
        last_pts_ms=last_video_pts_ms,
        last_frame_duration_ms=last_frame_duration_ms,
    )
    emitter.emit(
        "source_complete",
        {
            "source": "parking",
            "status": "COMPLETED",
            "processed_until_ms": last_video_pts_ms,
            "duration_ms": final_duration_ms,
            "frames_read": frames_seen,
            "frames_processed": frames_processed,
            "total_frames": total_frames,
        },
        video_time_ms=last_video_pts_ms,
    )
