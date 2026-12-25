"""Wook 실시간 주차분석 결과 영상(MP4) 생성 파이프라인 서비스.

1) 번호판 영상을 실제 모델로 분석해 전용 FIFO 큐를 구성하고 (OCR 실패 자리 보존),
2) 주차 영상을 실제 car_seg.onnx(마스크 생략) + 요청별 SessionByteTracker + geometry 판정으로 분석하며,
3) 해당 시점까지 확정된 관측·추적·매칭·주차 정보만 원본 프레임에 그려
   브라우저 호환 H.264(yuv420p) + faststart MP4를 스트리밍 생성한다.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from math import dist, hypot
from pathlib import Path
import time
from typing import Any, BinaryIO, Literal, Protocol

import numpy as np

from Service import hoonseok_service, plate_recognizer, wook_analysis_service_v2, wook_parking_analyzer_v2
from Service.wook_analysis_service_v2 import (
    V2AnalysisError,
    _detect_plates_fast,
    _detect_vehicle_in_entrance_roi,
    match_plate_box_v2,
)
from Service.wook_live_parking_models import (
    DEFAULT_LIVE_PARKING_RENDER_CONFIG,
    EPS,
    Box,
    LiveParkingContext,
    LiveParkingRenderConfig,
    LiveParkingResolvedSeat,
    OverlayTrackSnapshot,
    ParkingStatus,
    PlateQueueItem,
    Point,
    ProgressStage,
    WookLiveParkingDisconnected,
    WookLiveParkingError,
    parse_parking_context,
    resolve_parking_seats,
    sanitize_score,
)
from Service.wook_live_parking_renderer import LiveParkingFrameRenderer
from Service.wook_live_parking_video_io import (
    H264Mp4Writer,
    InputVideoReader,
    LiveParkingResultStore,
    check_h264_encoder_available,
    get_result_store,
    open_input_video,
    stage_uploaded_video,
)
from Service.wook_parking_analyzer_v2 import SessionByteTracker


class LiveParkingProgressEmitter(Protocol):
    def checkpoint(self) -> None: ...
    def emit_progress(self, stage: ProgressStage, processed_frames: int, total_frames: int | None) -> None: ...
    def emit_ready(self, *, result_id: str, width: int, height: int, duration_ms: int, mime_type: str = "video/mp4") -> None: ...


class _ProgressThrottler:
    """매 프레임 과도한 progress JSON 전송을 막고 일정 간격으로만 실제 처리량을 송신한다."""

    def __init__(self, emitter: LiveParkingProgressEmitter, config: LiveParkingRenderConfig) -> None:
        self._emitter = emitter
        self._min_interval_sec = config.progress_min_interval_sec
        self._min_frame_step = max(1, config.progress_min_frame_step)
        self._last_stage: ProgressStage | None = None
        self._last_frames = -1
        self._last_sent_at = -1e9

    def report(
        self,
        stage: ProgressStage,
        processed_frames: int,
        total_frames: int | None,
        *,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        stage_changed = stage != self._last_stage
        enough_frames = (processed_frames - self._last_frames) >= self._min_frame_step
        enough_time = (now - self._last_sent_at) >= self._min_interval_sec
        if force or stage_changed or (enough_frames and enough_time):
            self._emitter.emit_progress(stage, processed_frames, total_frames)
            self._last_stage = stage
            self._last_frames = processed_frames
            self._last_sent_at = now


# =====================================================================
# 1단계: 신규 기능 전용 번호판 FIFO 큐 구성 (실제 모델, V2 기준 유지)
# =====================================================================
@dataclass
class _QueuePlatePassage:
    entry_order: int
    first_seen_ms: int
    last_seen_ms: int
    first_seen_frame: int
    last_seen_frame: int
    trigger: Literal["plate_track", "entrance_vehicle_fallback"]
    target_box: list[float] | None = None
    votes: Counter[str] = field(default_factory=Counter)
    ocr_runs: int = 0
    ocr_failed_runs: int = 0
    emitted: bool = False
    ocr_stopped: bool = False
    plate_det_scores_by_text: dict[str, list[float]] = field(default_factory=dict)
    ocr_input_det_scores: list[float] = field(default_factory=list)


def _load_real_plate_model() -> Any:
    try:
        model, _ = wook_analysis_service_v2.get_plate_model()
        return model
    except V2AnalysisError as exc:
        raise WookLiveParkingError(code=exc.code, message=exc.message) from exc


def _load_optional_entrance_detector() -> Any:
    try:
        detector, _ = wook_analysis_service_v2.get_vehicle_detector(optional=True)
        return detector
    except V2AnalysisError:
        return None


def _load_real_parking_detector() -> Any:
    try:
        detector, _ = wook_parking_analyzer_v2.get_parking_vehicle_detector()
        return detector
    except V2AnalysisError as exc:
        raise WookLiveParkingError(code=exc.code, message=exc.message) from exc


def _build_plate_queue_from_reader(
    *,
    reader: InputVideoReader,
    config: LiveParkingRenderConfig,
    plate_model: Any,
    entrance_detector: Any,
    emitter: LiveParkingProgressEmitter,
    throttler: _ProgressThrottler,
) -> deque[PlateQueueItem]:
    queue: deque[PlateQueueItem] = deque()
    total_frames = reader.metadata.total_frames

    next_entry_order = 1
    active_passage: _QueuePlatePassage | None = None
    candidate_target: list[float] | None = None
    candidate_target_score: float | None = None
    candidate_hits = 0
    candidate_first_ms = 0
    candidate_first_frame = 0
    last_departed_box: list[float] | None = None

    entrance_present_since_ms: int | None = None
    entrance_present_first_frame = 0
    entrance_last_seen_frame = -1
    last_entrance_check_ms: int | None = None

    processed_frames = 0
    throttler.report("PLATE", 0, total_frames, force=True)

    def push_passage(
        passage: _QueuePlatePassage,
        plate_text: str | None,
        status: Literal["OK", "OCR_ERROR"],
    ) -> None:
        if passage.emitted:
            return
        passage.emitted = True
        passage.ocr_stopped = True

        top_candidate = passage.votes.most_common(1)[0] if passage.votes else (None, 0)
        chosen_text = plate_text if (status == "OK" and plate_text) else top_candidate[0]
        if chosen_text is not None:
            scores = passage.plate_det_scores_by_text.get(chosen_text, [])
            plate_det = sanitize_score(sum(scores) / len(scores)) if scores else None
        elif passage.ocr_input_det_scores:
            plate_det = sanitize_score(sum(passage.ocr_input_det_scores) / len(passage.ocr_input_det_scores))
        else:
            plate_det = None

        if passage.ocr_runs > 0:
            winning_votes = passage.votes[plate_text] if (status == "OK" and plate_text) else int(top_candidate[1])
            agreement = sanitize_score(winning_votes / float(passage.ocr_runs))
        else:
            agreement = None

        cleaned_plate = plate_text.strip() if (status == "OK" and isinstance(plate_text, str) and plate_text.strip()) else None
        final_status: Literal["OK", "OCR_ERROR"] = "OK" if cleaned_plate else "OCR_ERROR"
        queue.append(
            PlateQueueItem(
                entry_order=passage.entry_order,
                plate=cleaned_plate,
                ocr_status=final_status,
                plate_detection=plate_det,
                ocr_vote_agreement=agreement,
            )
        )

    def run_ocr(
        passage: _QueuePlatePassage,
        small_frame: np.ndarray,
        box: list[float],
        *,
        det_score: float | None,
    ) -> None:
        if passage.ocr_stopped or passage.ocr_runs >= config.max_ocr_runs:
            return
        text, valid = plate_model.read_plate(small_frame, box)
        passage.ocr_runs += 1
        clean_score = sanitize_score(det_score)
        if clean_score is not None:
            passage.ocr_input_det_scores.append(clean_score)
        if valid:
            passage.votes[text] += 1
            if clean_score is not None:
                passage.plate_det_scores_by_text.setdefault(text, []).append(clean_score)
            needed = max(config.plate_early_confirm_votes, passage.ocr_runs * config.plate_vote_ratio)
            if passage.votes[text] >= needed:
                push_passage(passage, text, "OK")
                return
        else:
            passage.ocr_failed_runs += 1

        if not passage.emitted and passage.ocr_runs >= config.max_ocr_runs:
            best = passage.votes.most_common(1)
            if best and best[0][1] >= max(config.plate_early_confirm_votes, passage.ocr_runs * config.plate_vote_ratio):
                push_passage(passage, best[0][0], "OK")
            else:
                push_passage(passage, None, "OCR_ERROR")

    def close_active(*, set_departed_guard: bool) -> None:
        nonlocal active_passage, last_departed_box
        if active_passage is None:
            return
        if not active_passage.emitted:
            best = active_passage.votes.most_common(1)
            if best and best[0][1] >= max(
                config.plate_early_confirm_votes,
                active_passage.ocr_runs * config.plate_vote_ratio,
            ):
                push_passage(active_passage, best[0][0], "OK")
            else:
                push_passage(active_passage, None, "OCR_ERROR")

        if set_departed_guard and active_passage.target_box is not None:
            last_departed_box = active_passage.target_box
        else:
            last_departed_box = None
        active_passage = None

    def reset_candidate() -> None:
        nonlocal candidate_target, candidate_target_score, candidate_hits, candidate_first_ms, candidate_first_frame
        candidate_target = None
        candidate_target_score = None
        candidate_hits = 0
        candidate_first_ms = 0
        candidate_first_frame = 0

    def update_candidate(cand_dets: list[tuple[list[float], float]], at_ms: int, frame_idx: int) -> bool:
        nonlocal candidate_target, candidate_target_score, candidate_hits, candidate_first_ms, candidate_first_frame
        if not cand_dets:
            reset_candidate()
            return False
        if candidate_target is not None:
            cand_match = match_plate_box_v2(candidate_target, cand_dets)
            if cand_match.status == "matched" and cand_match.matched is not None:
                candidate_hits += 1
                candidate_target = cand_match.matched[0]
                candidate_target_score = sanitize_score(cand_match.matched[1])
            elif cand_match.status == "ambiguous":
                reset_candidate()
                return False
            else:
                candidate_target = cand_dets[0][0]
                candidate_target_score = sanitize_score(cand_dets[0][1])
                candidate_hits = 1
                candidate_first_ms = at_ms
                candidate_first_frame = frame_idx
        else:
            candidate_target = cand_dets[0][0]
            candidate_target_score = sanitize_score(cand_dets[0][1])
            candidate_hits = 1
            candidate_first_ms = at_ms
            candidate_first_frame = frame_idx
        return candidate_hits >= config.plate_start_hits

    def promote_candidate(small_frame: np.ndarray, at_ms: int, frame_idx: int) -> None:
        nonlocal active_passage, next_entry_order, last_departed_box
        assert candidate_target is not None
        promoted_score = candidate_target_score
        if active_passage is None:
            active_passage = _QueuePlatePassage(
                entry_order=next_entry_order,
                first_seen_ms=candidate_first_ms,
                last_seen_ms=at_ms,
                first_seen_frame=candidate_first_frame,
                last_seen_frame=frame_idx,
                trigger="plate_track",
                target_box=candidate_target,
            )
            next_entry_order += 1
        else:
            active_passage.target_box = candidate_target
            active_passage.last_seen_ms = at_ms
            active_passage.last_seen_frame = frame_idx
            active_passage.trigger = "plate_track"
        target_box = active_passage.target_box
        last_departed_box = None
        reset_candidate()
        if target_box is not None:
            run_ocr(active_passage, small_frame, target_box, det_score=promoted_score)

    for frame in reader.iter_frames(checkpoint=emitter.checkpoint):
        emitter.checkpoint()
        processed_frames += 1
        frame_idx = frame.frame_index
        pts_ms = frame.pts_ms

        throttler.report("PLATE", processed_frames, total_frames)
        if frame_idx % config.plate_frame_step != 0:
            continue

        bgr = frame.to_bgr()
        small_frame, _ = plate_model._fit(bgr) if hasattr(plate_model, "_fit") else (bgr, 1.0)
        dets = _detect_plates_fast(
            plate_model,
            small_frame,
            target_box=active_passage.target_box if active_passage is not None else candidate_target,
            adaptive_tiling=config.plate_adaptive_tiling,
        )

        if last_departed_box is not None and not any(
            plate_recognizer.iou(d[0], last_departed_box) >= 0.1 for d in dets
        ):
            last_departed_box = None

        active_matched = False
        match_status: Literal["matched", "separated", "ambiguous", "missing", "none"] = "none"
        if active_passage is not None and active_passage.target_box is not None:
            match_res = match_plate_box_v2(active_passage.target_box, dets)
            match_status = match_res.status
            if match_res.status == "matched" and match_res.matched is not None:
                active_matched = True
                active_passage.target_box = match_res.matched[0]
                active_passage.last_seen_ms = pts_ms
                active_passage.last_seen_frame = frame_idx
                entrance_present_since_ms = None
                reset_candidate()
                if not active_passage.ocr_stopped and active_passage.ocr_runs < config.max_ocr_runs:
                    run_ocr(active_passage, small_frame, match_res.matched[0], det_score=match_res.matched[1])
            else:
                if match_res.status in {"ambiguous", "missing"}:
                    reset_candidate()
                if (frame_idx - active_passage.last_seen_frame) >= config.plate_lost_frames:
                    close_active(set_departed_guard=False)

        if active_passage is None or active_passage.target_box is None:
            filtered_dets = dets
            if last_departed_box is not None:
                filtered_dets = [d for d in dets if plate_recognizer.iou(d[0], last_departed_box) < 0.1]
            if filtered_dets:
                if update_candidate(filtered_dets, pts_ms, frame_idx):
                    promote_candidate(small_frame, pts_ms, frame_idx)
            else:
                reset_candidate()
                if (
                    config.enable_entrance_vehicle_check
                    and entrance_detector is not None
                    and (active_passage is None or active_passage.target_box is None)
                    and (
                        last_entrance_check_ms is None
                        or (pts_ms - last_entrance_check_ms) >= config.entrance_check_interval_ms
                    )
                ):
                    last_entrance_check_ms = pts_ms
                    present, _, _ = _detect_vehicle_in_entrance_roi(
                        entrance_detector,
                        bgr,
                        config.entrance_roi,
                        config.entrance_min_area_ratio,
                    )
                    if present:
                        if entrance_present_since_ms is None:
                            entrance_present_since_ms = pts_ms
                            entrance_present_first_frame = frame_idx
                        entrance_last_seen_frame = frame_idx
                        if (
                            active_passage is None
                            and (pts_ms - entrance_present_since_ms) >= config.entrance_min_presence_ms
                        ):
                            active_passage = _QueuePlatePassage(
                                entry_order=next_entry_order,
                                first_seen_ms=entrance_present_since_ms,
                                last_seen_ms=pts_ms,
                                first_seen_frame=entrance_present_first_frame,
                                last_seen_frame=frame_idx,
                                trigger="entrance_vehicle_fallback",
                                target_box=None,
                            )
                            next_entry_order += 1
                        elif active_passage is not None:
                            active_passage.last_seen_ms = pts_ms
                            active_passage.last_seen_frame = frame_idx
                    else:
                        fallback_lost = (
                            entrance_last_seen_frame >= 0
                            and (frame_idx - entrance_last_seen_frame) >= config.plate_lost_frames
                        )
                        if active_passage is not None and active_passage.target_box is None and fallback_lost:
                            close_active(set_departed_guard=False)
                            entrance_present_since_ms = None
                        elif entrance_present_since_ms is not None and fallback_lost:
                            entrance_present_since_ms = None
        elif not active_matched and match_status == "separated":
            if update_candidate(dets, pts_ms, frame_idx):
                close_active(set_departed_guard=True)
                promote_candidate(small_frame, pts_ms, frame_idx)

    if active_passage is not None:
        close_active(set_departed_guard=False)

    throttler.report("PLATE", processed_frames, total_frames, force=True)
    return queue


# =====================================================================
# 2단계: 주차 추적·geometry 판정·FIFO 큐 소비 + 프레임별 렌더링·H.264 인코딩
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
class _RenderTrackedVehicle:
    analysis_vehicle_id: str
    initial_track_id: int
    current_track_id: int
    first_seen_sec: float
    last_seen_sec: float
    last_box: Box
    last_detection_score: float | None = None
    linked_track_ids: list[int] = field(default_factory=list)
    observed_sec: float = 0.0
    velocity_px_per_sec: Point = (0.0, 0.0)
    entry_order: int | None = None
    entered_confirmed: bool = False
    missing_since: float | None = None

    # FIFO 큐 소비 결과 (진입 확정 시 1회만 소비, 재연결 시 재소비 금지)
    queue_consumed: bool = False
    matched_plate: str | None = None
    matched_plate_detection: float | None = None
    matched_ocr_vote_agreement: float | None = None

    # geometry 주차 상태 (V2 정지 2초 / 이탈 0.8초 기준 유지)
    candidate_status: ParkingStatus = "NOT_PARKED"
    candidate_seat_ids: tuple[int, ...] = ()
    anchor_center: Point = (0.0, 0.0)
    still_since: float = 0.0
    confirmed_status: ParkingStatus = "NOT_PARKED"
    confirmed_seat_ids: tuple[int, ...] = ()


def _evaluate_overlaps(
    box: Box,
    seats: list[LiveParkingResolvedSeat],
    width: int,
    height: int,
) -> list[tuple[LiveParkingResolvedSeat, float]]:
    vx1 = max(0.0, min(float(width), box[0]))
    vy1 = max(0.0, min(float(height), box[1]))
    vx2 = max(0.0, min(float(width), box[2]))
    vy2 = max(0.0, min(float(height), box[3]))
    veh_area = max(0.0, vx2 - vx1) * max(0.0, vy2 - vy1)
    if veh_area <= 1.0:
        return []
    clip_box = (vx1, vy1, vx2, vy2)

    overlaps: list[tuple[LiveParkingResolvedSeat, float]] = []
    for seat in seats:
        sx1, sy1, sx2, sy2 = seat.box_px
        if vx2 <= sx1 or sx2 <= vx1 or vy2 <= sy1 or sy2 <= vy1:
            continue
        clipped = hoonseok_service.clip_polygon(seat.polygon_px, clip_box)
        inter = min(float(hoonseok_service.area_of(clipped)), veh_area, seat.area_px)
        if inter > 0.0:
            overlaps.append((seat, inter / veh_area))
    overlaps.sort(key=lambda item: item[1], reverse=True)
    return overlaps


def _decide_geometry_candidate(
    box: Box,
    seats: list[LiveParkingResolvedSeat],
    width: int,
    height: int,
    config: LiveParkingRenderConfig,
) -> tuple[ParkingStatus, tuple[int, ...]]:
    overlaps = _evaluate_overlaps(box, seats, width, height)
    if not overlaps:
        return "NOT_PARKED", ()

    relevant = [item for item in overlaps if item[1] >= config.min_overlap]
    if not relevant:
        return "NOT_PARKED", ()

    straddled = [item for item in relevant if item[1] >= config.two_slot_overlap]
    if len(straddled) >= 2:
        return "WRONG_PARKING", tuple(sorted(item[0].seat_id for item in straddled))

    best_seat, best_containment = relevant[0]
    if (1.0 - best_containment) >= config.overline_ratio:
        return "WRONG_PARKING", tuple(sorted(item[0].seat_id for item in relevant))

    return "PARKED", (best_seat.seat_id,)


def _update_parking_state(
    vehicle: _RenderTrackedVehicle,
    cand_status: ParkingStatus,
    cand_seat_ids: tuple[int, ...],
    video_time_sec: float,
    config: LiveParkingRenderConfig,
) -> None:
    center = _box_center(vehicle.last_box)
    diag = dist((vehicle.last_box[0], vehicle.last_box[1]), (vehicle.last_box[2], vehicle.last_box[3]))
    move_limit = max(config.move_px, 0.06 * diag)

    if cand_status != vehicle.candidate_status or cand_seat_ids != vehicle.candidate_seat_ids:
        vehicle.candidate_status = cand_status
        vehicle.candidate_seat_ids = cand_seat_ids
        vehicle.anchor_center = center
        vehicle.still_since = video_time_sec
        return

    if cand_status in {"PARKED", "WRONG_PARKING"}:
        if dist(center, vehicle.anchor_center) >= move_limit:
            vehicle.anchor_center = center
            vehicle.still_since = video_time_sec
            return
        if video_time_sec - vehicle.still_since < config.parking_confirm_sec - EPS:
            return
        if vehicle.confirmed_status != cand_status or vehicle.confirmed_seat_ids != cand_seat_ids:
            vehicle.confirmed_status = cand_status
            vehicle.confirmed_seat_ids = cand_seat_ids
        return

    if vehicle.confirmed_status != "NOT_PARKED":
        if video_time_sec - vehicle.still_since >= config.leave_confirm_sec - EPS:
            vehicle.confirmed_status = "NOT_PARKED"
            vehicle.confirmed_seat_ids = ()


def _relink_candidates(
    box: Box,
    lost_vehicles: dict[str, _RenderTrackedVehicle],
    video_time_sec: float,
    config: LiveParkingRenderConfig,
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


def _create_default_tracker(config: LiveParkingRenderConfig) -> SessionByteTracker:
    return SessionByteTracker(
        track_high_thresh=config.vehicle_conf_high,
        track_low_thresh=config.vehicle_conf_low,
        new_track_thresh=max(config.vehicle_conf_high, config.vehicle_conf_new),
        match_thresh=0.80,
        track_buffer_sec=config.track_buffer_sec,
    )


def _create_default_writer(tmp_path: Path, width: int, height: int) -> H264Mp4Writer:
    return H264Mp4Writer(tmp_path, width=width, height=height)


def analyze_and_render_live_parking(
    session_id: str,
    plate_stream: BinaryIO,
    plate_filename: str | None,
    parking_stream: BinaryIO,
    parking_filename: str | None,
    raw_parking_context: str | None,
    emitter: LiveParkingProgressEmitter,
    *,
    config: LiveParkingRenderConfig = DEFAULT_LIVE_PARKING_RENDER_CONFIG,
    result_store: LiveParkingResultStore | None = None,
    plate_model_factory: Callable[[], Any] | None = None,
    entrance_detector_factory: Callable[[], Any] | None = None,
    vehicle_detector_factory: Callable[[], Any] | None = None,
    tracker_factory: Callable[[LiveParkingRenderConfig], Any] | None = None,
    video_opener: Callable[[Path], AbstractContextManager[InputVideoReader]] | None = None,
    writer_factory: Callable[[Path, int, int], Any] | None = None,
    encoder_checker: Callable[[], Any] | None = None,
    on_frame_rendered: Callable[[int, int, list[OverlayTrackSnapshot]], None] | None = None,
) -> None:
    """번호판 큐 생성 → 주차 분석·그리기·H.264 MP4 스트리밍 인코딩 → 완성 확인 후 ready 송신."""
    emitter.checkpoint()
    if not session_id or not session_id.strip():
        raise WookLiveParkingError(
            code="INVALID_REQUEST",
            message="session_id는 비어 있을 수 없습니다.",
        )

    context = parse_parking_context(raw_parking_context)
    (encoder_checker or check_h264_encoder_available)()
    store = result_store or get_result_store()
    opener = video_opener or open_input_video
    throttler = _ProgressThrottler(emitter, config)

    with (
        stage_uploaded_video(
            plate_stream,
            plate_filename,
            prefix="wook_live_parking_plate_",
            checkpoint=emitter.checkpoint,
        ) as plate_path,
        stage_uploaded_video(
            parking_stream,
            parking_filename,
            prefix="wook_live_parking_park_",
            checkpoint=emitter.checkpoint,
        ) as parking_path,
    ):
        emitter.checkpoint()

        # 1) 번호판 영상 분석 -> 신규 기능 전용 FIFO 큐 준비
        plate_model = plate_model_factory() if plate_model_factory is not None else _load_real_plate_model()
        entrance_detector: Any = None
        if config.enable_entrance_vehicle_check:
            entrance_detector = (
                entrance_detector_factory()
                if entrance_detector_factory is not None
                else _load_optional_entrance_detector()
            )
        emitter.checkpoint()

        with opener(plate_path) as plate_reader:
            plate_queue = _build_plate_queue_from_reader(
                reader=plate_reader,
                config=config,
                plate_model=plate_model,
                entrance_detector=entrance_detector,
                emitter=emitter,
                throttler=throttler,
            )

        emitter.checkpoint()

        # 2) 주차 영상 분석 + 프레임별 오버레이 그리기 + H.264/faststart MP4 스트리밍 인코딩
        vehicle_detector = (
            vehicle_detector_factory()
            if vehicle_detector_factory is not None
            else _load_real_parking_detector()
        )
        emitter.checkpoint()

        with opener(parking_path) as parking_reader:
            _run_parking_render_and_encode(
                reader=parking_reader,
                context=context,
                plate_queue=plate_queue,
                config=config,
                vehicle_detector=vehicle_detector,
                tracker_factory=tracker_factory,
                writer_factory=writer_factory,
                store=store,
                emitter=emitter,
                throttler=throttler,
                on_frame_rendered=on_frame_rendered,
            )


def _run_parking_render_and_encode(
    *,
    reader: InputVideoReader,
    context: LiveParkingContext,
    plate_queue: deque[PlateQueueItem],
    config: LiveParkingRenderConfig,
    vehicle_detector: Any,
    tracker_factory: Callable[[LiveParkingRenderConfig], Any] | None,
    writer_factory: Callable[[Path, int, int], Any] | None,
    store: LiveParkingResultStore,
    emitter: LiveParkingProgressEmitter,
    throttler: _ProgressThrottler,
    on_frame_rendered: Callable[[int, int, list[OverlayTrackSnapshot]], None] | None,
) -> None:
    tracker = tracker_factory(config) if tracker_factory is not None else _create_default_tracker(config)
    renderer = LiveParkingFrameRenderer()
    make_writer = writer_factory or _create_default_writer
    track_interval_sec = config.process_interval_ms / 1000.0
    total_frames = reader.metadata.total_frames

    vehicles: dict[str, _RenderTrackedVehicle] = {}
    track_to_vehicle: dict[int, str] = {}
    active_overlays: dict[str, OverlayTrackSnapshot] = {}
    next_entry_order = 1

    seats: list[LiveParkingResolvedSeat] | None = None
    seat_no_by_id: dict[int, str] = {}
    source_width = 0
    source_height = 0

    last_analyzed_pts_ms: int | None = None
    last_parking_check_pts_ms: int | None = None
    last_frame_duration_ms: int | None = None
    processed_frames = 0

    tmp_out_path = store.reserve_temp_path()
    writer: Any = None
    committed_result_id: str | None = None

    def flush_entered_vehicles(at_ms: int) -> None:
        nonlocal next_entry_order
        at_sec = at_ms / 1000.0
        pending = [v for v in vehicles.values() if not v.entered_confirmed]
        pending.sort(key=lambda v: (v.first_seen_sec, v.initial_track_id))

        for veh in pending:
            qualified = veh.observed_sec >= config.entry_confirm_sec - EPS
            if qualified:
                veh.entry_order = next_entry_order
                next_entry_order += 1
                veh.entered_confirmed = True
                # 진입 확정 시점에만 번호판 FIFO 큐를 1회 소비한다 (재연결 시 재소비 금지).
                if not veh.queue_consumed:
                    veh.queue_consumed = True
                    if plate_queue:
                        item = plate_queue.popleft()
                        if item.ocr_status == "OK" and item.plate:
                            veh.matched_plate = item.plate
                            veh.matched_plate_detection = item.plate_detection
                            veh.matched_ocr_vote_agreement = item.ocr_vote_agreement
                continue

            expired = (
                veh.missing_since is not None
                and at_sec - veh.missing_since > config.candidate_expire_sec + EPS
            )
            if expired:
                continue
            break

    throttler.report("PARKING", 0, total_frames, force=True)

    try:
        for frame in reader.iter_frames(checkpoint=emitter.checkpoint):
            emitter.checkpoint()
            pts_ms = frame.pts_ms
            bgr = frame.to_bgr()
            processed_frames += 1
            if frame.duration_ms is not None and frame.duration_ms > 0:
                last_frame_duration_ms = frame.duration_ms

            if seats is None:
                source_height, source_width = int(bgr.shape[0]), int(bgr.shape[1])
                seats = resolve_parking_seats(context, source_width, source_height)
                seat_no_by_id = {seat.seat_id: seat.seat_no for seat in seats}
                writer = make_writer(tmp_out_path, source_width, source_height)

            should_analyze = (
                last_analyzed_pts_ms is None
                or (pts_ms - last_analyzed_pts_ms) >= config.process_interval_ms
            )

            if should_analyze:
                step_dt_sec = 0.0 if last_analyzed_pts_ms is None else (pts_ms - last_analyzed_pts_ms) / 1000.0
                last_analyzed_pts_ms = pts_ms
                video_time_sec = pts_ms / 1000.0

                raw_dets = vehicle_detector.detect_vehicles(bgr, conf_threshold=config.vehicle_conf_low)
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
                        relink_map[tid] = _relink_candidates(box, lost_pool, video_time_sec, config)
                relink_counts = Counter(vid for cands in relink_map.values() for vid in cands)

                currently_seen_vids: set[str] = set()
                observed_pairs: list[tuple[int, _RenderTrackedVehicle, Box, float | None]] = []

                for tid, box, score, start_sec in sorted(representatives, key=lambda item: (item[3], item[0])):
                    det_score = sanitize_score(score)
                    vid = track_to_vehicle.get(tid)
                    if vid is None:
                        cands = relink_map.get(tid, [])
                        if len(cands) == 1 and relink_counts[cands[0]] == 1:
                            vid = cands[0]
                            track_to_vehicle[tid] = vid
                        else:
                            vid = f"v-{tid}"
                            track_to_vehicle[tid] = vid
                            vehicles[vid] = _RenderTrackedVehicle(
                                analysis_vehicle_id=vid,
                                initial_track_id=tid,
                                current_track_id=tid,
                                first_seen_sec=start_sec,
                                last_seen_sec=video_time_sec,
                                last_box=box,
                                last_detection_score=det_score,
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
                    observed_pairs.append((tid, veh, box, det_score))

                for vid, veh in vehicles.items():
                    if vid not in currently_seen_vids and veh.missing_since is None:
                        veh.missing_since = video_time_sec

                flush_entered_vehicles(pts_ms)

                if (
                    last_parking_check_pts_ms is None
                    or (pts_ms - last_parking_check_pts_ms) >= config.parking_check_interval_ms
                ):
                    last_parking_check_pts_ms = pts_ms
                    for vid in sorted(currently_seen_vids):
                        veh = vehicles[vid]
                        cand_status, cand_seats = _decide_geometry_candidate(
                            veh.last_box,
                            seats,
                            source_width,
                            source_height,
                            config,
                        )
                        _update_parking_state(veh, cand_status, cand_seats, video_time_sec, config)

                # 현재 시점까지 확정된 실제 관측만 오버레이 스냅샷으로 갱신한다.
                for tid, veh, box, det_score in observed_pairs:
                    # 진입 확정 전 차량에는 과거/미확정 주차 상태를 올리지 않는다.
                    shown_status: ParkingStatus = veh.confirmed_status if veh.entered_confirmed else "NOT_PARKED"
                    shown_seat_ids = veh.confirmed_seat_ids if veh.entered_confirmed else ()
                    shown_seat_nos = tuple(seat_no_by_id[sid] for sid in shown_seat_ids if sid in seat_no_by_id)
                    active_overlays[veh.analysis_vehicle_id] = OverlayTrackSnapshot(
                        analysis_vehicle_id=veh.analysis_vehicle_id,
                        track_id=str(tid),
                        box_px=box,
                        vehicle_detection=det_score,
                        parking_status=shown_status,
                        seat_ids=shown_seat_ids,
                        seat_nos=shown_seat_nos,
                        matched_plate=veh.matched_plate,
                        plate_detection=veh.matched_plate_detection,
                        ocr_vote_agreement=veh.matched_ocr_vote_agreement,
                        observed_at_ms=pts_ms,
                    )

                # 긴 유실 구간에는 이전 박스가 계속 남지 않도록 오래된 오버레이를 제거한다.
                stale_ids = [
                    vid
                    for vid, snap in active_overlays.items()
                    if (pts_ms - snap.observed_at_ms) > config.overlay_stale_hold_ms
                ]
                for vid in stale_ids:
                    active_overlays.pop(vid, None)

            # 분석 대상이 아닌 중간 프레임도 직전 최신 유효 관측만 재사용해 끊김 없이 그린다.
            visible_tracks = [
                snap
                for snap in active_overlays.values()
                if (pts_ms - snap.observed_at_ms) <= config.overlay_stale_hold_ms
            ]
            visible_tracks.sort(key=lambda s: s.analysis_vehicle_id)

            if on_frame_rendered is not None:
                on_frame_rendered(frame.frame_index, pts_ms, list(visible_tracks))

            annotated = renderer.render_frame(bgr, seats, visible_tracks)
            assert writer is not None
            writer.write_frame(annotated, pts_ms)

            throttler.report("PARKING", processed_frames, total_frames)

        if processed_frames == 0 or writer is None:
            raise WookLiveParkingError(
                code="INVALID_VIDEO",
                message="주차 영상에서 읽을 수 있는 프레임이 없습니다.",
            )

        throttler.report("PARKING", processed_frames, total_frames, force=True)
        emitter.checkpoint()

        # 3) 인코더 플러시·종료 및 컨테이너 검증 완료 후에만 결과 확정·ready 송신
        throttler.report("ENCODING", processed_frames, total_frames, force=True)
        verified = writer.finish(last_frame_duration_ms=last_frame_duration_ms)
        emitter.checkpoint()

        artifact = store.commit_result(
            tmp_out_path,
            width=verified.width,
            height=verified.height,
            duration_ms=verified.duration_ms,
        )
        committed_result_id = artifact.result_id

        emitter.emit_ready(
            result_id=artifact.result_id,
            width=artifact.width,
            height=artifact.height,
            duration_ms=artifact.duration_ms,
            mime_type=artifact.mime_type,
        )
    except WookLiveParkingDisconnected:
        if writer is not None:
            writer.abort()
        if committed_result_id is not None:
            store.delete_result(committed_result_id)
        raise
    except Exception:
        if writer is not None:
            writer.abort()
        if committed_result_id is not None:
            store.delete_result(committed_result_id)
        raise
    finally:
        if writer is not None:
            writer.abort()
        else:
            try:
                tmp_out_path.unlink(missing_ok=True)
            except OSError:
                pass
