"""Wook 실시간 분석 전용 번호판 영상 NDJSON 스트리밍 서비스.

기존 번호판 탐지·OCR 모델 캐시(plate_yolo.onnx, plate_ocr.onnx)와
V2의 차량 통과 구분·OCR 투표·조기 확정·입구 차량 보조 탐지 순수 함수를 읽기 전용으로 재사용하며,
요청별로 독립된 실행 루프와 통과 상태를 유지한다.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, BinaryIO, Literal

import numpy as np

from Service import plate_recognizer, wook_analysis_service_v2
from Service.wook_analysis_service_v2 import (
    OnnxVehicleDetector,
    V2AnalysisError,
    _detect_plates_fast,
    _detect_vehicle_in_entrance_roi,
    match_plate_box_v2,
)
from Service.wook_live_models import (
    DEFAULT_LIVE_PLATE_CONFIG,
    LivePlateConfig,
    WookLiveError,
    build_live_confidence,
    sanitize_live_score,
)
from Service.wook_live_stream import WookLiveEmitter
from Service.wook_live_video_io import LiveVideoReader, open_live_video, stage_live_video


@dataclass
class _LivePlatePassage:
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
    entrance_vehicle_score: float | None = None
    plate_det_scores_by_text: dict[str, list[float]] = field(default_factory=dict)
    ocr_input_det_scores: list[float] = field(default_factory=list)


_PLATE_PROGRESS_MIN_INTERVAL_SEC = 0.50
_PLATE_PROGRESS_MIN_FRAME_STEP = 25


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


def _load_live_plate_model() -> plate_recognizer.PlateRecognizerOnnx:
    try:
        model, _ = wook_analysis_service_v2.get_plate_model()
        return model
    except V2AnalysisError as exc:
        raise WookLiveError(code=exc.code, message=exc.message, fatal=True) from exc


def _load_optional_entrance_detector() -> OnnxVehicleDetector | None:
    try:
        detector, _ = wook_analysis_service_v2.get_vehicle_detector(optional=True)
        return detector
    except V2AnalysisError:
        return None


def analyze_live_plate_video(
    session_id: str,
    file_stream: BinaryIO,
    filename: str | None,
    emitter: WookLiveEmitter,
    *,
    config: LivePlateConfig = DEFAULT_LIVE_PLATE_CONFIG,
    plate_model_factory: Callable[[], Any] | None = None,
    entrance_detector_factory: Callable[[], Any] | None = None,
    video_opener: Callable[[Path], AbstractContextManager[LiveVideoReader]] | None = None,
) -> None:
    """번호판 영상을 실시간 분석해 차량 진입 순으로 plate_result와 source_complete를 스트리밍한다."""
    del session_id  # 요청 envelope의 session_id는 스트림 emitter가 부여한다.
    emitter.checkpoint()

    with stage_live_video(file_stream, filename, checkpoint=emitter.checkpoint) as video_path:
        emitter.checkpoint()
        plate_model = plate_model_factory() if plate_model_factory is not None else _load_live_plate_model()
        entrance_detector: Any = None
        if config.enable_entrance_vehicle_check:
            entrance_detector = (
                entrance_detector_factory()
                if entrance_detector_factory is not None
                else _load_optional_entrance_detector()
            )
        emitter.checkpoint()

        opener = video_opener if video_opener is not None else open_live_video
        with opener(video_path) as reader:
            _run_live_plate_loop(
                reader=reader,
                config=config,
                emitter=emitter,
                plate_model=plate_model,
                entrance_detector=entrance_detector,
            )


def _run_live_plate_loop(
    *,
    reader: LiveVideoReader,
    config: LivePlateConfig,
    emitter: WookLiveEmitter,
    plate_model: Any,
    entrance_detector: Any,
) -> None:
    next_entry_order = 1
    active_passage: _LivePlatePassage | None = None
    candidate_target: list[float] | None = None
    candidate_target_score: float | None = None
    candidate_hits = 0
    candidate_first_ms = 0
    candidate_first_frame = 0
    last_departed_box: list[float] | None = None

    entrance_present_since_ms: int | None = None
    entrance_present_first_frame = 0
    entrance_last_seen_frame = -1
    entrance_last_score: float | None = None
    last_entrance_check_ms: int | None = None

    total_frames = _resolve_reliable_int(getattr(reader, "total_frames", None))
    stream_duration_ms = _resolve_reliable_int(getattr(reader, "duration_ms", None))
    last_pts_ms = 0
    last_frame_duration_ms: int | None = None
    frames_seen = 0
    frames_processed = 0
    last_progress_frame = 0
    last_progress_at = time.monotonic()

    def emit_passage(
        passage: _LivePlatePassage,
        plate_text: str | None,
        status: Literal["OK", "OCR_ERROR"],
        at_ms: int,
    ) -> None:
        if passage.emitted:
            return
        passage.emitted = True
        passage.ocr_stopped = True
        top_candidate = passage.votes.most_common(1)[0] if passage.votes else (None, 0)
        chosen_text = plate_text if (status == "OK" and plate_text) else top_candidate[0]
        if chosen_text is not None:
            cand_scores = passage.plate_det_scores_by_text.get(chosen_text, [])
            plate_det_conf = (sum(cand_scores) / len(cand_scores)) if cand_scores else None
        elif passage.ocr_input_det_scores:
            plate_det_conf = sum(passage.ocr_input_det_scores) / len(passage.ocr_input_det_scores)
        else:
            plate_det_conf = None

        if passage.ocr_runs > 0:
            winning_votes = passage.votes[plate_text] if (status == "OK" and plate_text) else int(top_candidate[1])
            ocr_agreement: float | None = winning_votes / float(passage.ocr_runs)
        else:
            ocr_agreement = None

        emitter.emit(
            "plate_result",
            {
                "detection_id": f"plate-{passage.entry_order}",
                "entry_order": passage.entry_order,
                "plate": plate_text if status == "OK" and plate_text else None,
                "ocr_status": "OK" if status == "OK" and plate_text else "OCR_ERROR",
                "confidence": build_live_confidence(
                    vehicle_detection=passage.entrance_vehicle_score,
                    plate_detection=plate_det_conf,
                    ocr_vote_agreement=ocr_agreement,
                ),
            },
            video_time_ms=at_ms,
        )

    def run_ocr_for_passage(
        passage: _LivePlatePassage,
        small_frame: np.ndarray,
        box: list[float],
        at_ms: int,
        *,
        det_score: float | None = None,
    ) -> None:
        if passage.ocr_stopped or passage.ocr_runs >= config.max_ocr_runs:
            return
        text, valid = plate_model.read_plate(small_frame, box)
        passage.ocr_runs += 1
        clean_score = sanitize_live_score(det_score)
        if clean_score is not None:
            passage.ocr_input_det_scores.append(clean_score)
        if valid:
            passage.votes[text] += 1
            if clean_score is not None:
                passage.plate_det_scores_by_text.setdefault(text, []).append(clean_score)
            needed = max(config.early_confirm_votes, passage.ocr_runs * config.vote_ratio)
            if passage.votes[text] >= needed:
                emit_passage(passage, text, "OK", at_ms)
                return
        else:
            passage.ocr_failed_runs += 1

        if not passage.emitted and passage.ocr_runs >= config.max_ocr_runs:
            best = passage.votes.most_common(1)
            if best and best[0][1] >= max(config.early_confirm_votes, passage.ocr_runs * config.vote_ratio):
                emit_passage(passage, best[0][0], "OK", at_ms)
            else:
                emit_passage(passage, None, "OCR_ERROR", at_ms)

    def close_active_passage(
        at_ms: int,
        *,
        set_departed_guard: bool,
    ) -> None:
        nonlocal active_passage, last_departed_box
        if active_passage is None:
            return
        if not active_passage.emitted:
            best = active_passage.votes.most_common(1)
            if best and best[0][1] >= max(config.early_confirm_votes, active_passage.ocr_runs * config.vote_ratio):
                emit_passage(active_passage, best[0][0], "OK", at_ms)
            else:
                emit_passage(active_passage, None, "OCR_ERROR", at_ms)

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

    def update_candidate_with_dets(
        cand_dets: list[tuple[list[float], float]],
        at_ms: int,
        frame_idx: int,
    ) -> bool:
        nonlocal candidate_target, candidate_target_score, candidate_hits, candidate_first_ms, candidate_first_frame
        if not cand_dets:
            reset_candidate()
            return False

        if candidate_target is not None:
            cand_match = match_plate_box_v2(candidate_target, cand_dets)
            if cand_match.status == "matched" and cand_match.matched is not None:
                candidate_hits += 1
                candidate_target = cand_match.matched[0]
                candidate_target_score = sanitize_live_score(cand_match.matched[1])
            elif cand_match.status == "ambiguous":
                reset_candidate()
                return False
            else:
                candidate_target = cand_dets[0][0]
                candidate_target_score = sanitize_live_score(cand_dets[0][1])
                candidate_hits = 1
                candidate_first_ms = at_ms
                candidate_first_frame = frame_idx
        else:
            candidate_target = cand_dets[0][0]
            candidate_target_score = sanitize_live_score(cand_dets[0][1])
            candidate_hits = 1
            candidate_first_ms = at_ms
            candidate_first_frame = frame_idx

        return candidate_hits >= config.start_hits

    def promote_candidate_to_active(
        small_frame: np.ndarray,
        at_ms: int,
        frame_idx: int,
    ) -> None:
        nonlocal active_passage, next_entry_order, last_departed_box
        assert candidate_target is not None
        promoted_score = candidate_target_score
        if active_passage is None:
            active_passage = _LivePlatePassage(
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
            run_ocr_for_passage(active_passage, small_frame, target_box, at_ms, det_score=promoted_score)

    for video_frame in reader.iter_frames(checkpoint=emitter.checkpoint):
        emitter.checkpoint()
        frames_seen += 1
        frame_idx = video_frame.frame_index
        pts_ms = video_frame.pts_ms
        last_pts_ms = pts_ms
        if video_frame.duration_ms is not None and video_frame.duration_ms > 0:
            last_frame_duration_ms = video_frame.duration_ms

        now_mono = time.monotonic()
        if (
            (frames_seen - last_progress_frame) >= _PLATE_PROGRESS_MIN_FRAME_STEP
            and (now_mono - last_progress_at) >= _PLATE_PROGRESS_MIN_INTERVAL_SEC
        ):
            last_progress_frame = frames_seen
            last_progress_at = now_mono
            emitter.emit(
                "progress",
                {
                    "frames_read": frames_seen,
                    "frames_processed": frames_processed,
                    "total_frames": total_frames,
                    "processed_until_ms": pts_ms,
                    "duration_ms": stream_duration_ms,
                },
                video_time_ms=pts_ms,
            )

        if frame_idx % config.plate_frame_step != 0:
            continue
        frames_processed += 1

        bgr = video_frame.to_bgr()
        small_frame, _ = plate_model._fit(bgr) if hasattr(plate_model, "_fit") else (bgr, 1.0)
        dets = _detect_plates_fast(
            plate_model,
            small_frame,
            target_box=active_passage.target_box if active_passage is not None else candidate_target,
            adaptive_tiling=config.adaptive_tiling,
        )

        if last_departed_box is not None and not any(
            plate_recognizer.iou(d[0], last_departed_box) >= 0.1 for d in dets
        ):
            last_departed_box = None

        # 1) 현재 추적 중인 번호판 통과 차량 갱신
        active_matched_this_frame = False
        frame_match_status: Literal["matched", "separated", "ambiguous", "missing", "none"] = "none"
        if active_passage is not None and active_passage.target_box is not None:
            match_res = match_plate_box_v2(active_passage.target_box, dets)
            frame_match_status = match_res.status
            if match_res.status == "matched" and match_res.matched is not None:
                active_matched_this_frame = True
                active_passage.target_box = match_res.matched[0]
                active_passage.last_seen_ms = pts_ms
                active_passage.last_seen_frame = frame_idx
                entrance_present_since_ms = None
                entrance_last_score = None
                reset_candidate()
                if not active_passage.ocr_stopped and active_passage.ocr_runs < config.max_ocr_runs:
                    run_ocr_for_passage(
                        active_passage,
                        small_frame,
                        match_res.matched[0],
                        pts_ms,
                        det_score=match_res.matched[1],
                    )
            else:
                if match_res.status in {"ambiguous", "missing"}:
                    reset_candidate()
                if (frame_idx - active_passage.last_seen_frame) >= config.plate_lost_frames:
                    close_active_passage(pts_ms, set_departed_guard=False)

        # 2) 새 번호판 후보 또는 입구 차량 보조 통과 확인
        if active_passage is None or active_passage.target_box is None:
            filtered_dets = dets
            if last_departed_box is not None:
                filtered_dets = [d for d in dets if plate_recognizer.iou(d[0], last_departed_box) < 0.1]

            if filtered_dets:
                if update_candidate_with_dets(filtered_dets, pts_ms, frame_idx):
                    promote_candidate_to_active(small_frame, pts_ms, frame_idx)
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
                    present, ent_score, _ = _detect_vehicle_in_entrance_roi(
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
                        entrance_last_score = sanitize_live_score(ent_score)
                        if (
                            active_passage is None
                            and (pts_ms - entrance_present_since_ms) >= config.entrance_min_presence_ms
                        ):
                            active_passage = _LivePlatePassage(
                                entry_order=next_entry_order,
                                first_seen_ms=entrance_present_since_ms,
                                last_seen_ms=pts_ms,
                                first_seen_frame=entrance_present_first_frame,
                                last_seen_frame=frame_idx,
                                trigger="entrance_vehicle_fallback",
                                target_box=None,
                                entrance_vehicle_score=entrance_last_score,
                            )
                            next_entry_order += 1
                        elif active_passage is not None:
                            active_passage.last_seen_ms = pts_ms
                            active_passage.last_seen_frame = frame_idx
                            if entrance_last_score is not None:
                                active_passage.entrance_vehicle_score = entrance_last_score
                    else:
                        fallback_lost = (
                            entrance_last_seen_frame >= 0
                            and (frame_idx - entrance_last_seen_frame) >= config.plate_lost_frames
                        )
                        if active_passage is not None and active_passage.target_box is None and fallback_lost:
                            close_active_passage(pts_ms, set_departed_guard=False)
                            entrance_present_since_ms = None
                            entrance_last_score = None
                        elif entrance_present_since_ms is not None and fallback_lost:
                            entrance_present_since_ms = None
                            entrance_last_score = None
        elif not active_matched_this_frame and frame_match_status == "separated":
            if update_candidate_with_dets(dets, pts_ms, frame_idx):
                close_active_passage(pts_ms, set_departed_guard=True)
                promote_candidate_to_active(small_frame, pts_ms, frame_idx)

    if frames_seen == 0:
        raise WookLiveError(
            code="INVALID_VIDEO",
            message="읽을 수 있는 영상 프레임이 없습니다.",
            fatal=True,
        )

    if active_passage is not None:
        close_active_passage(last_pts_ms, set_departed_guard=False)

    final_duration_ms = _resolve_reliable_duration_ms(
        reader,
        last_pts_ms=last_pts_ms,
        last_frame_duration_ms=last_frame_duration_ms,
    )
    emitter.emit(
        "source_complete",
        {
            "source": "plate",
            "status": "COMPLETED",
            "processed_until_ms": last_pts_ms,
            "duration_ms": final_duration_ms,
            "frames_read": frames_seen,
            "frames_processed": frames_processed,
            "total_frames": total_frames,
        },
        video_time_ms=last_pts_ms,
    )
