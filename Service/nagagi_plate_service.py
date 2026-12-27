"""나가기(출구 영상 번호판 분석) 전용 영상 분석 서비스.

- 기존 번호판 모델 캐시(plate_service.get_model)와 탐지·OCR·투표·추적 순수 함수를 읽기 전용 재사용한다.
- 기존 모델 호출은 전용 어댑터 락으로 직렬화해 동시 요청에서도 thread safety를 보장하며,
  요청별 차량 통과·투표·진행률·이벤트 상태는 완전히 격리한다.
- 주차면·구역·ROI·DB·요금 계산·FCM 기능은 포함하지 않는다.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import shutil
import tempfile
from threading import Lock
import time
from typing import Any, BinaryIO, Literal, Protocol

import numpy as np

from Service import plate_recognizer, plate_service, wook_analysis_service_v2, wook_live_video_io
from Service.nagagi_models import (
    DEFAULT_NAGAGI_PLATE_CONFIG,
    NagagiDisconnected,
    NagagiError,
    NagagiPlateConfig,
    make_detection_id,
    sanitize_confidence,
    validate_upload_video_extension,
)
from Service.wook_live_models import WookLiveDisconnected, WookLiveError
from Service.wook_live_video_io import LiveVideoReader

_NON_VIDEO_TEXT_PREFIXES: tuple[bytes, ...] = (
    b"{",
    b"[",
    b"<!DOCTYPE",
    b"<html",
    b"<?xml",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"%PDF-",
)

# 기존 공유 ONNX 번호판 모델 호출 직렬화 락 (기존 모델 코드를 수정하지 않고 thread safety 보장)
_shared_plate_model_infer_lock = Lock()


class NagagiEventEmitter(Protocol):
    """컨트롤러가 NDJSON 이벤트를 즉시 송신하고 연결 종료를 점검하는 인터페이스."""

    def checkpoint(self) -> None: ...

    def emit(self, event_type: str, data: dict[str, Any]) -> None: ...


class NagagiPlateRecognizer(Protocol):
    """나가기 번호판 탐지·OCR 어댑터 인터페이스 (테스트에서 fake 주입 가능)."""

    def fit_frame(self, bgr: np.ndarray) -> np.ndarray: ...

    def detect_plates(
        self,
        frame: np.ndarray,
        *,
        target_box: list[float] | None,
        adaptive_tiling: bool,
    ) -> list[tuple[list[float], float]]: ...

    def read_plate(
        self,
        frame: np.ndarray,
        box: list[float],
    ) -> tuple[str, bool] | tuple[str, bool, float | None]: ...


class _SharedPlateModelAdapter:
    """기존 PlateRecognizerOnnx 싱글톤 호출을 직렬화하는 스레드 안전 어댑터."""

    def __init__(self, model: plate_recognizer.PlateRecognizerOnnx, infer_lock: Lock) -> None:
        self._model = model
        self._lock = infer_lock

    def fit_frame(self, bgr: np.ndarray) -> np.ndarray:
        if hasattr(self._model, "_fit"):
            fitted, _ = self._model._fit(bgr)
            return fitted
        return bgr

    def detect_plates(
        self,
        frame: np.ndarray,
        *,
        target_box: list[float] | None,
        adaptive_tiling: bool,
    ) -> list[tuple[list[float], float]]:
        with self._lock:
            return wook_analysis_service_v2._detect_plates_fast(
                self._model,
                frame,
                target_box=target_box,
                adaptive_tiling=adaptive_tiling,
            )

    def read_plate(self, frame: np.ndarray, box: list[float]) -> tuple[str, bool, float | None]:
        with self._lock:
            text, valid = self._model.read_plate(frame, box)
        # 기존 PaddleOCR ONNX는 문자별 확률을 노출하지 않으므로 근거 없는 confidence를 만들지 않는다.
        return text, bool(valid), None


def load_shared_plate_recognizer() -> NagagiPlateRecognizer:
    """기존 plate_service.get_model() 캐시를 재사용하되 실패 시 구조화된 503 오류로 변환한다."""
    try:
        model = plate_service.get_model()
    except plate_service.PlateModelUnavailableError as exc:
        raise NagagiError(
            status_code=503,
            code="MODEL_UNAVAILABLE",
            message=str(exc),
        ) from exc
    except Exception as exc:
        raise NagagiError(
            status_code=503,
            code="MODEL_UNAVAILABLE",
            message=f"번호판 인식 모델을 불러올 수 없습니다: {exc}",
        ) from exc
    return _SharedPlateModelAdapter(model, _shared_plate_model_infer_lock)


def _sniff_unsupported_content(header: bytes) -> bool:
    stripped = header.lstrip()
    return any(stripped.startswith(prefix) for prefix in _NON_VIDEO_TEXT_PREFIXES)


@contextmanager
def stage_nagagi_video(
    file_stream: BinaryIO,
    filename: str | None,
    *,
    content_type: str | None = None,
    max_video_bytes: int = DEFAULT_NAGAGI_PLATE_CONFIG.max_video_bytes,
    checkpoint: Callable[[], None] | None = None,
) -> Iterator[Path]:
    """업로드 영상을 요청별 독립 임시 폴더에 안전하게 보관하고 종료·오류·취소 시 반드시 삭제한다."""
    safe_ext = validate_upload_video_extension(filename, content_type)
    with tempfile.TemporaryDirectory(prefix="nagagi_upload_") as directory:
        path = Path(directory) / ("input" + safe_ext)
        total_bytes = 0
        head_bytes = bytearray()
        try:
            with path.open("wb") as out:
                while True:
                    if checkpoint is not None:
                        checkpoint()
                    chunk = file_stream.read(shutil.COPY_BUFSIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_video_bytes:
                        raise NagagiError(
                            status_code=413,
                            code="VIDEO_TOO_LARGE",
                            message=f"업로드 영상 크기가 허용 한도({max_video_bytes} bytes)를 초과했습니다.",
                        )
                    if len(head_bytes) < 64:
                        head_bytes.extend(chunk[: 64 - len(head_bytes)])
                    out.write(chunk)
        except (NagagiError, NagagiDisconnected):
            raise
        except (OSError, ValueError) as exc:
            raise NagagiError(
                status_code=400,
                code="VIDEO_UPLOAD_ERROR",
                message="업로드된 영상 파일을 읽는 중 오류가 발생했습니다.",
            ) from exc

        if checkpoint is not None:
            checkpoint()
        if total_bytes == 0:
            raise NagagiError(
                status_code=400,
                code="EMPTY_VIDEO_FILE",
                message="업로드된 영상 파일이 비어 있습니다.",
            )
        if _sniff_unsupported_content(bytes(head_bytes)):
            raise NagagiError(
                status_code=415,
                code="UNSUPPORTED_VIDEO_FORMAT",
                message="영상 파일 형식이 아니거나 지원하지 않는 파일입니다.",
            )
        yield path


@contextmanager
def open_nagagi_video(path: Path) -> Iterator[LiveVideoReader]:
    """기존 실제 PTS 영상 리더(wook_live_video_io.open_live_video)를 열고 오류를 구분해 반환한다."""
    try:
        with wook_live_video_io.open_live_video(path) as reader:
            yield reader
    except WookLiveDisconnected as exc:
        raise NagagiDisconnected from exc
    except WookLiveError as exc:
        raise NagagiError(
            status_code=400,
            code="VIDEO_OPEN_FAILED" if exc.code == "INVALID_VIDEO" else exc.code,
            message=exc.message,
        ) from exc


def _resolve_total_frames(reader: Any) -> int | None:
    raw = getattr(reader, "total_frames", None)
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw
    return None


@dataclass
class _NagagiVehiclePassage:
    passage_order: int
    detection_id: str
    first_seen_ms: int
    last_seen_ms: int
    first_seen_frame: int
    last_seen_frame: int
    target_box: list[float]
    votes: Counter[str] = field(default_factory=Counter)
    ocr_runs: int = 0
    ocr_failed_runs: int = 0
    ocr_confidences_by_text: dict[str, list[float]] = field(default_factory=dict)
    emitted: bool = False
    ocr_stopped: bool = False


def _unpack_read_result(raw: Any) -> tuple[str, bool, float | None]:
    if isinstance(raw, tuple) and len(raw) == 3:
        text, valid, conf = raw
        return str(text or ""), bool(valid), sanitize_confidence(conf)
    if isinstance(raw, tuple) and len(raw) == 2:
        text, valid = raw
        return str(text or ""), bool(valid), None
    return "", False, None


def _is_vote_confirmed(vote_count: int, ocr_runs: int, config: NagagiPlateConfig) -> bool:
    if config.min_votes == plate_recognizer.MIN_VOTES and config.vote_ratio == plate_recognizer.VOTE_RATIO:
        return bool(plate_recognizer._vote_confirmed(vote_count, ocr_runs))
    return vote_count >= max(config.min_votes, ocr_runs * config.vote_ratio)


def analyze_nagagi_video_reader(
    *,
    session_id: str,
    reader: LiveVideoReader,
    recognizer: NagagiPlateRecognizer,
    emitter: NagagiEventEmitter,
    config: NagagiPlateConfig = DEFAULT_NAGAGI_PLATE_CONFIG,
) -> None:
    """이미 준비된 영상 리더와 번호판 인식기로 출구 영상을 분석하고 NDJSON 이벤트를 즉시 방출한다.

    - started → (progress / plate_confirmed / plate_unreadable)* → completed 순서로 송신한다.
    - 스트리밍 시작 이후 예외는 호출부(컨트롤러)가 error 이벤트로 전달하며 completed를 보내지 않는다.
    """
    emitter.checkpoint()
    total_frames = _resolve_total_frames(reader)

    emitter.emit("started", {"totalFrames": total_frames})

    next_passage_order = 1
    active_passage: _NagagiVehiclePassage | None = None
    candidate_target: list[float] | None = None
    candidate_hits = 0
    candidate_first_ms = 0
    candidate_first_frame = 0
    last_departed_box: list[float] | None = None

    confirmed_count = 0
    unreadable_count = 0

    frames_seen = 0
    last_pts_ms = 0
    last_progress_frame = 0
    last_progress_ratio = 0.0
    last_progress_at = time.monotonic()

    def emit_progress(processed_frames: int, pts_ms: int, *, force: bool = False) -> None:
        nonlocal last_progress_frame, last_progress_ratio, last_progress_at
        now = time.monotonic()
        if not force:
            enough_frames = (processed_frames - last_progress_frame) >= max(1, config.progress_min_frame_step)
            enough_time = (now - last_progress_at) >= max(0.0, config.progress_min_interval_sec)
            if not (enough_frames and enough_time):
                return

        last_progress_frame = processed_frames
        last_progress_at = now
        if total_frames is not None and total_frames > 0:
            raw_ratio = min(1.0, max(0.0, processed_frames / float(total_frames)))
            progress_val: float | None = round(max(last_progress_ratio, raw_ratio), 4)
            last_progress_ratio = progress_val
        else:
            progress_val = None

        emitter.emit(
            "progress",
            {
                "processedFrames": processed_frames,
                "totalFrames": total_frames,
                "progress": progress_val,
                "videoTimeMs": max(0, int(pts_ms)),
            },
        )

    def emit_confirmed(passage: _NagagiVehiclePassage, plate_text: str, at_ms: int) -> None:
        nonlocal confirmed_count
        if passage.emitted:
            return
        passage.emitted = True
        passage.ocr_stopped = True
        confirmed_count += 1
        conf_list = passage.ocr_confidences_by_text.get(plate_text)
        ocr_conf = sanitize_confidence(sum(conf_list) / len(conf_list)) if conf_list else None
        emitter.emit(
            "plate_confirmed",
            {
                "detectionId": passage.detection_id,
                "plateNumber": plate_text,
                "videoTimeMs": max(0, int(at_ms)),
                "confidence": ocr_conf,
            },
        )

    def emit_unreadable(passage: _NagagiVehiclePassage, reason: str, at_ms: int) -> None:
        nonlocal unreadable_count
        if passage.emitted:
            return
        passage.emitted = True
        passage.ocr_stopped = True
        unreadable_count += 1
        emitter.emit(
            "plate_unreadable",
            {
                "detectionId": passage.detection_id,
                "plateNumber": None,
                "videoTimeMs": max(0, int(at_ms)),
                "reason": reason,
            },
        )

    def run_ocr_for_passage(
        passage: _NagagiVehiclePassage,
        small_frame: np.ndarray,
        box: list[float],
        at_ms: int,
    ) -> None:
        if passage.ocr_stopped or passage.ocr_runs >= config.max_ocr_runs:
            return
        text, valid, ocr_conf = _unpack_read_result(recognizer.read_plate(small_frame, box))
        passage.ocr_runs += 1
        cleaned = text.strip()
        if valid and cleaned:
            passage.votes[cleaned] += 1
            if ocr_conf is not None:
                passage.ocr_confidences_by_text.setdefault(cleaned, []).append(ocr_conf)
            if _is_vote_confirmed(passage.votes[cleaned], passage.ocr_runs, config):
                emit_confirmed(passage, cleaned, at_ms)
                return
        else:
            passage.ocr_failed_runs += 1

        if not passage.emitted and passage.ocr_runs >= config.max_ocr_runs:
            best = passage.votes.most_common(1)
            if best and _is_vote_confirmed(best[0][1], passage.ocr_runs, config):
                emit_confirmed(passage, best[0][0], at_ms)
            else:
                reason = "OCR_READ_FAILED" if passage.ocr_failed_runs == passage.ocr_runs else "MAX_OCR_RUNS_REACHED"
                emit_unreadable(passage, reason, at_ms)

    def close_active_passage(
        at_ms: int,
        *,
        close_reason: Literal["lost", "separated", "video_end"],
        set_departed_guard: bool,
    ) -> None:
        nonlocal active_passage, last_departed_box
        if active_passage is None:
            return
        if not active_passage.emitted:
            best = active_passage.votes.most_common(1)
            if best and _is_vote_confirmed(best[0][1], active_passage.ocr_runs, config):
                emit_confirmed(active_passage, best[0][0], at_ms)
            else:
                if active_passage.ocr_runs > 0 and active_passage.ocr_failed_runs == active_passage.ocr_runs:
                    reason = "OCR_READ_FAILED"
                elif close_reason == "video_end":
                    reason = "VIDEO_END_UNCONFIRMED"
                elif close_reason == "separated":
                    reason = "VEHICLE_SEPARATED_UNCONFIRMED"
                else:
                    reason = "INSUFFICIENT_VOTES"
                emit_unreadable(active_passage, reason, at_ms)

        last_departed_box = active_passage.target_box if set_departed_guard else None
        active_passage = None

    def reset_candidate() -> None:
        nonlocal candidate_target, candidate_hits, candidate_first_ms, candidate_first_frame
        candidate_target = None
        candidate_hits = 0
        candidate_first_ms = 0
        candidate_first_frame = 0

    def update_candidate_with_dets(
        cand_dets: list[tuple[list[float], float]],
        at_ms: int,
        frame_idx: int,
    ) -> bool:
        nonlocal candidate_target, candidate_hits, candidate_first_ms, candidate_first_frame
        if not cand_dets:
            reset_candidate()
            return False

        if candidate_target is not None:
            cand_match = wook_analysis_service_v2.match_plate_box_v2(candidate_target, cand_dets)
            if cand_match.status == "matched" and cand_match.matched is not None:
                candidate_hits += 1
                candidate_target = cand_match.matched[0]
            elif cand_match.status == "ambiguous":
                reset_candidate()
                return False
            else:
                candidate_target = cand_dets[0][0]
                candidate_hits = 1
                candidate_first_ms = at_ms
                candidate_first_frame = frame_idx
        else:
            candidate_target = cand_dets[0][0]
            candidate_hits = 1
            candidate_first_ms = at_ms
            candidate_first_frame = frame_idx

        return candidate_hits >= max(1, config.start_hits)

    def promote_candidate_to_active(
        small_frame: np.ndarray,
        at_ms: int,
        frame_idx: int,
    ) -> None:
        nonlocal active_passage, next_passage_order, last_departed_box
        assert candidate_target is not None
        order = next_passage_order
        next_passage_order += 1
        active_passage = _NagagiVehiclePassage(
            passage_order=order,
            detection_id=make_detection_id(session_id, order),
            first_seen_ms=candidate_first_ms,
            last_seen_ms=at_ms,
            first_seen_frame=candidate_first_frame,
            last_seen_frame=frame_idx,
            target_box=candidate_target,
        )
        last_departed_box = None
        reset_candidate()
        run_ocr_for_passage(active_passage, small_frame, active_passage.target_box, at_ms)

    try:
        for video_frame in reader.iter_frames(checkpoint=emitter.checkpoint):
            emitter.checkpoint()
            frames_seen += 1
            frame_idx = video_frame.frame_index
            pts_ms = video_frame.pts_ms
            last_pts_ms = pts_ms

            emit_progress(frames_seen, pts_ms, force=False)

            if frame_idx % max(1, config.frame_step) != 0:
                continue

            bgr = video_frame.to_bgr()
            emitter.checkpoint()
            small_frame = recognizer.fit_frame(bgr)
            dets = recognizer.detect_plates(
                small_frame,
                target_box=active_passage.target_box if active_passage is not None else candidate_target,
                adaptive_tiling=config.adaptive_tiling,
            )

            if last_departed_box is not None and not any(
                plate_recognizer.iou(d[0], last_departed_box) >= 0.1 for d in dets
            ):
                last_departed_box = None

            # 1) 현재 추적 중인 차량 통과 갱신
            active_matched = False
            match_status: Literal["matched", "separated", "ambiguous", "missing", "none"] = "none"
            if active_passage is not None:
                match_res = wook_analysis_service_v2.match_plate_box_v2(active_passage.target_box, dets)
                match_status = match_res.status
                if match_res.status == "matched" and match_res.matched is not None:
                    active_matched = True
                    active_passage.target_box = match_res.matched[0]
                    active_passage.last_seen_ms = pts_ms
                    active_passage.last_seen_frame = frame_idx
                    reset_candidate()
                    if not active_passage.ocr_stopped and active_passage.ocr_runs < config.max_ocr_runs:
                        run_ocr_for_passage(active_passage, small_frame, active_passage.target_box, pts_ms)
                else:
                    if match_res.status in {"ambiguous", "missing"}:
                        reset_candidate()
                    if (frame_idx - active_passage.last_seen_frame) >= config.lost_frames:
                        close_active_passage(pts_ms, close_reason="lost", set_departed_guard=False)

            # 2) 새 차량 통과 시작 또는 직전 차량과 분리(W * 0.5 이상 점프)된 뒤차 승격
            if active_passage is None:
                filtered_dets = dets
                if last_departed_box is not None:
                    filtered_dets = [d for d in dets if plate_recognizer.iou(d[0], last_departed_box) < 0.1]
                if filtered_dets:
                    if update_candidate_with_dets(filtered_dets, pts_ms, frame_idx):
                        promote_candidate_to_active(small_frame, pts_ms, frame_idx)
                else:
                    reset_candidate()
            elif not active_matched and match_status == "separated":
                if update_candidate_with_dets(dets, pts_ms, frame_idx):
                    close_active_passage(pts_ms, close_reason="separated", set_departed_guard=True)
                    promote_candidate_to_active(small_frame, pts_ms, frame_idx)
    except WookLiveDisconnected as exc:
        raise NagagiDisconnected from exc
    except WookLiveError as exc:
        raise NagagiError(
            status_code=400,
            code=exc.code,
            message=exc.message,
            fatal=True,
        ) from exc

    if frames_seen == 0:
        raise NagagiError(
            status_code=400,
            code="EMPTY_VIDEO_FRAMES",
            message="읽을 수 있는 영상 프레임이 없습니다.",
            fatal=True,
        )

    # 영상 종료 시 마지막 활성 차량의 미확정 상태 정리
    if active_passage is not None:
        close_active_passage(last_pts_ms, close_reason="video_end", set_departed_guard=False)

    if frames_seen > last_progress_frame:
        emit_progress(frames_seen, last_pts_ms, force=True)

    emitter.emit(
        "completed",
        {
            "detectedVehicleCount": confirmed_count + unreadable_count,
            "confirmedCount": confirmed_count,
            "unreadableCount": unreadable_count,
        },
    )
