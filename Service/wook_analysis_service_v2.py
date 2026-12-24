"""Wook V2 독립 NDJSON 분석 서비스 (번호판 분석, 공용 모델 캐시, 옵션·메트릭 유틸)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
import json
from math import isfinite
from pathlib import Path
from threading import Lock
import time
from typing import Any, BinaryIO, Literal, Protocol

import cv2
import numpy as np

from Service import hoonseok_service, parking_video_service, plate_recognizer, plate_service
from Service.plate_video_io import InvalidVideoError, open_video, stage_video

SourceType = Literal["plate", "parking"]
ParkingEngine = Literal["geometry", "slot"]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VEHICLE_MODEL_PATH = parking_video_service.VEHICLE_MODEL
VEHICLE_CLASS_IDS = frozenset(parking_video_service.VEHICLE_CLASSES)


class V2AnalysisError(RuntimeError):
    """V2 스트림에서 구조화된 error 이벤트로 전달할 분석 오류."""

    def __init__(self, *, stage: str, code: str, message: str, fatal: bool = True):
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


class StreamEmitter(Protocol):
    """V2 분석 결과를 NDJSON 이벤트로 즉시 송신하고 연결 종료를 점검한다."""

    def emit(self, event_type: str, data: dict[str, Any], *, video_time_sec: float = 0.0) -> None: ...
    def checkpoint(self) -> None: ...


# =====================================================================
# 옵션 파싱 및 기본값 (제한적 범위 보정)
# =====================================================================
def parse_json_object(raw: str | None, *, field_name: str, error_code: str) -> dict[str, Any]:
    if raw is None or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise V2AnalysisError(
            stage="request",
            code=error_code,
            message=f"{field_name} JSON 형식이 올바르지 않습니다: {exc.msg}",
            fatal=True,
        ) from exc
    if not isinstance(parsed, dict):
        raise V2AnalysisError(
            stage="request",
            code=error_code,
            message=f"{field_name}는 JSON 객체여야 합니다.",
            fatal=True,
        )
    return parsed


def _clamp_float(options: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    value = options.get(key, default)
    if value is None:
        return default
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
    return max(lo, min(hi, num))


def _clamp_int(options: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    value = options.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool):
        raise V2AnalysisError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 정수여야 합니다.",
            fatal=True,
        )
    try:
        num = int(value)
    except (TypeError, ValueError) as exc:
        raise V2AnalysisError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 정수여야 합니다.",
            fatal=True,
        ) from exc
    return max(lo, min(hi, num))


def _parse_bool(options: dict[str, Any], key: str, default: bool) -> bool:
    value = options.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    raise V2AnalysisError(
        stage="request",
        code="INVALID_OPTIONS",
        message=f"options.{key}는 불리언 값이어야 합니다.",
        fatal=True,
    )


def _parse_roi(options: dict[str, Any], key: str, default: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    raw = options.get(key)
    if raw is None:
        return default
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise V2AnalysisError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 [x1, y1, x2, y2] 정규화 좌표 4개여야 합니다.",
            fatal=True,
        )
    try:
        x1, y1, x2, y2 = (float(v) for v in raw)
    except (TypeError, ValueError) as exc:
        raise V2AnalysisError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key} 좌표는 숫자여야 합니다.",
            fatal=True,
        ) from exc
    if not all(isfinite(v) and 0.0 <= v <= 1.0 for v in (x1, y1, x2, y2)) or x1 >= x2 or y1 >= y2:
        raise V2AnalysisError(
            stage="request",
            code="INVALID_OPTIONS",
            message=f"options.{key}는 0~1 범위의 유효한 사각형이어야 합니다.",
            fatal=True,
        )
    return (x1, y1, x2, y2)


@dataclass(frozen=True)
class PlateOptionsV2:
    detect_interval_sec: float = 0.12
    post_confirm_detect_interval_sec: float = 0.24
    ocr_interval_sec: float = 0.20
    start_hits: int = 2
    early_confirm_votes: int = 3
    vote_ratio: float = 0.30
    max_ocr_runs: int = 12
    lost_timeout_sec: float = 0.60
    adaptive_tiling: bool = True
    enable_entrance_vehicle_check: bool = True
    entrance_roi: tuple[float, float, float, float] = (0.15, 0.20, 0.85, 0.98)
    entrance_min_presence_sec: float = 0.50
    entrance_min_area_ratio: float = 0.04
    entrance_check_interval_sec: float = 0.35
    metrics_interval_sec: float = 2.0

    @classmethod
    def from_raw(cls, raw: str | None) -> PlateOptionsV2:
        data = parse_json_object(raw, field_name="options", error_code="INVALID_OPTIONS")
        # Spring AnalysisOptions는 track_interval_sec 키를 보내므로 detect_interval_sec 미지정 시 이를 수용한다.
        detect_key = "detect_interval_sec" if "detect_interval_sec" in data else "track_interval_sec"
        return cls(
            detect_interval_sec=_clamp_float(data, detect_key, cls.detect_interval_sec, 0.03, 1.0),
            post_confirm_detect_interval_sec=_clamp_float(
                data, "post_confirm_detect_interval_sec", cls.post_confirm_detect_interval_sec, 0.05, 1.5
            ),
            ocr_interval_sec=_clamp_float(data, "ocr_interval_sec", cls.ocr_interval_sec, 0.04, 1.5),
            start_hits=_clamp_int(data, "start_hits", cls.start_hits, 1, 10),
            early_confirm_votes=_clamp_int(data, "early_confirm_votes", cls.early_confirm_votes, 1, 10),
            vote_ratio=_clamp_float(data, "vote_ratio", cls.vote_ratio, 0.10, 1.0),
            max_ocr_runs=_clamp_int(data, "max_ocr_runs", cls.max_ocr_runs, 3, 50),
            lost_timeout_sec=_clamp_float(data, "lost_timeout_sec", cls.lost_timeout_sec, 0.20, 5.0),
            adaptive_tiling=_parse_bool(data, "adaptive_tiling", cls.adaptive_tiling),
            enable_entrance_vehicle_check=_parse_bool(
                data, "enable_entrance_vehicle_check", cls.enable_entrance_vehicle_check
            ),
            entrance_roi=_parse_roi(data, "entrance_roi", cls.entrance_roi),
            entrance_min_presence_sec=_clamp_float(
                data, "entrance_min_presence_sec", cls.entrance_min_presence_sec, 0.10, 3.0
            ),
            entrance_min_area_ratio=_clamp_float(
                data, "entrance_min_area_ratio", cls.entrance_min_area_ratio, 0.005, 0.50
            ),
            entrance_check_interval_sec=_clamp_float(
                data, "entrance_check_interval_sec", cls.entrance_check_interval_sec, 0.10, 2.0
            ),
            metrics_interval_sec=_clamp_float(data, "metrics_interval_sec", cls.metrics_interval_sec, 0.50, 30.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "detect_interval_sec": self.detect_interval_sec,
            "post_confirm_detect_interval_sec": self.post_confirm_detect_interval_sec,
            "ocr_interval_sec": self.ocr_interval_sec,
            "start_hits": self.start_hits,
            "early_confirm_votes": self.early_confirm_votes,
            "vote_ratio": self.vote_ratio,
            "max_ocr_runs": self.max_ocr_runs,
            "lost_timeout_sec": self.lost_timeout_sec,
            "adaptive_tiling": self.adaptive_tiling,
            "enable_entrance_vehicle_check": self.enable_entrance_vehicle_check,
            "entrance_roi": list(self.entrance_roi),
            "entrance_min_presence_sec": self.entrance_min_presence_sec,
            "entrance_min_area_ratio": self.entrance_min_area_ratio,
            "entrance_check_interval_sec": self.entrance_check_interval_sec,
            "metrics_interval_sec": self.metrics_interval_sec,
        }


# =====================================================================
# 상태 없는 ONNX 모델 캐시 (차량 탐지 yolo26l-seg.onnx, 주차면 slot.onnx)
# =====================================================================
@dataclass(frozen=True)
class VehicleBoxDetection:
    box: tuple[float, float, float, float]
    score: float
    class_id: int


class OnnxVehicleDetector:
    """yolo26l-seg.onnx를 onnxruntime으로 직접 실행하는 상태 비공유 차량 탐지기."""

    def __init__(self, model_path: Path = VEHICLE_MODEL_PATH):
        if not model_path.is_file():
            raise FileNotFoundError(f"차량 탐지 모델 파일이 없습니다: {model_path}")
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.model_path = model_path
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        meta = self.session.get_modelmeta().custom_metadata_map
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.input_size = int(model_input.shape[2]) if isinstance(model_input.shape[2], int) else 640
        self.end2end = str(meta.get("end2end", "false")).lower() == "true"
        self.provider = self.session.get_providers()[0]
        self.device = "cuda" if self.provider == "CUDAExecutionProvider" else "cpu"

    def detect_vehicles(
        self,
        frame: np.ndarray,
        *,
        conf_threshold: float = 0.10,
        nms_iou: float = 0.45,
    ) -> list[VehicleBoxDetection]:
        height, width = frame.shape[:2]
        padded, scale, left, top, _, _ = hoonseok_service.letterbox(frame, self.input_size)
        outputs = self.session.run(None, {self.input_name: hoonseok_service.to_input(padded)})
        raw = outputs[0][0]

        if self.end2end or (raw.ndim == 2 and raw.shape[1] >= 6 and raw.shape[0] <= 1000):
            # end2end 출력: (N, 6+) = [x1, y1, x2, y2, score, class_id, ...]
            scores = raw[:, 4]
            class_ids = raw[:, 5]
            valid = (
                np.isfinite(raw[:, :6]).all(axis=1)
                & (scores >= conf_threshold)
                & (scores <= 1.0)
                & np.isin(class_ids, list(VEHICLE_CLASS_IDS))
            )
            if not valid.any():
                return []
            boxes = raw[valid, :4]
            scores = scores[valid]
            class_ids = class_ids[valid].astype(int)
            keep = np.argsort(-scores)
        else:
            # 일반 YOLO 출력: (4+C[+M], N) -> 전치
            rows = raw.T
            class_scores = rows[:, 4:4 + 80]
            class_ids = class_scores.argmax(axis=1)
            scores = class_scores.max(axis=1)
            valid = (
                np.isfinite(rows[:, :4]).all(axis=1)
                & (scores >= conf_threshold)
                & np.isin(class_ids, list(VEHICLE_CLASS_IDS))
            )
            if not valid.any():
                return []
            boxes = hoonseok_service.xywh_to_xyxy(rows[valid, :4])
            scores = scores[valid]
            class_ids = class_ids[valid].astype(int)
            keep = hoonseok_service.nms(boxes, scores, nms_iou)

        origin = np.array([left, top, left, top], dtype=np.float32)
        limits = np.array([width, height, width, height], dtype=np.float32)
        detections: list[VehicleBoxDetection] = []
        for idx in keep:
            x1, y1, x2, y2 = np.clip((boxes[idx] - origin) / scale, 0.0, limits).tolist()
            if x2 - x1 >= 4.0 and y2 - y1 >= 4.0:
                detections.append(VehicleBoxDetection((x1, y1, x2, y2), float(scores[idx]), int(class_ids[idx])))
        return detections


_vehicle_detector_cache: OnnxVehicleDetector | None = None
_vehicle_detector_lock = Lock()
_slot_model_cache: hoonseok_service.Model | None = None
_slot_model_lock = Lock()


def get_vehicle_detector(*, optional: bool = False) -> tuple[OnnxVehicleDetector | None, bool]:
    """캐시된 차량 탐지 ONNX 세션과 (이번 호출이 최초 로드인지 여부)를 반환한다."""
    global _vehicle_detector_cache
    if _vehicle_detector_cache is not None:
        return _vehicle_detector_cache, False
    with _vehicle_detector_lock:
        if _vehicle_detector_cache is not None:
            return _vehicle_detector_cache, False
        try:
            _vehicle_detector_cache = OnnxVehicleDetector()
        except FileNotFoundError as exc:
            if optional:
                return None, False
            raise V2AnalysisError(
                stage="model_load",
                code="MODEL_UNAVAILABLE",
                message=str(exc),
                fatal=True,
            ) from exc
        except Exception as exc:
            if optional:
                return None, False
            raise V2AnalysisError(
                stage="model_load",
                code="MODEL_UNAVAILABLE",
                message=f"차량 탐지 모델을 불러올 수 없습니다: {exc}",
                fatal=True,
            ) from exc
        return _vehicle_detector_cache, True


def get_slot_model() -> tuple[hoonseok_service.Model, bool]:
    """훈석 서비스의 slot.onnx만 단독으로 로드·캐시해 반환한다 (car_seg/car_obb 미로드)."""
    global _slot_model_cache
    if _slot_model_cache is not None:
        return _slot_model_cache, False
    with _slot_model_lock:
        if _slot_model_cache is not None:
            return _slot_model_cache, False
        try:
            _slot_model_cache = hoonseok_service.load_model("slot")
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
                message=f"주차면(slot.onnx) 모델을 불러올 수 없습니다: {exc}",
                fatal=True,
            ) from exc
        return _slot_model_cache, True


def get_plate_model() -> tuple[plate_recognizer.PlateRecognizerOnnx, bool]:
    """기존 plate_service 모델 캐시를 재사용하고 최초 로드 여부를 구분한다."""
    was_cold = plate_service._model is None
    try:
        model = plate_service.get_model()
    except plate_service.PlateModelUnavailableError as exc:
        raise V2AnalysisError(
            stage="model_load",
            code="MODEL_UNAVAILABLE",
            message=str(exc),
            fatal=True,
        ) from exc
    return model, was_cold


def model_device_info_from_session(session: Any) -> dict[str, str]:
    providers = getattr(session, "get_providers", lambda: ["CPUExecutionProvider"])()
    provider = providers[0] if providers else "CPUExecutionProvider"
    device = "cuda" if provider == "CUDAExecutionProvider" else "cpu"
    return {"device": device, "provider": provider}


# =====================================================================
# 번호판 V2 분석
# =====================================================================
@dataclass
class _PlatePassage:
    entry_order: int
    first_seen_sec: float
    last_seen_sec: float
    trigger: Literal["plate_track", "entrance_vehicle_fallback"]
    target_box: list[float] | None = None
    votes: Counter[str] = field(default_factory=Counter)
    ocr_runs: int = 0
    last_ocr_sec: float = -1e9
    emitted: bool = False
    ocr_stopped: bool = False
    confirmed_sec: float | None = None
    confirmed_plate: str | None = None
    confirmed_status: Literal["OK", "OCR_ERROR"] | None = None


def _detect_plates_fast(
    model: plate_recognizer.PlateRecognizerOnnx,
    frame: np.ndarray,
    *,
    target_box: list[float] | None,
    adaptive_tiling: bool,
) -> list[tuple[list[float], float]]:
    """기존 plate_yolo.onnx와 전처리를 그대로 쓰되 고해상도 불필요 타일링을 줄인다."""
    h, w = frame.shape[:2]
    if not adaptive_tiling or w < plate_recognizer.TILE_MIN_W or h <= plate_recognizer.TILE or not hasattr(model, "_yolo"):
        return model.find_plates(frame)

    # 1) 추적 중인 번호판이 있으면 그 주변 640x640 단일 크롭만 먼저 탐지
    if target_box is not None:
        cx = int((target_box[0] + target_box[2]) / 2)
        cy = int((target_box[1] + target_box[3]) / 2)
        tile = plate_recognizer.TILE
        ox = max(0, min(w - tile, cx - tile // 2))
        oy = max(0, min(h - tile, cy - tile // 2))
        crop = frame[oy:oy + tile, ox:ox + tile]
        hits = []
        for (x1, y1, x2, y2), score in model._yolo(crop):
            if (x2 - x1) / max(1.0, y2 - y1) >= 1.5:
                hits.append(([x1 + ox, y1 + oy, x2 + ox, y2 + oy], float(score)))
        if hits:
            hits.sort(key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]), reverse=True)
            return hits

    # 2) 전체 프레임 1회 탐지로 번호판이 잡히면 6장 추가 타일링을 생략
    full_hits = []
    for (x1, y1, x2, y2), score in model._yolo(frame):
        if (x2 - x1) / max(1.0, y2 - y1) >= 1.5:
            full_hits.append(([x1, y1, x2, y2], float(score)))
    if full_hits:
        full_hits.sort(key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]), reverse=True)
        return full_hits

    # 3) 전체 프레임에서 놓친 작은 번호판만 기존 타일링으로 보완
    return model.find_plates(frame)


def _has_vehicle_in_entrance_roi(
    detector: OnnxVehicleDetector,
    frame: np.ndarray,
    roi_norm: tuple[float, float, float, float],
    min_area_ratio: float,
) -> tuple[bool, float]:
    """입구 관심 영역에 실제 차량이 존재하는지 최소 탐지로 확인한다."""
    h, w = frame.shape[:2]
    frame_area = float(max(1, h * w))
    rx1, ry1, rx2, ry2 = roi_norm[0] * w, roi_norm[1] * h, roi_norm[2] * w, roi_norm[3] * h
    t0 = time.perf_counter()
    detections = detector.detect_vehicles(frame, conf_threshold=0.35)
    elapsed = time.perf_counter() - t0
    for det in detections:
        x1, y1, x2, y2 = det.box
        area = (x2 - x1) * (y2 - y1)
        if area / frame_area < min_area_ratio:
            continue
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
            return True, elapsed
    return False, elapsed


def analyze_plate_video_v2(
    session_id: str,
    file_stream: BinaryIO,
    filename: str | None,
    raw_options: str | None,
    emitter: StreamEmitter,
) -> None:
    """번호판 영상을 독립 분석하여 확정 즉시 plate_result NDJSON 이벤트를 송신한다."""
    total_start = time.perf_counter()
    opts = PlateOptionsV2.from_raw(raw_options)

    stage_start = time.perf_counter()
    try:
        with stage_video(file_stream, filename, checkpoint=emitter.checkpoint) as video_path:
            upload_stage_ms = (time.perf_counter() - stage_start) * 1000.0
            emitter.checkpoint()

            # 모델 준비
            model_start = time.perf_counter()
            plate_model, plate_cold = get_plate_model()
            entrance_detector: OnnxVehicleDetector | None = None
            entrance_cold = False
            if opts.enable_entrance_vehicle_check:
                entrance_detector, entrance_cold = get_vehicle_detector(optional=True)
            model_prepare_ms = (time.perf_counter() - model_start) * 1000.0
            cold_model_load = plate_cold or entrance_cold
            emitter.checkpoint()

            execution_devices: dict[str, dict[str, str]] = {
                "plate_yolo": (
                    model_device_info_from_session(plate_model.yolo)
                    if hasattr(plate_model, "yolo")
                    else {"device": getattr(plate_model, "device", "cpu"), "provider": "mock"}
                ),
                "plate_ocr": (
                    model_device_info_from_session(plate_model.ocr)
                    if hasattr(plate_model, "ocr")
                    else {"device": getattr(plate_model, "device", "cpu"), "provider": "mock"}
                ),
            }
            if entrance_detector is not None:
                execution_devices["entrance_vehicle"] = {
                    "device": entrance_detector.device,
                    "provider": entrance_detector.provider,
                }

            try:
                cap = open_video(video_path)
            except InvalidVideoError as exc:
                raise V2AnalysisError(stage="decode", code="INVALID_VIDEO", message=str(exc), fatal=True) from exc

            try:
                _run_plate_loop(
                    session_id=session_id,
                    cap=cap,
                    opts=opts,
                    emitter=emitter,
                    plate_model=plate_model,
                    entrance_detector=entrance_detector,
                    execution_devices=execution_devices,
                    cold_model_load=cold_model_load,
                    total_start=total_start,
                    upload_stage_ms=upload_stage_ms,
                    model_prepare_ms=model_prepare_ms,
                )
            finally:
                cap.release()
    except InvalidVideoError as exc:
        raise V2AnalysisError(stage="upload", code="INVALID_VIDEO", message=str(exc), fatal=True) from exc


def _run_plate_loop(
    *,
    session_id: str,
    cap: Any,
    opts: PlateOptionsV2,
    emitter: StreamEmitter,
    plate_model: plate_recognizer.PlateRecognizerOnnx,
    entrance_detector: OnnxVehicleDetector | None,
    execution_devices: dict[str, dict[str, str]],
    cold_model_load: bool,
    total_start: float,
    upload_stage_ms: float,
    model_prepare_ms: float,
) -> None:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not isfinite(fps) or fps <= 0:
        fps = 25.0
    dt = 1.0 / fps

    decode_sec = 0.0
    detect_infer_sec = 0.0
    ocr_infer_sec = 0.0
    entrance_infer_sec = 0.0
    frames_read = 0
    frames_ai_processed = 0
    ocr_runs_total = 0
    entrance_check_runs = 0

    next_entry_order = 1
    active_passage: _PlatePassage | None = None
    candidate_target: list[float] | None = None
    candidate_hits = 0
    candidate_first_sec = 0.0
    last_departed_box: list[float] | None = None

    # 입구 차량 통과 보완 상태
    entrance_present_since: float | None = None
    entrance_last_seen_sec: float = -1e9
    last_entrance_check_sec: float = -1e9

    last_detect_sec = -1e9
    last_metrics_sec = 0.0
    frame_width = 0
    frame_height = 0
    video_time_sec = -dt
    loop_start = time.perf_counter()

    first_plate_elapsed_ms: float | None = None
    confirmed_count = 0
    ocr_error_count = 0
    entrance_fallback_count = 0
    results_summary: list[dict[str, Any]] = []

    def build_metrics_payload(current_video_sec: float) -> dict[str, Any]:
        now = time.perf_counter()
        total_ms = max(0.0, (now - total_start) * 1000.0)
        loop_ms = max(0.0, (now - loop_start) * 1000.0)
        safe_upload_ms = max(0.0, upload_stage_ms)
        safe_model_ms = max(0.0, model_prepare_ms)
        detect_ms = max(0.0, detect_infer_sec * 1000.0)
        ocr_ms = max(0.0, ocr_infer_sec * 1000.0)
        entrance_ms = max(0.0, entrance_infer_sec * 1000.0)
        inference_ms = detect_ms + ocr_ms + entrance_ms
        decode_ms = max(0.0, decode_sec * 1000.0)
        accounted = safe_upload_ms + safe_model_ms + decode_ms + inference_ms
        other_ms = max(0.0, total_ms - accounted)
        return {
            "cold_model_load": cold_model_load,
            "execution_devices": execution_devices,
            "video": {
                "fps": round(fps, 3),
                "width": frame_width,
                "height": frame_height,
                "processed_video_sec": round(max(0.0, current_video_sec), 3),
            },
            "counts": {
                "frames_read": frames_read,
                "frames_ai_processed": frames_ai_processed,
                "ocr_runs": ocr_runs_total,
                "entrance_vehicle_checks": entrance_check_runs,
                "plate_confirmed": confirmed_count,
                "plate_ocr_error": ocr_error_count,
                "entrance_fallback_count": entrance_fallback_count,
            },
            # 합산 가능한 비겹침 구간(ms)
            "breakdown_ms": {
                "upload_stage_ms": round(safe_upload_ms, 2),
                "model_prepare_ms": round(safe_model_ms, 2),
                "decode_ms": round(decode_ms, 2),
                "inference_ms": round(inference_ms, 2),
                "detect_inference_ms": round(detect_ms, 2),
                "ocr_inference_ms": round(ocr_ms, 2),
                "entrance_vehicle_inference_ms": round(entrance_ms, 2),
                "other_ms": round(other_ms, 2),
            },
            # 중첩 경과 지표(ms) - breakdown_ms와 합산하지 않는다.
            "milestones_ms": {
                "total_elapsed_ms": round(total_ms, 2),
                "analysis_loop_ms": round(loop_ms, 2),
                "time_to_first_plate_ms": (
                    None if first_plate_elapsed_ms is None else round(max(0.0, first_plate_elapsed_ms), 2)
                ),
            },
            "diagnostics": {
                "entrance_vehicle_check_enabled": opts.enable_entrance_vehicle_check,
                "entrance_vehicle_detector_ready": entrance_detector is not None,
                "unverified_miss_note": (
                    None
                    if (opts.enable_entrance_vehicle_check and entrance_detector is not None)
                    else "입구 차량 보조 탐지기가 비활성화되었거나 모델이 없어 번호판이 전혀 보이지 않는 차량 누락은 검증할 수 없습니다."
                ),
            },
        }

    def emit_passage(passage: _PlatePassage, plate_text: str | None, status: Literal["OK", "OCR_ERROR"], at_sec: float) -> None:
        nonlocal first_plate_elapsed_ms, confirmed_count, ocr_error_count, entrance_fallback_count
        if passage.emitted:
            return
        passage.emitted = True
        passage.ocr_stopped = True
        passage.confirmed_sec = at_sec
        passage.confirmed_plate = plate_text
        passage.confirmed_status = status

        top_candidate = passage.votes.most_common(1)[0] if passage.votes else (None, 0)
        if status == "OK":
            confirmed_count += 1
        else:
            ocr_error_count += 1
            if passage.trigger == "entrance_vehicle_fallback":
                entrance_fallback_count += 1

        if first_plate_elapsed_ms is None:
            first_plate_elapsed_ms = (time.perf_counter() - total_start) * 1000.0

        payload = {
            "entry_order": passage.entry_order,
            "plate": plate_text,
            "ocr_status": status,
            "ocr_candidate": top_candidate[0],
            "votes": int(top_candidate[1]),
            "ocr_runs": passage.ocr_runs,
            "first_seen_sec": round(passage.first_seen_sec, 3),
            "confirmed_sec": round(at_sec, 3),
            "trigger": passage.trigger,
        }
        results_summary.append(payload)
        emitter.emit("plate_result", payload, video_time_sec=round(at_sec, 3))

    def close_active_passage(at_sec: float) -> None:
        nonlocal active_passage, last_departed_box
        if active_passage is None:
            return
        if not active_passage.emitted:
            best = active_passage.votes.most_common(1)
            if best and best[0][1] >= max(opts.early_confirm_votes, active_passage.ocr_runs * opts.vote_ratio):
                emit_passage(active_passage, best[0][0], "OK", at_sec)
            else:
                emit_passage(active_passage, None, "OCR_ERROR", at_sec)
        if active_passage.target_box is not None:
            last_departed_box = active_passage.target_box
        active_passage = None

    while True:
        emitter.checkpoint()
        t_dec = time.perf_counter()
        try:
            ok, frame = cap.read()
        except cv2.error as exc:
            raise V2AnalysisError(
                stage="decode",
                code="INVALID_VIDEO",
                message="영상 프레임을 읽을 수 없습니다.",
                fatal=True,
            ) from exc
        decode_sec += time.perf_counter() - t_dec

        if not ok or frame is None:
            if frames_read == 0:
                raise V2AnalysisError(
                    stage="decode",
                    code="INVALID_VIDEO",
                    message="읽을 수 있는 영상 프레임이 없습니다.",
                    fatal=True,
                )
            break

        if frames_read == 0:
            frame_height, frame_width = frame.shape[:2]

        ts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
        ts_sec = ts_ms / 1000.0
        video_time_sec = ts_sec if isfinite(ts_sec) and ts_sec > video_time_sec else video_time_sec + dt
        frames_read += 1

        # 확정 후에도 다음 차량 구분을 위한 추적은 유지하되 간격만 완화한다.
        detect_interval = (
            opts.post_confirm_detect_interval_sec
            if (active_passage is not None and active_passage.ocr_stopped)
            else opts.detect_interval_sec
        )
        if video_time_sec - last_detect_sec < detect_interval - 1e-6:
            continue
        last_detect_sec = video_time_sec
        frames_ai_processed += 1

        small_frame, _ = plate_model._fit(frame) if hasattr(plate_model, "_fit") else (frame, 1.0)
        t_det = time.perf_counter()
        dets = _detect_plates_fast(
            plate_model,
            small_frame,
            target_box=active_passage.target_box if active_passage is not None else candidate_target,
            adaptive_tiling=opts.adaptive_tiling,
        )
        detect_infer_sec += time.perf_counter() - t_det

        # 1) 현재 추적 중인 번호판 통과 처리
        if active_passage is not None and active_passage.target_box is not None:
            hit = plate_recognizer.follow(active_passage.target_box, dets)
            if hit is not None:
                active_passage.target_box = hit[0]
                active_passage.last_seen_sec = video_time_sec
                entrance_present_since = None
                # 확정 전이면서 OCR 간격이 됐을 때만 OCR 실행
                if (
                    not active_passage.ocr_stopped
                    and active_passage.ocr_runs < opts.max_ocr_runs
                    and video_time_sec - active_passage.last_ocr_sec >= opts.ocr_interval_sec - 1e-6
                ):
                    t_ocr = time.perf_counter()
                    text, valid = plate_model.read_plate(small_frame, hit[0])
                    ocr_infer_sec += time.perf_counter() - t_ocr
                    active_passage.ocr_runs += 1
                    active_passage.last_ocr_sec = video_time_sec
                    ocr_runs_total += 1
                    if valid:
                        active_passage.votes[text] += 1
                        needed = max(opts.early_confirm_votes, active_passage.ocr_runs * opts.vote_ratio)
                        if active_passage.votes[text] >= needed:
                            emit_passage(active_passage, text, "OK", video_time_sec)
            else:
                if video_time_sec - active_passage.last_seen_sec >= opts.lost_timeout_sec - 1e-6:
                    close_active_passage(video_time_sec)

        # 2) 새 번호판 후보 시작 또는 입구 차량 보조 통과와 연결
        if active_passage is None or active_passage.target_box is None:
            filtered_dets = dets
            if last_departed_box is not None:
                filtered_dets = [d for d in dets if plate_recognizer.iou(d[0], last_departed_box) < 0.1]
            if filtered_dets:
                cand = filtered_dets[0]
                if candidate_target is not None and plate_recognizer.follow(candidate_target, [cand]):
                    candidate_hits += 1
                else:
                    candidate_hits = 1
                    candidate_first_sec = video_time_sec
                candidate_target = cand[0]

                if candidate_hits >= opts.start_hits:
                    if active_passage is None:
                        active_passage = _PlatePassage(
                            entry_order=next_entry_order,
                            first_seen_sec=candidate_first_sec,
                            last_seen_sec=video_time_sec,
                            trigger="plate_track",
                            target_box=candidate_target,
                        )
                        next_entry_order += 1
                    else:
                        # 입구 차량 보조로 이미 확보한 entry_order에 번호판 트랙 연결
                        active_passage.target_box = candidate_target
                        active_passage.last_seen_sec = video_time_sec
                        active_passage.trigger = "plate_track"
                    candidate_target = None
                    candidate_hits = 0

                    # 시작 프레임에서 바로 첫 OCR 수행
                    t_ocr = time.perf_counter()
                    text, valid = plate_model.read_plate(small_frame, active_passage.target_box)
                    ocr_infer_sec += time.perf_counter() - t_ocr
                    active_passage.ocr_runs += 1
                    active_passage.last_ocr_sec = video_time_sec
                    ocr_runs_total += 1
                    if valid:
                        active_passage.votes[text] += 1
                        needed = max(opts.early_confirm_votes, active_passage.ocr_runs * opts.vote_ratio)
                        if active_passage.votes[text] >= needed:
                            emit_passage(active_passage, text, "OK", video_time_sec)
            else:
                candidate_target = None
                candidate_hits = 0

                # 3) 번호판이 전혀 보이지 않을 때 입구 영역 차량 통과 최소 확인
                if (
                    opts.enable_entrance_vehicle_check
                    and entrance_detector is not None
                    and (active_passage is None or active_passage.target_box is None)
                    and video_time_sec - last_entrance_check_sec >= opts.entrance_check_interval_sec - 1e-6
                ):
                    last_entrance_check_sec = video_time_sec
                    entrance_check_runs += 1
                    present, elapsed_ent = _has_vehicle_in_entrance_roi(
                        entrance_detector,
                        frame,
                        opts.entrance_roi,
                        opts.entrance_min_area_ratio,
                    )
                    entrance_infer_sec += elapsed_ent
                    if present:
                        if entrance_present_since is None:
                            entrance_present_since = video_time_sec
                        entrance_last_seen_sec = video_time_sec
                        if (
                            active_passage is None
                            and video_time_sec - entrance_present_since >= opts.entrance_min_presence_sec - 1e-6
                        ):
                            active_passage = _PlatePassage(
                                entry_order=next_entry_order,
                                first_seen_sec=entrance_present_since,
                                last_seen_sec=video_time_sec,
                                trigger="entrance_vehicle_fallback",
                                target_box=None,
                            )
                            next_entry_order += 1
                        elif active_passage is not None:
                            active_passage.last_seen_sec = video_time_sec
                    else:
                        if (
                            active_passage is not None
                            and active_passage.target_box is None
                            and video_time_sec - entrance_last_seen_sec >= opts.lost_timeout_sec - 1e-6
                        ):
                            close_active_passage(video_time_sec)
                            entrance_present_since = None
                        elif (
                            entrance_present_since is not None
                            and video_time_sec - entrance_last_seen_sec >= opts.lost_timeout_sec - 1e-6
                        ):
                            entrance_present_since = None

        if video_time_sec - last_metrics_sec >= opts.metrics_interval_sec - 1e-6:
            last_metrics_sec = video_time_sec
            emitter.emit("metrics", build_metrics_payload(video_time_sec), video_time_sec=round(video_time_sec, 3))

    # 영상 종료 시 미확정 통과 차량 자리 마무리 (실패 자리 보존)
    if active_passage is not None:
        close_active_passage(max(0.0, video_time_sec))

    final_video_sec = round(max(0.0, video_time_sec), 3)
    final_metrics = build_metrics_payload(final_video_sec)
    emitter.emit("metrics", final_metrics, video_time_sec=final_video_sec)
    emitter.emit(
        "source_complete",
        {
            "session_id": session_id,
            "source": "plate",
            "options": opts.to_dict(),
            "total_vehicles": len(results_summary),
            "results": results_summary,
            "metrics": final_metrics,
        },
        video_time_sec=final_video_sec,
    )
