"""확정된 분석 타임라인(entry/exit)을 원본 영상에 직접 합성해 MP4로 내보내는 서비스.

- YOLO·OCR·주차·출차 분석 모델을 로드하거나 재실행하지 않는다.
- 원본 영상 프레임과 Spring이 저장한 확정 타임라인 JSON만 사용해 순차 디코딩·합성·인코딩한다.
- entry는 WookLiveVideoPlayer / wookLiveAnalysisBuffer / wookLiveOverlayRenderer의 표시 규칙을,
  exit는 WookExitVideoPlayer / wookExitStore(createWookExitTimeline, renderWookExitOverlay)의 표시 규칙을 따른다.
- 해당 프레임의 실제 PTS 이하 시점까지 확정된 정보만 표시하고 미래 번호판·상태를 미리 그리지 않는다.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
import json
from math import hypot, isfinite
import os
from pathlib import Path
import shutil
from threading import Lock
from typing import Any, BinaryIO, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from Service.wook_live_parking_models import WookLiveParkingDisconnected, WookLiveParkingError
from Service.wook_live_parking_renderer import find_korean_font_path
from Service.wook_live_parking_video_io import (
    H264Mp4Writer,
    VerifiedMp4Info,
    check_h264_encoder_available,
    open_input_video,
)

AnalysisType = Literal["entry", "exit"]

# React 타임라인 설정(wookLiveAnalysisBuffer.js / wookExitStore.js)과 동일한 유지 상한
MAX_FRAME_HOLD_MS = 1000

# 입력 크기·항목·동시 실행 제한 (Spring 저장 한도와 정합)
DEFAULT_MAX_VIDEO_BYTES = 524_288_000  # 500 MiB
DEFAULT_MAX_TIMELINE_BYTES = 134_217_728  # 128 MiB
DEFAULT_MAX_TIMELINE_FRAMES = 60_000
DEFAULT_MAX_TIMELINE_EVENTS = 20_000
DEFAULT_MAX_CONCURRENT_EXPORTS = 2

_EXTRA_KOREAN_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\malgunbd.ttf",
    r"C:\Windows\Fonts\malgun.ttf",
    r"C:\Windows\Fonts\NanumGothicBold.ttf",
    r"C:\Windows\Fonts\NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/unfonts-core/UnDotumBold.ttf",
    "/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/Library/Fonts/AppleGothic.ttf",
)


class AnalysisVideoExportError(RuntimeError):
    """분석 영상 MP4 내보내기 오류 (HTTP 상태 코드 + JSON {code, message} 계약)."""

    def __init__(self, *, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = code
        self.message = message

    def to_response_body(self) -> dict[str, str]:
        return {
            "code": self.code,
            "message": self.message,
        }


class AnalysisVideoExportDisconnected(Exception):
    """요청 연결 종료 시 디코딩·합성·인코딩을 즉시 중단하고 임시 파일을 정리하기 위한 내부 예외."""


def _env_positive_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, parsed)


@dataclass(frozen=True)
class AnalysisVideoExportConfig:
    max_video_bytes: int = DEFAULT_MAX_VIDEO_BYTES
    max_timeline_bytes: int = DEFAULT_MAX_TIMELINE_BYTES
    max_timeline_frames: int = DEFAULT_MAX_TIMELINE_FRAMES
    max_timeline_events: int = DEFAULT_MAX_TIMELINE_EVENTS
    max_frame_hold_ms: int = MAX_FRAME_HOLD_MS

    @classmethod
    def from_env(cls) -> AnalysisVideoExportConfig:
        return cls(
            max_video_bytes=_env_positive_int("ANALYSIS_VIDEO_EXPORT_MAX_VIDEO_BYTES", DEFAULT_MAX_VIDEO_BYTES, minimum=1024),
            max_timeline_bytes=_env_positive_int(
                "ANALYSIS_VIDEO_EXPORT_MAX_TIMELINE_BYTES", DEFAULT_MAX_TIMELINE_BYTES, minimum=1024
            ),
            max_timeline_frames=_env_positive_int(
                "ANALYSIS_VIDEO_EXPORT_MAX_TIMELINE_FRAMES", DEFAULT_MAX_TIMELINE_FRAMES, minimum=1
            ),
            max_timeline_events=_env_positive_int(
                "ANALYSIS_VIDEO_EXPORT_MAX_TIMELINE_EVENTS", DEFAULT_MAX_TIMELINE_EVENTS, minimum=1
            ),
            max_frame_hold_ms=MAX_FRAME_HOLD_MS,
        )


class ExportConcurrencyLimiter:
    """동시 MP4 합성 작업 수를 제한해 CPU·메모리·디스크 과부하를 방지한다."""

    def __init__(self, max_concurrent: int | None = None) -> None:
        self._limit = (
            max(1, int(max_concurrent))
            if max_concurrent is not None
            else _env_positive_int("ANALYSIS_VIDEO_EXPORT_MAX_CONCURRENCY", DEFAULT_MAX_CONCURRENT_EXPORTS, minimum=1)
        )
        self._lock = Lock()
        self._active = 0

    @property
    def limit(self) -> int:
        return self._limit

    def try_acquire(self) -> bool:
        with self._lock:
            if self._active >= self._limit:
                return False
            self._active += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self._active > 0:
                self._active -= 1


_default_concurrency_limiter = ExportConcurrencyLimiter()


def get_export_concurrency_limiter() -> ExportConcurrencyLimiter:
    return _default_concurrency_limiter


# =====================================================================
# 한글 폰트 검증 및 Pillow 라벨 캐시 (폰트 누락 시 깨진 문자를 만들지 않고 오류 반환)
# =====================================================================
def _verify_korean_font_file(path: str) -> bool:
    """실제 TrueType/OpenType 폰트가 한글 글리프를 정상 렌더링하는지 검증한다."""
    if not path or not Path(path).is_file():
        return False
    try:
        font = ImageFont.truetype(path, 16)
        probe = Image.new("L", (160, 40), 0)
        draw = ImageDraw.Draw(probe)
        draw.text((4, 4), "한글주차출차", font=font, fill=255)
        bbox = probe.getbbox()
        return bbox is not None and (bbox[2] - bbox[0]) > 20 and (bbox[3] - bbox[1]) > 4
    except Exception:
        return False


def resolve_required_korean_font_path(*, explicit_path: str | None = None) -> str:
    """한글 렌더링이 검증된 폰트 경로를 반환한다. 없으면 FONT_UNAVAILABLE(503)를 발생시킨다."""
    candidates: list[str] = []
    if explicit_path and explicit_path.strip():
        candidates.append(explicit_path.strip())
    env_override = os.getenv("ANALYSIS_VIDEO_EXPORT_FONT_PATH")
    if env_override and env_override.strip():
        candidates.append(env_override.strip())
    shared_found = find_korean_font_path()
    if shared_found:
        candidates.append(shared_found)
    candidates.extend(_EXTRA_KOREAN_FONT_CANDIDATES)

    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if _verify_korean_font_file(candidate):
            return candidate

    raise AnalysisVideoExportError(
        status_code=503,
        code="FONT_UNAVAILABLE",
        message=(
            "한글 오버레이 렌더링에 사용할 TrueType/OpenType 한글 폰트를 찾을 수 없습니다. "
            "Noto Sans CJK / NanumGothic / Malgun Gothic 폰트를 설치하거나 "
            "ANALYSIS_VIDEO_EXPORT_FONT_PATH 환경변수로 폰트 경로를 지정해 주세요."
        ),
    )


@lru_cache(maxsize=32)
def _load_verified_font(font_path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_path, max(10, int(size)))


@lru_cache(maxsize=1024)
def _render_rounded_pill(
    text: str,
    font_path: str,
    font_size: int,
    bg_rgba: tuple[int, int, int, int],
    fg_rgb: tuple[int, int, int],
    pad_x: int,
    pad_y: int,
    radius: int,
    max_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """둥근 모서리 반투명 배지 + 한글 텍스트를 RGBA로 렌더링해 (BGR, float32 alpha)로 캐시한다."""
    font = _load_verified_font(font_path, font_size)
    probe = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    probe_draw = ImageDraw.Draw(probe)

    display_text = text
    left, top, right, bottom = probe_draw.textbbox((0, 0), display_text, font=font)
    text_w = max(1, int(right - left))
    text_h = max(1, int(bottom - top))

    max_text_w = max(12, int(max_width) - pad_x * 2)
    if text_w > max_text_w:
        # 프레임 너비를 넘는 긴 라벨은 말줄임 처리로 프레임 밖 잘림을 방지한다.
        lo, hi = 1, len(display_text)
        best = display_text[:1]
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = display_text[:mid] + "…"
            c_left, _, c_right, _ = probe_draw.textbbox((0, 0), cand, font=font)
            if (c_right - c_left) <= max_text_w:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        display_text = best
        left, top, right, bottom = probe_draw.textbbox((0, 0), display_text, font=font)
        text_w = max(1, int(right - left))
        text_h = max(1, int(bottom - top))

    width = min(max(1, int(max_width)), text_w + pad_x * 2)
    height = max(1, text_h + pad_y * 2)

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    safe_radius = max(0, min(int(radius), width // 2, height // 2))
    draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=safe_radius, fill=bg_rgba)
    draw.text(
        (pad_x - left, pad_y - top),
        display_text,
        font=font,
        fill=(fg_rgb[0], fg_rgb[1], fg_rgb[2], 255),
    )
    rgba = np.asarray(img, dtype=np.uint8)
    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
    return bgr, alpha


def _stamp_rgba_patch(
    canvas: np.ndarray,
    patch_bgr: np.ndarray,
    patch_alpha: np.ndarray,
    x: int,
    y: int,
) -> None:
    frame_h, frame_w = canvas.shape[:2]
    ph, pw = patch_bgr.shape[:2]
    if frame_w <= 0 or frame_h <= 0 or pw <= 0 or ph <= 0:
        return
    x1 = max(0, min(frame_w - pw, x)) if pw < frame_w else 0
    y1 = max(0, min(frame_h - ph, y)) if ph < frame_h else 0
    x2 = min(frame_w, x1 + pw)
    y2 = min(frame_h, y1 + ph)
    cw, ch = x2 - x1, y2 - y1
    if cw <= 0 or ch <= 0:
        return

    roi = canvas[y1:y2, x1:x2]
    src = patch_bgr[:ch, :cw]
    alpha = patch_alpha[:ch, :cw]
    blended = src.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
    canvas[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)


# =====================================================================
# 공통 정규화 유틸 (Spring snake_case / React camelCase 양쪽 호환)
# =====================================================================
def _norm_id(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text if text else None


def _norm_time_ms(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    num = float(value)
    if not isfinite(num) or num < 0.0:
        return None
    return int(round(num))


def _norm_ratio(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    num = float(value)
    if not isfinite(num) or not (0.0 <= num <= 1.0):
        return None
    return num


def _first_present(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _norm_non_negative_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    num = float(value)
    if not isfinite(num) or num < 0.0:
        return None
    return int(round(num))


def _clamp01(value: float) -> float:
    if not isfinite(value):
        return 0.0
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _norm_bbox(raw: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    coords: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        num = float(item)
        if not isfinite(num):
            return None
        coords.append(_clamp01(num))
    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _norm_polygon(raw: Any) -> tuple[tuple[float, float], ...] | None:
    if not isinstance(raw, list) or len(raw) < 3:
        return None
    points: list[tuple[float, float]] = []
    for pt in raw:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return None
        if isinstance(pt[0], bool) or isinstance(pt[1], bool):
            return None
        if not isinstance(pt[0], (int, float)) or not isinstance(pt[1], (int, float)):
            return None
        nx, ny = float(pt[0]), float(pt[1])
        if not (isfinite(nx) and isfinite(ny)):
            return None
        points.append((_clamp01(nx), _clamp01(ny)))
    return tuple(points)


def _norm_str_list(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        val = _norm_id(item)
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return tuple(out)


def _norm_seat_occupancy(raw: Any) -> str | None:
    if isinstance(raw, bool):
        return "OCCUPIED" if raw else "EMPTY"
    text = _norm_id(raw)
    if not text:
        return None
    upper = text.upper()
    if upper in {"OCCUPIED", "PARKED", "IN_USE", "BUSY"}:
        return "OCCUPIED"
    if upper in {"EMPTY", "AVAILABLE", "VACANT", "FREE"}:
        return "EMPTY"
    if upper == "UNKNOWN":
        return "UNKNOWN"
    return None


def _norm_seat_active(raw: dict[str, Any]) -> bool:
    if raw.get("active") is False:
        return False
    if raw.get("usable") is False or raw.get("enabled") is False:
        return False
    if raw.get("admin_disabled") is True or raw.get("adminDisabled") is True or raw.get("disabled") is True:
        return False
    admin_status = _norm_id(raw.get("admin_status") or raw.get("adminStatus"))
    if admin_status and admin_status.upper() in {"DISABLED", "INACTIVE", "UNAVAILABLE"}:
        return False
    return True


def _format_percent_1dp(ratio: float) -> str:
    val = round(ratio * 100.0, 1)
    if val.is_integer():
        return f"{int(val)}%"
    return f"{val:.1f}%"


def parse_analysis_type(raw: str | None) -> AnalysisType:
    if not isinstance(raw, str) or not raw.strip():
        raise AnalysisVideoExportError(
            status_code=400,
            code="INVALID_ANALYSIS_TYPE",
            message="analysis_type은 'entry' 또는 'exit'여야 합니다.",
        )
    normalized = raw.strip().lower()
    if normalized == "entry":
        return "entry"
    if normalized == "exit":
        return "exit"
    raise AnalysisVideoExportError(
        status_code=400,
        code="INVALID_ANALYSIS_TYPE",
        message=f"지원하지 않는 analysis_type입니다: {raw}. 'entry' 또는 'exit'만 허용됩니다.",
    )


def parse_timeline_json_stream(
    stream: BinaryIO,
    *,
    config: AnalysisVideoExportConfig,
    checkpoint: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """업로드된 타임라인 JSON 파일을 크기 제한 내에서 읽고 구조를 검증한다."""
    chunks: list[bytes] = []
    total_bytes = 0
    try:
        while True:
            if checkpoint is not None:
                checkpoint()
            block = stream.read(65_536)
            if not block:
                break
            total_bytes += len(block)
            if total_bytes > config.max_timeline_bytes:
                raise AnalysisVideoExportError(
                    status_code=413,
                    code="TIMELINE_TOO_LARGE",
                    message=f"타임라인 JSON 파일 크기가 허용 한도({config.max_timeline_bytes} bytes)를 초과했습니다.",
                )
            chunks.append(block)
    except (AnalysisVideoExportError, AnalysisVideoExportDisconnected):
        raise
    except (OSError, ValueError) as exc:
        raise AnalysisVideoExportError(
            status_code=400,
            code="INVALID_TIMELINE",
            message="타임라인 JSON 파일을 읽는 중 오류가 발생했습니다.",
        ) from exc

    if total_bytes == 0:
        raise AnalysisVideoExportError(
            status_code=400,
            code="INVALID_TIMELINE",
            message="타임라인 JSON 파일이 비어 있습니다.",
        )

    try:
        parsed = json.loads(b"".join(chunks).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AnalysisVideoExportError(
            status_code=400,
            code="INVALID_TIMELINE",
            message=f"타임라인 JSON 형식이 올바르지 않습니다: {exc}",
        ) from exc

    if not isinstance(parsed, dict):
        raise AnalysisVideoExportError(
            status_code=400,
            code="INVALID_TIMELINE",
            message="타임라인 JSON 최상위는 객체여야 합니다.",
        )

    raw_frames = parsed.get("frames")
    if raw_frames is not None and not isinstance(raw_frames, list):
        raise AnalysisVideoExportError(
            status_code=400,
            code="INVALID_TIMELINE",
            message="timeline.frames는 배열이어야 합니다.",
        )
    if isinstance(raw_frames, list) and len(raw_frames) > config.max_timeline_frames:
        raise AnalysisVideoExportError(
            status_code=413,
            code="TIMELINE_LIMIT_EXCEEDED",
            message=f"timeline.frames 개수({len(raw_frames)})가 허용 한도({config.max_timeline_frames})를 초과했습니다.",
        )

    raw_events = parsed.get("events")
    if raw_events is not None and not isinstance(raw_events, list):
        raise AnalysisVideoExportError(
            status_code=400,
            code="INVALID_TIMELINE",
            message="timeline.events는 배열이어야 합니다.",
        )
    if isinstance(raw_events, list) and len(raw_events) > config.max_timeline_events:
        raise AnalysisVideoExportError(
            status_code=413,
            code="TIMELINE_LIMIT_EXCEEDED",
            message=f"timeline.events 개수({len(raw_events)})가 허용 한도({config.max_timeline_events})를 초과했습니다.",
        )

    return parsed


# =====================================================================
# 공통 렌더 출력 데이터 모델 (프레임 1장 합성용)
# =====================================================================
@dataclass(frozen=True)
class _RenderSeat:
    seat_id: str | None
    seat_no: str
    polygon_norm: tuple[tuple[float, float], ...]
    fill_rgba: tuple[int, int, int, int]
    stroke_rgba: tuple[int, int, int, int]
    stroke_width: float
    dashed: bool
    badge_text: str
    badge_bg_rgba: tuple[int, int, int, int]
    badge_fg_rgb: tuple[int, int, int]


@dataclass(frozen=True)
class _RenderTrack:
    bbox_norm: tuple[float, float, float, float]
    fill_rgba: tuple[int, int, int, int]
    stroke_rgb: tuple[int, int, int]
    badge_text: str
    badge_bg_rgba: tuple[int, int, int, int]
    badge_fg_rgb: tuple[int, int, int]
    sub_badge_text: str | None = None


@dataclass(frozen=True)
class _OverlayScene:
    seats: tuple[_RenderSeat, ...]
    tracks: tuple[_RenderTrack, ...]


# =====================================================================
# ENTRY 타임라인 재생기 (WookLiveVideoPlayer + wookLiveAnalysisBuffer + wookLiveOverlayRenderer)
# =====================================================================
@dataclass(frozen=True)
class _LayoutSeat:
    seat_id: str | None
    seat_no: str
    polygon_norm: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class _EntryFrameTrack:
    track_id: str | None
    analysis_vehicle_id: str | None
    bbox: tuple[float, float, float, float]
    observed: bool
    parking_status: str | None
    seat_ids: tuple[str, ...]
    seat_nos: tuple[str, ...]


@dataclass(frozen=True)
class _EntryFrame:
    frame_index: int
    pts_ms: int
    tracks: tuple[_EntryFrameTrack, ...]
    order: int


@dataclass(frozen=True)
class _TimelineEvent:
    event_seq: int
    event_type: str
    video_time_ms: int
    data: dict[str, Any]
    order: int


class _EntryTimelinePlayer:
    """wookLiveAnalysisBuffer.createWookLiveTimeline + wookLiveOverlayRenderer 규칙 구현."""

    def __init__(self, raw: dict[str, Any], *, max_frame_hold_ms: int = MAX_FRAME_HOLD_MS) -> None:
        self._max_frame_hold_ms = max(0, int(max_frame_hold_ms))
        self._seats, self._seat_no_by_id = self._parse_layout(raw.get("layout"))
        self._frames = self._parse_frames(raw.get("frames"))
        self._events = self._parse_events(raw.get("events"))

        if not self._seats and not self._frames and not self._events:
            raise AnalysisVideoExportError(
                status_code=400,
                code="INVALID_TIMELINE",
                message="entry 타임라인에 유효한 layout·frames·events 데이터가 없습니다.",
            )

        # 순방향 스트리밍 커서 (현재 프레임 pts_ms 이하의 확정 상태만 누적)
        self._frame_cursor = -1
        self._event_cursor = -1
        self._matches: dict[str, dict[str, Any]] = {}
        self._parking: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _parse_layout(raw_layout: Any) -> tuple[tuple[_LayoutSeat, ...], dict[str, str]]:
        if not isinstance(raw_layout, dict):
            return (), {}
        raw_seats = raw_layout.get("seats")
        if not isinstance(raw_seats, list):
            return (), {}
        seats: list[_LayoutSeat] = []
        seat_no_by_id: dict[str, str] = {}
        for item in raw_seats:
            if not isinstance(item, dict):
                continue
            sid = _norm_id(item.get("seat_id") if "seat_id" in item else item.get("seatId"))
            sno = _norm_id(item.get("seat_no") if "seat_no" in item else item.get("seatNo")) or sid or ""
            if sid and sno:
                seat_no_by_id[sid] = sno
            poly = _norm_polygon(item.get("polygon"))
            if poly is None:
                continue
            seats.append(_LayoutSeat(seat_id=sid, seat_no=sno, polygon_norm=poly))
        return tuple(seats), seat_no_by_id

    @staticmethod
    def _parse_frames(raw_frames: Any) -> list[_EntryFrame]:
        if not isinstance(raw_frames, list):
            return []
        frames: list[_EntryFrame] = []
        for idx, item in enumerate(raw_frames):
            if not isinstance(item, dict):
                continue
            payload = item.get("data") if isinstance(item.get("data"), dict) else item
            pts_ms = _norm_time_ms(
                payload.get("pts_ms")
                if "pts_ms" in payload
                else (
                    payload.get("ptsMs")
                    if "ptsMs" in payload
                    else item.get("video_time_ms")
                )
            )
            if pts_ms is None:
                continue
            raw_tracks = payload.get("tracks")
            tracks: list[_EntryFrameTrack] = []
            if isinstance(raw_tracks, list):
                for t in raw_tracks:
                    if not isinstance(t, dict):
                        continue
                    bbox = _norm_bbox(t.get("bbox"))
                    if bbox is None:
                        continue
                    raw_ps = t.get("parking_status") if "parking_status" in t else t.get("parkingStatus")
                    ps = raw_ps.strip().upper() if isinstance(raw_ps, str) and raw_ps.strip() else None
                    tracks.append(
                        _EntryFrameTrack(
                            track_id=_norm_id(t.get("track_id") if "track_id" in t else t.get("trackId")),
                            analysis_vehicle_id=_norm_id(
                                t.get("analysis_vehicle_id")
                                if "analysis_vehicle_id" in t
                                else t.get("analysisVehicleId")
                            ),
                            bbox=bbox,
                            observed=t.get("observed") is not False,
                            parking_status=ps,
                            seat_ids=_norm_str_list(t.get("seat_ids") if "seat_ids" in t else t.get("seatIds")),
                            seat_nos=_norm_str_list(t.get("seat_nos") if "seat_nos" in t else t.get("seatNos")),
                        )
                    )
            fidx = _norm_non_negative_int(_first_present(payload, "frame_index", "frameIndex"))
            frames.append(
                _EntryFrame(
                    frame_index=fidx if fidx is not None else idx,
                    pts_ms=pts_ms,
                    tracks=tuple(tracks),
                    order=idx,
                )
            )
        frames.sort(key=lambda f: (f.pts_ms, f.frame_index, f.order))
        return frames

    @staticmethod
    def _parse_events(raw_events: Any) -> list[_TimelineEvent]:
        if not isinstance(raw_events, list):
            return []
        allowed = {"vehicle_entered", "match_result", "parking_changed", "plate_result"}
        events: list[_TimelineEvent] = []
        for idx, item in enumerate(raw_events):
            if not isinstance(item, dict):
                continue
            ev_type = _norm_id(item.get("type"))
            if not ev_type or ev_type not in allowed:
                continue
            data = item.get("data") if isinstance(item.get("data"), dict) else {}
            vtime = _norm_time_ms(
                item.get("video_time_ms")
                if "video_time_ms" in item
                else (
                    item.get("videoTimeMs")
                    if "videoTimeMs" in item
                    else (data.get("video_time_ms") if "video_time_ms" in data else data.get("pts_ms"))
                )
            )
            if vtime is None:
                vtime = 0
            seq_val = item.get("event_seq") if "event_seq" in item else item.get("eventSeq")
            ev_seq = seq_val if isinstance(seq_val, int) and not isinstance(seq_val, bool) else (idx + 1)
            events.append(_TimelineEvent(event_seq=ev_seq, event_type=ev_type, video_time_ms=vtime, data=data, order=idx))
        events.sort(key=lambda e: (e.video_time_ms, e.event_seq, e.order))
        return events

    def _apply_event(self, event: _TimelineEvent) -> None:
        data = event.data
        vid = _norm_id(
            data.get("analysis_vehicle_id") if "analysis_vehicle_id" in data else data.get("analysisVehicleId")
        )
        if not vid:
            return

        if event.event_type == "match_result":
            raw_ms = _norm_id(data.get("match_status") if "match_status" in data else data.get("matchStatus"))
            match_status = raw_ms.upper() if raw_ms else None
            raw_ocr = _norm_id(data.get("ocr_status") if "ocr_status" in data else data.get("ocrStatus"))
            ocr_status = raw_ocr.upper() if raw_ocr else None
            raw_plate = _norm_id(data.get("plate"))
            plate = raw_plate if (match_status == "MATCHED" and ocr_status != "OCR_ERROR" and raw_plate) else None
            self._matches[vid] = {
                "match_status": match_status,
                "ocr_status": ocr_status,
                "plate": plate,
            }
        elif event.event_type == "parking_changed":
            raw_ver = data.get("version")
            incoming_ver = raw_ver if isinstance(raw_ver, int) and not isinstance(raw_ver, bool) else None
            existing = self._parking.get(vid)
            if existing is not None and incoming_ver is not None and existing.get("version") is not None:
                if incoming_ver <= existing["version"]:
                    return
            raw_ps = _norm_id(data.get("parking_status") if "parking_status" in data else data.get("parkingStatus"))
            self._parking[vid] = {
                "version": incoming_ver if incoming_ver is not None else (existing.get("version") if existing else None),
                "parking_status": raw_ps.upper() if raw_ps else None,
                "seat_ids": _norm_str_list(data.get("seat_ids") if "seat_ids" in data else data.get("seatIds")),
                "seat_nos": _norm_str_list(data.get("seat_nos") if "seat_nos" in data else data.get("seatNos")),
            }

    def _resolve_seat_nos(self, seat_nos: tuple[str, ...], seat_ids: tuple[str, ...]) -> tuple[str, ...]:
        if seat_nos:
            return seat_nos
        if not seat_ids:
            return ()
        return tuple(self._seat_no_by_id[sid] for sid in seat_ids if sid in self._seat_no_by_id)

    def scene_at(self, pts_ms: int) -> _OverlayScene:
        # 1) 현재 pts_ms 이하의 확정 이벤트만 순차 적용 (미래 번호판·주차 상태 미노출)
        while self._event_cursor + 1 < len(self._events) and self._events[self._event_cursor + 1].video_time_ms <= pts_ms:
            self._event_cursor += 1
            self._apply_event(self._events[self._event_cursor])

        # 2) 현재 pts_ms 이하의 마지막 분석 프레임 선택 + MAX_FRAME_HOLD_MS 상한 적용
        while self._frame_cursor + 1 < len(self._frames) and self._frames[self._frame_cursor + 1].pts_ms <= pts_ms:
            self._frame_cursor += 1

        candidate_frame = self._frames[self._frame_cursor] if self._frame_cursor >= 0 else None
        frame_fresh = (
            candidate_frame is not None
            and pts_ms >= candidate_frame.pts_ms
            and (pts_ms - candidate_frame.pts_ms) <= self._max_frame_hold_ms
        )

        occupied_seat_ids: set[str] = set()
        occupied_seat_nos: set[str] = set()
        render_tracks: list[_RenderTrack] = []

        if frame_fresh and candidate_frame is not None:
            for tr in candidate_frame.tracks:
                if not tr.observed:
                    continue
                vid = tr.analysis_vehicle_id
                match = self._matches.get(vid) if vid else None
                parking = self._parking.get(vid) if vid else None

                has_matched_plate = bool(match and match.get("match_status") == "MATCHED" and match.get("plate"))
                primary_label = str(match["plate"]) if has_matched_plate else f"추적 ID: {tr.track_id or vid or '?'}"

                parking_status = (parking.get("parking_status") if parking else None) or tr.parking_status or "NOT_PARKED"
                seat_ids = parking["seat_ids"] if parking is not None else tr.seat_ids
                if parking is not None:
                    raw_seat_nos = (
                        parking["seat_nos"]
                        if parking["seat_nos"]
                        else (tr.seat_nos if parking.get("parking_status") == tr.parking_status else ())
                    )
                else:
                    raw_seat_nos = tr.seat_nos
                seat_nos = self._resolve_seat_nos(raw_seat_nos, seat_ids)

                display_label = primary_label
                if parking_status == "PARKED":
                    display_label = (
                        f"{primary_label} / {', '.join(seat_nos)} / 주차 완료"
                        if seat_nos
                        else f"{primary_label} / 주차 완료"
                    )
                    occupied_seat_ids.update(seat_ids)
                    occupied_seat_nos.update(seat_nos)
                elif parking_status == "WRONG_PARKING":
                    display_label = (
                        f"{primary_label} / {', '.join(seat_nos)} / 오주차"
                        if seat_nos
                        else f"{primary_label} / 오주차"
                    )
                    occupied_seat_ids.update(seat_ids)
                    occupied_seat_nos.update(seat_nos)
                elif parking_status == "PARKING_ERROR":
                    display_label = f"{primary_label} / 오류 처리됨"

                # wookLiveOverlayRenderer.js trackPalette()와 동일한 색상 계약
                if parking_status == "PARKED":
                    stroke_rgb = (34, 197, 94)
                    fill_rgba = (34, 197, 94, 36)
                    badge_bg = (21, 128, 61, 240)
                    badge_fg = (255, 255, 255)
                elif parking_status in {"WRONG_PARKING", "PARKING_ERROR"}:
                    stroke_rgb = (239, 68, 68)
                    fill_rgba = (239, 68, 68, 41)
                    badge_bg = (185, 28, 28, 240)
                    badge_fg = (255, 255, 255)
                elif has_matched_plate:
                    stroke_rgb = (59, 130, 246)
                    fill_rgba = (59, 130, 246, 36)
                    badge_bg = (29, 78, 216, 240)
                    badge_fg = (255, 255, 255)
                else:
                    stroke_rgb = (245, 158, 11)
                    fill_rgba = (245, 158, 11, 31)
                    badge_bg = (17, 24, 39, 224)
                    badge_fg = (254, 243, 199)

                render_tracks.append(
                    _RenderTrack(
                        bbox_norm=tr.bbox,
                        fill_rgba=fill_rgba,
                        stroke_rgb=stroke_rgb,
                        badge_text=display_label,
                        badge_bg_rgba=badge_bg,
                        badge_fg_rgb=badge_fg,
                    )
                )

        # wookLiveOverlayRenderer.js drawSeats()와 동일한 주차면 스타일
        render_seats: list[_RenderSeat] = []
        for seat in self._seats:
            occupied = (seat.seat_id is not None and seat.seat_id in occupied_seat_ids) or (
                bool(seat.seat_no) and seat.seat_no in occupied_seat_nos
            )
            render_seats.append(
                _RenderSeat(
                    seat_id=seat.seat_id,
                    seat_no=seat.seat_no,
                    polygon_norm=seat.polygon_norm,
                    fill_rgba=(34, 197, 94, 61) if occupied else (148, 163, 184, 36),
                    stroke_rgba=(74, 222, 128, 230) if occupied else (226, 232, 240, 166),
                    stroke_width=2.0 if occupied else 1.25,
                    dashed=False,
                    badge_text=seat.seat_no,
                    badge_bg_rgba=(21, 128, 61, 217) if occupied else (15, 23, 42, 173),
                    badge_fg_rgb=(248, 250, 252),
                )
            )

        return _OverlayScene(seats=tuple(render_seats), tracks=tuple(render_tracks))


# =====================================================================
# EXIT 타임라인 재생기 (WookExitVideoPlayer + wookExitStore.js)
# =====================================================================
@dataclass(frozen=True)
class _ExitMetrics:
    vehicle_detection: float | None = None
    initial_seat_overlap: float | None = None
    current_seat_overlap: float | None = None


@dataclass(frozen=True)
class _ExitFrameTrack:
    track_id: str | None
    analysis_vehicle_id: str | None
    vehicle_id: str | None
    record_id: str | None
    plate_number: str | None
    origin_seat_id: str | None
    origin_seat_no: str | None
    bbox: tuple[float, float, float, float]
    observed: bool
    metrics: _ExitMetrics | None


@dataclass(frozen=True)
class _ExitFrame:
    frame_index: int
    pts_ms: int
    tracks: tuple[_ExitFrameTrack, ...]
    order: int


def _extract_exit_metrics(raw: Any, fallback: _ExitMetrics | None = None) -> _ExitMetrics | None:
    src = raw if isinstance(raw, dict) else {}
    nested = src.get("confidence") if isinstance(src.get("confidence"), dict) else (
        src.get("metrics") if isinstance(src.get("metrics"), dict) else {}
    )
    raw_vd = _first_present(src, "vehicle_detection", "vehicleDetection", "detection_score", "detectionScore")
    if raw_vd is None:
        raw_vd = _first_present(nested, "vehicle_detection", "vehicleDetection", "detection_score", "detectionScore")
    vd = _norm_ratio(raw_vd)
    if vd is None and fallback is not None:
        vd = fallback.vehicle_detection

    raw_init_ov = _first_present(src, "initial_seat_overlap", "initialSeatOverlap")
    if raw_init_ov is None:
        raw_init_ov = _first_present(nested, "initial_seat_overlap", "initialSeatOverlap")
    init_ov = _norm_ratio(raw_init_ov)
    if init_ov is None and fallback is not None:
        init_ov = fallback.initial_seat_overlap

    raw_cur_ov = _first_present(src, "current_seat_overlap", "currentSeatOverlap")
    if raw_cur_ov is None:
        raw_cur_ov = _first_present(nested, "current_seat_overlap", "currentSeatOverlap")
    cur_ov = _norm_ratio(raw_cur_ov)
    if cur_ov is None and fallback is not None:
        cur_ov = fallback.current_seat_overlap

    if vd is None and init_ov is None and cur_ov is None:
        return None
    return _ExitMetrics(vehicle_detection=vd, initial_seat_overlap=init_ov, current_seat_overlap=cur_ov)


def _exit_lookup_key(
    *,
    analysis_vehicle_id: str | None,
    track_id: str | None,
    vehicle_id: str | None,
    origin_seat_id: str | None,
) -> str | None:
    if analysis_vehicle_id:
        return f"av:{analysis_vehicle_id}"
    if track_id:
        return f"tr:{track_id}"
    if vehicle_id:
        return f"vh:{vehicle_id}"
    if origin_seat_id:
        return f"seat:{origin_seat_id}"
    return None


class _ExitTimelinePlayer:
    """wookExitStore.createWookExitTimeline + renderWookExitOverlay 규칙 구현.

    Spring WookExitStorageService가 저장하는 timeline.json 구조(initial_snapshot이 ExitContext 형태인 경우)와
    React 초기 스냅샷 구조(initial_snapshot.vehicles / initial_validated.data.bindings)를 모두 수용한다.
    """

    _EVENT_TYPES = frozenset(
        {"seat_departed", "seat_state_saved", "seat_state_save_failed", "track_disappeared"}
    )

    def __init__(self, raw: dict[str, Any], *, max_frame_hold_ms: int = MAX_FRAME_HOLD_MS) -> None:
        self._max_frame_hold_ms = max(0, int(max_frame_hold_ms))
        self._seats: list[_LayoutSeat] = []
        self._seat_no_by_id: dict[str, str] = {}

        # 초기 차량/면 인덱스 및 시점 상태
        self._by_av: dict[str, dict[str, Any]] = {}
        self._by_track: dict[str, dict[str, Any]] = {}
        self._by_vehicle: dict[str, dict[str, Any]] = {}
        self._by_record: dict[str, dict[str, Any]] = {}
        self._by_seat: dict[str, dict[str, Any]] = {}

        self._vehicle_states: dict[str, dict[str, Any]] = {}
        self._seat_states: dict[str, dict[str, Any]] = {}

        self._init_from_snapshot_and_validated(raw)
        self._frames = self._parse_frames(raw.get("frames"))
        self._events = self._parse_events(raw.get("events"))

        if not self._seats and not self._frames and not self._events:
            raise AnalysisVideoExportError(
                status_code=400,
                code="INVALID_TIMELINE",
                message="exit 타임라인에 유효한 initial_snapshot·frames·events 데이터가 없습니다.",
            )

        self._frame_cursor = -1
        self._event_cursor = -1

    def _register_initial_vehicle(self, raw_v: dict[str, Any]) -> None:
        av = _norm_id(raw_v.get("analysis_vehicle_id") or raw_v.get("analysisVehicleId"))
        tr = _norm_id(
            raw_v.get("track_id")
            or raw_v.get("trackId")
            or raw_v.get("initial_track_id")
            or raw_v.get("initialTrackId")
        )
        vh = _norm_id(raw_v.get("vehicle_id") or raw_v.get("vehicleId"))
        rec = _norm_id(
            raw_v.get("parking_record_id")
            or raw_v.get("parkingRecordId")
            or raw_v.get("record_id")
            or raw_v.get("recordId")
        )
        seat_id = _norm_id(
            raw_v.get("original_seat_id")
            or raw_v.get("originalSeatId")
            or raw_v.get("origin_seat_id")
            or raw_v.get("originSeatId")
            or raw_v.get("seat_id")
            or raw_v.get("seatId")
        )
        seat_no = (
            _norm_id(
                raw_v.get("original_seat_no")
                or raw_v.get("originalSeatNo")
                or raw_v.get("origin_seat_no")
                or raw_v.get("originSeatNo")
                or raw_v.get("seat_no")
                or raw_v.get("seatNo")
            )
            or (self._seat_no_by_id.get(seat_id) if seat_id else None)
        )
        plate = _norm_id(raw_v.get("plate_number") or raw_v.get("plateNumber") or raw_v.get("plate"))

        # 기존에 같은 seat_id 또는 record_id로 등록된 초기 항목이 있으면 보강(merge)한다.
        existing = (
            (self._by_av.get(av) if av else None)
            or (self._by_record.get(rec) if rec else None)
            or (self._by_seat.get(seat_id) if seat_id else None)
            or (self._by_vehicle.get(vh) if vh else None)
            or (self._by_track.get(tr) if tr else None)
        )
        metrics = _extract_exit_metrics(raw_v, existing.get("metrics") if existing else None)

        if existing is not None:
            old_key = existing["key"]
            new_key = (
                _exit_lookup_key(
                    analysis_vehicle_id=av or existing.get("analysis_vehicle_id"),
                    track_id=tr or existing.get("track_id"),
                    vehicle_id=vh or existing.get("vehicle_id"),
                    origin_seat_id=seat_id or existing.get("origin_seat_id"),
                )
                or old_key
            )
            existing["key"] = new_key
            existing["analysis_vehicle_id"] = av or existing.get("analysis_vehicle_id")
            existing["track_id"] = tr or existing.get("track_id")
            existing["vehicle_id"] = vh or existing.get("vehicle_id")
            existing["record_id"] = rec or existing.get("record_id")
            existing["plate_number"] = plate or existing.get("plate_number")
            existing["origin_seat_id"] = seat_id or existing.get("origin_seat_id")
            existing["origin_seat_no"] = seat_no or existing.get("origin_seat_no")
            existing["metrics"] = metrics
            info = existing
            if old_key != new_key and old_key in self._vehicle_states:
                self._vehicle_states[new_key] = self._vehicle_states.pop(old_key)
        else:
            key = _exit_lookup_key(
                analysis_vehicle_id=av,
                track_id=tr,
                vehicle_id=vh,
                origin_seat_id=seat_id,
            )
            if not key:
                return
            info = {
                "key": key,
                "analysis_vehicle_id": av,
                "track_id": tr,
                "vehicle_id": vh,
                "record_id": rec,
                "plate_number": plate,
                "origin_seat_id": seat_id,
                "origin_seat_no": seat_no,
                "metrics": metrics,
            }

        if info["analysis_vehicle_id"]:
            self._by_av[info["analysis_vehicle_id"]] = info
        if info["track_id"]:
            self._by_track[info["track_id"]] = info
        if info["vehicle_id"]:
            self._by_vehicle[info["vehicle_id"]] = info
        if info["record_id"]:
            self._by_record[info["record_id"]] = info
        if info["origin_seat_id"]:
            self._by_seat[info["origin_seat_id"]] = info

        self._vehicle_states[info["key"]] = {
            "status": "PARKED",
            "plate_number": info["plate_number"],
            "origin_seat_id": info["origin_seat_id"],
            "origin_seat_no": info["origin_seat_no"],
            "disappeared": False,
            "metrics": info["metrics"],
        }

        if info["origin_seat_id"]:
            sid = info["origin_seat_id"]
            if sid not in self._seat_states:
                self._seat_states[sid] = {
                    "seat_id": sid,
                    "seat_no": info["origin_seat_no"] or sid,
                    "active": True,
                    "db_status_at_time": "OCCUPIED",
                    "departure_pending": False,
                    "save_failed": False,
                    "plate_number": info["plate_number"],
                }
            else:
                st = self._seat_states[sid]
                st["db_status_at_time"] = "OCCUPIED"
                if not st.get("plate_number") and info["plate_number"]:
                    st["plate_number"] = info["plate_number"]

    def _init_from_snapshot_and_validated(self, raw: dict[str, Any]) -> None:
        snap = raw.get("initial_snapshot")
        if not isinstance(snap, dict):
            snap = raw.get("initialSnapshot") if isinstance(raw.get("initialSnapshot"), dict) else {}

        # 1) layout / initial_snapshot.seats에서 주차면 polygon·초기 점유 상태 로드
        raw_layout = raw.get("layout") if isinstance(raw.get("layout"), dict) else (
            snap.get("layout") if isinstance(snap.get("layout"), dict) else {}
        )
        raw_seats: list[Any] = []
        for candidate in (
            snap.get("seats"),
            snap.get("zone_seats"),
            snap.get("zoneSeats"),
            raw_layout.get("seats"),
        ):
            if isinstance(candidate, list) and candidate:
                raw_seats = candidate
                break

        # initial_validated 이벤트에 seats/bindings가 있으면 보강 소스로 활용
        validated_bindings: list[dict[str, Any]] = []
        raw_events = raw.get("events")
        if isinstance(raw_events, list):
            for ev in raw_events:
                if not isinstance(ev, dict) or _norm_id(ev.get("type")) != "initial_validated":
                    continue
                ev_data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
                if not raw_seats and isinstance(ev_data.get("seats"), list):
                    raw_seats = ev_data["seats"]
                if isinstance(ev_data.get("bindings"), list):
                    validated_bindings.extend(b for b in ev_data["bindings"] if isinstance(b, dict))

        seen_seat_ids: set[str] = set()
        for item in raw_seats:
            if not isinstance(item, dict):
                continue
            sid = _norm_id(item.get("seat_id") if "seat_id" in item else item.get("seatId"))
            sno = _norm_id(item.get("seat_no") if "seat_no" in item else item.get("seatNo")) or sid or ""
            if sid and sno:
                self._seat_no_by_id[sid] = sno
            poly = _norm_polygon(item.get("polygon"))
            if poly is not None:
                self._seats.append(_LayoutSeat(seat_id=sid, seat_no=sno, polygon_norm=poly))

            if sid and sid not in seen_seat_ids:
                seen_seat_ids.add(sid)
                occ = _norm_seat_occupancy(
                    item.get("occupancy_status")
                    or item.get("occupancyStatus")
                    or item.get("seat_status")
                    or item.get("seatStatus")
                    or item.get("status")
                    or item.get("occupied")
                )
                plate = _norm_id(item.get("plate_number") or item.get("plateNumber") or item.get("plate"))
                if occ is None:
                    occ = "OCCUPIED" if (plate or item.get("vehicle_id") or item.get("vehicleId")) else "EMPTY"
                self._seat_states[sid] = {
                    "seat_id": sid,
                    "seat_no": sno,
                    "active": _norm_seat_active(item),
                    "db_status_at_time": occ,
                    "departure_pending": False,
                    "save_failed": False,
                    "plate_number": plate,
                }
                # Spring ExitContext 형식: 점유 면 항목 자체에 parking_record_id/vehicle_id/plate 포함
                if occ == "OCCUPIED" and (
                    plate
                    or item.get("parking_record_id")
                    or item.get("record_id")
                    or item.get("vehicle_id")
                ):
                    self._register_initial_vehicle(item)

        # 2) initial_snapshot.vehicles / initial_vehicles / bindings 등록
        for key in ("vehicles", "initial_vehicles", "initialVehicles", "parked_vehicles", "parkedVehicles", "mappings", "bindings"):
            arr = snap.get(key)
            if isinstance(arr, list):
                for item in arr:
                    if isinstance(item, dict):
                        self._register_initial_vehicle(item)

        # 3) initial_validated.data.bindings로 analysis_vehicle_id / track_id / initial_seat_overlap 보강
        for binding in validated_bindings:
            self._register_initial_vehicle(binding)

    @staticmethod
    def _parse_frames(raw_frames: Any) -> list[_ExitFrame]:
        if not isinstance(raw_frames, list):
            return []
        frames: list[_ExitFrame] = []
        for idx, item in enumerate(raw_frames):
            if not isinstance(item, dict):
                continue
            payload = item.get("data") if isinstance(item.get("data"), dict) else item
            pts_ms = _norm_time_ms(
                payload.get("pts_ms")
                if "pts_ms" in payload
                else (
                    payload.get("ptsMs")
                    if "ptsMs" in payload
                    else (item.get("video_time_ms") if "video_time_ms" in item else item.get("videoTimeMs"))
                )
            )
            if pts_ms is None:
                continue
            raw_tracks = payload.get("tracks")
            tracks: list[_ExitFrameTrack] = []
            if isinstance(raw_tracks, list):
                for t in raw_tracks:
                    if not isinstance(t, dict):
                        continue
                    bbox = _norm_bbox(t.get("bbox"))
                    if bbox is None:
                        continue
                    tracks.append(
                        _ExitFrameTrack(
                            track_id=_norm_id(t.get("track_id") if "track_id" in t else t.get("trackId")),
                            analysis_vehicle_id=_norm_id(
                                t.get("analysis_vehicle_id")
                                if "analysis_vehicle_id" in t
                                else t.get("analysisVehicleId")
                            ),
                            vehicle_id=_norm_id(t.get("vehicle_id") if "vehicle_id" in t else t.get("vehicleId")),
                            record_id=_norm_id(
                                t.get("parking_record_id")
                                or t.get("parkingRecordId")
                                or t.get("record_id")
                                or t.get("recordId")
                            ),
                            plate_number=_norm_id(
                                t.get("plate_number") or t.get("plateNumber") or t.get("plate")
                            ),
                            origin_seat_id=_norm_id(
                                t.get("original_seat_id")
                                or t.get("originalSeatId")
                                or t.get("origin_seat_id")
                                or t.get("originSeatId")
                                or t.get("seat_id")
                                or t.get("seatId")
                            ),
                            origin_seat_no=_norm_id(
                                t.get("original_seat_no")
                                or t.get("originalSeatNo")
                                or t.get("origin_seat_no")
                                or t.get("originSeatNo")
                                or t.get("seat_no")
                                or t.get("seatNo")
                            ),
                            bbox=bbox,
                            observed=t.get("observed") is not False,
                            metrics=_extract_exit_metrics(t),
                        )
                    )
            fidx = _norm_non_negative_int(_first_present(payload, "frame_index", "frameIndex"))
            frames.append(
                _ExitFrame(
                    frame_index=fidx if fidx is not None else idx,
                    pts_ms=pts_ms,
                    tracks=tuple(tracks),
                    order=idx,
                )
            )
        frames.sort(key=lambda f: (f.pts_ms, f.frame_index, f.order))
        return frames

    @classmethod
    def _parse_events(cls, raw_events: Any) -> list[_TimelineEvent]:
        if not isinstance(raw_events, list):
            return []
        events: list[_TimelineEvent] = []
        for idx, item in enumerate(raw_events):
            if not isinstance(item, dict):
                continue
            ev_type = _norm_id(item.get("type"))
            if not ev_type or ev_type not in cls._EVENT_TYPES:
                continue
            data = item.get("data") if isinstance(item.get("data"), dict) else {}
            vtime = _norm_time_ms(
                item.get("video_time_ms")
                if "video_time_ms" in item
                else (
                    item.get("videoTimeMs")
                    if "videoTimeMs" in item
                    else (
                        data.get("detected_video_time_ms")
                        if "detected_video_time_ms" in data
                        else (
                            data.get("departed_video_time_ms")
                            if "departed_video_time_ms" in data
                            else (data.get("video_time_ms") if "video_time_ms" in data else data.get("pts_ms"))
                        )
                    )
                )
            )
            if vtime is None:
                vtime = 0
            seq_val = item.get("event_seq") if "event_seq" in item else item.get("eventSeq")
            ev_seq = seq_val if isinstance(seq_val, int) and not isinstance(seq_val, bool) else (idx + 1)
            events.append(_TimelineEvent(event_seq=ev_seq, event_type=ev_type, video_time_ms=vtime, data=data, order=idx))
        events.sort(key=lambda e: (e.video_time_ms, e.event_seq, e.order))
        return events

    def _resolve_initial_vehicle(
        self,
        *,
        analysis_vehicle_id: str | None,
        track_id: str | None,
        vehicle_id: str | None,
        record_id: str | None,
        origin_seat_id: str | None,
    ) -> dict[str, Any] | None:
        if analysis_vehicle_id and analysis_vehicle_id in self._by_av:
            return self._by_av[analysis_vehicle_id]
        if record_id and record_id in self._by_record:
            return self._by_record[record_id]
        if track_id and track_id in self._by_track:
            return self._by_track[track_id]
        if vehicle_id and vehicle_id in self._by_vehicle:
            return self._by_vehicle[vehicle_id]
        if origin_seat_id and origin_seat_id in self._by_seat:
            return self._by_seat[origin_seat_id]
        return None

    def _apply_event(self, event: _TimelineEvent) -> None:
        data = event.data
        av = _norm_id(data.get("analysis_vehicle_id") or data.get("analysisVehicleId"))
        tr = _norm_id(data.get("track_id") or data.get("trackId"))
        vh = _norm_id(data.get("vehicle_id") or data.get("vehicleId"))
        rec = _norm_id(
            data.get("parking_record_id")
            or data.get("parkingRecordId")
            or data.get("record_id")
            or data.get("recordId")
        )
        raw_seat_id = _norm_id(
            data.get("original_seat_id")
            or data.get("originalSeatId")
            or data.get("origin_seat_id")
            or data.get("originSeatId")
            or data.get("seat_id")
            or data.get("seatId")
        )
        initial = self._resolve_initial_vehicle(
            analysis_vehicle_id=av,
            track_id=tr,
            vehicle_id=vh,
            record_id=rec,
            origin_seat_id=raw_seat_id,
        )
        key = (
            initial["key"]
            if initial is not None
            else _exit_lookup_key(
                analysis_vehicle_id=av,
                track_id=tr,
                vehicle_id=vh,
                origin_seat_id=raw_seat_id,
            )
        )
        seat_id = raw_seat_id or (initial.get("origin_seat_id") if initial else None)
        seat_no = (
            _norm_id(
                data.get("original_seat_no")
                or data.get("originalSeatNo")
                or data.get("origin_seat_no")
                or data.get("originSeatNo")
                or data.get("seat_no")
                or data.get("seatNo")
            )
            or (initial.get("origin_seat_no") if initial else None)
            or (self._seat_no_by_id.get(seat_id) if seat_id else None)
        )
        plate = _norm_id(data.get("plate_number") or data.get("plateNumber") or data.get("plate")) or (
            initial.get("plate_number") if initial else None
        )

        if key:
            prev = self._vehicle_states.get(key) or {
                "status": "PARKED",
                "plate_number": plate,
                "origin_seat_id": seat_id,
                "origin_seat_no": seat_no,
                "disappeared": False,
                "metrics": initial.get("metrics") if initial else None,
            }
            nxt = dict(prev)
            nxt["plate_number"] = plate or prev.get("plate_number")
            nxt["origin_seat_id"] = seat_id or prev.get("origin_seat_id")
            nxt["origin_seat_no"] = seat_no or prev.get("origin_seat_no")
            nxt["metrics"] = _extract_exit_metrics(data, prev.get("metrics")) or prev.get("metrics")

            if event.event_type == "seat_departed":
                if nxt["status"] != "EXITING":
                    nxt["status"] = "DEPARTED_SAVING"
            elif event.event_type == "seat_state_saved":
                nxt["status"] = "EXITING"
            elif event.event_type == "seat_state_save_failed":
                nxt["status"] = "SAVE_FAILED"
            elif event.event_type == "track_disappeared":
                nxt["disappeared"] = True
            self._vehicle_states[key] = nxt

        if seat_id:
            prev_seat = self._seat_states.get(seat_id) or {
                "seat_id": seat_id,
                "seat_no": seat_no or seat_id,
                "active": True,
                "db_status_at_time": "OCCUPIED",
                "departure_pending": False,
                "save_failed": False,
                "plate_number": plate,
            }
            nxt_seat = dict(prev_seat)
            if event.event_type == "seat_departed":
                if nxt_seat.get("db_status_at_time") != "EMPTY":
                    nxt_seat["departure_pending"] = True
                    nxt_seat["save_failed"] = False
            elif event.event_type == "seat_state_saved":
                nxt_seat["db_status_at_time"] = "EMPTY"
                nxt_seat["departure_pending"] = False
                nxt_seat["save_failed"] = False
            elif event.event_type == "seat_state_save_failed":
                nxt_seat["departure_pending"] = False
                nxt_seat["save_failed"] = True
            self._seat_states[seat_id] = nxt_seat

    def scene_at(self, pts_ms: int) -> _OverlayScene:
        # 1) 현재 pts_ms 이하의 확정 이벤트만 순차 적용 (미래 이탈/저장 상태 미노출)
        while self._event_cursor + 1 < len(self._events) and self._events[self._event_cursor + 1].video_time_ms <= pts_ms:
            self._event_cursor += 1
            self._apply_event(self._events[self._event_cursor])

        # 2) 현재 pts_ms 이하의 마지막 분석 프레임 선택 + MAX_FRAME_HOLD_MS 상한 적용
        while self._frame_cursor + 1 < len(self._frames) and self._frames[self._frame_cursor + 1].pts_ms <= pts_ms:
            self._frame_cursor += 1

        candidate_frame = self._frames[self._frame_cursor] if self._frame_cursor >= 0 else None
        frame_fresh = (
            candidate_frame is not None
            and pts_ms >= candidate_frame.pts_ms
            and (pts_ms - candidate_frame.pts_ms) <= self._max_frame_hold_ms
        )

        render_tracks: list[_RenderTrack] = []
        if frame_fresh and candidate_frame is not None:
            for tr in candidate_frame.tracks:
                if not tr.observed:
                    continue
                initial = self._resolve_initial_vehicle(
                    analysis_vehicle_id=tr.analysis_vehicle_id,
                    track_id=tr.track_id,
                    vehicle_id=tr.vehicle_id,
                    record_id=tr.record_id,
                    origin_seat_id=tr.origin_seat_id,
                )
                key = (
                    initial["key"]
                    if initial is not None
                    else _exit_lookup_key(
                        analysis_vehicle_id=tr.analysis_vehicle_id,
                        track_id=tr.track_id,
                        vehicle_id=tr.vehicle_id,
                        origin_seat_id=tr.origin_seat_id,
                    )
                )
                v_state = self._vehicle_states.get(key) if key else None

                plate = (
                    (v_state.get("plate_number") if v_state else None)
                    or tr.plate_number
                    or (initial.get("plate_number") if initial else None)
                )
                origin_seat_id = (
                    (v_state.get("origin_seat_id") if v_state else None)
                    or tr.origin_seat_id
                    or (initial.get("origin_seat_id") if initial else None)
                )
                origin_seat_no = (
                    (v_state.get("origin_seat_no") if v_state else None)
                    or tr.origin_seat_no
                    or (initial.get("origin_seat_no") if initial else None)
                    or (self._seat_no_by_id.get(origin_seat_id) if origin_seat_id else None)
                )

                visual_status = (v_state.get("status") if v_state else None) or "PARKED"
                if visual_status == "EXITING":
                    status_label = "출차 중"
                elif visual_status == "DEPARTED_SAVING":
                    status_label = "이탈 감지 · 저장 중"
                elif visual_status == "SAVE_FAILED":
                    status_label = "저장 실패"
                else:
                    status_label = "주차됨"

                resolved_tid = tr.track_id or (initial.get("track_id") if initial else None)
                track_tag = f"추적 #{resolved_tid}" if resolved_tid else None
                if plate and track_tag:
                    primary_label = f"{track_tag} · {plate}"
                else:
                    primary_label = (
                        plate
                        or track_tag
                        or (f"분석 {tr.analysis_vehicle_id}" if tr.analysis_vehicle_id else "차량")
                    )
                display_label = (
                    f"{primary_label} · {origin_seat_no} · {status_label}"
                    if origin_seat_no
                    else f"{primary_label} · {status_label}"
                )

                # 신뢰도·겹침률 보조 라벨 (renderWookExitOverlay 규칙)
                fallback_metrics = (v_state.get("metrics") if v_state else None) or (
                    initial.get("metrics") if initial else None
                )
                vd = tr.metrics.vehicle_detection if (tr.metrics and tr.metrics.vehicle_detection is not None) else (
                    fallback_metrics.vehicle_detection if fallback_metrics else None
                )
                cur_ov = (
                    tr.metrics.current_seat_overlap
                    if (tr.metrics and tr.metrics.current_seat_overlap is not None)
                    else (fallback_metrics.current_seat_overlap if fallback_metrics else None)
                )
                sub_parts: list[str] = []
                if vd is not None:
                    sub_parts.append(f"탐지 {_format_percent_1dp(vd)}")
                if cur_ov is not None:
                    sub_parts.append(f"겹침 {_format_percent_1dp(cur_ov)}")
                sub_label = " · ".join(sub_parts) if sub_parts else None

                # wookExitStore.js exitTrackPalette()와 동일한 색상 계약
                if visual_status == "EXITING":
                    stroke_rgb = (22, 163, 74)
                    fill_rgba = (22, 163, 74, 41)
                    badge_bg = (21, 128, 61, 240)
                elif visual_status == "DEPARTED_SAVING":
                    stroke_rgb = (245, 158, 11)
                    fill_rgba = (245, 158, 11, 41)
                    badge_bg = (180, 83, 9, 240)
                elif visual_status == "SAVE_FAILED":
                    stroke_rgb = (239, 68, 68)
                    fill_rgba = (239, 68, 68, 46)
                    badge_bg = (185, 28, 28, 240)
                else:
                    stroke_rgb = (59, 130, 246)
                    fill_rgba = (59, 130, 246, 36)
                    badge_bg = (29, 78, 216, 240)

                render_tracks.append(
                    _RenderTrack(
                        bbox_norm=tr.bbox,
                        fill_rgba=fill_rgba,
                        stroke_rgb=stroke_rgb,
                        badge_text=display_label,
                        badge_bg_rgba=badge_bg,
                        badge_fg_rgb=(255, 255, 255),
                        sub_badge_text=sub_label,
                    )
                )

        # wookExitStore.js drawExitSeats()와 동일한 주차면 스타일
        render_seats: list[_RenderSeat] = []
        for seat in self._seats:
            info = self._seat_states.get(seat.seat_id) if seat.seat_id else None
            is_disabled = bool(info and info.get("active") is False)
            is_empty = bool(info and info.get("db_status_at_time") == "EMPTY")
            is_pending = bool(info and info.get("departure_pending"))
            is_failed = bool(info and info.get("save_failed"))

            if is_disabled:
                fill_rgba = (100, 116, 139, 56)
                stroke_rgba = (148, 163, 184, 230)
                stroke_w = 1.5
                badge_bg = (51, 65, 85, 224)
                tag = f"{seat.seat_no} · 사용금지" if seat.seat_no else ""
            elif is_empty:
                fill_rgba = (34, 197, 94, 56)
                stroke_rgba = (74, 222, 128, 235)
                stroke_w = 2.0
                badge_bg = (21, 128, 61, 224)
                tag = f"{seat.seat_no} · 빈자리" if seat.seat_no else ""
            elif is_failed:
                fill_rgba = (239, 68, 68, 56)
                stroke_rgba = (248, 113, 113, 242)
                stroke_w = 2.0
                badge_bg = (185, 28, 28, 224)
                tag = seat.seat_no
            elif is_pending:
                fill_rgba = (245, 158, 11, 56)
                stroke_rgba = (251, 191, 36, 242)
                stroke_w = 2.0
                badge_bg = (180, 83, 9, 224)
                tag = seat.seat_no
            else:
                fill_rgba = (59, 130, 246, 41)
                stroke_rgba = (147, 197, 253, 217)
                stroke_w = 1.5
                badge_bg = (15, 23, 42, 194)
                tag = seat.seat_no

            render_seats.append(
                _RenderSeat(
                    seat_id=seat.seat_id,
                    seat_no=seat.seat_no,
                    polygon_norm=seat.polygon_norm,
                    fill_rgba=fill_rgba,
                    stroke_rgba=stroke_rgba,
                    stroke_width=stroke_w,
                    dashed=is_disabled or is_pending,
                    badge_text=tag,
                    badge_bg_rgba=badge_bg,
                    badge_fg_rgb=(248, 250, 252),
                )
            )

        return _OverlayScene(seats=tuple(render_seats), tracks=tuple(render_tracks))


# =====================================================================
# 프레임 직접 합성기 (OpenCV 반투명 도형 + 검증된 한글 폰트 Pillow 배지)
# =====================================================================
def _draw_dashed_polygon(
    canvas: np.ndarray,
    pts: np.ndarray,
    color_bgr: tuple[int, int, int],
    thickness: int,
    dash_px: float,
    gap_px: float,
) -> None:
    count = len(pts)
    if count < 2:
        return
    stride = max(2.0, dash_px + gap_px)
    for i in range(count):
        p1 = pts[i]
        p2 = pts[(i + 1) % count]
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        seg_len = hypot(dx, dy)
        if seg_len <= 1e-3:
            continue
        ux, uy = dx / seg_len, dy / seg_len
        pos = 0.0
        while pos < seg_len:
            end_pos = min(seg_len, pos + dash_px)
            sx = int(round(p1[0] + ux * pos))
            sy = int(round(p1[1] + uy * pos))
            ex = int(round(p1[0] + ux * end_pos))
            ey = int(round(p1[1] + uy * end_pos))
            cv2.line(canvas, (sx, sy), (ex, ey), color_bgr, thickness, lineType=cv2.LINE_AA)
            pos += stride


class _AnalysisOverlayCompositor:
    """단일 원본 BGR 프레임에 주차면·차량 박스·번호판·상태 라벨을 직접 합성한다."""

    def __init__(self, *, font_path: str) -> None:
        self._font_path = font_path

    def composite(self, bgr: np.ndarray, scene: _OverlayScene) -> np.ndarray:
        canvas = bgr.copy()
        height, width = canvas.shape[:2]
        if width <= 0 or height <= 0:
            return canvas

        scale = max(0.75, min(2.0, max(width, height) / 960.0))
        seat_font_size = max(11, int(round(11.5 * scale)))
        track_font_size = max(12, int(round(13.5 * scale)))
        sub_font_size = max(10, int(round(11.0 * scale)))
        box_thick = max(2, int(round(2.5 * scale)))
        pad_x = max(5, int(round(8 * scale)))
        pad_y = max(3, int(round(4 * scale)))
        seat_pad_x = max(4, int(round(5 * scale)))
        seat_pad_y = max(2, int(round(3 * scale)))
        dash_px = 5.0 * scale
        gap_px = 4.0 * scale

        # 1) 주차면 다각형 반투명 채우기 + 테두리 + 중앙 면 번호 배지
        for seat in scene.seats:
            pts_f = np.array(
                [[pt[0] * width, pt[1] * height] for pt in seat.polygon_norm],
                dtype=np.float32,
            )
            pts_i = np.rint(pts_f).astype(np.int32)
            if len(pts_i) < 3:
                continue

            fill_alpha = seat.fill_rgba[3] / 255.0
            if fill_alpha > 0.0:
                fill_bgr = (seat.fill_rgba[2], seat.fill_rgba[1], seat.fill_rgba[0])
                x1 = max(0, int(pts_i[:, 0].min()))
                y1 = max(0, int(pts_i[:, 1].min()))
                x2 = min(width, int(pts_i[:, 0].max()) + 1)
                y2 = min(height, int(pts_i[:, 1].max()) + 1)
                if x2 > x1 and y2 > y1:
                    roi = canvas[y1:y2, x1:x2]
                    overlay_roi = roi.copy()
                    local_pts = pts_i - np.array([[x1, y1]], dtype=np.int32)
                    cv2.fillPoly(overlay_roi, [local_pts], fill_bgr, lineType=cv2.LINE_AA)
                    cv2.addWeighted(overlay_roi, fill_alpha, roi, 1.0 - fill_alpha, 0.0, dst=roi)

            stroke_bgr = (seat.stroke_rgba[2], seat.stroke_rgba[1], seat.stroke_rgba[0])
            stroke_thick = max(1, int(round(seat.stroke_width * scale)))
            if seat.dashed:
                _draw_dashed_polygon(canvas, pts_f, stroke_bgr, stroke_thick, dash_px, gap_px)
            else:
                cv2.polylines(canvas, [pts_i], True, stroke_bgr, stroke_thick, lineType=cv2.LINE_AA)

            if seat.badge_text:
                cx = float(pts_f[:, 0].mean())
                cy = float(pts_f[:, 1].mean())
                pill_bgr, pill_alpha = _render_rounded_pill(
                    seat.badge_text,
                    self._font_path,
                    seat_font_size,
                    seat.badge_bg_rgba,
                    seat.badge_fg_rgb,
                    seat_pad_x,
                    seat_pad_y,
                    max(3, int(round(4 * scale))),
                    max(40, width - 4),
                )
                px = int(round(cx - pill_bgr.shape[1] / 2.0))
                py = int(round(cy - pill_bgr.shape[0] / 2.0))
                _stamp_rgba_patch(canvas, pill_bgr, pill_alpha, px, py)

        # 2) 차량 박스 반투명 채우기 + 테두리 + 상단 라벨 배지 (+ 출차 시 하단 지표 배지)
        for tr in scene.tracks:
            bx1 = max(0, min(width - 1, int(round(tr.bbox_norm[0] * width))))
            by1 = max(0, min(height - 1, int(round(tr.bbox_norm[1] * height))))
            bx2 = max(bx1 + 1, min(width - 1, int(round(tr.bbox_norm[2] * width))))
            by2 = max(by1 + 1, min(height - 1, int(round(tr.bbox_norm[3] * height))))

            fill_alpha = tr.fill_rgba[3] / 255.0
            if fill_alpha > 0.0 and bx2 > bx1 and by2 > by1:
                fill_bgr = (tr.fill_rgba[2], tr.fill_rgba[1], tr.fill_rgba[0])
                roi = canvas[by1:by2, bx1:bx2]
                color_layer = np.empty_like(roi)
                color_layer[:] = fill_bgr
                cv2.addWeighted(color_layer, fill_alpha, roi, 1.0 - fill_alpha, 0.0, dst=roi)

            stroke_bgr = (tr.stroke_rgb[2], tr.stroke_rgb[1], tr.stroke_rgb[0])
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), stroke_bgr, box_thick, lineType=cv2.LINE_AA)

            tag_x = bx1
            if tr.badge_text:
                pill_bgr, pill_alpha = _render_rounded_pill(
                    tr.badge_text,
                    self._font_path,
                    track_font_size,
                    tr.badge_bg_rgba,
                    tr.badge_fg_rgb,
                    pad_x,
                    pad_y,
                    max(4, int(round(5 * scale))),
                    max(48, width - 4),
                )
                ph, pw = pill_bgr.shape[:2]
                tag_x = max(2, min(width - pw - 2, bx1)) if pw + 4 < width else 0
                tag_y = by1 - ph - max(3, int(round(4 * scale)))
                if tag_y < 2:
                    tag_y = min(max(2, height - ph - 2), by1 + max(3, int(round(4 * scale))))
                _stamp_rgba_patch(canvas, pill_bgr, pill_alpha, tag_x, tag_y)

            if tr.sub_badge_text:
                sub_bgr, sub_alpha = _render_rounded_pill(
                    tr.sub_badge_text,
                    self._font_path,
                    sub_font_size,
                    (15, 23, 42, 209),
                    (226, 232, 240),
                    max(4, int(round(5 * scale))),
                    max(2, int(round(2.5 * scale))),
                    max(3, int(round(4 * scale))),
                    max(48, width - 4),
                )
                sh, sw = sub_bgr.shape[:2]
                sub_x = max(2, min(width - sw - 2, tag_x)) if sw + 4 < width else 0
                sub_y = min(max(2, height - sh - 2), by2 + max(2, int(round(3 * scale))))
                _stamp_rgba_patch(canvas, sub_bgr, sub_alpha, sub_x, sub_y)

        return canvas


# =====================================================================
# 순차 스트리밍 디코딩 → 타임라인 합성 → H.264/faststart MP4 인코딩 파이프라인
# =====================================================================
def _stage_video_into_dir(
    video_stream: BinaryIO,
    filename: str | None,
    work_dir: Path,
    *,
    max_video_bytes: int,
    checkpoint: Callable[[], None] | None = None,
) -> Path:
    suffix = Path(filename or "").suffix
    if len(suffix) > 10 or not (suffix.isascii() and suffix.startswith(".") and suffix[1:].isalnum()):
        suffix = ".mp4"
    target = work_dir / ("input" + suffix)
    total_bytes = 0
    try:
        with target.open("wb") as out:
            while True:
                if checkpoint is not None:
                    checkpoint()
                chunk = video_stream.read(shutil.COPY_BUFSIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_video_bytes:
                    raise AnalysisVideoExportError(
                        status_code=413,
                        code="VIDEO_TOO_LARGE",
                        message=f"업로드 영상 크기가 허용 한도({max_video_bytes} bytes)를 초과했습니다.",
                    )
                out.write(chunk)
    except (AnalysisVideoExportError, AnalysisVideoExportDisconnected):
        raise
    except (OSError, ValueError) as exc:
        raise AnalysisVideoExportError(
            status_code=400,
            code="INVALID_VIDEO",
            message="업로드된 원본 영상 파일을 읽는 중 오류가 발생했습니다.",
        ) from exc

    if checkpoint is not None:
        checkpoint()
    if total_bytes == 0:
        raise AnalysisVideoExportError(
            status_code=400,
            code="INVALID_VIDEO",
            message="업로드된 원본 영상 파일이 비어 있습니다.",
        )
    return target


def _translate_video_io_error(exc: WookLiveParkingError) -> AnalysisVideoExportError:
    if exc.code in {"ENCODER_UNAVAILABLE", "DECODER_UNAVAILABLE"}:
        return AnalysisVideoExportError(status_code=503, code=exc.code, message=exc.message)
    if exc.code in {"INVALID_VIDEO", "INVALID_VIDEO_TIMESTAMPS", "UPLOAD_ERROR"}:
        return AnalysisVideoExportError(status_code=400, code=exc.code, message=exc.message)
    return AnalysisVideoExportError(status_code=500, code=exc.code or "ENCODING_FAILED", message=exc.message)


def render_analysis_video_to_path(
    *,
    video_stream: BinaryIO,
    video_filename: str | None,
    timeline_stream: BinaryIO,
    analysis_type: str | None,
    work_dir: Path,
    checkpoint: Callable[[], None] | None = None,
    config: AnalysisVideoExportConfig | None = None,
    font_path: str | None = None,
) -> tuple[Path, VerifiedMp4Info]:
    """확정된 타임라인을 원본 영상에 순차 합성해 브라우저 재생 가능한 H.264/faststart MP4를 생성한다.

    - 모델 추론이나 재분석을 수행하지 않는다.
    - 전체 프레임을 메모리에 올리지 않고 1프레임씩 디코딩·합성·인코딩한다.
    - 인코딩 완료 및 MP4 무결성(H.264, yuv420p, faststart) 검증 후에만 결과 경로를 반환한다.
    """
    cfg = config if config is not None else AnalysisVideoExportConfig.from_env()
    if checkpoint is not None:
        checkpoint()

    resolved_type = parse_analysis_type(analysis_type)
    verified_font_path = resolve_required_korean_font_path(explicit_path=font_path)

    try:
        check_h264_encoder_available()
    except WookLiveParkingError as exc:
        raise _translate_video_io_error(exc) from exc

    timeline_raw = parse_timeline_json_stream(timeline_stream, config=cfg, checkpoint=checkpoint)
    player: _EntryTimelinePlayer | _ExitTimelinePlayer
    if resolved_type == "entry":
        player = _EntryTimelinePlayer(timeline_raw, max_frame_hold_ms=cfg.max_frame_hold_ms)
    else:
        player = _ExitTimelinePlayer(timeline_raw, max_frame_hold_ms=cfg.max_frame_hold_ms)

    input_path = _stage_video_into_dir(
        video_stream,
        video_filename,
        work_dir,
        max_video_bytes=cfg.max_video_bytes,
        checkpoint=checkpoint,
    )
    output_path = work_dir / "rendered.mp4"
    compositor = _AnalysisOverlayCompositor(font_path=verified_font_path)

    writer: H264Mp4Writer | None = None
    last_frame_duration_ms: int | None = None
    expected_w: int | None = None
    expected_h: int | None = None

    try:
        with open_input_video(input_path) as reader:
            for frame in reader.iter_frames(checkpoint=checkpoint):
                if checkpoint is not None:
                    checkpoint()
                bgr = frame.to_bgr()
                frame_h, frame_w = int(bgr.shape[0]), int(bgr.shape[1])
                if frame_w <= 0 or frame_h <= 0:
                    raise AnalysisVideoExportError(
                        status_code=400,
                        code="INVALID_VIDEO",
                        message="영상 프레임 해상도가 유효하지 않습니다.",
                    )

                if writer is None:
                    expected_w, expected_h = frame_w, frame_h
                    writer = H264Mp4Writer(output_path, width=frame_w, height=frame_h)
                elif frame_w != expected_w or frame_h != expected_h:
                    raise AnalysisVideoExportError(
                        status_code=400,
                        code="INVALID_VIDEO",
                        message="영상 도중 해상도가 변경되어 MP4 합성을 계속할 수 없습니다.",
                    )

                if frame.duration_ms is not None and frame.duration_ms > 0:
                    last_frame_duration_ms = frame.duration_ms

                # 원본 프레임의 실제 PTS로 타임라인 조회 → 합성 → 원본 PTS 그대로 H.264 인코딩
                scene = player.scene_at(frame.pts_ms)
                composited = compositor.composite(bgr, scene)
                writer.write_frame(composited, frame.pts_ms)

        if checkpoint is not None:
            checkpoint()
        if writer is None:
            raise AnalysisVideoExportError(
                status_code=400,
                code="INVALID_VIDEO",
                message="읽을 수 있는 영상 프레임이 없습니다.",
            )

        verified = writer.finish(last_frame_duration_ms=last_frame_duration_ms)
        writer = None
        return output_path, verified
    except AnalysisVideoExportDisconnected:
        if writer is not None:
            writer.abort()
        raise
    except WookLiveParkingDisconnected as exc:
        if writer is not None:
            writer.abort()
        raise AnalysisVideoExportDisconnected from exc
    except AnalysisVideoExportError:
        if writer is not None:
            writer.abort()
        raise
    except WookLiveParkingError as exc:
        if writer is not None:
            writer.abort()
        raise _translate_video_io_error(exc) from exc
    except Exception as exc:
        if writer is not None:
            writer.abort()
        raise AnalysisVideoExportError(
            status_code=500,
            code="EXPORT_ERROR",
            message=f"분석 영상 합성 중 예기치 않은 오류가 발생했습니다: {exc}",
        ) from exc
