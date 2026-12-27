"""나가기(출구 영상 번호판 분석) 전용 설정, 오류 모델, 요청/이벤트 계약 정의."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import os
from pathlib import Path
from typing import Any, Literal

from Service import plate_recognizer

NAGAGI_SCHEMA_VERSION = 1

NagagiEventType = Literal[
    "started",
    "progress",
    "plate_confirmed",
    "plate_unreadable",
    "completed",
    "error",
]

# 지원 가능한 일반 영상 확장자 목록 (명백히 비영상인 텍스트·이미지·문서 등을 스트리밍 전 차단)
SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
        ".webm",
        ".m4v",
        ".ts",
        ".mts",
        ".m2ts",
        ".mpg",
        ".mpeg",
        ".wmv",
        ".flv",
        ".3gp",
    }
)

DEFAULT_MAX_VIDEO_BYTES = 524_288_000  # 500 MiB


class NagagiError(RuntimeError):
    """나가기 API 오류 (스트리밍 전 HTTP JSON 또는 스트리밍 중 error 이벤트로 전달)."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        fatal: bool = True,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = code
        self.message = message
        self.fatal = fatal
        self.details = details

    def to_http_body(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        if self.details:
            body["details"] = self.details
        return body

    def to_event_data(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "fatal": bool(self.fatal),
        }


class NagagiDisconnected(Exception):
    """Spring 연결 종료·명시적 취소 시 분석 루프와 영상 디코딩을 즉시 중단하기 위한 예외."""


@dataclass(frozen=True)
class NagagiPlateConfig:
    """나가기 출구 번호판 분석 설정 (기존 번호판 모델 기본 기준을 변경하지 않고 재사용)."""

    frame_step: int = plate_recognizer.DEFAULT_STEP
    lost_frames: int = plate_recognizer.LOST_FRAMES
    start_hits: int = 2
    min_votes: int = plate_recognizer.MIN_VOTES
    vote_ratio: float = plate_recognizer.VOTE_RATIO
    max_ocr_runs: int = 12
    adaptive_tiling: bool = True
    progress_min_frame_step: int = 25
    progress_min_interval_sec: float = 0.50
    max_video_bytes: int = DEFAULT_MAX_VIDEO_BYTES


DEFAULT_NAGAGI_PLATE_CONFIG = NagagiPlateConfig()


def validate_session_id(raw: str | None) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise NagagiError(
            status_code=400,
            code="INVALID_SESSION_ID",
            message="sessionId는 비어 있을 수 없습니다.",
        )
    cleaned = raw.strip()
    if len(cleaned) > 128:
        raise NagagiError(
            status_code=400,
            code="INVALID_SESSION_ID",
            message="sessionId 길이가 허용 한도(128자)를 초과했습니다.",
        )
    return cleaned


def validate_upload_video_extension(
    filename: str | None,
    content_type: str | None = None,
) -> str:
    """업로드 파일의 안전한 확장자를 검증하고, 비영상 형식을 스트리밍 시작 전에 차단한다.

    사용자가 보낸 filename은 절대 파일 경로로 직접 사용하지 않고 검증된 확장자만 추출한다.
    """
    raw_name = (filename or "").strip()
    suffix = Path(raw_name).suffix.lower() if raw_name else ""
    ct = (content_type or "").split(";", 1)[0].strip().lower()

    if suffix:
        if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
            raise NagagiError(
                status_code=415,
                code="UNSUPPORTED_VIDEO_FORMAT",
                message=f"지원하지 않는 영상 형식입니다: {suffix}",
                details={"extension": suffix},
            )
        return suffix

    # 확장자가 없는 업로드라도 content-type이 명백한 비영상(text/*, image/*, application/json 등)이면 차단
    if ct and not (ct.startswith("video/") or ct == "application/octet-stream"):
        raise NagagiError(
            status_code=415,
            code="UNSUPPORTED_VIDEO_FORMAT",
            message=f"지원하지 않는 Content-Type입니다: {ct}",
            details={"contentType": ct},
        )
    return ".mp4"


def sanitize_confidence(value: Any) -> float | None:
    """근거 있는 0~1 수치만 허용하고 근거가 없으면 None을 반환한다."""
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    num = float(value)
    if not isfinite(num) or not (0.0 <= num <= 1.0):
        return None
    return round(num, 4)


def make_detection_id(session_id: str, passage_order: int) -> str:
    """한 차량 통과를 세션 내에서 유일하고 재처리 가능하게 식별하는 detectionId를 생성한다."""
    return f"nagagi-{session_id}-v{passage_order}"


def max_video_bytes_from_env() -> int:
    raw = os.getenv("NAGAGI_MAX_VIDEO_BYTES")
    if not raw or not raw.strip():
        return DEFAULT_MAX_VIDEO_BYTES
    try:
        parsed = int(raw.strip())
    except ValueError:
        return DEFAULT_MAX_VIDEO_BYTES
    return max(1024, parsed)
