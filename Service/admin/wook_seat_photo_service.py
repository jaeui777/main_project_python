"""Admin 사진 주차면 재분석 어댑터 서비스.

기존 Service/parking_seat_service.py의 모델 캐시·잠금·좌우 분할 검출 로직을 재사용하고,
업로드 크기/실제 이미지 디코딩/좌표/검출 한도 경고를 정규화해 Spring 계약 DTO로 반환한다.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from math import isfinite
import os
from pathlib import Path
import re
from typing import Any, BinaryIO
from uuid import UUID

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from Service import parking_seat_service
from Service.admin.wook_seat_photo_models import (
    WookSeatPhotoAnalyzeResponse,
    WookSeatPhotoImageSize,
    WookSeatPhotoSeat,
    WookSeatPhotoWarning,
)

SUPPORTED_IMAGE_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})
READ_CHUNK_BYTES = 64 * 1024
MAX_ZONE_NAME_LENGTH = 50
SEAT_NO_MAX_LENGTH = 10

_DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB
_DEFAULT_MIN_WIDTH = 64
_DEFAULT_MIN_HEIGHT = 64
_DEFAULT_MAX_WIDTH = 8192
_DEFAULT_MAX_HEIGHT = 8192
_DEFAULT_MAX_PIXELS = 40_000_000
_DEFAULT_MAX_ASPECT_RATIO = 10.0

_NON_IMAGE_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"%PDF-", "PDF"),
    (b"GIF87a", "GIF"),
    (b"GIF89a", "GIF"),
    (b"BM", "BMP"),
    (b"II*\x00", "TIFF"),
    (b"MM\x00*", "TIFF"),
    (b"\x00\x00\x01\x00", "ICO"),
    (b"PK\x03\x04", "ZIP"),
    (b"OggS", "OGG"),
    (b"ID3", "MP3"),
)


class WookSeatPhotoError(RuntimeError):
    """신규 admin 사진 분석 API의 구조화된 오류."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = dict(details or {})


@dataclass(frozen=True)
class WookSeatPhotoConfig:
    max_upload_bytes: int = _DEFAULT_MAX_UPLOAD_BYTES
    min_width: int = _DEFAULT_MIN_WIDTH
    min_height: int = _DEFAULT_MIN_HEIGHT
    max_width: int = _DEFAULT_MAX_WIDTH
    max_height: int = _DEFAULT_MAX_HEIGHT
    max_pixels: int = _DEFAULT_MAX_PIXELS
    max_aspect_ratio: float = _DEFAULT_MAX_ASPECT_RATIO
    model_path: Path = parking_seat_service.DEFAULT_MODEL


@dataclass(frozen=True)
class WookSeatPhotoRequestMeta:
    analysis_id: str
    zone_id: int
    zone_name: str


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, parsed)


def _env_float(name: str, default: float, *, minimum: float = 1.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        return default
    if not isfinite(parsed):
        return default
    return max(minimum, parsed)


def get_wook_seat_photo_config() -> WookSeatPhotoConfig:
    """환경 변수 기반 제한값과 기존 모델 경로를 불러온다."""
    raw_model = os.getenv("WOOK_SEAT_PHOTO_MODEL_PATH")
    model_path = Path(raw_model.strip()) if raw_model and raw_model.strip() else parking_seat_service.DEFAULT_MODEL
    return WookSeatPhotoConfig(
        max_upload_bytes=_env_int("WOOK_SEAT_PHOTO_MAX_UPLOAD_BYTES", _DEFAULT_MAX_UPLOAD_BYTES, minimum=1024),
        min_width=_env_int("WOOK_SEAT_PHOTO_MIN_WIDTH", _DEFAULT_MIN_WIDTH, minimum=2),
        min_height=_env_int("WOOK_SEAT_PHOTO_MIN_HEIGHT", _DEFAULT_MIN_HEIGHT, minimum=2),
        max_width=_env_int("WOOK_SEAT_PHOTO_MAX_WIDTH", _DEFAULT_MAX_WIDTH, minimum=64),
        max_height=_env_int("WOOK_SEAT_PHOTO_MAX_HEIGHT", _DEFAULT_MAX_HEIGHT, minimum=64),
        max_pixels=_env_int("WOOK_SEAT_PHOTO_MAX_PIXELS", _DEFAULT_MAX_PIXELS, minimum=4096),
        max_aspect_ratio=_env_float("WOOK_SEAT_PHOTO_MAX_ASPECT_RATIO", _DEFAULT_MAX_ASPECT_RATIO, minimum=1.5),
        model_path=model_path,
    )


def validate_wook_seat_photo_request(
    *,
    analysis_id: str | None,
    zone_id: Any,
    zone_name: str | None,
) -> WookSeatPhotoRequestMeta:
    """Spring 요청 메타데이터(UUID, zone_id, zone_name)를 검증한다."""
    if not isinstance(analysis_id, str) or not analysis_id.strip():
        raise WookSeatPhotoError(
            status_code=400,
            code="INVALID_ANALYSIS_ID",
            message="analysis_id는 유효한 UUID 문자열이어야 합니다.",
            details={"field": "analysis_id"},
        )
    cleaned_analysis_id = analysis_id.strip()
    try:
        UUID(cleaned_analysis_id)
    except ValueError as exc:
        raise WookSeatPhotoError(
            status_code=400,
            code="INVALID_ANALYSIS_ID",
            message="analysis_id가 올바른 UUID 형식이 아닙니다.",
            details={"field": "analysis_id"},
        ) from exc

    if isinstance(zone_id, bool):
        raise WookSeatPhotoError(
            status_code=400,
            code="INVALID_ZONE_ID",
            message="zone_id는 양의 정수여야 합니다.",
            details={"field": "zone_id"},
        )
    try:
        parsed_zone_id = int(zone_id)
    except (TypeError, ValueError) as exc:
        raise WookSeatPhotoError(
            status_code=400,
            code="INVALID_ZONE_ID",
            message="zone_id는 양의 정수여야 합니다.",
            details={"field": "zone_id"},
        ) from exc
    if parsed_zone_id <= 0:
        raise WookSeatPhotoError(
            status_code=400,
            code="INVALID_ZONE_ID",
            message="zone_id는 1 이상의 정수여야 합니다.",
            details={"field": "zone_id"},
        )

    if not isinstance(zone_name, str) or not zone_name.strip():
        raise WookSeatPhotoError(
            status_code=400,
            code="INVALID_ZONE_NAME",
            message="zone_name은 비어 있을 수 없습니다.",
            details={"field": "zone_name"},
        )
    cleaned_zone_name = zone_name.strip()
    if len(cleaned_zone_name) > MAX_ZONE_NAME_LENGTH or any(ord(ch) < 32 for ch in cleaned_zone_name):
        raise WookSeatPhotoError(
            status_code=400,
            code="INVALID_ZONE_NAME",
            message=f"zone_name은 제어 문자를 제외한 1~{MAX_ZONE_NAME_LENGTH}자 문자열이어야 합니다.",
            details={"field": "zone_name", "max_length": MAX_ZONE_NAME_LENGTH},
        )

    return WookSeatPhotoRequestMeta(
        analysis_id=cleaned_analysis_id,
        zone_id=parsed_zone_id,
        zone_name=cleaned_zone_name,
    )


def read_bounded_upload_bytes(file_stream: BinaryIO, *, max_bytes: int) -> bytes:
    """업로드 파일 전체를 무제한으로 읽지 않고 크기 상한까지만 청크 단위로 읽는다."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = file_stream.read(min(READ_CHUNK_BYTES, max_bytes - total + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise WookSeatPhotoError(
                status_code=413,
                code="FILE_TOO_LARGE",
                message=f"업로드 파일 크기가 허용 한도({max_bytes} bytes)를 초과했습니다.",
                details={"max_upload_bytes": max_bytes},
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _detect_unsupported_signature(data: bytes) -> str | None:
    for magic, label in _NON_IMAGE_SIGNATURES:
        if data.startswith(magic):
            return label
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "MP4"
    head = data[:256].lstrip()
    if head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in data[:1024].lower()):
        return "SVG"
    return None


def decode_and_validate_wook_seat_photo(
    image_bytes: bytes,
    *,
    config: WookSeatPhotoConfig,
) -> np.ndarray:
    """확장자/Content-Type 대신 실제 바이트와 디코딩 결과를 검증해 BGR 이미지를 반환한다."""
    if not image_bytes:
        raise WookSeatPhotoError(
            status_code=422,
            code="EMPTY_IMAGE",
            message="업로드된 사진 파일이 비어 있습니다.",
            details={},
        )
    if len(image_bytes) > config.max_upload_bytes:
        raise WookSeatPhotoError(
            status_code=413,
            code="FILE_TOO_LARGE",
            message=f"업로드 파일 크기가 허용 한도({config.max_upload_bytes} bytes)를 초과했습니다.",
            details={"max_upload_bytes": config.max_upload_bytes},
        )

    unsupported_sig = _detect_unsupported_signature(image_bytes)
    if unsupported_sig is not None:
        raise WookSeatPhotoError(
            status_code=415,
            code="UNSUPPORTED_IMAGE_FORMAT",
            message=f"지원하지 않는 파일 형식({unsupported_sig})입니다. JPEG, PNG, WEBP 이미지를 올려 주세요.",
            details={
                "detected_format": unsupported_sig,
                "supported_formats": sorted(SUPPORTED_IMAGE_FORMATS),
            },
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            detected_format = (opened.format or "").upper()
            if detected_format not in SUPPORTED_IMAGE_FORMATS:
                raise WookSeatPhotoError(
                    status_code=415,
                    code="UNSUPPORTED_IMAGE_FORMAT",
                    message=(
                        f"지원하지 않는 이미지 형식({detected_format or 'UNKNOWN'})입니다. "
                        "JPEG, PNG, WEBP 이미지를 올려 주세요."
                    ),
                    details={
                        "detected_format": detected_format or "UNKNOWN",
                        "supported_formats": sorted(SUPPORTED_IMAGE_FORMATS),
                    },
                )

            width, height = opened.size
            exif = opened.getexif()
            orientation = exif.get(274) if exif is not None else None
            if orientation in {5, 6, 7, 8}:
                width, height = height, width
            _validate_image_dimensions(width, height, config=config)

            # 전체 픽셀 디코딩 및 EXIF 회전 정규화
            transposed = ImageOps.exif_transpose(opened).convert("RGB")
            rgb = np.asarray(transposed, dtype=np.uint8)
    except WookSeatPhotoError:
        raise
    except Image.DecompressionBombError as exc:
        raise WookSeatPhotoError(
            status_code=422,
            code="IMAGE_RESOLUTION_TOO_LARGE",
            message="이미지 해상도가 허용 범위를 초과했습니다.",
            details={"max_pixels": config.max_pixels},
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise WookSeatPhotoError(
            status_code=422,
            code="CORRUPT_IMAGE",
            message="손상되었거나 읽을 수 없는 이미지 파일입니다.",
            details={},
        ) from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise WookSeatPhotoError(
            status_code=422,
            code="CORRUPT_IMAGE",
            message="유효한 컬러 이미지로 디코딩할 수 없습니다.",
            details={},
        )

    actual_height, actual_width = rgb.shape[:2]
    _validate_image_dimensions(actual_width, actual_height, config=config)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _validate_image_dimensions(width: int, height: int, *, config: WookSeatPhotoConfig) -> None:
    if width <= 0 or height <= 0:
        raise WookSeatPhotoError(
            status_code=422,
            code="INVALID_IMAGE_DIMENSIONS",
            message="이미지 해상도가 올바르지 않습니다.",
            details={"width": width, "height": height},
        )
    if width < config.min_width or height < config.min_height:
        raise WookSeatPhotoError(
            status_code=422,
            code="IMAGE_TOO_SMALL",
            message=f"이미지 해상도가 너무 작습니다 (최소 {config.min_width}x{config.min_height}).",
            details={
                "width": width,
                "height": height,
                "min_width": config.min_width,
                "min_height": config.min_height,
            },
        )
    if width > config.max_width or height > config.max_height or (width * height) > config.max_pixels:
        raise WookSeatPhotoError(
            status_code=422,
            code="IMAGE_RESOLUTION_TOO_LARGE",
            message=f"이미지 해상도가 허용 한도({config.max_width}x{config.max_height})를 초과했습니다.",
            details={
                "width": width,
                "height": height,
                "max_width": config.max_width,
                "max_height": config.max_height,
                "max_pixels": config.max_pixels,
            },
        )

    aspect_ratio = max(width, height) / float(min(width, height))
    if aspect_ratio > config.max_aspect_ratio:
        raise WookSeatPhotoError(
            status_code=422,
            code="EXTREME_ASPECT_RATIO",
            message="이미지 가로·세로 비율이 너무 극단적입니다. 주차면이 보이는 일반 사진을 올려 주세요.",
            details={
                "width": width,
                "height": height,
                "max_aspect_ratio": config.max_aspect_ratio,
            },
        )

    midpoint = width // 2
    for row_width in (midpoint, width - midpoint):
        scale = parking_seat_service.PARKING_IMAGE_SIZE / max(height, row_width)
        if round(min(height, row_width) * scale) == 0:
            raise WookSeatPhotoError(
                status_code=422,
                code="EXTREME_ASPECT_RATIO",
                message="이미지 가로·세로 비율이 분석에 적합하지 않습니다.",
                details={"width": width, "height": height},
            )


def normalize_wook_zone_prefix(zone_name: str) -> str:
    """기존 주차면 생성 규칙과 호환되도록 구역 접두어를 정규화한다."""
    compact = re.sub(r"\s+", "", zone_name or "").upper()
    return re.sub(r"(구역|존|ZONE)$", "", compact) or compact


def format_wook_seat_no(zone_name: str, bay_id: int) -> str:
    """기존 Spring/챗봇 구역 생성 규칙(예: A-01, A-11)에 맞춰 seat_no를 생성한다."""
    padded = f"{bay_id:02d}"
    prefix = normalize_wook_zone_prefix(zone_name)
    prefixed = f"{prefix}-{padded}" if prefix else padded
    return prefixed if len(prefixed) <= SEAT_NO_MAX_LENGTH else padded


def _sanitize_polygon(raw_polygon: Any, *, width: int, height: int) -> tuple[list[list[int]], np.ndarray, float] | None:
    if not isinstance(raw_polygon, list) or len(raw_polygon) < 3:
        return None

    cleaned: list[list[int]] = []
    for pt in raw_polygon:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            return None
        try:
            rx, ry = float(pt[0]), float(pt[1])
        except (TypeError, ValueError):
            return None
        if not (isfinite(rx) and isfinite(ry)):
            return None
        cx = max(0, min(width, int(round(rx))))
        cy = max(0, min(height, int(round(ry))))
        if not cleaned or cleaned[-1] != [cx, cy]:
            cleaned.append([cx, cy])

    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    if len(cleaned) < 3:
        return None

    pts = np.asarray(cleaned, dtype=np.float32)
    hull = cv2.convexHull(pts)
    area = float(cv2.contourArea(hull))
    if area <= 0.0:
        return None
    return cleaned, hull, area


def _extract_confidence(raw_value: Any) -> float | None:
    if raw_value is None or isinstance(raw_value, bool):
        return None
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return None
    if not isfinite(value) or not (0.0 <= value <= 1.0):
        return None
    return round(value, 4)


def normalize_wook_seat_photo_result(
    *,
    raw_detection: dict[str, Any],
    analysis_id: str,
    zone_id: int,
    zone_name: str,
    image_width: int,
    image_height: int,
) -> WookSeatPhotoAnalyzeResponse:
    """기존 검출기 결과를 신규 admin 응답 DTO로 정규화한다."""
    warnings: list[WookSeatPhotoWarning] = []
    seats: list[WookSeatPhotoSeat] = []
    seen_detected_ids: set[str] = set()
    seen_seat_nos: set[str] = set()
    accepted_hulls: list[tuple[float, np.ndarray]] = []

    invalid_polygon_count = 0
    duplicate_removed_count = 0

    max_per_side = int(raw_detection.get("max_bays_per_side") or parking_seat_service.MAX_BAYS_PER_SIDE)
    detected_counts = raw_detection.get("detected_counts")
    if isinstance(detected_counts, dict):
        for side, label in (("left", "좌측"), ("right", "우측")):
            raw_count = detected_counts.get(side)
            if isinstance(raw_count, int) and raw_count > max_per_side:
                dropped = raw_count - max_per_side
                warnings.append(
                    WookSeatPhotoWarning(
                        code="SIDE_BAY_LIMIT_EXCEEDED",
                        message=(
                            f"{label} 검출 주차면({raw_count}면)이 기존 번호 규칙 한도(측면당 최대 {max_per_side}면)를 "
                            f"초과하여 {dropped}면이 제외되었습니다. 불완전한 배치이므로 교체 저장을 차단해야 합니다."
                        ),
                    )
                )

    for row, first_id in (("left", 1), ("right", max_per_side + 1)):
        raw_side = raw_detection.get(row)
        if not isinstance(raw_side, list):
            continue
        for index, item in enumerate(raw_side):
            if not isinstance(item, dict):
                invalid_polygon_count += 1
                continue

            sanitized = _sanitize_polygon(item.get("polygon"), width=image_width, height=image_height)
            if sanitized is None:
                invalid_polygon_count += 1
                continue
            polygon, hull, area = sanitized

            is_dup_poly = any(
                cv2.intersectConvexConvex(hull, ex_hull)[0]
                >= parking_seat_service.DUPLICATE_OVERLAP * min(area, ex_area)
                for ex_area, ex_hull in accepted_hulls
            )
            if is_dup_poly:
                duplicate_removed_count += 1
                continue

            raw_id = item.get("id")
            if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0:
                bay_id = raw_id
            else:
                bay_id = first_id + index

            # 기존 좌(1..max)/우(max+1..2*max) 번호 규칙을 벗어난 비정상 ID는 임의 번호로 통과시키지 않는다.
            expected_min = first_id
            expected_max = first_id + max_per_side - 1
            if not (expected_min <= bay_id <= expected_max):
                warnings.append(
                    WookSeatPhotoWarning(
                        code="NUMBERING_RULE_OUT_OF_RANGE",
                        message=f"{row} 측면의 주차면 번호({bay_id})가 기존 번호 규칙 범위({expected_min}~{expected_max})를 벗어나 제외되었습니다.",
                    )
                )
                continue

            detected_id = f"{row}-{bay_id:02d}"
            seat_no = format_wook_seat_no(zone_name, bay_id)
            if detected_id in seen_detected_ids or seat_no in seen_seat_nos:
                duplicate_removed_count += 1
                continue

            seen_detected_ids.add(detected_id)
            seen_seat_nos.add(seat_no)
            accepted_hulls.append((area, hull))
            seats.append(
                WookSeatPhotoSeat(
                    detected_id=detected_id,
                    seat_no=seat_no,
                    row=row,
                    polygon=polygon,
                    # 기존 available=True는 점유 판단이 아니므로 항상 UNKNOWN으로 반환한다.
                    occupancy_status="UNKNOWN",
                    confidence=_extract_confidence(item.get("confidence")),
                )
            )

    if invalid_polygon_count > 0:
        warnings.append(
            WookSeatPhotoWarning(
                code="INVALID_POLYGON_DROPPED",
                message=f"유효하지 않은 좌표 또는 면적 0인 다각형 {invalid_polygon_count}건을 제외했습니다.",
            )
        )
    if duplicate_removed_count > 0:
        warnings.append(
            WookSeatPhotoWarning(
                code="DUPLICATE_SEAT_REMOVED",
                message=f"중복 검출되거나 번호가 겹친 주차면 {duplicate_removed_count}건을 정리했습니다.",
            )
        )
    if not seats:
        warnings.append(
            WookSeatPhotoWarning(
                code="NO_SEATS_DETECTED",
                message="사진에서 주차면이 검출되지 않았습니다. 빈 결과로 기존 DB 배치를 삭제하거나 교체하지 마세요.",
            )
        )

    return WookSeatPhotoAnalyzeResponse(
        analysis_id=analysis_id,
        zone_id=zone_id,
        zone_name=zone_name,
        image_size=WookSeatPhotoImageSize(width=image_width, height=image_height),
        total_bays=len(seats),
        seats=seats,
        warnings=warnings,
    )


def analyze_wook_seat_photo_bytes(
    *,
    image_bytes: bytes,
    analysis_id: str,
    zone_id: int,
    zone_name: str,
    config: WookSeatPhotoConfig | None = None,
) -> WookSeatPhotoAnalyzeResponse:
    """단일 사진 바이트를 검증하고 기존 주차면 검출기를 호출해 정규화된 DTO를 반환한다."""
    active_config = config or get_wook_seat_photo_config()
    image = decode_and_validate_wook_seat_photo(image_bytes, config=active_config)
    height, width = image.shape[:2]

    try:
        raw_detection = parking_seat_service.detect_parking_spaces_image_detailed(
            image,
            model_path=active_config.model_path,
        )
    except (FileNotFoundError, ImportError, ModuleNotFoundError) as exc:
        raise WookSeatPhotoError(
            status_code=503,
            code="MODEL_UNAVAILABLE",
            message="주차면 검출 모델을 사용할 수 없습니다.",
            details={},
        ) from exc
    except ValueError as exc:
        message = str(exc)
        if "Unsupported parking model task" in message:
            raise WookSeatPhotoError(
                status_code=503,
                code="MODEL_UNAVAILABLE",
                message="주차면 검출 모델 구성이 올바르지 않습니다.",
                details={},
            ) from exc
        raise WookSeatPhotoError(
            status_code=422,
            code="UNPROCESSABLE_IMAGE",
            message="사진을 주차면 배치 분석에 사용할 수 없습니다.",
            details={},
        ) from exc
    except OSError as exc:
        raise WookSeatPhotoError(
            status_code=503,
            code="MODEL_UNAVAILABLE",
            message="주차면 검출 모델을 불러오는 중 오류가 발생했습니다.",
            details={},
        ) from exc

    return normalize_wook_seat_photo_result(
        raw_detection=raw_detection,
        analysis_id=analysis_id,
        zone_id=zone_id,
        zone_name=zone_name,
        image_width=width,
        image_height=height,
    )
