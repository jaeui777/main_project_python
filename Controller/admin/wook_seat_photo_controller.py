"""Admin 사진 주차면 재분석 API 컨트롤러."""

from __future__ import annotations

from collections.abc import Callable, Coroutine
import logging
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from Service.admin import wook_seat_photo_service
from Service.admin.wook_seat_photo_models import (
    WookSeatPhotoAnalyzeResponse,
    WookSeatPhotoErrorResponse,
)
from Service.admin.wook_seat_photo_service import WookSeatPhotoError

_logger = logging.getLogger(__name__)
_MULTIPART_OVERHEAD_BYTES = 64 * 1024


def _error_json(status_code: int, code: str, message: str, details: dict[str, Any] | None = None) -> JSONResponse:
    payload = WookSeatPhotoErrorResponse(code=code, message=message, details=details or {})
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _extract_error_fields(errors: list[dict[str, Any]]) -> list[str]:
    fields: list[str] = []
    for item in errors:
        loc = item.get("loc")
        if isinstance(loc, (list, tuple)) and loc:
            name = str(loc[-1])
            if name not in fields:
                fields.append(name)
    return fields


class WookSeatPhotoRoute(APIRoute):
    """신규 사진 분석 엔드포인트 전용 오류 응답 포맷({code, message, details})을 보장한다."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        original_route_handler = super().get_route_handler()

        async def custom_route_handler(request: Request) -> Response:
            config = wook_seat_photo_service.get_wook_seat_photo_config()
            raw_length = request.headers.get("content-length")
            if raw_length is not None:
                try:
                    content_length = int(raw_length)
                except ValueError:
                    return _error_json(400, "INVALID_REQUEST", "Content-Length 헤더가 올바르지 않습니다.", {})
                if content_length > config.max_upload_bytes + _MULTIPART_OVERHEAD_BYTES:
                    return _error_json(
                        413,
                        "FILE_TOO_LARGE",
                        f"업로드 파일 크기가 허용 한도({config.max_upload_bytes} bytes)를 초과했습니다.",
                        {"max_upload_bytes": config.max_upload_bytes},
                    )

            try:
                return await original_route_handler(request)
            except WookSeatPhotoError as error:
                return _error_json(error.status_code, error.code, error.message, error.details)
            except RequestValidationError as error:
                fields = _extract_error_fields(error.errors())
                return _error_json(
                    400,
                    "INVALID_REQUEST",
                    "필수 요청 파라미터가 누락되었거나 형식이 올바르지 않습니다.",
                    {"fields": fields},
                )
            except ValidationError as error:
                fields = _extract_error_fields(error.errors())
                return _error_json(
                    400,
                    "INVALID_REQUEST",
                    "요청 데이터 검증에 실패했습니다.",
                    {"fields": fields},
                )
            except StarletteHTTPException as error:
                status = error.status_code if error.status_code in {400, 413, 415, 422, 503} else 400
                code_map = {
                    400: "INVALID_REQUEST",
                    413: "FILE_TOO_LARGE",
                    415: "UNSUPPORTED_MEDIA_TYPE",
                    422: "UNPROCESSABLE_IMAGE",
                    503: "MODEL_UNAVAILABLE",
                }
                return _error_json(status, code_map.get(status, "INVALID_REQUEST"), "요청을 처리할 수 없습니다.", {})
            except Exception:
                _logger.exception("Admin Wook 사진 주차면 분석 실패")
                return _error_json(
                    500,
                    "INTERNAL_ERROR",
                    "사진 주차면 분석 중 내부 오류가 발생했습니다.",
                    {},
                )

        return custom_route_handler


router = APIRouter(
    prefix="/admin/wook-seat-photo",
    tags=["Admin Wook 사진 주차면 재분석"],
    route_class=WookSeatPhotoRoute,
)


@router.post(
    "/analyze",
    summary="사진에서 주차면 배치 재분석 (Admin)",
    response_model=WookSeatPhotoAnalyzeResponse,
    status_code=200,
    responses={
        400: {"model": WookSeatPhotoErrorResponse, "description": "UUID/구역 등 요청 메타데이터 오류"},
        413: {"model": WookSeatPhotoErrorResponse, "description": "허용 업로드 크기 초과"},
        415: {"model": WookSeatPhotoErrorResponse, "description": "지원하지 않는 실제 이미지 형식"},
        422: {"model": WookSeatPhotoErrorResponse, "description": "손상 이미지 또는 분석 부적합 이미지"},
        503: {"model": WookSeatPhotoErrorResponse, "description": "모델 파일 없음 또는 모델 사용 불가"},
    },
)
def analyze_wook_seat_photo(
    file: Annotated[UploadFile, File(description="주차면 배치 분석 대상 사진 파일")],
    analysis_id: Annotated[str, Form(description="Spring에서 발급한 UUID 문자열")],
    zone_id: Annotated[int, Form(description="실제 구역 ID")],
    zone_name: Annotated[str, Form(description="실제 구역명")],
) -> WookSeatPhotoAnalyzeResponse:
    """장시간 추론이 이벤트 루프를 막지 않도록 FastAPI 동기 스레드풀에서 실행하고 업로드 파일을 즉시 정리한다."""
    try:
        metadata = wook_seat_photo_service.validate_wook_seat_photo_request(
            analysis_id=analysis_id,
            zone_id=zone_id,
            zone_name=zone_name,
        )
        config = wook_seat_photo_service.get_wook_seat_photo_config()
        image_bytes = wook_seat_photo_service.read_bounded_upload_bytes(
            file.file,
            max_bytes=config.max_upload_bytes,
        )
        return wook_seat_photo_service.analyze_wook_seat_photo_bytes(
            image_bytes=image_bytes,
            analysis_id=metadata.analysis_id,
            zone_id=metadata.zone_id,
            zone_name=metadata.zone_name,
            config=config,
        )
    finally:
        file.file.close()
