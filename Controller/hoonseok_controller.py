"""훈석의 사진 주차 분석 API를 정의하고 폼 값 검증과 JSON·JPEG 응답을 처리한다."""

from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BeforeValidator, Field

from Service.hoonseok_service import (
    DEFAULT_ANGLE,
    MAX_IMAGE_BYTES,
    OVERLINE_RATIO,
    ImageTooLargeError,
    ModelError,
    ShootAngle,
    analyze_image,
    decode_image,
    render_jpeg,
)

router = APIRouter(prefix="/hoonseok", tags=["훈석 - 주차면 인식 + 위반 판정"])

ANGLE_FORM_HELP = "촬영 각도: oblique = 비스듬한 사진 (foot 0.4) / vertical = 위에서 수직 사진 (foot 1.0)"
OVERLINE_FORM_HELP = f"선 침범 기준 0~1 (비워 두면 {OVERLINE_RATIO}). 칸밖비율이 이 값 이상이면 OVERLINE"


def blank_to_none(value):
    """폼에서 빈 기준값을 보내면 서비스의 기본값을 사용한다."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


Ratio01 = Annotated[float, Field(ge=0, le=1)]
OverlineInput = Annotated[
    Ratio01 | None,
    BeforeValidator(blank_to_none),
    Form(description=OVERLINE_FORM_HELP),
]


def read_upload(file: UploadFile):
    data = file.file.read(MAX_IMAGE_BYTES + 1)
    try:
        return decode_image(data)
    except ImageTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def run_analysis(img, angle, overline_ratio):
    try:
        return analyze_image(img, angle, overline_ratio)
    except ModelError as exc:
        status = 500 if exc.code == "MODEL_INFERENCE_FAILED" else 503
        raise HTTPException(status_code=status, detail={"code": exc.code, "model": f"{exc.model}.onnx"}) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# POST /hoonseok/analyze
# 멀티파트의 사진 file과 선택값 angle, overline_ratio를 받아 주차면·차량 판정을 JSON으로 반환한다.
@router.post("/analyze", summary="사진 → 주차면 + 차량 판정 JSON")
def analyze(
    file: UploadFile = File(..., description="주차장 사진 (jpg/png)"),
    angle: ShootAngle = Form(DEFAULT_ANGLE, description=ANGLE_FORM_HELP),
    overline_ratio: OverlineInput = None,
):
    return run_analysis(read_upload(file), angle, overline_ratio)


# POST /hoonseok/analyze/image
# 같은 폼으로 사진을 받아 주차면과 차량 판정을 원본 위에 그린 JPEG를 반환한다.
@router.post(
    "/analyze/image",
    summary="사진 → 판정 결과를 그린 jpg",
    response_class=Response,
    responses={200: {"content": {"image/jpeg": {}}}},
)
def analyze_as_image(
    file: UploadFile = File(..., description="주차장 사진 (jpg/png)"),
    angle: ShootAngle = Form(DEFAULT_ANGLE, description=ANGLE_FORM_HELP),
    overline_ratio: OverlineInput = None,
):
    img = read_upload(file)
    result = run_analysis(img, angle, overline_ratio)
    return Response(content=render_jpeg(img, result), media_type="image/jpeg")
