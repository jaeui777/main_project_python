"""훈석의 사진 주차 분석 API를 정의하고 JSON·JPEG 응답을 처리한다."""

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response

from Service.hoonseok_service import (
    analyze_image,
    decode_image,
    render_jpeg,
)

router = APIRouter(prefix="/hoonseok", tags=["훈석 - 주차면 인식 + 위반 판정"])


def read_upload(file: UploadFile):
    data = file.file.read()
    try:
        return decode_image(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def run_analysis(img):
    try:
        return analyze_image(img)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# POST /hoonseok/analyze
# 멀티파트의 사진 file을 받아 주차면·차량 판정을 JSON으로 반환한다.
@router.post("/analyze", summary="사진 → 주차면 + 차량 판정 JSON")
def analyze(
    file: UploadFile = File(..., description="주차장 사진 (jpg/png)"),
):
    return run_analysis(read_upload(file))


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
):
    img = read_upload(file)
    result = run_analysis(img)
    return Response(content=render_jpeg(img, result), media_type="image/jpeg")
