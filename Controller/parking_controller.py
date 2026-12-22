# ~~ Wook 주차 API에서 잘못된 영상, 모델 누락, 없는 결과 파일을 구분해 응답한다.
"""Wook의 Spring 연결 확인, 영상 주차 분석, 사진 주차면 검출 API를 정의한다."""

from random import randint
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from Service import parking_seat_service, parking_video_service
from Service.plate_video_io import InvalidVideoError

router = APIRouter(tags=["주차면"])


class ParkingResponse(parking_video_service.ParkingReport):
    video_id: UUID
    video_url: str


# GET /check
# Spring의 연결 확인 요청에 1~9 사이의 JSON 정수를 반환한다.
@router.get("/check", summary="Spring 연결 확인용 숫자 반환")
def generate_number() -> int:
    return randint(1, 9)


# POST /check
# 멀티파트 필드 video로 영상을 받아 주차 이력, 점유 상태, 결과 영상 다운로드 URL을 반환한다.
@router.post(
    "/check",
    summary="영상에서 주차 상태 확인",
    responses={400: {"description": "읽을 수 없는 영상"}, 503: {"description": "분석 모델 없음"}},
)
def check_parking(
    request: Request,
    video: Annotated[
        UploadFile,
        File(description="주차 상태를 확인할 영상", json_schema_extra={"format": "binary"}),
    ],
) -> ParkingResponse:
    try:
        video_id, report = parking_video_service.analyze_uploaded_video(video.file)
    except InvalidVideoError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return ParkingResponse(
        **report.model_dump(),
        video_id=video_id,
        video_url=str(request.url_for("download_video", video_id=video_id)),
    )


# GET /check/{video_id}/video
# 영상 분석 응답으로 받은 UUID에 해당하는 MP4를 내려준다.
@router.get(
    "/check/{video_id}/video",
    name="download_video",
    summary="주차 상태 표시 영상 다운로드",
    response_class=FileResponse,
    responses={
        200: {"content": {"video/mp4": {"schema": {"type": "string", "format": "binary"}}}},
        404: {"description": "결과 영상 없음"},
    },
)
def download_video(video_id: UUID) -> FileResponse:
    path = parking_video_service.result_video_path(video_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="결과 영상을 찾을 수 없습니다.")
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=f"parking-{video_id}.mp4",
    )


# POST /parkseat
# 멀티파트 필드 file과 zone을 받아 구역명, 좌우 주차면 번호, 다각형 좌표를 반환한다.
@router.post("/parkseat", summary="사진에서 주차면 위치 확인")
def parkseat(file: UploadFile = File(...), zone: str = Form(...)) -> dict:
    try:
        detected = parking_seat_service.detect_parking_spaces_bytes(file.file.read())
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"zone": zone, **detected}
