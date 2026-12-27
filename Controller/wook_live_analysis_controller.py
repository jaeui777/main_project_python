"""Wook 실시간 분석 전용 번호판·주차 영상 NDJSON 스트리밍 API 컨트롤러."""

from __future__ import annotations

from functools import partial
from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile

from Service import wook_live_parking_service, wook_live_plate_service
from Service.wook_live_stream import WookLiveNdjsonResponse

router = APIRouter(prefix="/wook-live-analysis/v1", tags=["Wook 실시간 영상 분석"])


@router.post(
    "/plate/stream",
    summary="번호판 영상 실시간 분석 (NDJSON 스트림)",
    response_class=WookLiveNdjsonResponse,
    status_code=200,
)
def stream_live_plate_analysis(
    session_id: Annotated[str, Form(description="분석 세션 ID")],
    file: Annotated[UploadFile, File(description="번호판 영상 파일 (바이너리 업로드)")],
) -> WookLiveNdjsonResponse:
    return WookLiveNdjsonResponse(
        source="plate",
        session_id=session_id,
        upload_file=file,
        worker=partial(
            wook_live_plate_service.analyze_live_plate_video,
            session_id,
            file.file,
            file.filename,
        ),
    )


@router.post(
    "/parking/stream",
    summary="주차 영상 실시간 분석 (NDJSON 스트림)",
    response_class=WookLiveNdjsonResponse,
    status_code=200,
)
def stream_live_parking_analysis(
    session_id: Annotated[str, Form(description="분석 세션 ID")],
    file: Annotated[UploadFile, File(description="주차 영상 파일 (바이너리 업로드)")],
    parking_context: Annotated[
        str | None,
        Form(description="구역·주차면 정규화 배치 컨텍스트 JSON 문자열"),
    ] = None,
) -> WookLiveNdjsonResponse:
    return WookLiveNdjsonResponse(
        source="parking",
        session_id=session_id,
        upload_file=file,
        worker=partial(
            wook_live_parking_service.analyze_live_parking_video,
            session_id,
            file.file,
            file.filename,
            parking_context,
        ),
    )
