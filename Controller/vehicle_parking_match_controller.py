"""프론트에서 주차 영상을 올리면 같은 세션의 번호판 순서대로 매칭한다."""

from functools import partial
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile

from Controller.vehicle_match_stream import VehicleMatchStream
from Service import vehicle_match_session, vehicle_parking_match_service
from Service.plate_video_io import InvalidVideoError, VideoProgress


router = APIRouter(prefix="/vehicle-match", tags=["번호판 주차 매칭"])


@router.post(
    "/{session_id}/parking",
    summary="주차 영상의 차량에 스캔한 번호판 배정",
    responses={
        400: {"description": "읽을 수 없는 영상"},
        404: {"description": "번호판 스캔을 완료하지 않은 세션"},
        409: {"description": "세션의 영상 분석 진행 중"},
        503: {"description": "분석 모델 없음"},
    },
)
def match_parking_video(
    session_id: str,
    file: Annotated[UploadFile, File(description="차량이 순서대로 들어오는 주차 영상")],
) -> vehicle_parking_match_service.ParkingMatchResponse:
    return _match(session_id, file)


@router.post(
    "/{session_id}/parking/stream", summary="차량별 주차 매칭 결과 스트리밍",
    response_class=VehicleMatchStream, status_code=200,
)
def match_parking_video_stream(
    session_id: str,
    file: Annotated[UploadFile, File(description="차량이 순서대로 들어오는 주차 영상")],
) -> VehicleMatchStream:
    return VehicleMatchStream("parking", session_id, partial(_match, session_id, file))


def _match(
    session_id: str, file: UploadFile, progress: VideoProgress | None = None,
) -> vehicle_parking_match_service.ParkingMatchResponse:
    try:
        return vehicle_parking_match_service.match_video(session_id, file.file, file.filename, progress=progress)
    except InvalidVideoError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except vehicle_match_session.SessionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except vehicle_match_session.SessionBusyError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except (FileNotFoundError, ImportError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
