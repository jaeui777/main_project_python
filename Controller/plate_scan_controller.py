"""Receive a plate scan video for a vehicle matching session."""

from functools import partial
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from Controller.vehicle_match_stream import VehicleMatchStream
from Service import plate_scan_service, plate_service, vehicle_match_session
from Service.plate_video_io import InvalidVideoError, VideoProgress

router = APIRouter(prefix='/vehicle-match', tags=['번호판 주차 매칭'])


@router.post('/{session_id}/scan', summary='번호판 스캔 및 세션 큐 등록')
def scan_plates(
    session_id: str,
    file: Annotated[UploadFile, File(description='번호판 스캔 영상')],
    step: Annotated[int, Query(ge=1, description='분석할 프레임 간격')] = plate_service.DEFAULT_STEP,
) -> plate_scan_service.PlateScanReport:
    return _scan(session_id, file, step)


@router.post(
    '/{session_id}/scan/stream', summary='차량별 번호판 스캔 결과 스트리밍',
    response_class=VehicleMatchStream, status_code=200,
)
def scan_plates_stream(
    session_id: str,
    file: Annotated[UploadFile, File(description='번호판 스캔 영상')],
    step: Annotated[int, Query(ge=1, description='분석할 프레임 간격')] = plate_service.DEFAULT_STEP,
) -> VehicleMatchStream:
    return VehicleMatchStream('scan', session_id, partial(_scan, session_id, file, step))


def _scan(
    session_id: str, file: UploadFile, step: int, progress: VideoProgress | None = None,
) -> plate_scan_service.PlateScanReport:
    try:
        return plate_scan_service.scan_uploaded_video(session_id, file.file, file.filename, step, progress=progress)
    except InvalidVideoError as error:
        raise HTTPException(400, str(error)) from error
    except vehicle_match_session.SessionBusyError as error:
        raise HTTPException(409, str(error)) from error
    except plate_service.PlateModelUnavailableError as error:
        raise HTTPException(503, str(error)) from error
