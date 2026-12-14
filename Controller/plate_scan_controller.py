"""Receive a plate scan video for a vehicle matching session."""

from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from Service import plate_scan_service, plate_service, vehicle_match_session
from Service.plate_video_io import InvalidVideoError

router = APIRouter(prefix='/vehicle-match', tags=['번호판 주차 매칭'])


@router.post('/{session_id}/scan', summary='번호판 스캔 및 세션 큐 등록')
def scan_plates(
    session_id: str,
    file: Annotated[UploadFile, File(description='번호판 스캔 영상')],
    step: Annotated[int, Query(ge=1, description='분석할 프레임 간격')] = 1,
) -> plate_scan_service.PlateScanReport:
    try:
        return plate_scan_service.scan_uploaded_video(session_id, file.file, file.filename, step)
    except InvalidVideoError as error:
        raise HTTPException(400, str(error)) from error
    except vehicle_match_session.SessionBusyError as error:
        raise HTTPException(409, str(error)) from error
    except plate_service.PlateModelUnavailableError as error:
        raise HTTPException(503, str(error)) from error
