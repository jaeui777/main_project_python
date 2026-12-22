"""Recognize plate scan videos and queue one entry for each vehicle."""

from typing import BinaryIO

from pydantic import BaseModel

from Service import plate_service, vehicle_match_session
from Service.plate_video_io import VideoProgress


class ScanVehicle(BaseModel):
    order: int
    plate: str | None
    ocr_candidate: str | None
    ocr_status: str
    votes: int
    frames_read: int
    first_seen_sec: float
    last_read_sec: float


class PlateScanReport(BaseModel):
    session_id: str
    scan_results: dict[int, str]
    vehicles: list[ScanVehicle]


def scan_uploaded_video(
    session_id: str,
    source: BinaryIO,
    filename: str | None,
    step: int = plate_service.DEFAULT_STEP,
    *,
    progress: VideoProgress | None = None,
) -> PlateScanReport:
    scan_results: dict[int, str] = {}
    vehicles: list[ScanVehicle] = []
    with vehicle_match_session.scan_session(session_id) as scan:
        options = {'checkpoint': progress.checkpoint} if progress is not None else {}
        with plate_service.stream_video_results(source, filename, step, **options) as results:
            if progress is not None:
                progress.ready()
            for result in results:
                candidate = result['번호판']
                status = result['상태']
                plate = candidate if status == 'OK' else None
                slot = scan.append(plate)
                scan_results[slot.order] = slot.result
                vehicle = ScanVehicle(
                    order=slot.order,
                    plate=plate,
                    ocr_candidate=candidate,
                    ocr_status=status,
                    votes=result['표수'],
                    frames_read=result['읽은장수'],
                    first_seen_sec=result['처음초'],
                    last_read_sec=result['마지막초'],
                )
                vehicles.append(vehicle)
                if progress is not None:
                    progress.vehicle(vehicle, slot.result)
        report = PlateScanReport(
            session_id=session_id,
            scan_results=scan_results,
            vehicles=vehicles,
        )
        if progress is not None:
            progress.checkpoint()
    return report
