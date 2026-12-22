"""주차 영상의 차량 등장 순서와 세션의 번호판 스캔 결과를 연결한다."""

from collections.abc import Callable, Iterable, Iterator
from typing import BinaryIO, Literal

from pydantic import BaseModel

from Service import parking_video_service, vehicle_match_session
from Service.plate_video_io import VideoProgress, stage_video


_PARKING_LABELS = {
    "PARKED": "주차됨",
    "NOT_PARKED": "주차 안됨",
    "WRONG_PARKING": "주차 잘못됨",
}


class VehicleMatch(parking_video_service.TrackedVehicle):
    entry_order: int
    track_id: int
    scan_order: int | None
    plate: str | None
    match_status: Literal["MATCHED", "OCR_ERROR", "QUEUE_EMPTY", "TRACK_UNCERTAIN"]
    parking_result: str


class ParkingMatchResponse(BaseModel):
    session_id: str
    matches: dict[int, str]
    vehicles: list[VehicleMatch]
    remaining_plates: dict[int, str]


def _assign_plates(
    tracked: Iterable[parking_video_service.TrackedVehicle],
    take: Callable[[], vehicle_match_session.ScanSlot | None],
) -> Iterator[tuple[int, parking_video_service.TrackedVehicle, vehicle_match_session.ScanSlot | None]]:
    for order, vehicle in enumerate(tracked, 1):
        yield order, vehicle, None if vehicle.possible_vehicle_ids else take()


def _match_vehicle(
    entry_order: int, vehicle: parking_video_service.TrackedVehicle, slot: vehicle_match_session.ScanSlot | None,
) -> tuple[VehicleMatch, str]:
    if vehicle.possible_vehicle_ids:
        status, result = "TRACK_UNCERTAIN", "error"
    elif slot is None:
        status, result = "QUEUE_EMPTY", "unmatched"
    else:
        status, result = ("MATCHED" if slot.plate else "OCR_ERROR"), slot.result

    return VehicleMatch(
        **vehicle.model_dump(),
        entry_order=entry_order,
        track_id=vehicle.track_ids[-1],
        scan_order=slot.order if slot else None,
        plate=slot.plate if slot else None,
        match_status=status,
        parking_result=_PARKING_LABELS[vehicle.parking_status],
    ), result


def _publish_matches(queue: vehicle_match_session.PlateQueue, progress: VideoProgress):
    snapshot = queue.snapshot()
    published: dict[int, tuple] = {}

    def publish(tracked: list[parking_video_service.TrackedVehicle]) -> None:
        slots = iter(snapshot)
        for order, vehicle, slot in _assign_plates(tracked, lambda: next(slots, None)):
            signature = (
                order, slot, vehicle.parking_status, tuple(vehicle.parking_space_ids),
                tuple(vehicle.track_ids), vehicle.tracking_status, len(vehicle.tracking_gaps),
                vehicle.identity_uncertain, tuple(vehicle.possible_vehicle_ids),
            )
            if published.get(vehicle.vehicle_id) != signature:
                progress.vehicle(*_match_vehicle(order, vehicle, slot))
                published[vehicle.vehicle_id] = signature

    return publish


def match_video(
    session_id: str, file: BinaryIO, filename: str | None, *, progress: VideoProgress | None = None,
) -> ParkingMatchResponse:
    checkpoint = progress.checkpoint if progress is not None else None
    with vehicle_match_session.parking_session(session_id) as queue:
        with stage_video(file, filename, checkpoint=checkpoint) as path:
            if progress is None:
                tracked = parking_video_service.analyze_vehicle_arrivals(path)
            else:
                tracked = parking_video_service.analyze_vehicle_arrivals(
                    path, on_update=_publish_matches(queue, progress),
                    on_ready=progress.ready, checkpoint=checkpoint,
                )
        matches: dict[int, str] = {}
        vehicles: list[VehicleMatch] = []
        for entry_order, vehicle, slot in _assign_plates(tracked, queue.take):
            match, result = _match_vehicle(entry_order, vehicle, slot)
            matches[entry_order] = result
            vehicles.append(match)

        report = ParkingMatchResponse(
            session_id=session_id,
            matches=matches,
            vehicles=vehicles,
            remaining_plates={slot.order: slot.result for slot in queue.slots},
        )
        if checkpoint is not None:
            checkpoint()
    return report
