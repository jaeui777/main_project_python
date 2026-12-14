"""주차 영상의 차량 등장 순서와 세션의 번호판 스캔 결과를 연결한다."""

from typing import BinaryIO, Literal

from pydantic import BaseModel

from Service import parking_video_service, vehicle_match_session
from Service.plate_video_io import stage_video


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


def match_video(session_id: str, file: BinaryIO, filename: str | None) -> ParkingMatchResponse:
    with vehicle_match_session.parking_session(session_id) as queue, stage_video(file, filename) as path:
        assigned: dict[int, vehicle_match_session.ScanSlot | None] = {}

        def assign_plate(vehicle_id: int, possible_vehicle_ids: tuple[int, ...]) -> None:
            if vehicle_id not in assigned:
                assigned[vehicle_id] = None if possible_vehicle_ids else queue.take()

        tracked = parking_video_service.analyze_vehicle_arrivals(path, assign_plate)
        tracked_by_id = {vehicle.vehicle_id: vehicle for vehicle in tracked}
        matches: dict[int, str] = {}
        vehicles: list[VehicleMatch] = []
        for entry_order, (vehicle_id, slot) in enumerate(assigned.items(), 1):
            vehicle = tracked_by_id[vehicle_id]
            if vehicle.possible_vehicle_ids:
                status, result = "TRACK_UNCERTAIN", "error"
            elif slot is None:
                status, result = "QUEUE_EMPTY", "unmatched"
            else:
                status, result = ("MATCHED" if slot.plate else "OCR_ERROR"), slot.result

            matches[entry_order] = result
            vehicles.append(VehicleMatch(
                **vehicle.model_dump(),
                entry_order=entry_order,
                track_id=vehicle.track_ids[-1],
                scan_order=slot.order if slot else None,
                plate=slot.plate if slot else None,
                match_status=status,
                parking_result=_PARKING_LABELS[vehicle.parking_status],
            ))

        return ParkingMatchResponse(
            session_id=session_id,
            matches=matches,
            vehicles=vehicles,
            remaining_plates={slot.order: slot.result for slot in queue.slots},
        )
