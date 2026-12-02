"""Track motion and parking state using the source video's elapsed time."""

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import math


Point = tuple[float, float]


class VehicleStatus(str, Enum):
    MOVING = "MOVING"
    STOPPING = "STOPPING"
    PARKED = "PARKED"


@dataclass(frozen=True)
class VehicleState:
    status: VehicleStatus
    stopped_seconds: float
    center: Point
    trail: tuple[Point, ...]
    displacement_px: float


@dataclass(frozen=True)
class ParkingEvent:
    track_id: int
    timestamp: float
    stopped_seconds: float


@dataclass
class _Vehicle:
    center: Point
    anchor: Point
    last_seen: float
    trail: deque[Point]
    status: VehicleStatus = VehicleStatus.STOPPING
    stopped_seconds: float = 0.0
    moving_until: float = 0.0
    missing: bool = False


class ParkingMonitor:
    """Evaluate each ByteTrack ID from consecutive decoded-frame observations."""

    def __init__(
        self,
        park_seconds: float = 7.0,
        tolerance_px: float = 4.0,
        tolerance_box_ratio: float = 0.025,
        smoothing_seconds: float = 0.25,
        max_gap_seconds: float = 0.75,
        expire_seconds: float = 3.0,
        trail_length: int = 120,
        moving_hold_seconds: float = 0.5,
    ) -> None:
        settings = (park_seconds, tolerance_px, tolerance_box_ratio, smoothing_seconds,
                    max_gap_seconds, expire_seconds, moving_hold_seconds)
        if any(not math.isfinite(value) or value < 0 for value in settings):
            raise ValueError("Parking settings must be finite and nonnegative.")
        if park_seconds <= 0 or trail_length < 1 or expire_seconds < max_gap_seconds:
            raise ValueError("Use positive parking time and trail length, and let expiry cover the gap.")

        self.park_seconds = park_seconds
        self.tolerance_px = tolerance_px
        self.tolerance_box_ratio = tolerance_box_ratio
        self.smoothing_seconds = smoothing_seconds
        self.max_gap_seconds = max_gap_seconds
        self.expire_seconds = expire_seconds
        self.trail_length = trail_length
        self.moving_hold_seconds = moving_hold_seconds
        self._vehicles: dict[int, _Vehicle] = {}
        self._last_timestamp = 0.0

    def update(
        self, timestamp: float, tracks: Mapping[int, Sequence[float]]
    ) -> tuple[dict[int, VehicleState], list[ParkingEvent]]:
        """Pass every decoded frame, including frames with an empty track mapping."""
        if not math.isfinite(timestamp) or timestamp < self._last_timestamp:
            raise ValueError("Frame timestamps must be finite and nondecreasing.")
        self._last_timestamp = timestamp

        expired = []
        for track_id, vehicle in self._vehicles.items():
            if track_id not in tracks:
                vehicle.missing = True
                if timestamp - vehicle.last_seen > self.expire_seconds:
                    expired.append(track_id)
        for track_id in expired:
            del self._vehicles[track_id]

        states = {}
        events = []
        for track_id, (x1, y1, x2, y2) in tracks.items():
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            vehicle = self._vehicles.get(track_id)
            displacement = 0.0
            if vehicle is None or (
                vehicle.missing and timestamp - vehicle.last_seen > self.max_gap_seconds
            ):
                vehicle = _Vehicle(center, center, timestamp, deque([center], maxlen=self.trail_length))
                self._vehicles[track_id] = vehicle
            else:
                previous_status = vehicle.status
                box_diagonal = math.hypot(x2 - x1, y2 - y1)
                tolerance = max(self.tolerance_px, box_diagonal * self.tolerance_box_ratio)
                displacement = self._observe(vehicle, center, timestamp, tolerance)
                if vehicle.status == VehicleStatus.PARKED and previous_status != VehicleStatus.PARKED:
                    events.append(ParkingEvent(track_id, timestamp, vehicle.stopped_seconds))

            states[track_id] = VehicleState(
                status=vehicle.status,
                stopped_seconds=0.0 if vehicle.status == VehicleStatus.MOVING else vehicle.stopped_seconds,
                center=center,
                trail=tuple(vehicle.trail),
                displacement_px=displacement,
            )
        return states, events

    def _observe(self, vehicle: _Vehicle, center: Point, timestamp: float, tolerance: float) -> float:
        delta = timestamp - vehicle.last_seen
        weight = -math.expm1(-delta / self.smoothing_seconds) if self.smoothing_seconds else 1.0
        filtered = (
            vehicle.center[0] + weight * (center[0] - vehicle.center[0]),
            vehicle.center[1] + weight * (center[1] - vehicle.center[1]),
        )

        # The anchor stays fixed throughout a stop candidate so slow drift accumulates.
        displacement = math.dist(vehicle.anchor, filtered)
        if displacement > tolerance:
            vehicle.anchor = filtered
            vehicle.stopped_seconds = 0.0
            vehicle.moving_until = timestamp + self.moving_hold_seconds
            vehicle.status = VehicleStatus.MOVING
        else:
            if not vehicle.missing:
                vehicle.stopped_seconds += delta
            if timestamp < vehicle.moving_until:
                vehicle.status = VehicleStatus.MOVING
            elif vehicle.stopped_seconds >= self.park_seconds - 1e-9:
                vehicle.status = VehicleStatus.PARKED
            else:
                vehicle.status = VehicleStatus.STOPPING

        vehicle.center = filtered
        vehicle.last_seen = timestamp
        vehicle.missing = False
        vehicle.trail.append(filtered)
        return displacement
