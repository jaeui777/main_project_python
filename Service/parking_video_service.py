# ~~ Wook 영상 분석에서 주차면 모델이 없을 때 slot.onnx를 사용하고 영상 입력을 검증한다.
"""Wook의 영상 분석 서비스.

주차면 검출과 차량 추적으로 점유 및 주차 이력을 계산하고, 표시를 입힌 MP4를 저장한다.
"""

from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from math import dist, isfinite
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from threading import Lock
from typing import BinaryIO, Literal
from uuid import UUID, uuid4

import cv2
import numpy as np
from pydantic import BaseModel, Field

from Service import parking_seat_service
from Service.plate_video_io import InvalidVideoError, open_video

ROOT = Path(__file__).resolve().parents[1]
PARKING_MODEL = ROOT / "model" / "best.onnx"
VEHICLE_MODEL = ROOT / "model" / "yolo26l-seg.onnx"
LEGACY_RESULT_DIR = ROOT / "runs" / "parking"
RESULT_DIR = ROOT / "assets" / "runs" / "parking"
VEHICLE_CLASSES = [2, 3, 5, 7]
PARKING_CLASS_ID, PARKING_IMGSZ, PARKING_CONF = 0, 640, 0.35
DUP_OVERLAP, MIN_OVERLAP = 0.65, 0.15
SCAN_INTERVAL, MAX_SCAN_FRAMES = 2.0, 16
SAMPLE_INTERVAL, PARKING_SEC, LOST_GRACE, MOVE_PX, EPS = 1.0, 3.0, 0.3, 7.0, 1e-6
MATCH_PARKING_SEC, MATCH_LOST_GRACE, MATCH_RELINK_LIMIT = 2.0, 0.2, 1.0
MATCH_MIN_OBSERVED_SEC, DUPLICATE_TRACK_IOU = 0.5, 0.75
WRONG_MSG = "잘못 주차 되었습니다"
COLOR_AVAIL, COLOR_OCC, COLOR_TRACK = (0, 200, 0), (0, 0, 255), (255, 190, 0)
TRACKING_LOCK = Lock()

Point = tuple[float, float]
Box = tuple[float, float, float, float]
Detection = tuple[int, Box, Point, frozenset[str]]


class ParkingEvent(BaseModel):
    vehicle_id: int
    parking_space_id: str


class ParkingReport(BaseModel):
    vehicle_ids: list[int]
    parking_space_ids: list[str]
    parking_space_polygons: dict[str, list[tuple[int, int]]]
    parking_history: list[ParkingEvent]
    available_space_ids: list[str]
    unavailable_space_ids: list[str]
    wrong_parking_count: int
    wrong_parking_message: str | None


class TrackingGap(BaseModel):
    last_seen_sec: float
    duration_sec: float
    recovered: bool
    exceeded_grace: bool


class TrackedVehicle(BaseModel):
    vehicle_id: int
    track_ids: list[int]
    first_frame: int
    last_frame: int
    first_seen_sec: float
    last_seen_sec: float
    last_box: Box
    parking_status: Literal["PARKED", "NOT_PARKED", "WRONG_PARKING"] = "NOT_PARKED"
    parking_space_ids: list[str] = Field(default_factory=list)
    stationary_sec: float = 0.0
    tracking_status: Literal["TRACKED", "RECOVERED", "LOST"] = "TRACKED"
    tracking_gaps: list[TrackingGap] = Field(default_factory=list)
    identity_uncertain: bool = False
    possible_vehicle_ids: list[int] = Field(default_factory=list)


@dataclass
class VehicleState:
    candidate_spaces: frozenset[str] = frozenset()
    occupied_spaces: frozenset[str] = frozenset()
    confirmed_spaces: frozenset[str] = frozenset()
    anchor: Point = (0, 0)
    still_since: float = 0.0
    last_sample: float = 0.0
    tracker_id: int = -1
    last_seen: float = 0.0
    last_point: Point = (0, 0)
    last_box: Box = (0, 0, 0, 0)
    missing_since: float | None = None

    def update(
        self, point: Point, spaces: frozenset[str], t: float, *,
        parking_sec: float = PARKING_SEC, sample_interval: float = SAMPLE_INTERVAL,
    ) -> bool:
        self.occupied_spaces &= spaces
        if not self.occupied_spaces:
            self.confirmed_spaces = frozenset()
        if spaces != self.candidate_spaces:
            self.candidate_spaces, self.anchor = spaces, point
            self.still_since = self.last_sample = t
            return False
        if not spaces or t - self.last_sample < sample_interval - EPS:
            return False
        self.last_sample = t
        if dist(point, self.anchor) >= MOVE_PX:
            self.anchor, self.still_since = point, t
        # 같은 주차면에서 차량이 정해진 시간 동안 멈춰 있으면 점유를 확정한다.
        if t - self.still_since < parking_sec - EPS:
            return False
        new_event = self.confirmed_spaces != spaces
        self.confirmed_spaces = self.occupied_spaces = spaces
        return new_event


class _ArrivalObservations:
    def __init__(
        self, on_arrival: Callable[[int, tuple[int, ...]], None] | None,
        on_update: Callable[[list[TrackedVehicle]], None] | None = None,
    ):
        self.on_arrival = on_arrival
        self.on_update = on_update
        self.vehicles: dict[int, TrackedVehicle] = {}
        self.missing_since: dict[int, float] = {}
        self.observed_frames: Counter[int] = Counter()

    def observe(
        self, vehicle_id: int, state: VehicleState, frame_number: int,
        possible_ids: tuple[int, ...], uncertain_relink: bool,
    ) -> None:
        t = state.last_seen
        self.observed_frames[vehicle_id] += 1
        vehicle = self.vehicles.get(vehicle_id)
        if vehicle is None:
            vehicle = TrackedVehicle(
                vehicle_id=vehicle_id,
                track_ids=[state.tracker_id],
                first_frame=frame_number,
                last_frame=frame_number,
                first_seen_sec=round(t, 3),
                last_seen_sec=round(t, 3),
                last_box=state.last_box,
                identity_uncertain=bool(possible_ids),
                possible_vehicle_ids=list(possible_ids),
            )
            self.vehicles[vehicle_id] = vehicle
        else:
            missing_since = self.missing_since.pop(vehicle_id, None)
            id_changed = vehicle.track_ids[-1] != state.tracker_id
            if missing_since is not None or id_changed:
                duration = t - missing_since if missing_since is not None else 0.0
                vehicle.tracking_gaps.append(self._gap(vehicle, duration, recovered=True))
                vehicle.tracking_status = "RECOVERED"
            if id_changed:
                vehicle.track_ids.append(state.tracker_id)
            vehicle.last_frame = frame_number
            vehicle.last_seen_sec = round(t, 3)
            vehicle.last_box = state.last_box
            vehicle.identity_uncertain |= uncertain_relink

        stationary = t - state.still_since if state.candidate_spaces else 0.0
        confirmed = (
            state.confirmed_spaces
            if stationary >= MATCH_PARKING_SEC - EPS and state.confirmed_spaces == state.candidate_spaces
            else frozenset()
        )
        vehicle.stationary_sec = round(stationary, 3)
        vehicle.parking_space_ids = sorted(confirmed)
        if len(confirmed) == 1:
            vehicle.parking_status = "PARKED"
        elif confirmed:
            vehicle.parking_status = "WRONG_PARKING"
        else:
            vehicle.parking_status = "NOT_PARKED"

    def _confirmed(self, t: float, frame_interval: float) -> dict[int, TrackedVehicle]:
        # 완료 전후에 같은 누적 관측 기준과 최초 관측 순서를 적용한다.
        confirmed = {
            vid: vehicle for vid, vehicle in self.vehicles.items()
            if (self.observed_frames[vid] - 1) * frame_interval >= MATCH_MIN_OBSERVED_SEC - EPS
        }
        for vid, vehicle in confirmed.items():
            updates = {}
            if vehicle.possible_vehicle_ids:
                updates['possible_vehicle_ids'] = [
                    candidate for candidate in vehicle.possible_vehicle_ids if candidate in confirmed
                ]
            since = self.missing_since.get(vid)
            if since is not None and t - since > MATCH_LOST_GRACE + EPS:
                updates['tracking_status'] = 'LOST'
                updates['tracking_gaps'] = [*vehicle.tracking_gaps, self._gap(vehicle, t - since, recovered=False)]
            if updates:
                confirmed[vid] = vehicle.model_copy(update=updates)
        return confirmed

    def publish(self, t: float, frame_interval: float) -> None:
        if self.on_update is not None:
            self.on_update(list(self._confirmed(t, frame_interval).values()))

    def finish(self, end_sec: float, frame_interval: float) -> None:
        self.vehicles = self._confirmed(end_sec, frame_interval)
        if self.on_arrival is not None:
            for vid, vehicle in self.vehicles.items():
                self.on_arrival(vid, tuple(vehicle.possible_vehicle_ids))
        if self.on_update is not None:
            self.on_update(list(self.vehicles.values()))

    @staticmethod
    def _gap(vehicle: TrackedVehicle, duration: float, *, recovered: bool) -> TrackingGap:
        return TrackingGap(
            last_seen_sec=vehicle.last_seen_sec,
            duration_sec=round(duration, 3),
            recovered=recovered,
            exceeded_grace=duration > MATCH_LOST_GRACE + EPS,
        )


def detect_parking_spaces(
    video_path: Path, model, *, checkpoint: Callable[[], None] | None = None,
) -> dict[str, np.ndarray]:
    obs: list[tuple[float, float, np.ndarray]] = []
    # slot.onnx에서는 처음부터 차 있는 주차면도 분석 대상에 포함한다.
    classes = [0, 1] if model.task == "detect" else [PARKING_CLASS_ID]
    cap = open_video(video_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        n = max(1, int(frame_count)) if isfinite(frame_count) else 1
        interval = round(fps * SCAN_INTERVAL) if isfinite(fps) else 1
        step = max(1, interval, (n + MAX_SCAN_FRAMES - 1) // MAX_SCAN_FRAMES)
        for i in range(0, n, step):
            if checkpoint is not None:
                checkpoint()
            if i:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            res = model.predict(
                frame, imgsz=PARKING_IMGSZ, classes=classes,
                conf=PARKING_CONF, device="cpu", verbose=False,
            )[0]
            for conf, contour in parking_seat_service.scored_parking_contours(res, model.task):
                if len(contour) >= 3:
                    poly = cv2.convexHull(np.asarray(contour, dtype=np.float32))
                    area = cv2.contourArea(poly)
                    if area > 0:
                        obs.append((conf, area, poly))
    finally:
        cap.release()

    # 샘플 프레임마다 다시 잡힌 주차면은 겹치는 면적을 기준으로 하나만 남긴다.
    unique: list[tuple[float, np.ndarray]] = []
    for _, area, poly in sorted(obs, key=lambda x: x[0], reverse=True):
        if not any(
            cv2.intersectConvexConvex(poly, ex)[0] >= DUP_OVERLAP * min(area, ex_area)
            for ex_area, ex in unique
        ):
            unique.append((area, poly))

    polys = sorted((p for _, p in unique), key=lambda p: tuple(p.reshape(-1, 2).mean(axis=0)[::-1]))
    return {f"P{i:02d}": p for i, p in enumerate(polys, 1)}


def occupied_candidates(box: tuple[float, float, float, float], spaces: dict[str, np.ndarray]) -> frozenset[str]:
    x1, y1, x2, y2 = box
    # 차량 상부가 뒤쪽 칸을 가려도 차체 하단과 겹치는 면적만 계산한다.
    top = y2 - (y2 - y1) / 4
    fp = np.array([(x1, top), (x2, top), (x2, y2), (x1, y2)], dtype=np.float32)
    min_area = cv2.contourArea(fp) * MIN_OVERLAP
    overlaps = [
        (area, sid, clipped)
        for sid, poly in spaces.items()
        for area, clipped in [cv2.intersectConvexConvex(fp, poly)]
        if clipped is not None and area > 0 and area >= min_area
    ]
    occupied: list[str] = []
    for area, sid, clipped in sorted(overlaps, key=lambda x: x[0], reverse=True):
        # 주차면끼리 겹치는 부분을 서로 다른 칸의 점유로 중복 계산하지 않는다.
        shared = max((cv2.intersectConvexConvex(clipped, spaces[o])[0] for o in occupied), default=0.0)
        if area - shared >= min_area:
            occupied.append(sid)
    return frozenset(occupied)


def draw_vehicle(frame, box, vid: int, st: VehicleState) -> None:
    x1, y1, x2, y2 = map(round, box)
    label, color = f"ID {vid}", COLOR_TRACK
    if st.occupied_spaces:
        color = COLOR_OCC
        status = (
            ("INCORRECT PARKING" if len(st.confirmed_spaces) > 1 else "PARKED")
            if st.occupied_spaces == st.confirmed_spaces == st.candidate_spaces
            else "MOVING"
        )
        label = f"{label} | {status}"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def draw_parking_spaces(frame: np.ndarray, outlines: dict[str, np.ndarray], unavailable: set[str]) -> None:
    for sid, poly in outlines.items():
        occ = sid in unavailable
        color = COLOR_OCC if occ else COLOR_AVAIL
        label = f"{sid}: {'OCCUPIED' if occ else 'AVAILABLE'}"
        x, y = poly.reshape(-1, 2).mean(axis=0).astype(int)
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0][0]
        cv2.polylines(frame, [poly], True, color, 2)
        cv2.putText(frame, label, (max(0, x - tw // 2), y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def set_end2end(predictor) -> None:
    meta = getattr(predictor.model, "metadata", None) or {}
    if str(meta.get("end2end", False)).lower() == "true":
        predictor.model.end2end = True


def _box_iou(box: Box, other: Box) -> float:
    x1, y1, x2, y2 = box
    ox1, oy1, ox2, oy2 = other
    overlap = max(0.0, min(x2, ox2) - max(x1, ox1)) * max(0.0, min(y2, oy2) - max(y1, oy1))
    area = (x2 - x1) * (y2 - y1) + (ox2 - ox1) * (oy2 - oy1) - overlap
    return overlap / area if area > 0 else 0.0


def _group_arrival_detections(
    detections: list[Detection], tracker_to_vehicle: dict[int, int], states: dict[int, VehicleState],
) -> list[Detection]:
    active: dict[int, Detection] = {}
    new: list[Detection] = []
    for detection in detections:
        tid = detection[0]
        vid = tracker_to_vehicle.get(tid)
        if vid is None:
            new.append(detection)
        elif vid not in active or (vid in states and states[vid].tracker_id == tid):
            active[vid] = detection

    # 같은 차를 가리키는 복수의 ID 중 직전 프레임에 사용한 ID를 우선한다.
    representatives = list(active.values())
    for detection in new:
        # 잠깐 겹쳤다가 갈라지는 실제 차량은 검출이 분리되는 프레임부터 추적한다.
        if not any(_box_iou(detection[1], existing[1]) >= DUPLICATE_TRACK_IOU for existing in representatives):
            representatives.append(detection)
    representatives.sort(key=lambda detection: (detection[2][0], detection[0]))
    return representatives


def _relink_candidates(
    box: Box, point: Point, spaces: frozenset[str], lost: dict[int, VehicleState],
    t: float, match_arrivals: bool,
) -> list[int]:
    if not match_arrivals:
        return [
            vid for vid, state in lost.items()
            if state.candidate_spaces == spaces and dist(point, state.last_point) < MOVE_PX
        ]

    short, long = [], []
    for vid, state in lost.items():
        ox1, oy1, ox2, oy2 = state.last_box
        iou = _box_iou(box, state.last_box)
        distance = dist(point, state.last_point)
        same_spaces = state.candidate_spaces == spaces
        gap = t - state.missing_since if state.missing_since is not None else 0.0
        if gap <= MATCH_LOST_GRACE + EPS:
            # 짧게 가린 차량은 차체 크기에 비례한 이동을 허용하되 후보가 하나일 때 연결한다.
            if distance <= max(MOVE_PX, 0.3 * max(ox2 - ox1, oy2 - oy1)) and (same_spaces or iou >= 0.3):
                short.append(vid)
        elif same_spaces and iou >= 0.6:
            # 오래 가린 차량은 마지막 위치가 충분히 겹칠 때만 잠정 연결한다.
            long.append(vid)
    return short or long


def analyze_parking(video_path: Path, output_path: Path) -> ParkingReport:
    return _analyze_parking(video_path, output_path)


def analyze_vehicle_arrivals(
    video_path: Path, on_arrival: Callable[[int, tuple[int, ...]], None] | None = None, *,
    on_update: Callable[[list[TrackedVehicle]], None] | None = None,
    on_ready: Callable[[], None] | None = None,
    checkpoint: Callable[[], None] | None = None,
) -> list[TrackedVehicle]:
    """영상에서 확인한 차량의 최초 관측 순서로 콜백을 호출하고 추적 결과를 반환한다."""
    arrivals = _ArrivalObservations(on_arrival, on_update)
    _analyze_parking(video_path, None, arrivals, on_ready=on_ready, checkpoint=checkpoint)
    return list(arrivals.vehicles.values())


def _analyze_parking(
    video_path: Path, output_path: Path | None, arrivals: _ArrivalObservations | None = None,
    *, on_ready: Callable[[], None] | None = None, checkpoint: Callable[[], None] | None = None,
) -> ParkingReport:
    from ultralytics import YOLO

    states: dict[int, VehicleState] = {}
    t2v: dict[int, int] = {}
    vids: set[int] = set()
    history: list[ParkingEvent] = []
    wrong_vids: set[int] = set()
    unavailable: set[str] = set()
    match_arrivals = arrivals is not None

    # ByteTrack의 전역 추적 ID가 다른 영상 분석 중 재설정되지 않도록 한다.
    with ExitStack() as stack:
        if checkpoint is None:
            stack.enter_context(TRACKING_LOCK)
        else:
            while not TRACKING_LOCK.acquire(timeout=0.1):
                checkpoint()
            stack.callback(TRACKING_LOCK.release)
            checkpoint()
        cap = open_video(video_path)
        stack.callback(cap.release)
        try:
            ok, frame = cap.read()
        except cv2.error as error:
            raise InvalidVideoError("영상 프레임을 읽을 수 없어요.") from error
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not ok or frame is None or not isfinite(fps) or fps <= 0:
            raise InvalidVideoError("영상 프레임 또는 FPS를 읽을 수 없어요.")
        if not VEHICLE_MODEL.is_file():
            raise FileNotFoundError(f"차량 추적 모델이 없어요: {VEHICLE_MODEL}")

        parking_model = PARKING_MODEL if PARKING_MODEL.is_file() else parking_seat_service.DEFAULT_MODEL
        options = {'checkpoint': checkpoint} if checkpoint is not None else {}
        spaces = detect_parking_spaces(video_path, parking_seat_service.load_parking_model(parking_model), **options)
        outlines = {sid: np.rint(p).astype(np.int32) for sid, p in spaces.items()}
        dt = 1 / fps
        writer = None
        if output_path is not None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            stack.callback(writer.release)
            if not writer.isOpened():
                raise OSError("주차 분석 결과 영상을 저장할 수 없어요.")

        vmodel = YOLO(str(VEHICLE_MODEL), task="segment")
        vmodel.add_callback("on_predict_start", set_end2end)
        t = -dt
        frame_number = 0
        if on_ready is not None:
            on_ready()

        while ok and frame is not None:
            if checkpoint is not None:
                checkpoint()
            frame_number += 1
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            t = ts if isfinite(ts) and ts > t else t + dt
            boxes = vmodel.track(
                frame, tracker="bytetrack.yaml", persist=True, classes=VEHICLE_CLASSES,
                imgsz=640, device="cpu", verbose=False,
            )[0].boxes
            dets: list[Detection] = []
            if boxes is not None and boxes.id is not None:
                for tid, box in zip(boxes.id.int().cpu().tolist(), boxes.xyxy.cpu().tolist()):
                    point = ((box[0] + box[2]) / 2, box[3])
                    dets.append((tid, tuple(box), point, occupied_candidates(box, spaces)))
            if match_arrivals:
                dets = _group_arrival_detections(dets, t2v, states)

            # 짧게 사라진 뒤 같은 칸 근처에 다시 나타난 차량은 기존 ID로 연결한다.
            seen = {t2v[tid] for tid, *_ in dets if tid in t2v}
            if match_arrivals:
                lost = {
                    vid: st for vid, st in states.items()
                    if vid not in seen and (
                        st.missing_since is None or t - st.missing_since <= MATCH_RELINK_LIMIT + EPS
                    )
                }
            else:
                lost = {vid: st for vid, st in states.items() if vid not in seen and t - st.last_seen <= LOST_GRACE + EPS}
            cands = {
                tid: _relink_candidates(box, pt, sids, lost, t, match_arrivals)
                for tid, box, pt, sids in dets
                if tid not in t2v
            }
            counts = Counter(vid for ms in cands.values() for vid in ms)

            vis: dict[int, VehicleState] = {}
            for tid, box, pt, sids in dets:
                vid = t2v.get(tid)
                possible_ids: tuple[int, ...] = ()
                uncertain_relink = False
                if vid is None:
                    ms = cands[tid]
                    if len(ms) == 1 and counts[ms[0]] == 1:
                        vid = ms[0]
                        previous = states[vid]
                        # 매칭 영상은 이전 추적 ID가 재등장해도 같은 차량으로 분류한다.
                        if not match_arrivals:
                            t2v.pop(previous.tracker_id, None)
                        uncertain_relink = (
                            match_arrivals and previous.missing_since is not None
                            and t - previous.missing_since > MATCH_LOST_GRACE + EPS
                        )
                    else:
                        vid = max(vids) + 1 if tid in vids else tid
                        possible_ids = tuple(sorted(ms))
                    t2v[tid] = vid

                st = states.get(vid) or VehicleState()
                if st.missing_since is not None:
                    gap = t - (st.missing_since if match_arrivals else st.last_seen)
                    grace = MATCH_LOST_GRACE if match_arrivals else LOST_GRACE
                    if gap > grace + EPS:
                        st = VehicleState()
                    else:
                        st.still_since += gap
                        st.last_sample += gap
                        st.missing_since = None

                if st.update(
                    pt, sids, t,
                    parking_sec=MATCH_PARKING_SEC if match_arrivals else PARKING_SEC,
                    sample_interval=0.0 if match_arrivals else SAMPLE_INTERVAL,
                ):
                    if len(st.occupied_spaces) == 1:
                        history.append(ParkingEvent(vehicle_id=vid, parking_space_id=next(iter(st.occupied_spaces))))
                    else:
                        wrong_vids.add(vid)

                st.tracker_id, st.last_seen, st.last_point, st.last_box = tid, t, pt, box
                vids.add(vid)
                vis[vid] = st
                if arrivals is not None:
                    arrivals.observe(vid, st, frame_number, possible_ids, uncertain_relink)
                if writer is not None:
                    draw_vehicle(frame, box, vid, st)

            for vid, st in lost.items():
                if vid not in vis:
                    if st.missing_since is None:
                        st.missing_since = t
                        if arrivals is not None:
                            arrivals.missing_since[vid] = t
                    if not match_arrivals or t - st.missing_since <= MATCH_LOST_GRACE + EPS:
                        vis[vid] = st

            states = (lost | vis) if match_arrivals else vis
            unavailable = {sid for st in vis.values() for sid in st.occupied_spaces}
            if arrivals is not None:
                arrivals.publish(t, dt)
            if writer is not None:
                draw_parking_spaces(frame, outlines, unavailable)
                writer.write(frame)
            try:
                ok, frame = cap.read()
            except cv2.error as error:
                raise InvalidVideoError("영상 프레임을 읽을 수 없어요.") from error

        if arrivals is not None:
            arrivals.finish(t + dt, dt)

    return ParkingReport(
        vehicle_ids=sorted(vids),
        parking_space_ids=list(spaces),
        parking_space_polygons={sid: p.reshape(-1, 2).tolist() for sid, p in outlines.items()},
        parking_history=history,
        available_space_ids=[sid for sid in spaces if sid not in unavailable],
        unavailable_space_ids=[sid for sid in spaces if sid in unavailable],
        wrong_parking_count=len(wrong_vids),
        wrong_parking_message=WRONG_MSG if wrong_vids else None,
    )


def result_video_path(video_id: UUID) -> Path:
    path = RESULT_DIR / f"{video_id}.mp4"
    legacy_path = LEGACY_RESULT_DIR / path.name
    return legacy_path if not path.is_file() and legacy_path.is_file() else path


def analyze_uploaded_video(source: BinaryIO) -> tuple[UUID, ParkingReport]:
    """업로드를 임시 파일로 열고 분석이 끝난 영상만 다운로드 경로에 저장한다."""
    video_id = uuid4()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RESULT_DIR) as directory:
        directory = Path(directory)
        input_path = directory / "input.mp4"
        output_path = directory / "annotated.mp4"
        with input_path.open("wb") as stream:
            copyfileobj(source, stream)
        report = analyze_parking(input_path, output_path)
        output_path.replace(RESULT_DIR / f"{video_id}.mp4")
    return video_id, report
