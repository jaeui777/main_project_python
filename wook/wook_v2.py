from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from math import dist, isfinite
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated
from uuid import UUID, uuid4

import cv2
import numpy as np
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
PARKING_MODEL = ROOT / "model" / "best.onnx"
VEHICLE_MODEL = ROOT / "model" / "yolo26l-seg.onnx"
RESULT_DIR = ROOT / "runs" / "parking"
VEHICLE_CLASSES = [2, 3, 5, 7]
PARKING_CLASS_ID, PARKING_IMGSZ, PARKING_CONF = 0, 640, 0.35
DUP_OVERLAP, MIN_OVERLAP = 0.65, 0.15
SCAN_INTERVAL, MAX_SCAN_FRAMES = 2.0, 16
SAMPLE_INTERVAL, PARKING_SEC, LOST_GRACE, MOVE_PX, EPS = 1.0, 3.0, 0.3, 7.0, 1e-6
WRONG_MSG = "잘못 주차 되었습니다"
COLOR_AVAIL, COLOR_OCC, COLOR_TRACK = (0, 200, 0), (0, 0, 255), (255, 190, 0)
TRACKING_LOCK = Lock()

Point = tuple[float, float]
app = FastAPI(title="자동 주차면 인식 API", docs_url="/swagger")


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


class ParkingResponse(ParkingReport):
    video_id: UUID
    video_url: str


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
    missing: bool = False

    def update(self, point: Point, spaces: frozenset[str], t: float) -> bool:
        self.occupied_spaces &= spaces
        if not self.occupied_spaces:
            self.confirmed_spaces = frozenset()
        if spaces != self.candidate_spaces:
            self.candidate_spaces, self.anchor = spaces, point
            self.still_since = self.last_sample = t
            return False
        if not spaces or t - self.last_sample < SAMPLE_INTERVAL - EPS:
            return False
        self.last_sample = t
        if dist(point, self.anchor) >= MOVE_PX:
            self.anchor, self.still_since = point, t
        if t - self.still_since < PARKING_SEC - EPS:
            return False
        new_event = self.confirmed_spaces != spaces
        self.confirmed_spaces = self.occupied_spaces = spaces
        return new_event


def detect_parking_spaces(video_path: Path, model) -> dict[str, np.ndarray]:
    obs: list[tuple[float, float, np.ndarray]] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        step = max(1, round(fps * SCAN_INTERVAL), (n + MAX_SCAN_FRAMES - 1) // MAX_SCAN_FRAMES)
        for i in range(0, n, step):
            if i:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok:
                continue
            res = model.predict(
                frame, imgsz=PARKING_IMGSZ, classes=[PARKING_CLASS_ID],
                conf=PARKING_CONF, device="cpu", verbose=False,
            )[0]
            if res.masks is None:
                continue
            for conf, contour in zip(res.boxes.conf.cpu().tolist(), res.masks.xy):
                if len(contour) >= 3:
                    poly = cv2.convexHull(np.asarray(contour, dtype=np.float32))
                    area = cv2.contourArea(poly)
                    if area > 0:
                        obs.append((conf, area, poly))
    finally:
        cap.release()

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


def analyze_parking(video_path: Path, output_path: Path) -> ParkingReport:
    from ultralytics import YOLO

    states: dict[int, VehicleState] = {}
    t2v: dict[int, int] = {}
    vids: set[int] = set()
    history: list[ParkingEvent] = []
    wrong_vids: set[int] = set()
    unavailable: set[str] = set()

    with TRACKING_LOCK, ExitStack() as stack:
        spaces = detect_parking_spaces(video_path, YOLO(str(PARKING_MODEL), task="segment"))
        outlines = {sid: np.rint(p).astype(np.int32) for sid, p in spaces.items()}

        cap = cv2.VideoCapture(str(video_path))
        stack.callback(cap.release)
        ok, frame = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS)
        dt = 1 / fps
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        stack.callback(writer.release)

        vmodel = YOLO(str(VEHICLE_MODEL), task="segment")
        vmodel.add_callback("on_predict_start", set_end2end)
        t = -dt

        while ok:
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            t = ts if isfinite(ts) and ts > t else t + dt
            boxes = vmodel.track(
                frame, tracker="bytetrack.yaml", persist=True, classes=VEHICLE_CLASSES,
                imgsz=640, device="cpu", verbose=False,
            )[0].boxes
            dets = []
            if boxes is not None and boxes.id is not None:
                for tid, box in zip(boxes.id.int().cpu().tolist(), boxes.xyxy.cpu().tolist()):
                    dets.append((tid, box, ((box[0] + box[2]) / 2, box[3]), occupied_candidates(box, spaces)))

            seen = {t2v[tid] for tid, *_ in dets if tid in t2v}
            lost = {vid: st for vid, st in states.items() if vid not in seen and t - st.last_seen <= LOST_GRACE + EPS}
            cands = {
                tid: [
                    vid for vid, st in lost.items()
                    if st.candidate_spaces == sids and dist(pt, st.last_point) < MOVE_PX
                ]
                for tid, _, pt, sids in dets
                if tid not in t2v
            }
            counts = Counter(vid for ms in cands.values() for vid in ms)

            vis: dict[int, VehicleState] = {}
            for tid, box, pt, sids in dets:
                vid = t2v.get(tid)
                if vid is None:
                    ms = cands[tid]
                    if len(ms) == 1 and counts[ms[0]] == 1:
                        vid = ms[0]
                        t2v.pop(states[vid].tracker_id, None)
                    else:
                        vid = max(vids) + 1 if tid in vids else tid
                    t2v[tid] = vid

                st = states.get(vid) or VehicleState()
                if st.missing:
                    gap = t - st.last_seen
                    if gap > LOST_GRACE + EPS:
                        st = VehicleState()
                    else:
                        st.still_since += gap
                        st.last_sample += gap
                        st.missing = False

                if st.update(pt, sids, t):
                    if len(st.occupied_spaces) == 1:
                        history.append(ParkingEvent(vehicle_id=vid, parking_space_id=next(iter(st.occupied_spaces))))
                    else:
                        wrong_vids.add(vid)

                st.tracker_id, st.last_seen, st.last_point = tid, t, pt
                vids.add(vid)
                vis[vid] = st
                draw_vehicle(frame, box, vid, st)

            for vid, st in lost.items():
                if vid not in vis:
                    st.missing = True
                    vis[vid] = st

            states = vis
            unavailable = {sid for st in states.values() for sid in st.occupied_spaces}
            draw_parking_spaces(frame, outlines, unavailable)
            writer.write(frame)
            ok, frame = cap.read()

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


@app.post("/check", summary="영상에서 주차 상태 확인")
def check_parking(
    request: Request,
    video: Annotated[UploadFile, File(description="주차 상태를 확인할 영상", json_schema_extra={"format": "binary"})],
) -> ParkingResponse:
    video_id = uuid4()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RESULT_DIR) as d:
        inp, out = Path(d) / "input.mp4", Path(d) / "annotated.mp4"
        with inp.open("wb") as f:
            copyfileobj(video.file, f)
        report = analyze_parking(inp, out)
        out.replace(RESULT_DIR / f"{video_id}.mp4")
    return ParkingResponse(
        **report.model_dump(),
        video_id=video_id,
        video_url=str(request.url_for("download_video", video_id=video_id)),
    )


@app.get(
    "/check/{video_id}/video",
    summary="주차 상태 표시 영상 다운로드",
    response_class=FileResponse,
    responses={200: {"content": {"video/mp4": {"schema": {"type": "string", "format": "binary"}}}}},
)
def download_video(video_id: UUID) -> FileResponse:
    return FileResponse(RESULT_DIR / f"{video_id}.mp4", media_type="video/mp4", filename=f"parking-{video_id}.mp4")


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()