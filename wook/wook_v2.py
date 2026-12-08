"""Detect parking bays with best.onnx and check occupancy in a video."""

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
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARKING_MODEL_PATH = PROJECT_ROOT / "model" / "best.onnx"
# VEHICLE_MODEL_PATH = PROJECT_ROOT / "model" / "yolo11n.pt"
VEHICLE_MODEL_PATH = PROJECT_ROOT / "model" / "yolo26l-seg.onnx"
RESULT_DIR = PROJECT_ROOT / "runs" / "parking"
VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO car, motorcycle, bus, truck
PARKING_CLASS_ID = 0  # best.onnx: ParkingSpace
PARKING_INFERENCE_SIZE = 640
PARKING_CONFIDENCE = 0.35
DUPLICATE_PARKING_OVERLAP = 0.65
MIN_VEHICLE_FOOTPRINT_OVERLAP = 0.15
PARKING_SCAN_INTERVAL_SECONDS = 2.0
MAX_PARKING_SCAN_FRAMES = 16
SAMPLE_INTERVAL_SECONDS = 1.0
PARKING_SECONDS = 3.0
TRACK_LOST_GRACE_SECONDS = 0.3
MOVEMENT_THRESHOLD_PX = 7.0
WRONG_PARKING_MESSAGE = "잘못 주차 되었습니다"
AVAILABLE_COLOR = (0, 200, 0)
OCCUPIED_COLOR = (0, 0, 255)
TRACKING_COLOR = (255, 190, 0)
TIME_TOLERANCE = 1e-6

# ByteTrack은 초기화할 때 프로세스 전역 ID 카운터를 재설정한다.
TRACKING_LOCK = Lock()

Point = tuple[float, float]

app = FastAPI(title="자동 주차면 인식 API", docs_url="/swagger")

PARKING_DOCS_HTML = """
<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>주차 영상 검사</title>
  <style>
    :root { color-scheme: light dark; font-family: system-ui, sans-serif; }
    body { margin: 0; }
    main { max-width: 48rem; margin: 0 auto; padding: 2rem 1rem; }
    header { display: flex; align-items: baseline; justify-content: space-between; gap: 1rem; }
    h1 { margin: 0 0 1.5rem; font-size: 1.7rem; }
    label { display: block; margin-bottom: 0.5rem; font-weight: 650; }
    form > div { margin-bottom: 1.25rem; }
    button { padding: 0.55rem 1.1rem; font: inherit; cursor: pointer; }
    button:disabled { cursor: wait; }
    p { margin: 0.5rem 0; }
    #status { margin-top: 1rem; }
    pre { padding: 0.75rem; overflow: auto; background: color-mix(in srgb, CanvasText 8%, Canvas); }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>주차 영상 검사</h1>
      <a href="swagger">Swagger API 문서</a>
    </header>

    <form id="parking-form" action="check" method="post" enctype="multipart/form-data">
      <div>
        <label for="video">영상 파일</label>
        <input id="video" name="video" type="file" accept="video/*" required>
      </div>
      <button type="submit">주차 검사</button>
    </form>

    <p id="status" role="status"></p>
    <a id="download" hidden>결과 영상 다운로드</a>
    <pre id="result" hidden></pre>
  </main>

  <script>
    const form = document.getElementById("parking-form");
    const button = form.querySelector("button");
    const status = document.getElementById("status");
    const download = document.getElementById("download");
    const result = document.getElementById("result");

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      button.disabled = true;
      download.hidden = true;
      result.hidden = true;
      status.textContent = "주차면을 찾고 차량을 추적하고 있습니다.";

      try {
        const response = await fetch(form.action, {
          method: form.method,
          body: new FormData(form),
        });
        const isJson = response.headers.get("content-type")?.includes("application/json");
        const report = isJson ? await response.json() : await response.text();
        result.textContent = isJson ? JSON.stringify(report, null, 2) : report;
        result.hidden = false;
        if (response.ok) {
          download.href = report.video_url;
          download.hidden = false;
          status.textContent = "분석이 완료됐습니다.";
        } else {
          status.textContent = `검사 요청을 처리하지 못했습니다 (${response.status}).`;
        }
      } catch {
        status.textContent = "서버 응답을 받지 못했습니다.";
      } finally {
        button.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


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

    def update(self, point: Point, spaces: frozenset[str], video_time: float) -> bool:
        """Update occupancy and return whether a new parking event was confirmed."""
        self.occupied_spaces &= spaces
        if not self.occupied_spaces:
            self.confirmed_spaces = frozenset()

        if spaces != self.candidate_spaces:
            self.candidate_spaces = spaces
            self.anchor = point
            self.still_since = self.last_sample = video_time
            return False

        if not spaces or video_time - self.last_sample < SAMPLE_INTERVAL_SECONDS - TIME_TOLERANCE:
            return False

        self.last_sample = video_time
        if dist(point, self.anchor) >= MOVEMENT_THRESHOLD_PX:
            self.anchor = point
            self.still_since = video_time

        if video_time - self.still_since < PARKING_SECONDS - TIME_TOLERANCE:
            return False

        new_event = self.confirmed_spaces != spaces
        self.confirmed_spaces = self.occupied_spaces = spaces
        return new_event


def detect_parking_spaces(
    video_path: Path,
    model,
) -> dict[str, np.ndarray]:
    """Find parking bays in sampled frames and assign IDs for this video."""
    observations: list[tuple[float, float, np.ndarray]] = []
    with ExitStack() as resources:
        capture = cv2.VideoCapture(str(video_path))
        resources.callback(capture.release)
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        scan_step = max(
            1,
            round(fps * PARKING_SCAN_INTERVAL_SECONDS),
            (frame_count + MAX_PARKING_SCAN_FRAMES - 1) // MAX_PARKING_SCAN_FRAMES,
        )
        for frame_index in range(0, frame_count, scan_step):
            if frame_index:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                continue
            result = model.predict(
                frame,
                imgsz=PARKING_INFERENCE_SIZE,
                classes=[PARKING_CLASS_ID],
                conf=PARKING_CONFIDENCE,
                device="cpu",
                verbose=False,
            )[0]
            if result.masks is None:
                continue

            confidences = result.boxes.conf.cpu().tolist()
            for confidence, contour in zip(confidences, result.masks.xy):
                if len(contour) < 3:
                    continue
                polygon = cv2.convexHull(np.asarray(contour, dtype=np.float32))
                area = cv2.contourArea(polygon)
                if area > 0:
                    observations.append((confidence, area, polygon))

    unique: list[tuple[float, np.ndarray]] = []
    for _, area, polygon in sorted(observations, key=lambda item: item[0], reverse=True):
        if any(
            cv2.intersectConvexConvex(polygon, existing)[0]
            >= DUPLICATE_PARKING_OVERLAP * min(area, existing_area)
            for existing_area, existing in unique
        ):
            continue
        unique.append((area, polygon))

    polygons = [polygon for _, polygon in unique]
    polygons.sort(key=lambda polygon: tuple(polygon.reshape(-1, 2).mean(axis=0)[::-1]))
    return {f"P{number:02d}": polygon for number, polygon in enumerate(polygons, start=1)}


def occupied_candidates(
    box: tuple[float, float, float, float],
    spaces: dict[str, np.ndarray],
) -> frozenset[str]:
    x1, y1, x2, y2 = box
    # 차량 상부가 뒤쪽 주차면을 가리는 영향을 줄이기 위해 하단 1/4을 사용한다.
    base_top = y2 - (y2 - y1) / 4
    footprint = np.array(
        [(x1, base_top), (x2, base_top), (x2, y2), (x1, y2)],
        dtype=np.float32,
    )
    minimum_area = cv2.contourArea(footprint) * MIN_VEHICLE_FOOTPRINT_OVERLAP
    overlaps = []
    for space_id, polygon in spaces.items():
        area, clipped = cv2.intersectConvexConvex(footprint, polygon)
        if clipped is not None and area > 0 and area >= minimum_area:
            overlaps.append((area, space_id, clipped))

    occupied = []
    for area, space_id, clipped in sorted(overlaps, key=lambda item: item[0], reverse=True):
        # 자동 검출된 주차면끼리 겹치는 부분을 두 번째 면의 점유로 중복 계산하지 않는다.
        shared_area = max(
            (cv2.intersectConvexConvex(clipped, spaces[other_id])[0] for other_id in occupied),
            default=0.0,
        )
        if area - shared_area >= minimum_area:
            occupied.append(space_id)
    return frozenset(occupied)


def draw_vehicle(frame, box, vehicle_id: int, state: VehicleState) -> None:
    x1, y1, x2, y2 = map(round, box)
    label = f"ID {vehicle_id}"
    color = TRACKING_COLOR
    if state.occupied_spaces:
        color = OCCUPIED_COLOR
        status = "MOVING"
        if state.occupied_spaces == state.confirmed_spaces == state.candidate_spaces:
            status = "INCORRECT PARKING" if len(state.confirmed_spaces) > 1 else "PARKED"
        label = f"{label} | {status}"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        frame, label, (x1, max(18, y1 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
    )


def draw_parking_spaces(
    frame: np.ndarray,
    outlines: dict[str, np.ndarray],
    unavailable: set[str],
) -> None:
    for space_id, polygon in outlines.items():
        occupied = space_id in unavailable
        color = OCCUPIED_COLOR if occupied else AVAILABLE_COLOR
        label = f"{space_id}: {'OCCUPIED' if occupied else 'AVAILABLE'}"
        x, y = polygon.reshape(-1, 2).mean(axis=0).astype(int)
        (text_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.polylines(frame, [polygon], True, color, 2)
        cv2.putText(
            frame, label, (max(0, x - text_width // 2), y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
        )


def configure_end_to_end_segmentation(predictor) -> None:
    """Read the end-to-end flag used by newer ONNX exports."""
    backend = predictor.model
    metadata = getattr(backend, "metadata", None) or {}
    if str(metadata.get("end2end", False)).lower() == "true":
        backend.end2end = True


def analyze_parking(video_path: Path, output_path: Path) -> ParkingReport:
    """Detect parking bays, track vehicles, and write the annotated MP4."""
    from ultralytics import YOLO

    states: dict[int, VehicleState] = {}
    tracker_to_vehicle: dict[int, int] = {}
    vehicle_ids: set[int] = set()
    history: list[ParkingEvent] = []
    wrong_vehicle_ids: set[int] = set()
    unavailable: set[str] = set()

    with TRACKING_LOCK, ExitStack() as resources:
        parking_model = YOLO(str(PARKING_MODEL_PATH), task="segment")
        spaces = detect_parking_spaces(video_path, parking_model)
        outlines = {
            space_id: np.rint(polygon).astype(np.int32)
            for space_id, polygon in spaces.items()
        }

        capture = cv2.VideoCapture(str(video_path))
        resources.callback(capture.release)
        ok, frame = capture.read()
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_interval = 1 / fps
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height),
        )
        resources.callback(writer.release)

        vehicle_model = YOLO(str(VEHICLE_MODEL_PATH), task="segment")
        vehicle_model.add_callback("on_predict_start", configure_end_to_end_segmentation)
        video_time = -frame_interval

        while ok:
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            video_time = timestamp if isfinite(timestamp) and timestamp > video_time else video_time + frame_interval
            result = vehicle_model.track(
                frame, tracker="bytetrack.yaml", persist=True, classes=VEHICLE_CLASSES,
                imgsz=640, device="cpu", verbose=False,
            )[0]
            boxes = result.boxes
            detections = []

            if boxes is not None and boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()
                for tracker_id, box in zip(track_ids, boxes.xyxy.cpu().tolist()):
                    x1, _, x2, y2 = box
                    point = ((x1 + x2) / 2, y2)
                    detections.append((tracker_id, box, point, occupied_candidates(box, spaces)))

            seen_ids = {
                tracker_to_vehicle[tracker_id]
                for tracker_id, _, _, _ in detections
                if tracker_id in tracker_to_vehicle
            }
            recently_lost = {
                vehicle_id: state
                for vehicle_id, state in states.items()
                if vehicle_id not in seen_ids
                and video_time - state.last_seen <= TRACK_LOST_GRACE_SECONDS + TIME_TOLERANCE
            }

            # 새 추적 ID는 주차면 구성이 같고 위치가 가까운 차량과 비교한다.
            candidates = {
                tracker_id: [
                    vehicle_id
                    for vehicle_id, state in recently_lost.items()
                    if state.candidate_spaces == space_ids
                    and dist(point, state.last_point) < MOVEMENT_THRESHOLD_PX
                ]
                for tracker_id, _, point, space_ids in detections
                if tracker_id not in tracker_to_vehicle
            }
            match_counts = Counter(
                vehicle_id for matches in candidates.values() for vehicle_id in matches
            )

            visible_states = {}
            for tracker_id, box, point, space_ids in detections:
                vehicle_id = tracker_to_vehicle.get(tracker_id)
                if vehicle_id is None:
                    matches = candidates[tracker_id]
                    if len(matches) == 1 and match_counts[matches[0]] == 1:
                        vehicle_id = matches[0]
                        tracker_to_vehicle.pop(states[vehicle_id].tracker_id, None)
                    else:
                        vehicle_id = tracker_id
                        if vehicle_id in vehicle_ids:
                            vehicle_id = max(vehicle_ids) + 1
                    tracker_to_vehicle[tracker_id] = vehicle_id

                state = states.get(vehicle_id) or VehicleState()
                if state.missing:
                    gap = video_time - state.last_seen
                    if gap > TRACK_LOST_GRACE_SECONDS + TIME_TOLERANCE:
                        state = VehicleState()
                    else:
                        # 관측이 끊긴 시간만큼 정지 시간 계산을 늦춘다.
                        state.still_since += gap
                        state.last_sample += gap
                        state.missing = False

                new_event = state.update(point, space_ids, video_time)
                if new_event and len(state.occupied_spaces) == 1:
                    history.append(ParkingEvent(
                        vehicle_id=vehicle_id,
                        parking_space_id=next(iter(state.occupied_spaces)),
                    ))
                elif new_event:
                    wrong_vehicle_ids.add(vehicle_id)

                state.tracker_id = tracker_id
                state.last_seen = video_time
                state.last_point = point
                vehicle_ids.add(vehicle_id)
                visible_states[vehicle_id] = state
                draw_vehicle(frame, box, vehicle_id, state)

            # 짧게 가려진 차량은 마지막 점유를 유지한다.
            for vehicle_id, state in recently_lost.items():
                if vehicle_id not in visible_states:
                    state.missing = True
                    visible_states[vehicle_id] = state

            states = visible_states
            unavailable = {
                space_id
                for state in states.values()
                for space_id in state.occupied_spaces
            }
            draw_parking_spaces(frame, outlines, unavailable)
            writer.write(frame)
            ok, frame = capture.read()

    return ParkingReport(
        vehicle_ids=sorted(vehicle_ids),
        parking_space_ids=list(spaces),
        parking_space_polygons={
            space_id: polygon.reshape(-1, 2).tolist()
            for space_id, polygon in outlines.items()
        },
        parking_history=history,
        available_space_ids=[space_id for space_id in spaces if space_id not in unavailable],
        unavailable_space_ids=[space_id for space_id in spaces if space_id in unavailable],
        wrong_parking_count=len(wrong_vehicle_ids),
        wrong_parking_message=WRONG_PARKING_MESSAGE if wrong_vehicle_ids else None,
    )


@app.get("/docs", include_in_schema=False)
def parking_docs() -> HTMLResponse:
    return HTMLResponse(PARKING_DOCS_HTML, headers={"Cache-Control": "no-store"})


@app.post("/check", summary="영상에서 주차 상태 확인")
def check_parking(
    request: Request,
    video: Annotated[
        UploadFile,
        File(description="주차 상태를 확인할 영상", json_schema_extra={"format": "binary"}),
    ],
) -> ParkingResponse:
    video_id = uuid4()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=RESULT_DIR) as directory:
        input_path = Path(directory) / "input.mp4"
        annotated_path = Path(directory) / "annotated.mp4"
        with input_path.open("wb") as input_file:
            copyfileobj(video.file, input_file)
        report = analyze_parking(input_path, annotated_path)
        annotated_path.replace(RESULT_DIR / f"{video_id}.mp4")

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
    return FileResponse(
        RESULT_DIR / f"{video_id}.mp4",
        media_type="video/mp4",
        filename=f"parking-{video_id}.mp4",
    )


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()


# 주차 시간은 영상 시간 3초를 기준으로 했다. 카메라와 주차장에 맞춰 조정할지 결정해야 한다.
# 한 차가 주차면을 벗어났다가 다시 주차하면 이력에 한 건 더 쌓인다. 출차 시각도 남길지 결정해야 한다.
# 결과의 차량 ID는 영상 한 편에서만 유효하다. 0.3초를 넘겨 사라지거나 연결 후보가 여러 대면 새 ID로 집계될 수 있다.
# 차량 추적이 끊기면 마지막 점유를 0.3초까지 유지한다. 이 구간에 영상이 끝나면 마지막 점유가 결과에 남는다.
# 종료 직전에 멈춰 3초를 채우지 못한 차량은 점유 이력에 포함되지 않는다. 이런 주차면을 예약 또는 점유 중으로 볼지 정해야 한다.
# 차량 하단의 15% 이상이 각 주차면의 구별되는 부분에 들어오면 점유로 본다. 카메라 각도에 맞춰 이 값을 조정할 수 있다.
# 샘플링한 프레임에서 계속 가려진 주차면은 자동 인식 결과에서 빠질 수 있다.
# 주차면 ID는 영상별로 부여한다. 카메라가 움직이면 고정 좌표가 어긋날 수 있다.
# 빈 영상, 손상된 영상, FPS가 없는 파일, 지원하지 않는 코덱은 사용자에게 어떤 오류를 돌려줄지 정해야 한다.
# 가중치가 없고 인터넷 연결이 안 되는 경우 및 저장 디스크가 부족한 경우의 처리는 별도로 정해야 한다.
# 결과 영상에는 원본 음성이 포함되지 않는다. 영상의 가변 프레임 간격은 출력에서 고정 FPS로 저장된다.
# 존재하지 않는 영상 ID의 응답과 저장된 MP4 파일의 보관 기간을 정해야 한다.
