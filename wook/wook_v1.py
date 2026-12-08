"""Track vehicles and check user-defined parking spaces in a video."""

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
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, BeforeValidator, FiniteFloat
from pydantic_core import from_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "model" / "yolo11m.pt"
RESULT_DIR = PROJECT_ROOT / "runs" / "parking"
VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO car, motorcycle, bus, truck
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

Point = tuple[FiniteFloat, FiniteFloat]
ParkingSpaces = dict[str, tuple[Point, Point, Point, Point]]
PARKING_SPACES_EXAMPLE = '{"A01":[[100,100],[300,100],[300,400],[100,400]]}'

app = FastAPI(title="주차 인식 API", docs_url="/swagger")


class ParkingEvent(BaseModel):
    vehicle_id: int
    parking_space_id: str


class ParkingReport(BaseModel):
    vehicle_ids: list[int]
    parking_space_ids: list[str]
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
    return frozenset(
        space_id
        for space_id, polygon in spaces.items()
        if cv2.intersectConvexConvex(footprint, polygon)[0] > 0
    )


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
    font: ImageFont.FreeTypeFont | None,
) -> None:
    labels = []
    for space_id, polygon in outlines.items():
        occupied = space_id in unavailable
        color = OCCUPIED_COLOR if occupied else AVAILABLE_COLOR
        label = f"{space_id}: {'OCCUPIED' if occupied else 'AVAILABLE'}"
        position = tuple(polygon.reshape(-1, 2).mean(axis=0).astype(int))
        cv2.polylines(frame, [polygon], True, color, 2)
        labels.append((label, position, color))

    if font is None:
        for label, (x, y), color in labels:
            (text_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.putText(
                frame, label, (max(0, x - text_width // 2), y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
            )
        return

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for label, position, color in labels:
        draw.text(position, label, font=font, fill=color[::-1], stroke_width=1, anchor="ms")
    frame[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def analyze_parking(
    video_path: Path,
    parking_spaces: ParkingSpaces,
    output_path: Path,
) -> ParkingReport:
    """Analyze a local video and write the annotated MP4."""
    from ultralytics import YOLO

    spaces = {
        space_id: cv2.convexHull(np.array(corners, dtype=np.float32))
        for space_id, corners in parking_spaces.items()
    }
    outlines = {
        space_id: np.rint(polygon).astype(np.int32)
        for space_id, polygon in spaces.items()
    }
    font = ImageFont.truetype("malgun.ttf", 18) if any(not space_id.isascii() for space_id in spaces) else None
    states: dict[int, VehicleState] = {}
    tracker_to_vehicle: dict[int, int] = {}
    vehicle_ids: set[int] = set()
    history: list[ParkingEvent] = []
    wrong_vehicle_ids: set[int] = set()
    unavailable: set[str] = set()

    with TRACKING_LOCK, ExitStack() as resources:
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

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(MODEL_PATH))
        video_time = -frame_interval

        while ok:
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            video_time = timestamp if isfinite(timestamp) and timestamp > video_time else video_time + frame_interval
            result = model.track(
                frame, tracker="bytetrack.yaml", persist=True, classes=VEHICLE_CLASSES,
                device="cpu", verbose=False,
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
            draw_parking_spaces(frame, outlines, unavailable, font)
            writer.write(frame)
            ok, frame = capture.read()

    return ParkingReport(
        vehicle_ids=sorted(vehicle_ids),
        parking_space_ids=list(parking_spaces),
        parking_history=history,
        available_space_ids=[space_id for space_id in spaces if space_id not in unavailable],
        unavailable_space_ids=[space_id for space_id in spaces if space_id in unavailable],
        wrong_parking_count=len(wrong_vehicle_ids),
        wrong_parking_message=WRONG_PARKING_MESSAGE if wrong_vehicle_ids else None,
    )


@app.get("/docs", include_in_schema=False)
def parking_docs() -> HTMLResponse:
    page = Path(__file__).with_name("parking_docs.html")
    return HTMLResponse(page.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.post("/check", summary="영상에서 주차 상태 확인")
def check_parking(
    request: Request,
    video: Annotated[
        UploadFile,
        File(description="주차 상태를 확인할 영상", json_schema_extra={"format": "binary"}),
    ],
    parking_spaces: Annotated[
        ParkingSpaces,
        BeforeValidator(from_json, json_schema_input_type=str),
        Form(
            description=f"주차면 ID별 원본 영상의 픽셀 좌표 4개를 JSON으로 입력. 예시 `{PARKING_SPACES_EXAMPLE}`",
            examples=[PARKING_SPACES_EXAMPLE],
        ),
    ],
) -> ParkingResponse:
    video_id = uuid4()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=RESULT_DIR) as directory:
        input_path = Path(directory) / "input.mp4"
        annotated_path = Path(directory) / "annotated.mp4"
        with input_path.open("wb") as input_file:
            copyfileobj(video.file, input_file)
        report = analyze_parking(input_path, parking_spaces, annotated_path)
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
# 한 차량이 두 면과 조금만 겹쳐도 잘못된 주차로 잡힐 수 있다. 최소 겹침 면적과 하단 영역 높이는 카메라 각도에 맞춰 결정해야 한다.
# 화면 밖 좌표, 중복 꼭짓점, 볼록하지 않은 주차면, 중복 주차면 ID는 입력 검증 방식을 정해야 한다.
# 원본 좌표와 영상이 다른 해상도이거나 카메라가 이동하면 주차면이 어긋날 수 있다.
# 빈 영상, 손상된 영상, FPS가 없는 파일, 지원하지 않는 코덱은 사용자에게 어떤 오류를 돌려줄지 정해야 한다.
# 가중치가 없고 인터넷 연결이 안 되는 경우 및 저장 디스크가 부족한 경우의 처리는 별도로 정해야 한다.
# 한글 주차면 ID는 맑은 고딕을 사용한다. 이 글꼴이 없는 환경에서 사용할 글꼴을 정해야 한다.
# 결과 영상에는 원본 음성이 포함되지 않는다. 영상의 가변 프레임 간격은 출력에서 고정 FPS로 저장된다.
# 존재하지 않는 영상 ID의 응답과 저장된 MP4 파일의 보관 기간을 정해야 한다.