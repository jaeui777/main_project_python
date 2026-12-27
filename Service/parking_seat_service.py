# ~~ Wook 사진 분석에서 좌우 영역의 축소 크기를 검증하고 영상 분석과 모델·좌표 변환을 공용으로 쓴다.
"""Wook의 사진 주차면 검출 서비스.

중앙 통로 양쪽에서 주차면 다각형을 찾고 좌우 주차면에 번호를 부여한다.
"""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from threading import Lock

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "model" / "slot.onnx"
PARKING_IMAGE_SIZE = 640
MAX_BAYS_PER_SIDE = 10
AISLE_HALF_WIDTH_FRACTION = 0.10
BOTTOM_MARGIN_FRACTION = 0.01
DUPLICATE_OVERLAP = 0.65
_IMAGE_ERROR = "Cannot decode uploaded image."

_MODEL_CACHE = {}
_MODEL_LOCK = Lock()


def load_parking_model(model_path: Path):
    """Load a fresh YOLO predictor with the task declared in the model."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Parking model not found: {model_path}")
    from ultralytics import YOLO

    task = "segment"
    if model_path.suffix.lower() == ".onnx":
        from onnx import load_model

        metadata = load_model(str(model_path), load_external_data=False).metadata_props
        task = next((item.value for item in metadata if item.key == "task"), task)
    if task not in {"detect", "segment"}:
        raise ValueError(f"Unsupported parking model task: {task}")
    return YOLO(str(model_path), task=task)


def get_model(model_path: Path = DEFAULT_MODEL):
    if model_path not in _MODEL_CACHE:
        _MODEL_CACHE[model_path] = load_parking_model(model_path)
    return _MODEL_CACHE[model_path]


def scored_parking_contours(result, task: str):
    """Pair each parking contour with its confidence for detection and segmentation models."""
    boxes = result.boxes
    if boxes is None:
        return ()
    if result.masks is not None:
        contours = result.masks.xy
    elif task == "detect":
        # 탐지 모델의 사각형을 기존 polygon 응답에 맞춰 네 꼭짓점으로 표현한다.
        contours = [
            [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            for x1, y1, x2, y2 in boxes.xyxy.cpu().tolist()
        ]
    else:
        return ()
    return zip(boxes.conf.cpu().tolist(), contours)


def _select_row_candidates(
    model,
    image: np.ndarray,
    start_x: int,
    stop_x: int,
    *,
    classes: list[int] | None = None,
) -> list[tuple[float, float, float, np.ndarray]]:
    height, width = image.shape[:2]
    result = model.predict(
        image[:, start_x:stop_x],
        imgsz=PARKING_IMAGE_SIZE,
        conf=0.35,
        classes=[0] if classes is None else classes,
        device="cpu",
        verbose=False,
    )[0]
    center_x = width / 2
    aisle_half_width = width * AISLE_HALF_WIDTH_FRACTION
    bottom_limit = height * (1 - BOTTOM_MARGIN_FRACTION)
    scored = scored_parking_contours(result, model.task)
    selected = []
    # 반쪽 화면 좌표를 원본에 맞춘 뒤 중앙 통로, 하단 및 중복 검출을 거른다.

    for conf, contour in sorted(scored, key=lambda item: item[0], reverse=True):
        if len(contour) < 3:
            continue

        points = np.asarray(contour, dtype=np.float32).copy()
        points[:, 0] += start_x
        polygon = cv2.convexHull(points)
        moments = cv2.moments(polygon)
        area = moments["m00"]
        if area <= 0:
            continue

        x = moments["m10"] / area
        y = moments["m01"] / area
        if abs(x - center_x) < aisle_half_width or points[:, 1].max() >= bottom_limit:
            continue

        duplicate = any(
            cv2.intersectConvexConvex(polygon, existing)[0]
            >= DUPLICATE_OVERLAP * min(area, existing_area)
            for _, existing_area, _, existing in selected
        )
        if not duplicate:
            selected.append((y, area, float(conf), polygon))

    return selected


def detect_row(model, image: np.ndarray, start_x: int, stop_x: int) -> list[np.ndarray]:
    # 신뢰도 상위 주차면에 대해 영상 아래쪽부터 순서대로 번호를 부여한다.
    selected = _select_row_candidates(model, image, start_x, stop_x)[:MAX_BAYS_PER_SIDE]
    return [polygon for _, _, _, polygon in sorted(selected, key=lambda bay: bay[0], reverse=True)]


def detect_parking_spaces_bytes(image_bytes: bytes, model_path: Path = DEFAULT_MODEL) -> dict:
    """Return left IDs starting at 1 and right IDs starting at 11, with availability."""
    if not image_bytes:
        raise ValueError(_IMAGE_ERROR)
    try:
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError(_IMAGE_ERROR) from error
    if image is None:
        raise ValueError(_IMAGE_ERROR)

    height, width = image.shape[:2]
    if width < 2:
        raise ValueError("Image is too narrow to split into parking rows.")
    midpoint = width // 2
    for row_width in (midpoint, width - midpoint):
        scale = PARKING_IMAGE_SIZE / max(height, row_width)
        if round(min(height, row_width) * scale) == 0:
            raise ValueError("이미지 가로·세로 비율이 너무 극단적이에요. 주차면이 보이는 일반 사진을 올려 주세요.")
    # 요청들이 같은 YOLO 예측기를 동시에 사용하지 않도록 모델 로드와 추론을 묶는다.
    with _MODEL_LOCK:
        model = get_model(model_path)
        rows = {
            "left": detect_row(model, image, 0, midpoint),
            "right": detect_row(model, image, midpoint, width),
        }

    total_bays = len(rows["left"]) + len(rows["right"])
    result = {
        "image_size": {"width": width, "height": height},
        "total_bays": total_bays,
        "available_bays": total_bays,
    }
    for side, first_id in (("left", 1), ("right", MAX_BAYS_PER_SIDE + 1)):
        result[side] = [
            {
                "id": bay_id,
                "available": True,
                "polygon": np.rint(polygon.reshape(-1, 2)).astype(int).tolist(),
            }
            for bay_id, polygon in enumerate(rows[side], start=first_id)
        ]
    return result


def detect_parking_spaces_image_detailed(
    image: np.ndarray,
    model_path: Path = DEFAULT_MODEL,
) -> dict:
    """디코딩된 BGR 이미지에서 좌우 주차면, 실제 신뢰도, 상한 적용 전 후보 개수를 반환한다."""
    if image is None or getattr(image, "ndim", 0) < 2:
        raise ValueError(_IMAGE_ERROR)
    height, width = image.shape[:2]
    if width < 2:
        raise ValueError("Image is too narrow to split into parking rows.")
    midpoint = width // 2
    for row_width in (midpoint, width - midpoint):
        scale = PARKING_IMAGE_SIZE / max(height, row_width)
        if round(min(height, row_width) * scale) == 0:
            raise ValueError("이미지 가로·세로 비율이 너무 극단적이에요. 주차면이 보이는 일반 사진을 올려 주세요.")

    with _MODEL_LOCK:
        model = get_model(model_path)
        classes = [0, 1] if getattr(model, "task", None) == "detect" else [0]
        raw_rows = {
            "left": _select_row_candidates(model, image, 0, midpoint, classes=classes),
            "right": _select_row_candidates(model, image, midpoint, width, classes=classes),
        }

    result = {
        "image_size": {"width": width, "height": height},
        "max_bays_per_side": MAX_BAYS_PER_SIDE,
        "detected_counts": {
            "left": len(raw_rows["left"]),
            "right": len(raw_rows["right"]),
        },
    }
    for side, first_id in (("left", 1), ("right", MAX_BAYS_PER_SIDE + 1)):
        limited = raw_rows[side][:MAX_BAYS_PER_SIDE]
        ordered = sorted(
            limited,
            key=lambda bay: (-bay[0], float(bay[3].reshape(-1, 2)[:, 0].mean()), -bay[2]),
        )
        result[side] = [
            {
                "id": bay_id,
                "available": True,
                "confidence": conf,
                "polygon": np.rint(polygon.reshape(-1, 2)).astype(int).tolist(),
            }
            for bay_id, (_, _, conf, polygon) in enumerate(ordered, start=first_id)
        ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Number parking bays from a parking lot photo.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()

    try:
        with redirect_stdout(sys.stderr):
            result = detect_parking_spaces_bytes(args.image.read_bytes(), args.model)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
