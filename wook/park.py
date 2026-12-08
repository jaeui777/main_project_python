"""Number parking bays in a centered, two-row camera view."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import cv2
from fastapi import File, Form, HTTPException, UploadFile
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "model" / "best.onnx"
MAX_BAYS_PER_SIDE = 10
AISLE_HALF_WIDTH_FRACTION = 0.10
BOTTOM_MARGIN_FRACTION = 0.01
DUPLICATE_OVERLAP = 0.65

_MODEL_CACHE = {}


def get_model(model_path: Path = DEFAULT_MODEL):
    """Load the YOLO segmentation model once and reuse it across requests."""
    if model_path not in _MODEL_CACHE:
        if not model_path.is_file():
            raise FileNotFoundError(f"Parking model not found: {model_path}")
        from ultralytics import YOLO

        _MODEL_CACHE[model_path] = YOLO(str(model_path), task="segment")
    return _MODEL_CACHE[model_path]


def detect_row(model, image: np.ndarray, start_x: int, stop_x: int) -> list[np.ndarray]:
    height, width = image.shape[:2]
    result = model.predict(
        image[:, start_x:stop_x],
        imgsz=640,
        conf=0.35,
        classes=[0],
        device="cpu",
        verbose=False,
    )[0]
    if result.masks is None:
        return []

    center_x = width / 2
    aisle_half_width = width * AISLE_HALF_WIDTH_FRACTION
    bottom_limit = height * (1 - BOTTOM_MARGIN_FRACTION)
    scored = zip(result.boxes.conf.cpu().tolist(), result.masks.xy)
    selected = []

    for _, contour in sorted(scored, key=lambda item: item[0], reverse=True):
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
            for _, existing_area, existing in selected
        )
        if not duplicate:
            selected.append((y, area, polygon))

    selected = selected[:MAX_BAYS_PER_SIDE]
    return [polygon for _, _, polygon in sorted(selected, key=lambda bay: bay[0], reverse=True)]


def detect_parking_spaces_bytes(image_bytes: bytes, model_path: Path = DEFAULT_MODEL) -> dict:
    """Return left IDs starting at 1 and right IDs starting at 11, with availability."""
    image = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise ValueError("Cannot decode uploaded image.")

    height, width = image.shape[:2]
    midpoint = width // 2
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


async def parkseat(
    file: UploadFile = File(...),
    zone: str = Form(...),
) -> dict:
    """Receive image and zone from Spring Boot and return detected bay polygons."""
    image_bytes = await file.read()
    try:
        detected = detect_parking_spaces_bytes(image_bytes)
        return {"zone": zone, **detected}
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error))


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