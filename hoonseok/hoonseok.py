"""통합 FastAPI 앱에 등록하는 주차장 이미지 분석 라우터."""

import io
import time
from enum import Enum
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps, UnidentifiedImageError

from .inference import ModelError, bounds, infer


class ShootAngle(str, Enum):
    oblique = "oblique"
    vertical = "vertical"


DEFAULT_ANGLE = ShootAngle.oblique
FOOT_BY_ANGLE = {ShootAngle.oblique: 0.40, ShootAngle.vertical: 1.0}
MIN_OVERLAP = 0.10
TWO_SLOT_OVERLAP = 0.25
OVERLINE_RATIO = 0.30
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 30_000_000
CODE_TEXT = {
    "NORMAL": "정상",
    "2SLOT": "두 칸 걸침",
    "NOPARK": "구역 외 주차",
    "OVERLINE": "선 침범",
    "UNKNOWN": "판정 불가",
}
VIOLATION_CODES = {"2SLOT", "NOPARK", "OVERLINE"}
SLOT_STATE_TEXT = {"empty": "빈자리", "occupied": "주차됨"}
SLOT_COLORS = {"empty": (0, 200, 0), "occupied": (0, 0, 255)}

router = APIRouter(prefix="/hoonseok", tags=["훈석 - 차량 및 주차면 분석"])


def clip_polygon(polygon, box):
    """차량 외곽선을 축 정렬 사각형으로 자른다. 오목한 외곽선도 면적 계산에 사용한다."""
    points = list(polygon)
    for axis, edge, side in [(0, box[0], 1), (1, box[1], 1), (0, box[2], -1), (1, box[3], -1)]:
        if not points:
            break
        clipped = []
        previous = points[-1]
        previous_inside = side * (previous[axis] - edge) >= 0
        for point in points:
            inside = side * (point[axis] - edge) >= 0
            if inside != previous_inside:
                fraction = (edge - previous[axis]) / (point[axis] - previous[axis])
                clipped.append(previous + fraction * (point - previous))
            if inside:
                clipped.append(point)
            previous, previous_inside = point, inside
        points = clipped
    return np.asarray(points, dtype=np.float32).reshape(-1, 2)


def area_of(polygon):
    return cv2.contourArea(polygon) if len(polygon) >= 3 else 0.0


def assess(vehicle, slots, width, height, foot, overline_ratio):
    # 수직 촬영에서는 외곽선 전체, 사선 촬영에서는 이미지 아래쪽 일부를 바닥 영역으로 근사한다.
    _, min_y, _, max_y = vehicle.box
    footprint = clip_polygon(vehicle.polygon, (0, max(0, max_y - (max_y - min_y) * foot), width, height))
    area = area_of(footprint)
    matches = []
    if area > 0:
        fp_box = bounds(footprint)
        for i, slot in enumerate(slots):
            if (np.minimum(fp_box[2:], slot.box[2:]) <= np.maximum(fp_box[:2], slot.box[:2])).any():
                continue
            slot_area = area_of(slot.polygon)
            intersection = min(area_of(clip_polygon(footprint, slot.box)), area, slot_area)
            if intersection > 0:
                matches.append({
                    "slot_id": i,
                    "intersection_area_px2": intersection,
                    "vehicle_containment": intersection / area,
                    "slot_coverage": intersection / slot_area,
                })
    relevant = [match for match in matches if match["vehicle_containment"] >= MIN_OVERLAP]
    best = max(matches, key=lambda match: match["vehicle_containment"], default=None)
    outside = 1.0 - (best["vehicle_containment"] if best else 0.0) if slots and area > 0 else None
    if outside is None:
        code = "UNKNOWN"
    elif sum(match["vehicle_containment"] >= TWO_SLOT_OVERLAP for match in matches) >= 2:
        code = "2SLOT"
    elif not relevant:
        code = "NOPARK"
    elif outside >= overline_ratio:
        code = "OVERLINE"
    else:
        code = "NORMAL"

    # 정지 여부를 알 수 없는 단일 이미지에서는 기하학적 위반 후보만 반환한다.
    return {
        "판정": CODE_TEXT[code],
        "코드": code,
        "위반": False,
        "violation_status": ("candidate" if code in VIOLATION_CODES
                             else "unknown" if code == "UNKNOWN" else "none"),
        "겹친주차면": [match["slot_id"] for match in relevant],
        "배정칸": best["slot_id"] if relevant else None,
        "칸밖비율": outside,
        "footprint_polygon": footprint.tolist(),
        "slot_overlaps": matches,
    }


def analyze_image(img, angle=DEFAULT_ANGLE, overline_ratio=None):
    start = time.perf_counter()
    angle = ShootAngle(angle)
    foot = FOOT_BY_ANGLE[angle]
    if overline_ratio is None:
        overline_ratio = OVERLINE_RATIO
    height, width = img.shape[:2]
    vehicles, slots, stats = infer(img)

    # 주차면 모델의 empty/occupied 결과를 보존하고 차량과의 겹침은 별도로 제공한다.
    space_list = [
        {
            "번호": i,
            "상태": SLOT_STATE_TEXT[slot.label],
            "status": slot.label,
            "신뢰도": slot.score,
            "다각형": slot.polygon.tolist(),
            "bbox": slot.box.tolist(),
        }
        for i, slot in enumerate(slots)
    ]
    car_list = [
        {
            "번호": i,
            "좌표": vehicle.box.tolist(),
            "신뢰도": vehicle.score,
            "source": vehicle.source,
            "label": vehicle.label,
            "segmentation_polygon": None if vehicle.segmentation is None else vehicle.segmentation.tolist(),
            "obb_polygon": None if vehicle.obb is None else vehicle.obb.tolist(),
            "obb_confidence": vehicle.obb_score,
            **assess(vehicle, slots, width, height, foot, overline_ratio),
        }
        for i, vehicle in enumerate(vehicles)
    ]
    empty_count = sum(slot.label == "empty" for slot in slots)
    return {
        "사진크기": [width, height],
        "촬영각도": angle.value,
        "foot": foot,
        "overline_ratio": overline_ratio,
        "motion_status": "unverified",
        "요약": {
            "전체주차면": len(slots),
            "빈자리": empty_count,
            "주차됨": len(slots) - empty_count,
            "차량수": len(vehicles),
            "위반수": 0,
            "violation_candidate_count": sum(car["violation_status"] == "candidate" for car in car_list),
        },
        "주차면": space_list,
        "차량": car_list,
        "inference": stats,
        "처리시간ms": round((time.perf_counter() - start) * 1000),
    }


def read_upload(file):
    data = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, detail="이미지는 15 MiB 이하여야 합니다.")
    try:
        with Image.open(io.BytesIO(data)) as pil:
            if pil.width * pil.height > MAX_IMAGE_PIXELS:
                raise HTTPException(413, detail="이미지는 3천만 픽셀 이하여야 합니다.")
            # EXIF 회전이 반영된 이미지의 좌측 상단이 응답의 좌표 원점이다.
            rgb = np.asarray(ImageOps.exif_transpose(pil).convert("RGB"))
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, detail="이미지는 3천만 픽셀 이하여야 합니다.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(400, detail="사진 파일을 읽을 수 없습니다. JPG 또는 PNG를 올려 주세요.") from exc
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def run_analysis(img):
    try:
        return analyze_image(img)
    except ModelError as exc:
        status = 500 if exc.code == "MODEL_INFERENCE_FAILED" else 503
        raise HTTPException(status, detail={"code": exc.code, "model": f"{exc.model}.onnx"}) from exc


ImageFile = Annotated[UploadFile, File(description="주차장 사진 (JPG 또는 PNG)")]
ANALYSIS_ERRORS = {
    400: {"description": "읽을 수 없는 이미지"},
    413: {"description": "업로드 크기 또는 이미지 픽셀 한도 초과"},
    500: {"description": "모델 추론 실패"},
    503: {"description": "모델 파일 누락 또는 로드 실패"},
}


@router.post("/analyze", summary="사진의 차량, 주차면 및 위반 후보를 JSON으로 반환", responses=ANALYSIS_ERRORS)
def analyze(file: ImageFile):
    return run_analysis(read_upload(file))


@router.post(
    "/analyze/image",
    summary="사진에 차량 및 주차면의 탐지 결과를 그려 JPG로 반환",
    response_class=Response,
    responses={200: {"content": {"image/jpeg": {}}}, **ANALYSIS_ERRORS},
)
def analyze_as_image(file: ImageFile):
    img = read_upload(file)
    result = run_analysis(img)
    overlay = img.copy()
    for slot in result["주차면"]:
        pts = np.rint(slot["다각형"]).astype(np.int32)
        cv2.fillPoly(overlay, [pts], SLOT_COLORS[slot["status"]])
    canvas = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
    for car in result["차량"]:
        points = car["segmentation_polygon"] or car["obb_polygon"]
        x1, y1, x2, y2 = (round(x) for x in car["좌표"])
        color = {"candidate": (0, 128, 255), "unknown": (0, 200, 255), "none": (0, 200, 0)}[car["violation_status"]]
        if points:
            cv2.polylines(canvas, [np.rint(points).astype(np.int32)], True, color, 2)
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, f"#{car['번호']} {car['코드']}", (x1, max(14, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(500, detail="결과 이미지를 인코딩할 수 없습니다.")
    return Response(content=encoded.tobytes(), media_type="image/jpeg")
