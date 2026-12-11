"""훈석의 사진 주차 분석 서비스.

ONNX 모델로 주차면과 차량을 검출하고, 주차 위반을 판정해 JSON용 데이터와 표시 이미지를 만든다.
"""

import io
import os
import threading
import time
from enum import Enum

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


# =====================================================================
# 설정 상수 (숫자는 전부 여기서 조절)
# =====================================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIRS = [
    os.path.join(PROJECT_ROOT, "hoonseok"),  # 기존에 팀원이 직접 배치한 모델 경로
    os.path.join(PROJECT_ROOT, "model"),
]
SPACE_MODEL_FILES = ["best (4).onnx", "best.onnx"]  # 주차면 모델 후보 이름
CAR_MODEL_FILES = ["car.onnx"]  # 차량 모델 후보 이름

SPACE_IMGSZ = 640  # 주차면 모델 입력 크기 (모델에서 못 읽을 때만 사용)
SPACE_CONF = 0.25  # 주차면 확신도 기준 (이보다 낮으면 버림)
SPACE_IOU = 0.7  # 주차면 NMS 겹침 기준 (nms=False 모델일 때만 사용)
MASK_THRESHOLD = 0.5  # 마스크 확률이 이보다 크면 주차면 픽셀로 봄
SPACE_DUPLICATE_OVERLAP = 0.5  # 두 주차면이 (작은 칸 기준) 이 비율 이상 겹치면 같은 칸으로 보고 하나만 남김
SPACE_STATE_NAMES = {0: "빈자리", 1: "주차됨"}  # 클래스 번호 → 상태 이름

CAR_IMGSZ = 640  # 차량 모델 입력 크기 (모델에서 못 읽을 때만 사용, car.onnx 는 640 으로 내보냄)
CAR_CONF = 0.3  # 차량 확신도 기준
CAR_IOU = 0.7  # 차량 NMS 겹침 기준 (클래스 상관없이)
CAR_CLASSES = (2, 5, 7)  # COCO 번호: 2 승용차, 5 버스, 7 트럭

MAX_DET = 300  # 모델별 최대 결과 개수

class ShootAngle(str, Enum):  # Swagger에서 선택할 수 있는 촬영 각도
    oblique = "oblique"  # 비스듬히 찍은 사진
    vertical = "vertical"  # 위에서 수직으로 찍은 사진


FOOT_BY_ANGLE = {  # 촬영 각도별 '차 바닥 영역 비율(foot)' = 차 박스 아래쪽 몇 %를 바닥으로 볼지
    ShootAngle.oblique: 0.4,  # 비스듬한 사진: 차 높이 때문에 지붕이 뒤쪽 칸 위로 밀려 보임 → 아래 40%만 바닥으로 봄
    ShootAngle.vertical: 1.0,  # 수직 사진: 차 윤곽이 곧 바닥 자리 → 박스 전체를 바닥으로 봄
}
DEFAULT_ANGLE = ShootAngle.oblique  # 아무것도 안 고르면 쓰는 각도 (학습 사진이 비스듬한 사진이라서)

MIN_OVERLAP = 0.10  # 이 비율 미만으로 겹친 칸은 '안 겹친 것'으로 무시
TWO_SLOT_OVERLAP = 0.25  # 두 칸 이상과 각각 이 비율 이상 겹치면 '두 칸 걸침'
OCCUPIED_FIX_OVERLAP = 0.30  # 차 바닥이 이 비율 이상 겹친 칸은 '주차됨'으로 바로잡음
# 요청에서 overline_ratio를 생략하면 배정 칸 밖으로 나간 차량 바닥이 30% 이상일 때 선 침범으로 본다.
OVERLINE_RATIO = 0.30

CODE_TEXT = {  # 판정 코드 → 한국어
>>>>>>> 853bccf4da9595f31f81de95cb3555e85720aa38:Service/hoonseok_service.py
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


<<<<<<< HEAD:hoonseok/hoonseok.py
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
=======
# =====================================================================
# 결과 그림 그리기
# =====================================================================
def draw_label(canvas, text, x, y, color, scale, thick):
    """글자 뒤에 색 상자를 깔고 흰 글자로 씀 (잘 보이게)"""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)  # 글자 크기
    y = max(y, th + base + 2)  # 사진 위로 넘어가지 않게
    cv2.rectangle(canvas, (x, y - th - base - 2), (x + tw + 4, y), color, -1)  # 배경 상자
    cv2.putText(canvas, text, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick)  # 글자


def draw_result(img, result):
    """판정 결과를 사진 위에 그림"""
    H, W = img.shape[:2]  # 사진 크기
    thick = max(2, round(max(H, W) / 600))  # 사진 크기에 맞춘 선 굵기
    scale = thick * 0.4  # 글자 크기
    overlay = img.copy()  # 반투명용 복사본
    for s in result["주차면"]:  # 주차면마다 색 채우기
        color = COLOR_EMPTY if s["상태"] == "빈자리" else COLOR_OCCUPIED  # 상태별 색
        cv2.fillPoly(overlay, [np.array(s["다각형"], np.int32)], color)  # 다각형 채우기
    canvas = cv2.addWeighted(overlay, FILL_ALPHA, img, 1 - FILL_ALPHA, 0)  # 반투명 합성
    for s in result["주차면"]:  # 주차면 테두리 + 번호
        pts = np.array(s["다각형"], np.int32)  # 꼭짓점
        color = COLOR_EMPTY if s["상태"] == "빈자리" else COLOR_OCCUPIED  # 상태별 색
        cv2.polylines(canvas, [pts], True, color, max(1, thick // 2))  # 테두리
        cx, cy = pts.mean(axis=0).astype(int)  # 가운데 위치
        cv2.putText(canvas, str(s["번호"]), (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale * 0.8, (255, 255, 255), max(1, thick // 2))  # 주차면 번호
    for c in result["차량"]:  # 차마다 박스 + 코드
        x1, y1, x2, y2 = c["좌표"]  # 박스 좌표
        if c["코드"] == "UNKNOWN":  # 판정 불가
            color = COLOR_CAR_UNKNOWN  # 노랑
        else:  # 정상/위반
            color = COLOR_CAR_BAD if c["위반"] else COLOR_CAR_OK  # 빨강/초록
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick)  # 박스
        fp = footprint_of(c["좌표"], result["foot"]).round().astype(np.int32)  # 판정에 쓴 바닥 영역 (응답의 foot 그대로)
        cv2.polylines(canvas, [fp], True, COLOR_FOOTPRINT, max(1, thick // 2))  # 바닥 영역 = 보라 테두리
        out_text = "" if c["칸밖비율"] is None else f" {round(c['칸밖비율'] * 100)}%"  # 칸밖비율(%) 글자
        draw_label(canvas, f"#{c['번호']} {c['코드']}{out_text}", x1, y1 - 2, color, scale, max(1, thick // 2))  # 라벨
    return canvas  # 완성된 그림


def decode_image(data: bytes) -> np.ndarray:
    """사진의 EXIF 회전을 적용하고 OpenCV의 BGR 배열로 변환한다."""
    try:
        with Image.open(io.BytesIO(data)) as uploaded:
            rgb = ImageOps.exif_transpose(uploaded).convert("RGB")
    except Exception as exc:
        raise ValueError("사진 파일을 읽을 수 없습니다. jpg/png 사진을 올려 주세요.") from exc
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def render_jpeg(img: np.ndarray, result: dict) -> bytes:
    """판정 결과를 원본 사진 위에 그려 JPEG로 인코딩한다."""
    canvas = draw_result(img, result)
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("판정 결과를 JPEG로 저장할 수 없습니다.")
    return encoded.tobytes()
>>>>>>> 853bccf4da9595f31f81de95cb3555e85720aa38:Service/hoonseok_service.py
