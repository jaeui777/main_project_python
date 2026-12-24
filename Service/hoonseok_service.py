"""훈석의 사진 주차 분석 서비스.

ONNX 모델로 주차면과 차량을 검출하고, 주차 위반을 판정해 JSON용 데이터와 표시 이미지를 만든다.
"""

import ast
import io
import os
import threading
import time
from dataclasses import dataclass, replace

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
MODEL_SPECS = {  # 모델 파일 이름(.onnx 제외) → (작업 유형, 클래스 이름들). 파일 메타데이터와 다르면 오류
    "car_seg": ("segment", {"car"}),  # 차량 외곽선 (세그멘테이션)
    "car_obb": ("obb", {"small vehicle"}),  # 차량 회전 박스 (보완 탐지)
    "slot": ("detect", {"empty", "occupied"}),  # 주차면 위치 + 빈자리/주차됨
}

SLOT_CONF = 0.25  # 주차면 확신도 기준 (이보다 낮으면 버림)
SLOT_NMS_IOU = 0.55  # 주차면 NMS 겹침 기준
SLOT_DUPLICATE_IOS = 0.85  # 두 주차면이 (작은 칸 기준) 이 비율 이상 겹치면 같은 칸으로 보고 하나만 남김
MASK_THRESHOLD = 0.5  # 마스크 확률이 이보다 크면 차량 픽셀로 봄

CAR_CONF = 0.3  # 차량 확신도 기준
CAR_NMS_IOU = 0.45  # 차량 NMS 겹침 기준 (클래스 상관없이)
MERGE_IOU = 0.50  # 세그멘테이션 차량과 OBB 차량의 IoU가 이 값 이상이면 같은 차로 합침
MERGE_IOS = 0.70  # 또는 (작은 쪽 기준) 겹침 비율이 이 값 이상이면 같은 차로 합침
MIN_VEHICLE_AREA_PX = 16  # 이보다 작은 차량 박스는 버림 (원본 픽셀²)
MAX_VEHICLE_IMAGE_AREA_RATIO = 0.25  # 사진 넓이의 이 비율보다 큰 차량 박스는 버림
MAX_VEHICLE_ASPECT_RATIO = 6.0  # 긴 변 ÷ 짧은 변이 이 값보다 큰 차량 박스는 버림
MIN_MASK_AREA_PX = 4  # 이보다 작은 마스크 외곽선은 버리고 박스를 사용

MAX_DET = 300  # 모델별 최대 결과 개수

MIN_OVERLAP = 0.10  # 이 비율 미만으로 겹친 칸은 '안 겹친 것'으로 무시
TWO_SLOT_OVERLAP = 0.25  # 두 칸 이상과 각각 이 비율 이상 겹치면 '두 칸 걸침'
OVERLINE_RATIO = 0.30  # 배정 칸 밖으로 나간 차량 바닥이 이 비율 이상이면 '선 침범'

CODE_TEXT = {  # 판정 코드 → 한국어
    "NORMAL": "정상",
    "2SLOT": "두 칸 걸침",
    "NOPARK": "구역 외 주차",
    "OVERLINE": "선 침범",
    "UNKNOWN": "판정 불가",
}
VIOLATION_CODES = {"2SLOT", "NOPARK", "OVERLINE"}  # 위반 후보로 치는 코드
SLOT_STATE_TEXT = {"empty": "빈자리", "occupied": "주차됨"}  # 주차면 모델 클래스 → 상태 이름

COLOR_EMPTY = (0, 200, 0)  # 빈자리 = 초록 (BGR 순서)
COLOR_OCCUPIED = (0, 0, 255)  # 주차됨 = 빨강
COLOR_CAR_OK = (0, 200, 0)  # 정상 차 = 초록 박스
COLOR_CAR_BAD = (0, 0, 255)  # 위반 차 = 빨강 박스
COLOR_CAR_UNKNOWN = (0, 200, 255)  # 판정 불가 차 = 노랑 박스
COLOR_FOOTPRINT = (255, 0, 160)  # 차 바닥 영역 = 보라 테두리 (BGR 순서)
FILL_ALPHA = 0.35  # 주차면 반투명 정도 (0 투명 ~ 1 불투명)


# =====================================================================
# 모델 불러오기 (첫 요청 때 한 번만)
# =====================================================================
_sessions = {}  # 불러온 모델 보관함
_load_lock = threading.Lock()  # 동시에 두 번 불러오지 않게 잠금


@dataclass(frozen=True)
class Model:  # 열린 모델 + 후처리에 필요한 정보
    session: ort.InferenceSession
    input_name: str
    size: int  # 정사각형 입력 한 변
    names: dict[int, str]  # 클래스 번호 → 이름
    processed: bool  # True 면 NMS까지 끝난 (후보수, 6+) 형식


@dataclass(frozen=True)
class Detection:  # 탐지 하나 (좌표는 모두 원본 사진 기준)
    source: str  # 어느 모델에서 나왔는지 (car_seg / car_obb / slot)
    label: str
    score: float
    box: np.ndarray  # [x1, y1, x2, y2]
    polygon: np.ndarray  # 판정에 쓰는 다각형 (N, 2)
    segmentation: np.ndarray | None = None  # 마스크 외곽선
    obb: np.ndarray | None = None  # 회전 박스 네 꼭짓점
    obb_score: float | None = None


def find_model(file_names, label):
    """후보 폴더 x 후보 이름 중 실제로 있는 파일 경로를 돌려줌 (hoonseok/ 먼저, 다음 model/)"""
    for folder in MODEL_DIRS:  # 폴더를 차례로 확인
        for name in file_names:  # 그 폴더 안에서 후보 이름을 차례로 확인
            path = os.path.join(folder, name)  # 확인할 경로
            if os.path.exists(path):  # 파일이 있으면
                return path  # 그 경로 사용
    folders = " 또는 ".join(MODEL_DIRS)  # 안내용 폴더 목록
    raise FileNotFoundError(  # 하나도 없으면 알기 쉬운 오류
        f"{label} 모델 파일이 없습니다. {folders} 폴더에 '{file_names[0]}' 이름으로 넣어 주세요."
    )


def open_session(path, label):
    """ONNX 파일을 열고, 입력·출력 모양을 화면에 출력"""
    avail = ort.get_available_providers()  # 쓸 수 있는 실행 장치 목록
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]  # GPU 우선
    sess = ort.InferenceSession(path, providers=providers)  # 모델 열기
    print(f"[{label} 모델] {os.path.basename(path)}  실행장치={sess.get_providers()[0]}")  # 파일·장치 출력
    for i in sess.get_inputs():  # 입력 모양 출력
        print(f"   입력 {i.name}: {i.shape} {i.type}")
    for o in sess.get_outputs():  # 출력 모양 출력
        print(f"   출력 {o.name}: {o.shape}")
    return sess  # 열린 모델 돌려줌


def load_model(key):
    """모델을 열고 메타데이터(작업 유형·클래스·입출력 모양)가 MODEL_SPECS와 맞는지 확인"""
    sess = open_session(find_model([f"{key}.onnx"], key), key)
    meta = sess.get_modelmeta().custom_metadata_map  # Ultralytics가 내보낼 때 넣은 정보
    task, expected_names = MODEL_SPECS[key]
    names = dict(ast.literal_eval(meta["names"]))
    if meta.get("task") != task or set(names.values()) != expected_names or set(names) != set(range(len(names))):
        raise ValueError(f"{key}.onnx: 모델 작업 유형 또는 클래스 이름이 다릅니다.")

    model_input, = sess.get_inputs()
    batch, channels, height, width = model_input.shape
    if (batch, channels) != (1, 3) or not isinstance(height, int) or height != width:
        raise ValueError(f"{key}.onnx: 고정 크기의 정사각형 NCHW 입력이 필요합니다.")
    if model_input.type != "tensor(float)":
        raise ValueError(f"{key}.onnx: FP32 ONNX 입력이 필요합니다.")

    outputs = sess.get_outputs()
    if len(outputs) != (2 if task == "segment" else 1):
        raise ValueError(f"{key}.onnx: 모델 출력 개수가 다릅니다.")
    args = ast.literal_eval(meta.get("args", "{}"))
    processed = args.get("nms") is True or meta.get("end2end", "").lower() == "true"
    mask_channels = outputs[1].shape[1] if task == "segment" else 0
    row_width = (6 if processed else 4 + len(names)) + mask_channels + (task == "obb")
    if outputs[0].shape[2 if processed else 1] != row_width or (processed and task == "obb"):
        raise ValueError(f"{key}.onnx: 지원하지 않는 ONNX 출력 형식입니다.")
    return Model(sess, model_input.name, height, names, processed)


def get_models():
    """{모델 이름: Model} 을 돌려줌. 처음 한 번만 실제로 불러오고, 실패한 모델은 다음 요청에서 다시 시도"""
    with _load_lock:  # 한 번에 한 요청만 들어오게
        for key in MODEL_SPECS:
            if key not in _sessions:
                _sessions[key] = load_model(key)
        return _sessions.copy()


# =====================================================================
# 공통 도구
# =====================================================================
def letterbox(img, size):
    """사진을 비율 유지한 채 size x size 정사각형에 넣고 남는 곳은 회색으로 채움"""
    h, w = img.shape[:2]  # 원본 높이, 너비
    r = min(size / h, size / w)  # 줄이는 비율
    nw, nh = int(round(w * r)), int(round(h * r))  # 줄인 뒤 크기
    if (nw, nh) != (w, h):  # 크기가 달라지면
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)  # 크기 변경
    left = int(round((size - nw) / 2 - 0.1))  # 왼쪽 여백
    top = int(round((size - nh) / 2 - 0.1))  # 위쪽 여백
    right, bottom = size - nw - left, size - nh - top  # 오른쪽·아래 여백
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))  # 회색 채움
    return img, r, left, top, nw, nh  # 원래 좌표로 되돌릴 때 필요한 값들


def to_input(img):
    """BGR 그림 → 모델 입력 (1, 3, H, W) 0~1 실수"""
    x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]  # RGB + 채널 앞으로
    return np.ascontiguousarray(x, dtype=np.float32) / 255.0  # 0~1 로 나눔


def xywh_to_xyxy(xywh):
    """[중심x, 중심y, 너비, 높이] → [x1, y1, x2, y2]"""
    return np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                     xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1)


def nms(boxes, scores, iou, classes=None):
    """겹친 박스 중 점수 높은 것만 남김. classes 를 주면 같은 클래스끼리만 비교"""
    if len(boxes) == 0:  # 박스가 없으면
        return np.zeros(0, dtype=int)  # 빈 결과
    b = boxes.astype(np.float32).copy()  # 원본 보호용 복사
    if classes is not None:  # 클래스별 NMS 일 때
        b += classes[:, None].astype(np.float32) * 10000.0  # 클래스마다 멀리 떨어뜨려서 서로 안 겹치게
    xywh = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in b]  # OpenCV 형식
    keep = np.array(cv2.dnn.NMSBoxes(xywh, [float(s) for s in scores], 0.0, iou), dtype=int).reshape(-1)  # NMS
    return keep[np.argsort(-scores[keep])][:MAX_DET]  # 점수 높은 순 + 최대 개수


def rotated_nms(boxes, scores, angles, iou):
    """회전 박스([중심x, 중심y, 너비, 높이] + 라디안 각도)용 NMS"""
    rects = [(tuple(map(float, b[:2])), tuple(map(float, b[2:])), float(a))  # OpenCV 회전 박스는 도 단위
             for b, a in zip(boxes, np.degrees(angles))]
    keep = np.array(cv2.dnn.NMSBoxesRotated(rects, [float(s) for s in scores], 0.0, iou), dtype=int).reshape(-1)
    return keep[np.argsort(-scores[keep])][:MAX_DET]  # 점수 높은 순 + 최대 개수


def rectangle(box):
    """[x1, y1, x2, y2] → 네 꼭짓점 (4, 2)"""
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def bounds(points):
    """다각형 (N, 2) → 감싸는 박스 [x1, y1, x2, y2]"""
    return np.concatenate((points.min(axis=0), points.max(axis=0)))


def polygon_overlap(first, second):
    """볼록 다각형 두 개의 (IoU, 작은 쪽 기준 겹침 비율 IoS)"""
    if (np.minimum(first.max(axis=0), second.max(axis=0))
            <= np.maximum(first.min(axis=0), second.min(axis=0))).any():  # 박스부터 안 겹치면
        return 0.0, 0.0
    a, b = cv2.contourArea(first), cv2.contourArea(second)
    area, _ = cv2.intersectConvexConvex(first, second)  # 겹친 넓이
    area = min(max(area, 0.0), a, b)
    if area <= 0:
        return 0.0, 0.0
    return area / (a + b - area), area / min(a, b)


# =====================================================================
# ① 주차면·차량 찾기 (slot.onnx / car_seg.onnx / car_obb.onnx)
# =====================================================================
def mask_contour(coefs, proto, box, size, content):
    """세그멘테이션 계수 → 마스크 외곽선 (letterbox 좌표). 박스와 회색 여백 밖은 잘라냄"""
    mask = (coefs @ proto.reshape(len(proto), -1)).reshape(proto.shape[1:])  # 계수 x 재료 = 마스크 값
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_LINEAR)  # 모델 입력 크기로 확대
    left, top, width, height = content
    x1, y1 = np.maximum(np.floor(box[:2]).astype(int), (left, top))
    x2, y2 = np.minimum(np.ceil(box[2:]).astype(int), (left + width, top + height))
    if x1 >= x2 or y1 >= y2:
        return None
    cutoff = np.log(MASK_THRESHOLD / (1 - MASK_THRESHOLD))  # 확률 기준 → 로짓 기준 (0.5 → 0)
    binary = (mask[y1:y2, x1:x2] > cutoff).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)  # 가장 큰 덩어리
    simplified = cv2.approxPolyDP(contour, 0.5, True)
    if len(simplified) >= 3:
        contour = simplified
    return contour.reshape(-1, 2).astype(np.float32) + np.array([x1, y1], np.float32)


def valid_vehicle(size, center, width, height):
    """차량 박스 크기·종횡비·중심점이 정상 범위인지 (원본 좌표 기준)"""
    short, long = sorted(size)
    cx, cy = center
    return (
        short > 0
        and MIN_VEHICLE_AREA_PX <= short * long <= MAX_VEHICLE_IMAGE_AREA_RATIO * width * height
        and long / short <= MAX_VEHICLE_ASPECT_RATIO
        and 0 <= cx < width
        and 0 <= cy < height
    )


def detect(img, key, model, *, conf_threshold=None, include_masks=True):
    """사진 → (확신도 통과 후보 수, [Detection, ...] 원본좌표)"""
    height, width = img.shape[:2]  # 원본 크기
    padded, scale, left, top, resized_w, resized_h = letterbox(img, model.size)  # 정사각형으로 맞추기
    outputs = model.session.run(None, {model.input_name: to_input(padded)})  # 모델 실행
    rows = outputs[0][0] if model.processed else outputs[0][0].T  # (후보수, 값) 모양으로
    proto = outputs[1][0] if key == "car_seg" else None  # 마스크 재료 (세그멘테이션만)
    num_classes = len(model.names)

    if model.processed:  # NMS까지 끝난 형식
        scores = rows[:, 4]
        class_ids = rows[:, 5]
    else:  # 기본 형식
        class_scores = rows[:, 4:4 + num_classes]
        class_ids = class_scores.argmax(axis=1)
        scores = class_scores.max(axis=1)

    default_conf = SLOT_CONF if key == "slot" else CAR_CONF
    conf = default_conf if conf_threshold is None else float(conf_threshold)
    valid = (np.isfinite(rows).all(axis=1) & (scores >= conf) & (scores <= 1)
             & (class_ids >= 0) & (class_ids < num_classes) & (class_ids == np.floor(class_ids)))
    rows, scores, class_ids = rows[valid], scores[valid], class_ids[valid].astype(int)
    candidate_count = len(rows)
    if not candidate_count:
        return candidate_count, []

    boxes = rows[:, :4]
    angles = rows[:, -1] if key == "car_obb" else None  # OBB 는 마지막 값이 각도(라디안)
    origin = np.array([left, top], dtype=np.float32)
    if model.processed:
        sizes = boxes[:, 2:] - boxes[:, :2]
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    else:
        sizes, centers = boxes[:, 2:], boxes[:, :2]
    # 차량 크기와 중심을 검사한 후 NMS를 적용해 비정상 후보가 정상 차량을 가리지 않게 한다.
    if key != "slot":
        valid = np.array([valid_vehicle(s, c, width, height)
                          for s, c in zip(sizes / scale, (centers - origin) / scale)])
    else:
        valid = (sizes > 0).all(axis=1)
    if not valid.any():
        return candidate_count, []

    rows, scores, class_ids, boxes = rows[valid], scores[valid], class_ids[valid], boxes[valid]
    if angles is not None:
        angles = angles[valid]
    elif not model.processed:
        boxes = xywh_to_xyxy(boxes)
    if model.processed:
        keep = np.argsort(-scores)[:MAX_DET]
    elif angles is not None:
        keep = rotated_nms(boxes, scores, angles, CAR_NMS_IOU)
    else:
        keep = nms(boxes, scores, SLOT_NMS_IOU if key == "slot" else CAR_NMS_IOU)
    image_size = np.array([width, height], dtype=np.float32)

    detections = []
    for i in keep:
        box = boxes[i]
        score = float(scores[i])
        label = model.names[class_ids[i]]
        if angles is not None:  # 회전 박스
            rotated = (tuple(map(float, box[:2])), tuple(map(float, box[2:])), float(np.degrees(angles[i])))
            corners = (cv2.boxPoints(rotated) - origin) / scale
            # 회전 사각형 자체는 보존하며 표시용 축 정렬 박스만 이미지 경계로 제한한다.
            bbox = np.clip(bounds(corners), 0, np.tile(image_size, 2))
            detections.append(Detection(key, label, score, bbox, corners, obb=corners, obb_score=score))
            continue

        points = np.clip((rectangle(box) - origin) / scale, 0, image_size)
        bbox = bounds(points)
        if cv2.contourArea(points) <= 0:
            continue
        contour = None
        if proto is not None and include_masks:  # 세그멘테이션이면 마스크 외곽선
            offset = 6 if model.processed else 4 + num_classes
            contour = mask_contour(rows[i, offset:], proto, box, model.size, (left, top, resized_w, resized_h))
            if contour is not None:
                contour = np.clip((contour - origin) / scale, 0, image_size)
                if len(contour) < 3 or cv2.contourArea(contour) < MIN_MASK_AREA_PX:
                    contour = None
        geometry = points if contour is None else contour
        detections.append(Detection(key, label, score, bbox, geometry, segmentation=contour))
    return candidate_count, detections


def remove_duplicate_spaces(slots):
    """같은 주차면이 여러 번 잡히면 확신도 높은 것 하나만 남김"""
    kept = []
    for slot in sorted(slots, key=lambda item: -item.score):  # 확신도 높은 것부터
        if all(polygon_overlap(slot.polygon, other.polygon)[1] < SLOT_DUPLICATE_IOS for other in kept):
            kept.append(slot)
    return kept


# =====================================================================
# ② 차량 앙상블 (세그멘테이션 + OBB)
# =====================================================================
def merge_vehicles(segmented, rotated):
    """같은 차를 두 모델이 잡았으면 하나로 합침. (합친 차량 목록, 합쳐진 쌍 개수)"""
    seg_hulls = [cv2.convexHull(item.polygon).reshape(-1, 2) for item in segmented]  # 볼록 껍질로 비교
    matches = []
    for i, hull in enumerate(seg_hulls):
        for j, obb in enumerate(rotated):
            iou, ios = polygon_overlap(hull, obb.polygon)
            if iou >= MERGE_IOU or ios >= MERGE_IOS:
                matches.append((iou, ios, i, j))

    # 가장 잘 겹치는 쌍부터 하나씩 합친다. 두 모델의 원본 좌표와 OBB 점수를 함께 보존한다.
    paired_seg, paired_obb = set(), set()
    merged = list(segmented)
    for iou, _, i, j in sorted(matches, reverse=True):
        if i in paired_seg or j in paired_obb:
            continue
        seg, obb = segmented[i], rotated[j]
        # IoU는 낮은데 IoS로만 짝이 됐다면 한쪽이 다른 쪽을 크게 감싼 것이다
        # (마스크가 옆 차·통로까지 번지거나 여러 대를 한 덩어리로 잡은 경우). 차 한 대에 가까운 작은 쪽 모양으로 판정한다.
        seg_is_tighter = iou >= MERGE_IOU or cv2.contourArea(seg_hulls[i]) <= cv2.contourArea(obb.polygon)
        if seg.segmentation is not None and seg_is_tighter:
            merged[i] = replace(seg, obb=obb.obb, obb_score=obb.score)
        else:
            merged[i] = replace(obb, segmentation=seg.segmentation)  # OBB 모양으로 판정, 마스크는 참고용으로 보존
        paired_seg.add(i)
        paired_obb.add(j)
    merged.extend(obb for j, obb in enumerate(rotated) if j not in paired_obb)  # OBB 만 잡은 차 추가
    return merged, len(paired_obb)


def infer(img):
    """사진 → (차량 목록, 주차면 목록, 모델별 집계)"""
    detections, stats = {}, {}
    for key, model in get_models().items():
        candidates, detections[key] = detect(img, key, model)
        stats[key] = {"confidence_candidates": candidates, "detections": len(detections[key])}
    vehicles, duplicates = merge_vehicles(detections["car_seg"], detections["car_obb"])
    return vehicles, remove_duplicate_spaces(detections["slot"]), {
        **stats,
        "before_merge": len(detections["car_seg"]) + len(detections["car_obb"]),
        "matched_duplicates": duplicates,
        "after_merge": len(vehicles),
    }


# =====================================================================
# ③ 판정
# =====================================================================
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


def assess(vehicle, slots, width, height):
    # 위에서 수직으로 찍은 사진이므로 차량 외곽선 전체(사진 안쪽)를 바닥 영역으로 본다.
    footprint = clip_polygon(vehicle.polygon, (0, 0, width, height))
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
    elif outside >= OVERLINE_RATIO:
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


def analyze_image(img):
    start = time.perf_counter()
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
            **assess(vehicle, slots, width, height),
        }
        for i, vehicle in enumerate(vehicles)
    ]
    empty_count = sum(slot.label == "empty" for slot in slots)
    return {
        "사진크기": [width, height],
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
        x1, y1, x2, y2 = (int(round(v)) for v in c["좌표"])  # 박스 좌표 (실수 → 정수)
        if c["코드"] == "UNKNOWN":  # 판정 불가
            color = COLOR_CAR_UNKNOWN  # 노랑
        else:  # 정상/위반 후보
            color = COLOR_CAR_BAD if c["violation_status"] == "candidate" else COLOR_CAR_OK  # 빨강/초록
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick)  # 박스
        fp = np.rint(c["footprint_polygon"]).astype(np.int32)  # 판정에 쓴 바닥 영역 (응답 값 그대로)
        if len(fp) >= 3:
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
