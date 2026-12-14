# ~~ 훈석 ONNX 추론을 Service로 옮겼으며 프로젝트 model 폴더의 차량·주차면 모델을 사용한다.
"""공용 ONNX 모델을 읽고 원본 이미지 좌표로 탐지 결과를 복원한다."""

import ast
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import onnxruntime as ort


MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
MODEL_SPECS = {
    "car_seg": ("segment", {"car"}),
    "car_obb": ("obb", {"small vehicle"}),
    "slot": ("detect", {"empty", "occupied"}),
}
MAX_DETECTIONS = 300
CAR_CONF = 0.30
SLOT_CONF = 0.25
CAR_NMS_IOU = 0.45
SLOT_NMS_IOU = 0.55
SLOT_DUPLICATE_IOS = 0.85
MERGE_IOU = 0.50
MERGE_IOS = 0.70
MASK_THRESHOLD = 0.50
MIN_VEHICLE_AREA_PX = 16
MAX_VEHICLE_IMAGE_AREA_RATIO = 0.25
MAX_VEHICLE_ASPECT_RATIO = 6.0
MIN_MASK_AREA_PX = 4

logger = logging.getLogger(__name__)
_sessions = {}
_load_lock = Lock()


class ModelError(RuntimeError):
    def __init__(self, model, code):
        self.model = model
        self.code = code
        super().__init__(f"{model}.onnx: {code}")


@dataclass(frozen=True)
class Model:
    session: ort.InferenceSession
    input_name: str
    size: int
    names: dict[int, str]
    processed: bool


@dataclass(frozen=True)
class Detection:
    source: str
    label: str
    score: float
    box: np.ndarray
    polygon: np.ndarray
    segmentation: np.ndarray | None = None
    obb: np.ndarray | None = None
    obb_score: float | None = None


def load_model(key):
    path = MODEL_DIR / f"{key}.onnx"
    if not path.is_file():
        raise ModelError(key, "MODEL_MISSING")
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        meta = session.get_modelmeta().custom_metadata_map
        task, expected_names = MODEL_SPECS[key]
        names = dict(ast.literal_eval(meta["names"]))
        if meta["task"] != task or set(names.values()) != expected_names or set(names) != set(range(len(names))):
            raise ValueError("모델 작업 유형 또는 클래스 이름 불일치")

        model_input, = session.get_inputs()
        batch, channels, height, width = model_input.shape
        if (batch, channels) != (1, 3) or not isinstance(height, int) or height != width:
            raise ValueError("고정 크기의 정사각형 NCHW 입력이 필요합니다.")
        if model_input.type != "tensor(float)":
            raise ValueError("FP32 ONNX 입력이 필요합니다.")

        outputs = session.get_outputs()
        if len(outputs) != (2 if task == "segment" else 1):
            raise ValueError("모델 출력 개수 불일치")
        args = ast.literal_eval(meta.get("args", "{}"))
        processed = args.get("nms") is True or meta.get("end2end", "").lower() == "true"
        mask_channels = outputs[1].shape[1] if task == "segment" else 0
        row_width = (6 if processed else 4 + len(names)) + mask_channels + (task == "obb")
        if outputs[0].shape[2 if processed else 1] != row_width or (processed and task == "obb"):
            raise ValueError("지원하지 않는 ONNX 출력 형식")
        return Model(session, model_input.name, height, names, processed)
    except Exception as exc:
        logger.exception("%s 모델을 로드할 수 없습니다.", key)
        raise ModelError(key, "MODEL_LOAD_FAILED") from exc


def get_models():
    # 동시 요청에서도 한 번에 하나씩 로드한다. 실패한 모델은 다음 요청에서 다시 확인한다.
    with _load_lock:
        for key in MODEL_SPECS:
            if key not in _sessions:
                _sessions[key] = load_model(key)
        return _sessions.copy()


def letterbox(img, size):
    height, width = img.shape[:2]
    scale = min(size / height, size / width)
    resized_w, resized_h = max(1, round(width * scale)), max(1, round(height * scale))
    resized = cv2.resize(img, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    left, top = (size - resized_w) // 2, (size - resized_h) // 2
    padded = cv2.copyMakeBorder(
        resized, top, size - resized_h - top, left, size - resized_w - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    return padded, scale, left, top, resized_w, resized_h


def to_input(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def xywh_to_xyxy(boxes):
    half = boxes[:, 2:] / 2
    return np.concatenate((boxes[:, :2] - half, boxes[:, :2] + half), axis=1)


def rectangle(box):
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def bounds(points):
    return np.concatenate((points.min(axis=0), points.max(axis=0)))


def nms(boxes, scores, key, angles):
    if key == "car_obb":
        # ONNX는 라디안, OpenCV의 회전 박스는 도 단위를 사용한다.
        rects = [(tuple(map(float, b[:2])), tuple(map(float, b[2:])), float(a))
                 for b, a in zip(boxes, np.degrees(angles))]
        keep = cv2.dnn.NMSBoxesRotated(rects, scores.tolist(), 0.0, CAR_NMS_IOU)
    else:
        xywh = boxes.copy()
        xywh[:, 2:] -= xywh[:, :2]
        threshold = SLOT_NMS_IOU if key == "slot" else CAR_NMS_IOU
        keep = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.0, threshold)
    return np.asarray(keep, dtype=int).reshape(-1)[:MAX_DETECTIONS]


def mask_contour(coefs, proto, box, size, content):
    # 로짓 0은 마스크 확률 0.5에 해당한다. 박스와 letterbox의 패딩을 함께 잘라낸다.
    mask = (coefs @ proto.reshape(len(proto), -1)).reshape(proto.shape[1:])
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_LINEAR)
    left, top, width, height = content
    x1, y1 = np.maximum(np.floor(box[:2]).astype(int), (left, top))
    x2, y2 = np.minimum(np.ceil(box[2:]).astype(int), (left + width, top + height))
    if x1 >= x2 or y1 >= y2:
        return None
    cutoff = np.log(MASK_THRESHOLD / (1 - MASK_THRESHOLD))
    binary = (mask[y1:y2, x1:x2] > cutoff).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    simplified = cv2.approxPolyDP(contour, 0.5, True)
    if len(simplified) >= 3:
        contour = simplified
    return contour.reshape(-1, 2).astype(np.float32) + np.array([x1, y1], np.float32)


def valid_vehicle(size, center, width, height):
    short, long = sorted(size)
    cx, cy = center
    return (
        short > 0
        and MIN_VEHICLE_AREA_PX <= short * long <= MAX_VEHICLE_IMAGE_AREA_RATIO * width * height
        and long / short <= MAX_VEHICLE_ASPECT_RATIO
        and 0 <= cx < width
        and 0 <= cy < height
    )


def detect(img, key, model):
    """모델의 필터링 전 후보 수와 원본 좌표로 복원한 탐지를 반환한다."""
    height, width = img.shape[:2]
    padded, scale, left, top, resized_w, resized_h = letterbox(img, model.size)
    outputs = model.session.run(None, {model.input_name: to_input(padded)})
    rows = outputs[0][0] if model.processed else outputs[0][0].T
    proto = outputs[1][0] if key == "car_seg" else None
    num_classes = len(model.names)

    if model.processed:
        scores = rows[:, 4]
        class_ids = rows[:, 5]
    else:
        class_scores = rows[:, 4:4 + num_classes]
        class_ids = class_scores.argmax(axis=1)
        scores = class_scores.max(axis=1)

    conf = SLOT_CONF if key == "slot" else CAR_CONF
    valid = (np.isfinite(rows).all(axis=1) & (scores >= conf) & (scores <= 1)
             & (class_ids >= 0) & (class_ids < num_classes) & (class_ids == np.floor(class_ids)))
    rows, scores, class_ids = rows[valid], scores[valid], class_ids[valid].astype(int)
    candidate_count = len(rows)
    if not candidate_count:
        return candidate_count, []

    boxes = rows[:, :4]
    angles = rows[:, -1] if key == "car_obb" else None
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
    keep = np.argsort(-scores)[:MAX_DETECTIONS] if model.processed else nms(boxes, scores, key, angles)
    image_size = np.array([width, height], dtype=np.float32)

    detections = []
    for i in keep:
        box = boxes[i]
        score = float(scores[i])
        label = model.names[class_ids[i]]
        if angles is not None:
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
        if proto is not None:
            offset = 6 if model.processed else 4 + num_classes
            contour = mask_contour(rows[i, offset:], proto, box, model.size, (left, top, resized_w, resized_h))
            if contour is not None:
                contour = np.clip((contour - origin) / scale, 0, image_size)
                if len(contour) < 3 or cv2.contourArea(contour) < MIN_MASK_AREA_PX:
                    contour = None
        geometry = points if contour is None else contour
        detections.append(Detection(key, label, score, bbox, geometry, segmentation=contour))
    return candidate_count, detections


def polygon_overlap(first, second):
    # 볼록 다각형끼리 계산하며, 앙상블에서는 세그멘테이션 외곽선의 볼록 껍질을 사용한다.
    if (np.minimum(first.max(axis=0), second.max(axis=0))
            <= np.maximum(first.min(axis=0), second.min(axis=0))).any():
        return 0.0, 0.0
    a, b = cv2.contourArea(first), cv2.contourArea(second)
    area, _ = cv2.intersectConvexConvex(first, second)
    area = min(max(area, 0.0), a, b)
    if area <= 0:
        return 0.0, 0.0
    return area / (a + b - area), area / min(a, b)


def deduplicate_slots(slots):
    kept = []
    for slot in sorted(slots, key=lambda item: -item.score):
        if all(polygon_overlap(slot.polygon, other.polygon)[1] < SLOT_DUPLICATE_IOS for other in kept):
            kept.append(slot)
    return kept


def merge_vehicles(segmented, rotated):
    seg_hulls = [cv2.convexHull(item.polygon).reshape(-1, 2) for item in segmented]
    matches = []
    for i, hull in enumerate(seg_hulls):
        for j, obb in enumerate(rotated):
            iou, ios = polygon_overlap(hull, obb.polygon)
            if iou >= MERGE_IOU or ios >= MERGE_IOS:
                matches.append((iou, ios, i, j))

    # 가장 잘 겹치는 쌍부터 하나씩 합친다. 두 모델의 원본 좌표와 OBB 점수를 함께 보존한다.
    paired_seg, paired_obb = set(), set()
    merged = list(segmented)
    for _, _, i, j in sorted(matches, reverse=True):
        if i in paired_seg or j in paired_obb:
            continue
        seg, obb = segmented[i], rotated[j]
        if seg.segmentation is not None:
            merged[i] = replace(seg, obb=obb.obb, obb_score=obb.score)
        else:
            merged[i] = obb
        paired_seg.add(i)
        paired_obb.add(j)
    merged.extend(obb for j, obb in enumerate(rotated) if j not in paired_obb)
    return merged, len(paired_obb)


def infer(img):
    detections, stats = {}, {}
    for key, model in get_models().items():
        try:
            candidates, detections[key] = detect(img, key, model)
        except Exception as exc:
            logger.exception("%s 모델 추론을 실행할 수 없습니다.", key)
            raise ModelError(key, "MODEL_INFERENCE_FAILED") from exc
        stats[key] = {"confidence_candidates": candidates, "detections": len(detections[key])}
    vehicles, duplicates = merge_vehicles(detections["car_seg"], detections["car_obb"])
    return vehicles, deduplicate_slots(detections["slot"]), {
        **stats,
        "before_merge": len(detections["car_seg"]) + len(detections["car_obb"]),
        "matched_duplicates": duplicates,
        "after_merge": len(vehicles),
    }
