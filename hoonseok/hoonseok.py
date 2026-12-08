"""



- 혼자 실행:   python hoonseok/hoonseok.py   →  http://127.0.0.1:8001/docs
- 팀 앱에 붙이기:  from hoonseok.hoonseok import router  →  app.include_router(router)
"""
import io  # 업로드된 바이트를 파일처럼 다루기
import os  # 파일 경로 다루기
import threading  # 모델을 한 번만 불러오도록 잠금
import time  # 처리 시간 재기

import cv2  # 그림 처리 / 다각형 계산
import numpy as np  # 숫자 배열 계산
import onnxruntime as ort  # ONNX 모델 실행 (torch 없이)
from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile  # API 만들기
from fastapi.middleware.cors import CORSMiddleware  # React 에서 호출 허용
from fastapi.responses import Response  # jpg 그림 응답
from PIL import Image, ImageOps  # 사진 열기 + 휴대폰 회전 정보 반영


# =====================================================================
# 설정 상수 (숫자는 전부 여기서 조절)
# =====================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # 이 파일이 있는 폴더 (실행 위치와 상관없음)
SPACE_MODEL_FILES = ["best.onnx", "best (3).onnx"]  # 주차면 모델 후보 이름 (앞에서부터 찾음)
CAR_MODEL_FILES = ["car.onnx"]  # 차량 모델 후보 이름
PORT = 8001  # 혼자 실행할 때 포트 (팀 앱 wook.py 가 8000 사용 중이라 피함)

SPACE_IMGSZ = 640  # 주차면 모델 입력 크기 (모델에서 못 읽을 때만 사용)
SPACE_CONF = 0.25  # 주차면 확신도 기준 (이보다 낮으면 버림)
SPACE_IOU = 0.7  # 주차면 NMS 겹침 기준 (nms=False 모델일 때만 사용)
MASK_THRESHOLD = 0.5  # 마스크 확률이 이보다 크면 주차면 픽셀로 봄
SPACE_DUPLICATE_OVERLAP = 0.5  # 두 주차면이 (작은 칸 기준) 이 비율 이상 겹치면 같은 칸으로 보고 하나만 남김
SPACE_STATE_NAMES = {0: "빈자리", 1: "주차됨"}  # 클래스 번호 → 상태 이름

CAR_IMGSZ = 1280  # 차량 모델 입력 크기 (모델에서 못 읽을 때만 사용)
CAR_CONF = 0.3  # 차량 확신도 기준
CAR_IOU = 0.7  # 차량 NMS 겹침 기준 (클래스 상관없이)
CAR_CLASSES = (2, 5, 7)  # COCO 번호: 2 승용차, 5 버스, 7 트럭

MAX_DET = 300  # 모델별 최대 결과 개수

FOOTPRINT_RATIO = 0.25  # 차 박스 아래쪽 몇 %를 '바닥 영역'으로 볼지 (0.25 = 아래 1/4)
MIN_OVERLAP = 0.10  # 이 비율 미만으로 겹친 칸은 '안 겹친 것'으로 무시
TWO_SLOT_OVERLAP = 0.25  # 두 칸 이상과 각각 이 비율 이상 겹치면 '두 칸 걸침'
OCCUPIED_FIX_OVERLAP = 0.30  # 차 바닥이 이 비율 이상 겹친 칸은 '주차됨'으로 바로잡음

CODE_TEXT = {  # 판정 코드 → 한국어
    "NORMAL": "정상",
    "2SLOT": "두 칸 걸침",
    "NOPARK": "구역 외 주차",
    "UNKNOWN": "판정 불가",
}
VIOLATION_CODES = ("2SLOT", "NOPARK")  # 위반으로 치는 코드

COLOR_EMPTY = (0, 200, 0)  # 빈자리 = 초록 (BGR 순서)
COLOR_OCCUPIED = (0, 0, 255)  # 주차됨 = 빨강
COLOR_CAR_OK = (0, 200, 0)  # 정상 차 = 초록 박스
COLOR_CAR_BAD = (0, 0, 255)  # 위반 차 = 빨강 박스
COLOR_CAR_UNKNOWN = (0, 200, 255)  # 판정 불가 차 = 노랑 박스
FILL_ALPHA = 0.35  # 주차면 반투명 정도 (0 투명 ~ 1 불투명)


# =====================================================================
# 모델 불러오기 (첫 요청 때 한 번만)
# =====================================================================
_sessions = {}  # 불러온 모델 보관함
_load_lock = threading.Lock()  # 동시에 두 번 불러오지 않게 잠금


def find_model(file_names, label):
    """후보 이름들 중 실제로 있는 파일 경로를 돌려줌"""
    for name in file_names:  # 후보를 차례로 확인
        path = os.path.join(BASE_DIR, name)  # 이 파일 옆 경로
        if os.path.exists(path):  # 파일이 있으면
            return path  # 그 경로 사용
    raise FileNotFoundError(  # 하나도 없으면 알기 쉬운 오류
        f"{label} 모델 파일이 없습니다. {BASE_DIR} 폴더에 {file_names[0]} 을 넣어 주세요."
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


def get_models():
    """(주차면 모델, 차량 모델) 을 돌려줌. 처음 한 번만 실제로 불러옴"""
    with _load_lock:  # 한 번에 한 요청만 들어오게
        if "space" not in _sessions:  # 주차면 모델이 아직 없으면
            _sessions["space"] = open_session(find_model(SPACE_MODEL_FILES, "주차면"), "주차면")
        if _sessions.get("car") is None:  # 차량 모델이 아직 없으면
            try:
                _sessions["car"] = open_session(find_model(CAR_MODEL_FILES, "차량"), "차량")
            except FileNotFoundError as e:  # 차량 모델이 없으면 주차면만 분석
                print("[경고]", e, "→ 차량 판정 없이 주차면만 분석합니다.")
                _sessions["car"] = None
    return _sessions["space"], _sessions["car"]  # 차량 모델은 없으면 None


def input_size(sess, default):
    """모델 입력 크기(정사각형 한 변) 읽기"""
    shape = sess.get_inputs()[0].shape  # [1, 3, 높이, 너비]
    return shape[2] if isinstance(shape[2], int) else default  # 숫자가 아니면 기본값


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


# =====================================================================
# ① 주차면 찾기 (best.onnx, 세그멘테이션)
# =====================================================================
def detect_spaces(img, sess):
    """사진 → [{'polygon': 원본좌표 다각형(N,2), 'score': 확신도, 'cls': 0빈자리/1주차됨}, ...]"""
    H, W = img.shape[:2]  # 원본 크기
    size = input_size(sess, SPACE_IMGSZ)  # 모델 입력 크기 (640)
    padded, r, left, top, nw, nh = letterbox(img, size)  # 정사각형으로 맞추기
    outs = sess.run(None, {sess.get_inputs()[0].name: to_input(padded)})  # 모델 실행
    det = np.asarray(outs[0], dtype=np.float32)[0]  # 탐지 결과 (배치 1 제거)
    proto = np.asarray(outs[1], dtype=np.float32)[0]  # 마스크 재료 (32, 160, 160)
    nm = proto.shape[0]  # 마스크 계수 개수 (32)

    if det.shape[0] > det.shape[1]:  # (후보수, 38) 모양 → nms=True 로 내보낸 형식
        boxes = det[:, :4]  # x1, y1, x2, y2
        scores = det[:, 4]  # 확신도
        classes = det[:, 5].round().astype(int)  # 클래스
        coefs = det[:, 6:6 + nm]  # 마스크 계수 32개
        keep = np.where(scores >= SPACE_CONF)[0]  # 확신도 기준 통과한 것만
        keep = keep[np.argsort(-scores[keep])][:MAX_DET]  # 점수 높은 순
    else:  # (38, 8400) 모양 → nms=False 기본 형식, NMS 직접 적용
        det = det.T  # (8400, 38) 로 돌림
        nc = det.shape[1] - 4 - nm  # 클래스 수 (2)
        boxes = xywh_to_xyxy(det[:, :4])  # 박스 형식 변환
        cls_scores = det[:, 4:4 + nc]  # 클래스별 점수
        classes = cls_scores.argmax(1)  # 가장 높은 클래스
        scores = cls_scores.max(1)  # 그 점수
        coefs = det[:, 4 + nc:]  # 마스크 계수
        cand = np.where(scores >= SPACE_CONF)[0]  # 확신도 통과 후보
        keep = cand[nms(boxes[cand], scores[cand], SPACE_IOU, classes[cand])]  # 클래스별 NMS

    if len(keep) == 0:  # 주차면이 하나도 없으면
        return []  # 빈 목록
    boxes, scores, classes, coefs = boxes[keep], scores[keep], classes[keep], coefs[keep]  # 남은 것만

    ph, pw = proto.shape[1:]  # 마스크 재료 크기 (160, 160)
    masks = coefs @ proto.reshape(nm, -1)  # 계수 x 재료 = 칸별 마스크 값
    masks = (1.0 / (1.0 + np.exp(-masks))).reshape(-1, ph, pw)  # 0~1 확률로 (시그모이드)

    spaces = []  # 결과 담을 목록
    for box, score, cls, m in zip(boxes, scores, classes, masks):  # 칸마다
        m = cv2.resize(m, (size, size), interpolation=cv2.INTER_LINEAR)  # 160 → 640 확대
        x1, y1 = np.floor(np.clip(box[:2], 0, size)).astype(int)  # 박스 왼쪽 위 (정수)
        x2, y2 = np.ceil(np.clip(box[2:], 0, size)).astype(int)  # 박스 오른쪽 아래 (정수)
        binary = np.zeros((size, size), np.uint8)  # 빈 마스크
        binary[y1:y2, x1:x2] = (m[y1:y2, x1:x2] > MASK_THRESHOLD)  # 박스 안쪽만 주차면 픽셀 표시
        binary = binary[top:top + nh, left:left + nw]  # 회색 여백 잘라내기
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # 테두리 찾기
        if contours:  # 테두리가 있으면
            pts = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)  # 가장 큰 덩어리
        else:  # 마스크가 너무 작으면 박스 네 꼭짓점 사용
            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32) - [left, top]
        pts = pts / r  # 640 좌표 → 원본 사진 좌표
        pts[:, 0] = pts[:, 0].clip(0, W)  # 사진 밖으로 안 나가게 (가로)
        pts[:, 1] = pts[:, 1].clip(0, H)  # 사진 밖으로 안 나가게 (세로)
        hull = cv2.convexHull(pts.astype(np.float32))  # 볼록 다각형으로 (겹침 계산용)
        simple = cv2.approxPolyDP(hull, 0.01 * cv2.arcLength(hull, True), True)  # 꼭짓점 줄이기
        if len(simple) >= 3:  # 줄여도 삼각형 이상이면
            hull = simple  # 줄인 것 사용
        hull = hull.reshape(-1, 2).astype(np.float32)  # (N, 2) 모양으로
        if len(hull) < 3 or cv2.contourArea(hull) < 1:  # 넓이가 없으면
            continue  # 버림
        spaces.append({"polygon": hull, "score": float(score), "cls": int(cls)})  # 결과 추가
    return remove_duplicate_spaces(spaces)  # 같은 칸이 두 번 잡힌 것 정리 후 돌려줌


def remove_duplicate_spaces(spaces):
    """같은 주차면이 여러 번 잡히면 확신도 높은 것 하나만 남김 (spaces 는 확신도 높은 순)"""
    kept = []  # 남길 주차면
    for s in sorted(spaces, key=lambda s: -s["score"]):  # 확신도 높은 것부터
        area = cv2.contourArea(s["polygon"])  # 이 칸 넓이
        duplicate = False  # 중복 여부
        for k in kept:  # 이미 남긴 칸들과 비교
            inter, _ = cv2.intersectConvexConvex(s["polygon"], k["polygon"])  # 겹친 넓이
            smaller = min(area, cv2.contourArea(k["polygon"]))  # 둘 중 작은 칸 넓이
            if smaller > 0 and inter / smaller >= SPACE_DUPLICATE_OVERLAP:  # 많이 겹치면
                duplicate = True  # 같은 칸으로 봄
                break
        if not duplicate:  # 중복이 아니면
            kept.append(s)  # 남김
    return kept  # 정리된 주차면 목록


# =====================================================================
# ② 차 찾기 (car.onnx, COCO 검출)
# =====================================================================
def detect_cars(img, sess):
    """사진 → ([[x1, y1, x2, y2], ...] 원본좌표, [확신도, ...])"""
    H, W = img.shape[:2]  # 원본 크기
    size = input_size(sess, CAR_IMGSZ)  # 모델 입력 크기 (1280)
    padded, r, left, top, _, _ = letterbox(img, size)  # 정사각형으로 맞추기
    out = np.asarray(sess.run(None, {sess.get_inputs()[0].name: to_input(padded)})[0], dtype=np.float32)[0]  # 실행
    if out.shape[-1] == 6:  # (300, 6) = 이미 정리된 형식
        boxes, scores = out[:, :4], out[:, 4]  # 박스, 확신도
        classes = out[:, 5].round().astype(int)  # 클래스
    else:  # (84, 33600) = 기본 형식
        if out.shape[0] < out.shape[1]:  # 가로세로가 뒤집혀 있으면
            out = out.T  # (33600, 84) 로 돌림
        boxes = xywh_to_xyxy(out[:, :4])  # 박스 형식 변환
        classes = out[:, 4:].argmax(1)  # 가장 높은 클래스
        scores = out[:, 4:].max(1)  # 그 점수
    cand = np.where((scores >= CAR_CONF) & np.isin(classes, CAR_CLASSES))[0]  # 확신도 + 차 종류만
    keep = cand[nms(boxes[cand], scores[cand], CAR_IOU)]  # 클래스 상관없이 NMS
    boxes, scores = boxes[keep].copy(), scores[keep]  # 남은 것만
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / r).clip(0, W)  # 가로 좌표 → 원본
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / r).clip(0, H)  # 세로 좌표 → 원본
    return [[float(v) for v in b] for b in boxes], [float(s) for s in scores]  # 파이썬 목록으로


# =====================================================================
# ③ 판정 (모델 없이도 시험 가능한 순수 계산 부분)
# =====================================================================
def footprint_of(box):
    """차 박스 → 바닥 영역(아래쪽 FOOTPRINT_RATIO 만큼) 네 꼭짓점"""
    x1, y1, x2, y2 = box  # 박스 좌표
    base_top = y2 - (y2 - y1) * FOOTPRINT_RATIO  # 바닥 영역 윗변 높이
    return np.array([[x1, base_top], [x2, base_top], [x2, y2], [x1, y2]], np.float32)  # 사각형


def overlap_ratio(footprint, polygon):
    """바닥 영역과 주차면이 겹친 넓이 ÷ 바닥 영역 넓이 (0~1)"""
    area = cv2.contourArea(footprint)  # 바닥 영역 넓이
    if area <= 0:  # 넓이가 0이면 (이상한 박스)
        return 0.0  # 겹침 없음
    inter, _ = cv2.intersectConvexConvex(footprint, np.asarray(polygon, np.float32))  # 겹친 넓이
    return float(min(max(inter, 0.0) / area, 1.0))  # 0~1 사이로


def judge(car_boxes, spaces):
    """
    차 박스들과 주차면들을 비교해서 판정.
    car_boxes: [[x1, y1, x2, y2], ...]
    spaces:    [{'polygon': (N,2), 'cls': 0 또는 1}, ...]
    돌려줌: (차별 결과 목록, 바로잡은 주차면 상태 목록)
    """
    states = [int(s["cls"]) for s in spaces]  # 모델이 본 빈자리/주차됨 (기본값)
    results = []  # 차별 결과
    for box in car_boxes:  # 차마다
        if not spaces:  # 사진에 주차면이 하나도 없으면
            results.append({"code": "UNKNOWN", "spaces": [], "ratios": []})  # 판정 불가
            continue  # 다음 차
        fp = footprint_of(box)  # 바닥 영역
        ratios = [overlap_ratio(fp, s["polygon"]) for s in spaces]  # 칸마다 겹침 비율
        touched = [i for i, v in enumerate(ratios) if v >= MIN_OVERLAP]  # 의미 있게 겹친 칸
        strong = [i for i, v in enumerate(ratios) if v >= TWO_SLOT_OVERLAP]  # 많이 겹친 칸
        if len(strong) >= 2:  # 두 칸 이상과 많이 겹침
            code = "2SLOT"  # 두 칸 걸침
        elif not touched:  # 어떤 칸과도 의미 있게 안 겹침
            code = "NOPARK"  # 구역 외 주차
        else:  # 그 밖에는 (애매하면 후하게)
            code = "NORMAL"  # 정상
        for i, v in enumerate(ratios):  # 칸마다
            if v >= OCCUPIED_FIX_OVERLAP:  # 차 바닥이 많이 올라가 있으면
                states[i] = 1  # '주차됨' 으로 바로잡기
        results.append({"code": code, "spaces": touched, "ratios": ratios})  # 결과 추가
    return results, states  # 차 결과 + 주차면 상태


def build_response(W, H, spaces, states, car_boxes, car_scores, results, elapsed_ms):
    """계산 결과 → React 에서 쓸 JSON 모양"""
    space_list = [  # 주차면 목록
        {
            "번호": i,  # 주차면 번호
            "상태": SPACE_STATE_NAMES.get(states[i], "주차됨"),  # 빈자리/주차됨
            "신뢰도": round(s["score"], 2),  # 모델 확신도
            "다각형": [[int(round(x)), int(round(y))] for x, y in s["polygon"]],  # 정수 좌표
        }
        for i, s in enumerate(spaces)
    ]
    car_list = [  # 차량 목록
        {
            "번호": i,  # 차 번호
            "좌표": [int(round(v)) for v in box],  # [x1, y1, x2, y2]
            "신뢰도": round(score, 2),  # 확신도
            "판정": CODE_TEXT[res["code"]],  # 한국어 판정
            "코드": res["code"],  # 영문 코드
            "위반": res["code"] in VIOLATION_CODES,  # 위반 여부
            "겹친주차면": res["spaces"],  # 의미 있게 겹친 주차면 번호들
        }
        for i, (box, score, res) in enumerate(zip(car_boxes, car_scores, results))
    ]
    return {
        "사진크기": [int(W), int(H)],  # [너비, 높이]
        "요약": {
            "전체주차면": len(space_list),  # 주차면 수
            "빈자리": sum(1 for s in space_list if s["상태"] == "빈자리"),  # 빈자리 수
            "주차됨": sum(1 for s in space_list if s["상태"] == "주차됨"),  # 주차됨 수
            "차량수": len(car_list),  # 차 수
            "위반수": sum(1 for c in car_list if c["위반"]),  # 위반 차 수
        },
        "주차면": space_list,  # 주차면 상세
        "차량": car_list,  # 차량 상세
        "처리시간ms": int(round(elapsed_ms)),  # 걸린 시간
    }


def analyze_image(img):
    """BGR 사진 한 장 → 응답 JSON (①②③④ 전체)"""
    start = time.perf_counter()  # 시간 재기 시작
    space_sess, car_sess = get_models()  # 모델 가져오기
    H, W = img.shape[:2]  # 사진 크기
    spaces = detect_spaces(img, space_sess)  # ① 주차면
    if car_sess is not None:  # ② 차 (모델이 있을 때만)
        car_boxes, car_scores = detect_cars(img, car_sess)
    else:  # 차량 모델이 없으면 차 없음으로 처리
        car_boxes, car_scores = [], []
    results, states = judge(car_boxes, spaces)  # ③ 판정
    elapsed = (time.perf_counter() - start) * 1000  # 걸린 시간(ms)
    return build_response(W, H, spaces, states, car_boxes, car_scores, results, elapsed)  # ④ JSON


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
        draw_label(canvas, f"#{c['번호']} {c['코드']}", x1, y1 - 2, color, scale, max(1, thick // 2))  # 글자
    return canvas  # 완성된 그림


# =====================================================================
# ④ API (주소: /hoonseok/...)
# =====================================================================
router = APIRouter(prefix="/hoonseok", tags=["훈석 - 주차면 인식 + 위반 판정"])  # 팀 앱에 붙일 수 있는 라우터


def read_upload(file: UploadFile):
    """업로드된 사진 → BGR numpy (휴대폰 회전 정보 반영)"""
    data = file.file.read()  # 파일 내용 읽기
    try:
        pil = Image.open(io.BytesIO(data))  # 사진 열기
        pil = ImageOps.exif_transpose(pil).convert("RGB")  # 회전 반영 + RGB 로
    except Exception:  # 사진이 아니거나 깨졌으면
        raise HTTPException(status_code=400, detail="사진 파일을 읽을 수 없습니다. jpg/png 사진을 올려 주세요.")
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)  # OpenCV 형식(BGR)으로


def run_analysis(img):
    """분석 실행 + 모델 파일 없을 때 알기 쉬운 오류"""
    try:
        return analyze_image(img)  # 분석
    except FileNotFoundError as e:  # 모델 파일이 없으면
        raise HTTPException(status_code=500, detail=str(e))  # 500 + 안내 문구


@router.post("/analyze", summary="사진 → 주차면 + 차량 판정 JSON")
def analyze(file: UploadFile = File(..., description="주차장 사진 (jpg/png)")):
    img = read_upload(file)  # 사진 읽기
    return run_analysis(img)  # JSON 응답


@router.post(
    "/analyze/image",
    summary="사진 → 판정 결과를 그린 jpg",
    response_class=Response,
    responses={200: {"content": {"image/jpeg": {}}}},
)
def analyze_as_image(file: UploadFile = File(..., description="주차장 사진 (jpg/png)")):
    img = read_upload(file)  # 사진 읽기
    result = run_analysis(img)  # 판정
    canvas = draw_result(img, result)  # 그림 그리기
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])  # jpg 로 압축
    return Response(content=buf.tobytes(), media_type="image/jpeg")  # 그림 응답


# =====================================================================
# 혼자 실행할 때 쓰는 앱 (팀 앱에 붙일 때는 router 만 가져가면 됨)
# =====================================================================
app = FastAPI(title="차곡 - 훈석 AI (주차면 인식 + 위반 판정)")  # 내 전용 앱
app.add_middleware(  # React(axios) 호출 허용
    CORSMiddleware,
    allow_origins=["*"],  # 개발 중에는 모든 주소 허용 (배포 때 React 주소로 좁히기)
    allow_methods=["*"],  # 모든 방식(GET, POST...) 허용
    allow_headers=["*"],  # 모든 헤더 허용
)
app.include_router(router)  # 내 API 붙이기


if __name__ == "__main__":
    import uvicorn  # 서버 실행기

    try:
        get_models()  # 켤 때 미리 불러와서 입력·출력 모양 확인
    except FileNotFoundError as e:  # 모델이 없어도 서버는 켬
        print("[경고]", e)
    print(f"테스트 화면: http://127.0.0.1:{PORT}/docs")  # 안내
    uvicorn.run(app, host="127.0.0.1", port=PORT)  # 서버 시작
