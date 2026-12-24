# ~~ 번호판 탐지·OCR·영상 추적을 맡고, 극단 비율 사진을 보정하며 영상을 기본적으로 끝까지 분석한다.
# 번호판 인식 - 배포용 경량 버전 (torch 없이 onnxruntime + opencv + numpy 만 사용)
# 사진 / 여러 장 / 영상 → 번호판 (탐지 YOLO26, 글자 읽기 PaddleOCR 전이학습 모델)
# 배포용 파일 3개는 model/plate에 둔다. 글자 읽기는 PaddleOCR 전이학습 모델(tools.plate.export_paddle_onnx)
import json
import os
import re
from collections import Counter

import cv2
import numpy as np

from Service.plate_paths import ONNX_DIR, ONNX_FILENAMES
from Service.plate_video_io import InvalidVideoError, open_video

YOLO_ONNX, OCR_ONNX, CHARS_JSON = (os.path.join(ONNX_DIR, name) for name in ONNX_FILENAMES)

# 학습·시연 때와 같은 값
TILE = 640              # 조각 크기
CONF = 0.4              # 이 점수 이상만 번호판
START_FRAMES = 3        # 연속으로 이만큼 잡혀야 그 차로 고정
LOST_FRAMES = 15        # 이만큼 안 보이면 차가 나간 것
DEFAULT_STEP = 2        # 영상은 2프레임마다 1장만 분석 (정확도 그대로, 처리 시간 절반 → 실시간보다 빠름)
MAX_W = 1920            # 이보다 큰 사진·영상은 줄여서 처리
TILE_MIN_W = 1280       # 이보다 좁은 화면(단속카메라 960)은 조각 없이 통째로 (번호판이 커서 충분, CPU에서 5배 빠름)
MAX_JUMP = 0.5          # 같은 차로 볼 최대 이동 거리 (번호판 폭의 몇 배): 실제로는 한 프레임에 번호판 폭의 5% 정도 움직임
MIN_VOTES, VOTE_RATIO = 3, 0.3
EARLY_MIN_READS = 20    # 실시간(스트리밍) 빠른 확정은 최소 이만큼 읽은 뒤에만: 멀리 있을 때 몇 장만 보고 확정하지 않게
NEW = re.compile(r'^\d{2,3}[가-힣]\d{4}$')
OLD = re.compile(r'^[가-힣]{2}\d{1,2}[가-힣]\d{4}$')


def onnx_files_ready():
    return all(os.path.isfile(path) for path in (YOLO_ONNX, OCR_ONNX, CHARS_JSON))


def is_plate_format(text):
    return bool(NEW.match(text) or OLD.match(text))


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return inter / (area(a) + area(b) - inter + 1e-6)


def follow(prev, dets):
    """이전 위치와 가장 많이 겹치거나 가까운 번호판 (같은 차인지 판단)"""
    best, best_score = None, 0
    pw = prev[2] - prev[0]
    pcx, pcy = (prev[0] + prev[2]) / 2, (prev[1] + prev[3]) / 2
    for box, s in dets:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        dist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
        if dist > pw * MAX_JUMP:      # 한 번에 이만큼 튀면 다른 차 (앞차가 나가자마자 뒤차가 바로 보이는 경우)
            continue
        score = iou(prev, box) + max(0, 1 - dist / (pw * 1.5))
        if score > best_score:
            best, best_score = (box, s), score
    return best if best_score > 0.2 else None


def letterbox(img, size=640):
    """비율 유지하며 size×size 로 맞추고 남는 곳은 회색(114)으로 채우기 (YOLO 학습 때와 같은 방식)"""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = max(1, round(h * r)), max(1, round(w * r))
    if (nh, nw) != (h, w):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = img
    return canvas, r, left, top


def _vote_confirmed(count, read_count):
    return count >= max(MIN_VOTES, read_count * VOTE_RATIO)


def _vote_result(votes, read_count):
    top = votes.most_common(3)
    best, count = top[0] if top else (None, 0)
    return {'번호판': best, '상태': 'OK' if _vote_confirmed(count, read_count) else 'NEEDS_CHECK',
            '표수': count, '읽은장수': read_count,
            '후보': [{'번호판': text, '표수': votes_count} for text, votes_count in top]}


class PlateRecognizerOnnx:
    engine = 'onnx'

    def __init__(self):
        if not onnx_files_ready():
            raise FileNotFoundError(
                f'번호판 모델이 없어요: {ONNX_DIR}\n'
                'plate_yolo.onnx, plate_ocr.onnx, ocr_chars.json 파일을 모두 넣어 주세요. '
                '팀원에게 모델을 받거나 python -B -m tools.plate.commands onnx 명령으로 변환할 수 있어요.'
            )

        import onnxruntime as ort

        wanted = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        providers = [p for p in wanted if p in ort.get_available_providers()]
        self.yolo = ort.InferenceSession(YOLO_ONNX, providers=providers)
        self.ocr = ort.InferenceSession(OCR_ONNX, providers=providers)
        self.yolo_in = self.yolo.get_inputs()[0].name
        self.ocr_in = self.ocr.get_inputs()[0].name
        self.device = 'cuda' if 'CUDAExecutionProvider' in self.yolo.get_providers() else 'cpu'
        with open(CHARS_JSON, encoding='utf-8') as f:
            info = json.load(f)
        self.chars, self.ignore = info['chars'], info['ignore']
        self.img_h, self.img_w = info['img_h'], info['img_w']
        if info.get('engine') != 'paddle':
            raise FileNotFoundError(f'{CHARS_JSON}가 예전 EasyOCR 모델용이에요. 새 plate_model.zip을 받아 model/plate에 풀어 주세요.')
        print('ONNX 번호판 모델 준비 완료 (장치:', self.device + ')', flush=True)

    # ---------- 탐지 ----------
    def _yolo(self, img):
        """조각 하나 → [(박스, 점수)] (조각 좌표)"""
        canvas, r, left, top = letterbox(img)
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.yolo.run(None, {self.yolo_in: x})[0]
        if out.shape[-1] == 6:                      # YOLO26 (NMS 없는 출력): [x1, y1, x2, y2, 점수, 클래스] × 최대 300개
            det = out[0]
            boxes, scores = det[:, :4], det[:, 4]
        else:                                       # 예전 YOLO 출력: (1, 4+클래스수, 후보수) = 중심x, 중심y, 폭, 높이, 점수...
            p = out[0].T
            scores = p[:, 4:].max(1)
            cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
            boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        keep = scores >= CONF
        boxes = (boxes[keep] - [left, top, left, top]) / r   # 640 캔버스 좌표 → 조각 원래 좌표
        return list(zip(boxes.tolist(), scores[keep].tolist()))

    def detect(self, frame):
        """프레임 전체 (+ 넓은 화면이면 겹치는 조각들) → 번호판 박스 합치고 겹친 것 정리(NMS)"""
        h, w = frame.shape[:2]
        crops, offsets = [frame], [(0, 0)]
        if w >= TILE_MIN_W and h > TILE:
            for y in sorted(set(list(range(0, h - TILE, TILE // 2)) + [h - TILE])):
                for x in sorted(set(list(range(0, w - TILE, TILE // 2)) + [w - TILE])):
                    crops.append(frame[y:y + TILE, x:x + TILE])
                    offsets.append((x, y))
        boxes, scores = [], []
        for crop, (ox, oy) in zip(crops, offsets):
            for (x1, y1, x2, y2), s in self._yolo(crop):
                if (x2 - x1) / max(1, y2 - y1) < 1.5:    # 번호판은 가로로 긴 모양
                    continue
                boxes.append([x1 + ox, y1 + oy, x2 + ox, y2 + oy])
                scores.append(float(s))
        if not boxes:
            return []
        xywh = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes]
        keep = cv2.dnn.NMSBoxes(xywh, scores, 0.0, 0.3)          # torchvision.ops.nms 대신
        return [(boxes[i], scores[i]) for i in np.array(keep).flatten()]

    @staticmethod
    def _fit(img):
        h, w = img.shape[:2]
        if w <= MAX_W:
            return img, 1.0
        s = MAX_W / w
        return cv2.resize(img, (MAX_W, max(1, int(h * s)))), s

    def find_plates(self, img):
        dets = self.detect(img)
        return sorted(dets, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]), reverse=True)

    # ---------- 글자 읽기 ----------
    def _paddle_input(self, bgr):
        """PaddleOCR 학습 때와 같은 전처리: 컬러(BGR) 그대로 높이 48, 비율 유지, 오른쪽을 0으로 채움"""
        H, W = self.img_h, self.img_w
        w = min(W, max(1, int(np.ceil(H * bgr.shape[1] / bgr.shape[0]))))
        img = cv2.resize(bgr, (w, H)).astype(np.float32) / 255.0
        img = ((img - 0.5) / 0.5).transpose(2, 0, 1)
        pad = np.zeros((3, H, W), np.float32)
        pad[:, :, :w] = img
        return pad[None]                                                 # (1, 3, 48, 320)

    def read_plate(self, img, box):
        x1, y1, x2, y2 = map(int, box)
        mx, my = int((x2 - x1) * 0.1), int((y2 - y1) * 0.1)
        crop = img[max(0, y1 - my):y2 + my, max(0, x1 - mx):x2 + mx]
        if crop.size == 0:
            return '', False
        logits = self.ocr.run(None, {self.ocr_in: self._paddle_input(crop)})[0]   # (1, 글자칸, 글자수)
        logits[:, :, self.ignore] = -1e9                                      # 번호판에 안 나오는 글자 막기
        seq = logits.argmax(2)[0]
        text, prev = '', -1
        for idx in seq:                                                       # CTC: 같은 글자 반복·빈칸 제거
            if idx != prev and idx != 0:
                text += self.chars[idx]
            prev = idx
        return text, is_plate_format(text)

    @staticmethod
    def vote(reads):
        return _vote_result(Counter(text for text, valid in reads if valid), len(reads))

    # ---------- API 기능 3개 ----------
    def recognize_image(self, img):
        small, s = self._fit(img)
        dets = self.find_plates(small)
        if not dets:
            return {'번호판': None, '상태': 'NOT_FOUND', '탐지개수': 0}
        box, score = dets[0]
        text, ok = self.read_plate(small, box)
        return {'번호판': text or None, '상태': 'OK' if ok else 'NEEDS_CHECK',
                '탐지신뢰도': round(score, 3), '좌표': [int(v / s) for v in box], '탐지개수': len(dets)}

    def recognize_frames(self, frames):
        reads = []
        for img in frames:
            small, _ = self._fit(img)
            dets = self.find_plates(small)
            if dets:
                reads.append(self.read_plate(small, dets[0][0]))
        if not reads:
            return {'번호판': None, '상태': 'NOT_FOUND', '표수': 0, '읽은장수': 0, '후보': []}
        return self.vote(reads)

    def recognize_video(self, path, step=DEFAULT_STEP, max_cars=None):
        """영상 전체의 차량별 추적 및 최종 투표 결과를 반환한다."""
        cap = open_video(path)
        try:
            results = self._scan_capture(cap, step, max_cars, emit_early=False)
            cars = []
            while True:
                try:
                    cars.append(next(results))
                except StopIteration as finished:
                    return {'차량수': len(cars), '차량목록': cars, '전체프레임': finished.value}
        finally:
            cap.release()

    def iter_video_results(self, path, step=DEFAULT_STEP, max_cars=None):
        """차량마다 확정 시점 또는 추적 종료 시점의 결과를 한 건씩 전달한다."""
        if max_cars is not None and max_cars <= 0:
            return
        cap = open_video(path)
        try:
            yield from self.iter_capture_results(cap, step, max_cars)
        finally:
            cap.release()

    def iter_capture_results(self, cap, step=DEFAULT_STEP, max_cars=None, *, checkpoint=None):
        """호출자가 연 영상에서 차량별 결과를 보내고, 영상 닫기는 호출자에게 맡긴다."""
        yield from self._scan_capture(cap, step, max_cars, emit_early=True, checkpoint=checkpoint)

    def _scan_capture(self, cap, step, max_cars, *, emit_early, checkpoint=None):
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        votes = Counter()
        completed_cars, read_count, emitted = 0, 0, False
        target, streak, lost, state, last_box = None, 0, 0, '찾는 중', None
        first_sec = idx = last_seen = 0

        def vehicle_result():
            return {'순서': completed_cars + 1, **_vote_result(votes, read_count),
                    '처음초': first_sec, '마지막초': round(last_seen / fps, 2)}

        while True:
            if checkpoint is not None:
                checkpoint()
            try:
                ok, frame = cap.read()
            except cv2.error as error:
                raise InvalidVideoError('영상 프레임을 읽을 수 없어요.') from error
            if not ok or frame is None:
                if idx == 0:
                    raise InvalidVideoError('읽을 수 있는 영상 프레임이 없어요.')
                break
            if idx % step:
                idx += 1
                continue
            frame, _ = self._fit(frame)
            dets = self.find_plates(frame)
            if state == '찾는 중':
                if last_box is not None:
                    dets = [d for d in dets if iou(d[0], last_box) < 0.1]
                if dets:
                    cand = dets[0]
                    streak = streak + 1 if target is not None and follow(target, [cand]) else 1
                    target = cand[0]
                    if streak >= START_FRAMES:
                        state, lost, first_sec = '추적 중', 0, round(idx / fps, 2)
                else:
                    streak, target = 0, None
            if state == '추적 중':
                hit = follow(target, dets)
                if hit:
                    target, lost, last_seen = hit[0], 0, idx
                    if not emitted:
                        text, valid = self.read_plate(frame, hit[0])
                        read_count += 1
                        if valid:
                            votes[text] += 1
                            # 기준은 읽은 장수와 함께 높아지므로 새 표를 받은 후보만 확정될 수 있다.
                            if emit_early and read_count >= EARLY_MIN_READS and _vote_confirmed(votes[text], read_count):
                                emitted = True
                                yield vehicle_result()
                                if max_cars is not None and completed_cars + 1 >= max_cars:
                                    return idx
                else:
                    lost += step
                    if lost >= LOST_FRAMES:
                        if read_count:
                            if not emitted:
                                yield vehicle_result()
                            completed_cars += 1
                        if max_cars is not None and completed_cars >= max_cars:
                            return idx
                        last_box, target, streak, lost = target, None, 0, 0
                        votes.clear()
                        read_count, emitted = 0, False
                        state = '찾는 중'
            idx += 1
        if state == '추적 중' and read_count and not emitted:
            yield vehicle_result()
        return idx


def create_model() -> PlateRecognizerOnnx:
    return PlateRecognizerOnnx()
