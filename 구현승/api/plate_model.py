# 번호판 인식 최종 모델: YOLO(번호판 위치) + 전이학습 OCR(글자) + 형식 검사 + 투표를 하나로 묶음
# plate_api.py(서버)가 이 파일을 불러서 씀. 서버 켤 때 한 번만 모델을 불러옴
#
# 사용 예)
#   m = PlateRecognizer()
#   m.recognize_image(img)        # 사진 한 장 → 가장 가까운 차 번호판
#   m.recognize_frames(frames)    # 같은 차를 찍은 여러 장 → 투표로 확정
#   m.recognize_video(path)       # 영상 → 들어온 순서대로 차마다 번호 확정
import os
import re
import sys
from collections import Counter

import cv2
import easyocr
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 구현승 폴더 (common·demo·api 를 불러오기 위해)
from demo.detect_cars import (BASE, LOST_FRAMES, START_FRAMES, TILE, WEIGHTS,  # noqa: E402
                         detect, follow, iou)
from demo.read_car_plates import NEW, OLD, OCR_WEIGHTS, to_tensor  # noqa: E402
from common.video_io import open_video  # noqa: E402

LABEL_DIR = os.path.join(BASE, '01_ocr_plate_aihub')
MAX_W = 1920            # 이보다 큰 사진·영상은 줄여서 처리
MIN_VOTES = 3           # 투표로 확정하려면 최소 이만큼 같은 번호가 나와야 함
VOTE_RATIO = 0.3        # 그리고 읽은 장수의 30% 이상이어야 함
# 학습 라벨 CSV가 없는 컴퓨터(팀원)용: 번호판에 나오는 한글
PLATE_HANGUL = ('가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주바사아자배하허호'
                '육해공국합서울부산대구인천광주대전울산세종경기강원충북남전제')


def is_plate_format(text):
    return bool(NEW.match(text) or OLD.match(text))


class PlateRecognizer:
    def __init__(self, yolo_weights=WEIGHTS, ocr_weights=OCR_WEIGHTS):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print('번호판 YOLO:', yolo_weights, flush=True)
        self.yolo = YOLO(yolo_weights)

        print('OCR:', ocr_weights, flush=True)
        reader = easyocr.Reader(['ko', 'en'], gpu=torch.cuda.is_available(), verbose=False)
        self.ocr, converter = reader.recognizer, reader.converter
        net = self.ocr.module if hasattr(self.ocr, 'module') else self.ocr
        net.load_state_dict(torch.load(ocr_weights, map_location=reader.device))
        self.ocr.eval()
        self.ocr_device = reader.device
        self.chars = converter.character

        # 번호판에 나오는 글자만 허용 (학습 때와 같은 규칙)
        train_csv = os.path.join(LABEL_DIR, 'ocr_train_labels.csv')
        valid_csv = os.path.join(LABEL_DIR, 'ocr_valid_labels.csv')
        if os.path.exists(train_csv) and os.path.exists(valid_csv):
            text = ''.join(pd.concat([pd.read_csv(train_csv)['value'], pd.read_csv(valid_csv)['value']]))
        else:
            text = PLATE_HANGUL + '0123456789'
        allowed = {converter.dict[c] for c in set(text) if c in converter.dict}
        self.ignore = [i for i in range(1, len(self.chars)) if i not in allowed]
        print('모델 준비 완료 (장치:', self.device + ')', flush=True)

    # ---------- 기본 부품 ----------
    @staticmethod
    def _fit(img):
        """너무 큰 사진은 줄이기. 줄인 비율도 돌려줌 (좌표를 원래 크기로 되돌릴 때 씀)"""
        h, w = img.shape[:2]
        if w <= MAX_W:
            return img, 1.0
        s = MAX_W / w
        return cv2.resize(img, (MAX_W, int(h * s))), s

    def find_plates(self, img):
        """사진에서 번호판 박스 찾기 → [(박스, 점수), ...] 큰 것부터"""
        h, w = img.shape[:2]
        if h <= TILE or w <= TILE:          # 작은 사진은 조각 없이 통째로
            r = self.yolo(img, imgsz=640, conf=0.4, verbose=False)[0]
            dets = [(b, s) for b, s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())
                    if (b[2] - b[0]) / max(1, b[3] - b[1]) >= 1.5]
        else:
            dets = detect(self.yolo, img)
        return sorted(dets, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]), reverse=True)

    def read_plate(self, img, box):
        """박스 부분을 잘라서 OCR → (번호, 형식 맞는지)"""
        x1, y1, x2, y2 = map(int, box)
        mx, my = int((x2 - x1) * 0.1), int((y2 - y1) * 0.1)
        crop = img[max(0, y1 - my):y2 + my, max(0, x1 - mx):x2 + mx]
        if crop.size == 0:
            return '', False
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        x = to_tensor(gray).unsqueeze(0).to(self.ocr_device)
        with torch.no_grad():
            preds = self.ocr(x, torch.zeros(1, 1, dtype=torch.long, device=self.ocr_device))
            preds[:, :, self.ignore] = -1e9
            seq = preds.argmax(2)[0].cpu().numpy()
        text, prev = '', -1
        for idx in seq:
            if idx != prev and idx != 0:
                text += self.chars[idx]
            prev = idx
        return text, is_plate_format(text)

    @staticmethod
    def vote(reads):
        """여러 장 읽은 결과 [(번호, 형식OK), ...] → 투표로 최종 번호"""
        votes = Counter(t for t, ok in reads if ok)
        if not votes:
            return {'번호판': None, '상태': 'NEEDS_CHECK', '표수': 0, '읽은장수': len(reads), '후보': []}
        best, count = votes.most_common(1)[0]
        ok = count >= max(MIN_VOTES, len(reads) * VOTE_RATIO)
        return {'번호판': best, '상태': 'OK' if ok else 'NEEDS_CHECK', '표수': count,
                '읽은장수': len(reads), '후보': [{'번호판': t, '표수': c} for t, c in votes.most_common(3)]}

    # ---------- API에서 쓰는 기능 3개 ----------
    def recognize_image(self, img):
        """사진 한 장 → 가장 큰(가까운) 번호판. 한 장이라 투표가 없으니 형식이 맞으면 OK"""
        small, s = self._fit(img)
        dets = self.find_plates(small)
        if not dets:
            return {'번호판': None, '상태': 'NOT_FOUND', '탐지개수': 0}
        box, score = dets[0]
        text, ok = self.read_plate(small, box)
        return {'번호판': text or None, '상태': 'OK' if ok else 'NEEDS_CHECK',
                '탐지신뢰도': round(score, 3), '좌표': [int(v / s) for v in box], '탐지개수': len(dets)}

    def recognize_frames(self, frames):
        """같은 차를 찍은 여러 장 → 장마다 가장 큰 번호판을 읽고 투표"""
        reads = []
        for img in frames:
            small, _ = self._fit(img)
            dets = self.find_plates(small)
            if dets:
                reads.append(self.read_plate(small, dets[0][0]))
        if not reads:
            return {'번호판': None, '상태': 'NOT_FOUND', '표수': 0, '읽은장수': 0, '후보': []}
        return self.vote(reads)

    def recognize_video(self, path, step=1, max_cars=10):
        """영상 → 첫 번째 차부터 순서대로 추적하면서 차마다 투표 (detect_cars.py와 같은 규칙)"""
        cap = open_video(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        cars, reads = [], []
        target, streak, lost, state, last_box = None, 0, 0, '찾는 중', None
        first_sec = idx = 0

        def close_car():
            if reads:
                cars.append({'순서': len(cars) + 1, **self.vote(reads),
                             '처음초': first_sec, '마지막초': round(last_seen / fps, 2)})

        last_seen = 0
        while True:
            ok, frame = cap.read()
            if not ok:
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
                        state, lost, reads, first_sec = '추적 중', 0, [], round(idx / fps, 2)
                else:
                    streak, target = 0, None
            if state == '추적 중':
                hit = follow(target, dets)
                if hit:
                    target, lost, last_seen = hit[0], 0, idx
                    reads.append(self.read_plate(frame, hit[0]))
                else:
                    lost += step
                    if lost >= LOST_FRAMES:
                        close_car()
                        last_box, target, streak, lost, reads = target, None, 0, 0, []
                        state = '찾는 중' if len(cars) < max_cars else '끝'
            if state == '끝':
                break
            idx += 1
        if state == '추적 중':
            close_car()
        cap.release()
        return {'차량수': len(cars), '차량목록': cars, '전체프레임': idx}
