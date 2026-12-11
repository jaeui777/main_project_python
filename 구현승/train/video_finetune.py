# 영상 전이학습: 한국 번호판 합성 영상의 프레임으로 번호판 탐지 YOLO를 한 번 더 학습
# - 출발점: 1번 자료로 학습한 번호판 YOLO (plate_baseline/best.pt)  → 전이학습
# - 정답 박스: video_plate_labels.csv (합성할 때 번호판을 붙인 정확한 위치, car1 = 첫 번째 차, car2 = 다음 차)
# - 탐지할 때처럼 640 조각으로 잘라서 학습 (작은 번호판도 크게 보이게)
# - 5프레임마다 1장은 검증용으로 빼서 학습에 안 씀
# 실행: python 구현승/train/video_finetune.py   → 다음에 python 구현승/train/export_onnx.py
import os
import sys
import random
import shutil

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 구현승 폴더 (common 을 불러오기 위해)
from common.data_paths import TRAIN_BASE as BASE, VIDEO_DIR   # 학습용 원본 데이터 (common/data_paths.py 에서 관리)
from common.video_io import VideoOut, open_video

YOLO26_WEIGHTS = os.path.join(BASE, 'results', '현승', 'plate_yolo26', 'weights', 'best.pt')
USE_26 = os.path.exists(YOLO26_WEIGHTS)       # YOLO26으로 학습한 게 있으면 그걸로 출발
BASE_WEIGHTS = YOLO26_WEIGHTS if USE_26 else os.path.join(BASE, 'results', '현승', 'plate_baseline', 'weights', 'best.pt')
RUN_NAME = 'plate_video_ft26' if USE_26 else 'plate_video_ft'
VIDEO_IN = os.path.join(VIDEO_DIR, 'korean_plate_demo.mp4')   # 번호판을 한국식으로 바꾼 영상 (차 2대)
LABELS = os.path.join(VIDEO_DIR, 'video_plate_labels.csv')
DATA_DIR = os.path.join(BASE, 'results', '현승', 'video_dataset')
SAVE_DIR = os.path.join(BASE, 'results', '현승')

TILE = 640
MIN_VISIBLE = 0.6      # 번호판이 60% 이상 보이는 것만 정답으로 사용 (가려진 건 제외)
VAL_EVERY = 5          # 5프레임마다 1장은 검증용
EPOCHS = 30
random.seed(0)


def write_image(path, img):
    cv2.imencode('.jpg', img)[1].tofile(path)   # 한글 경로 저장용


def inside_ratio(box, crop):
    """번호판 박스가 조각 안에 몇 % 들어가는지"""
    x1, y1 = max(box[0], crop[0]), max(box[1], crop[1])
    x2, y2 = min(box[2], crop[2]), min(box[3], crop[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((box[2] - box[0]) * (box[3] - box[1]) + 1e-6)


def save_sample(split, name, img, boxes, ox=0, oy=0):
    """이미지 + YOLO 라벨(클래스 x중심 y중심 폭 높이, 0~1) 저장"""
    h, w = img.shape[:2]
    write_image(os.path.join(DATA_DIR, split, 'images', name + '.jpg'), img)
    lines = []
    for x1, y1, x2, y2 in boxes:
        x1, x2 = np.clip([x1 - ox, x2 - ox], 0, w)
        y1, y2 = np.clip([y1 - oy, y2 - oy], 0, h)
        if x2 - x1 < 4 or y2 - y1 < 3:
            continue
        lines.append(f'0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}')
    with open(os.path.join(DATA_DIR, split, 'labels', name + '.txt'), 'w') as f:
        f.write('\n'.join(lines))


def make_dataset():
    labels = pd.read_csv(LABELS)
    shutil.rmtree(DATA_DIR, ignore_errors=True)
    for split in ('train', 'val'):
        os.makedirs(os.path.join(DATA_DIR, split, 'images'))
        os.makedirs(os.path.join(DATA_DIR, split, 'labels'))

    cap = open_video(VIDEO_IN)
    if not cap.isOpened():
        raise SystemExit(f'영상을 못 열었어요: {VIDEO_IN} (영어 경로인지 확인)')
    idx, count = 0, {'train': 0, 'val': 0}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] != 1920:      # 정답 박스가 1920 폭 기준
            frame = cv2.resize(frame, (1920, int(frame.shape[0] * 1920 / frame.shape[1])))
        h, w = frame.shape[:2]
        rows = labels[labels['frame'] == idx]
        good = rows[rows['visible'] >= MIN_VISIBLE][['x1', 'y1', 'x2', 'y2']].values.tolist()
        hidden = rows[rows['visible'] < MIN_VISIBLE][['x1', 'y1', 'x2', 'y2']].values.tolist()
        split = 'val' if idx % VAL_EVERY == 0 else 'train'

        def ok_crop(c):
            # 반쯤 가려진 번호판이나 잘린 번호판이 걸치는 조각은 헷갈리니까 안 씀
            if any(inside_ratio(b, c) > 0.05 for b in hidden):
                return False
            return all(inside_ratio(b, c) == 0 or inside_ratio(b, c) > 0.9 for b in good)

        # 1) 프레임 전체 (탐지할 때도 전체 화면을 한 번 봄)
        if not hidden:
            save_sample(split, f'f{idx:04d}_full', frame, good)
            count[split] += 1
        # 2) 번호판이 들어간 640 조각 (번호판마다 위치를 바꿔서 2장)
        for k, b in enumerate(good):
            for t in range(2):
                for _ in range(20):
                    x = random.randint(int(max(0, b[2] - TILE)), int(min(w - TILE, b[0])))
                    y = random.randint(int(max(0, b[3] - TILE)), int(min(h - TILE, b[1])))
                    c = (x, y, x + TILE, y + TILE)
                    if ok_crop(c):
                        inside = [g for g in good if inside_ratio(g, c) > 0.9]
                        save_sample(split, f'f{idx:04d}_p{k}{t}', frame[y:y + TILE, x:x + TILE], inside, x, y)
                        count[split] += 1
                        break
        # 3) 번호판 없는 조각 (3프레임마다 1장, 오탐지 줄이기)
        if idx % 3 == 0:
            for _ in range(20):
                x, y = random.randint(0, w - TILE), random.randint(0, h - TILE)
                c = (x, y, x + TILE, y + TILE)
                if all(inside_ratio(b, c) == 0 for b in good + hidden):
                    save_sample(split, f'f{idx:04d}_bg', frame[y:y + TILE, x:x + TILE], [], x, y)
                    count[split] += 1
                    break
        idx += 1
    cap.release()

    with open(os.path.join(DATA_DIR, 'data.yaml'), 'w', encoding='utf-8') as f:
        f.write(f'path: {DATA_DIR}\ntrain: train/images\nval: val/images\nnames:\n  0: plate\n')
    print(f'영상 {idx}프레임 → 학습 {count["train"]}장, 검증 {count["val"]}장', flush=True)


if __name__ == '__main__':
    # 1. 영상 프레임 + 정답 박스 → YOLO 학습 데이터
    make_dataset()

    # 2. 기존 번호판 YOLO에서 출발해서 영상에 맞게 한 번 더 학습 (전이학습)
    print('출발 가중치:', BASE_WEIGHTS, flush=True)
    model = YOLO(BASE_WEIGHTS)
    model.train(
        data=os.path.join(DATA_DIR, 'data.yaml'),
        epochs=EPOCHS,
        imgsz=640,
        batch=8,
        workers=0,
        freeze=10,          # 앞쪽 10층(기본 특징 뽑는 부분)은 그대로 두고 뒤쪽만 학습
        lr0=0.001,          # 이미 잘 학습된 모델이라 조금씩만 바꿈
        device=0 if torch.cuda.is_available() else 'cpu',
        project=SAVE_DIR,
        name=RUN_NAME,
        exist_ok=True,
    )
    print('\n새 가중치:', os.path.join(SAVE_DIR, RUN_NAME, 'weights', 'best.pt'))
    print('다음: python 구현승/train/export_onnx.py (새 가중치를 ONNX로 바꿔서 팀원에게 공유)')
