# 영상 전이학습: 한국 번호판 합성 영상의 프레임으로 번호판 탐지 YOLO를 한 번 더 학습
# - 출발점: 번호판 YOLO26 가중치, 없으면 이전 plate_baseline 가중치
# - 정답 박스: plate_training_labels.csv (합성할 때 번호판을 붙인 정확한 위치, car1 = 첫 번째 차, car2 = 다음 차)
# - 탐지할 때처럼 640 조각으로 잘라서 학습 (작은 번호판도 크게 보이게)
# - 5프레임마다 1장은 검증용으로 빼서 학습에 안 씀
# 실행: python -m Service.plate.training.train_plate_video_detector   → 다음에 python -m Service.plate.training.export_plate_onnx
import json
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from Service.plate.plate_paths import (  # noqa: E402
    BASE,
    BUNDLED_TRAIN_BASE,
    PLATE_TRAINING_LABELS,
    PLATE_TRAINING_VIDEO,
    TRAIN_BASE,
    require_file,
)
from Service.plate.plate_video_io import InvalidVideoError, open_video  # noqa: E402

SAVE_DIR = os.path.join(TRAIN_BASE, 'results', '현승')
DATA_DIR = os.path.join(SAVE_DIR, 'video_dataset')

TILE = 640
MIN_VISIBLE = 0.6      # 번호판이 60% 이상 보이는 것만 정답으로 사용 (가려진 건 제외)
VAL_EVERY = 5          # 5프레임마다 1장은 검증용
EPOCHS = 30
random.seed(0)


def training_weights():
    checked = []
    for source_run, target_run in (('plate_yolo26', 'plate_video_ft26'), ('plate_baseline', 'plate_video_ft')):
        for root in dict.fromkeys((TRAIN_BASE, BUNDLED_TRAIN_BASE, BASE)):
            path = os.path.join(root, 'results', '현승', source_run, 'weights', 'best.pt')
            if os.path.isfile(path):
                return path, target_run
            checked.append(path)
    locations = '\n'.join(checked)
    raise SystemExit(f'영상 추가 학습에 쓸 번호판 가중치가 없어요. 확인한 경로:\n{locations}')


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
    labels = pd.read_csv(PLATE_TRAINING_LABELS)
    cap = open_video(PLATE_TRAINING_VIDEO)
    try:
        shutil.rmtree(DATA_DIR, ignore_errors=True)
        for split in ('train', 'val'):
            os.makedirs(os.path.join(DATA_DIR, split, 'images'))
            os.makedirs(os.path.join(DATA_DIR, split, 'labels'))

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
    finally:
        cap.release()

    # 공백이나 특수 문자가 포함된 폴더도 YAML 문자열로 정확하게 전달한다.
    yaml_path = json.dumps(Path(DATA_DIR).as_posix(), ensure_ascii=False)
    with open(os.path.join(DATA_DIR, 'data.yaml'), 'w', encoding='utf-8') as f:
        f.write(f'path: {yaml_path}\ntrain: train/images\nval: val/images\nnames:\n  0: plate\n')
    print(f'영상 {idx}프레임 → 학습 {count["train"]}장, 검증 {count["val"]}장', flush=True)


if __name__ == '__main__':
    require_file(PLATE_TRAINING_VIDEO, '추가 학습 영상')
    require_file(PLATE_TRAINING_LABELS, '추가 학습 번호판 좌표 CSV')
    base_weights, run_name = training_weights()

    # 1. 영상 프레임 + 정답 박스 → YOLO 학습 데이터
    try:
        make_dataset()
    except InvalidVideoError as exc:
        raise SystemExit(str(exc)) from exc

    # 2. 기존 번호판 YOLO에서 출발해서 영상에 맞게 한 번 더 학습 (전이학습)
    print('출발 가중치:', base_weights, flush=True)
    model = YOLO(base_weights)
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
        name=run_name,
        exist_ok=True,
    )
    print('\n새 가중치:', os.path.join(SAVE_DIR, run_name, 'weights', 'best.pt'))
    print('다음: python -m Service.plate.training.export_plate_onnx (새 가중치를 ONNX로 바꿔서 팀원에게 공유)')
