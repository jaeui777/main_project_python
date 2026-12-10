# 번호판 탐지 데이터 합치기 -> YOLO26n(최신 YOLO) 전이학습 -> 장면 사진 40장 탐지+OCR 테스트
# (예전 YOLOv8n 결과는 plate_baseline 폴더에 그대로 남아 있음)
# 실행: python 구현승/train/plate_detect_train.py
import os
import re
import subprocess
import sys

import cv2
import easyocr
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 구현승 폴더 (common·demo·api 를 불러오기 위해)
from common.data_paths import TRAIN_BASE as BASE   # 학습용 원본 데이터 (common/data_paths.py 에서 관리)
MERGED = os.path.join(BASE, '05_detect_plate_merged')
SAVE_DIR = os.path.join(BASE, 'results', '현승')
SCENE_DIR = os.path.join(BASE, '04_scene_test_front', 'selected_test_40')
MODEL = 'yolo26n.pt'      # 최신 Ultralytics YOLO (2026년 1월 공개), 처음 실행 때 자동 다운로드
RUN_NAME = 'plate_yolo26'  # 결과 폴더 이름 (YOLOv8n은 plate_baseline)


def read_image(path):
    # 한글 경로도 읽을 수 있게 numpy로 읽기
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


if __name__ == '__main__':   # Windows에서 학습할 때 꼭 필요
    print('GPU 사용 가능:', torch.cuda.is_available())

    # 8. 탐지 데이터 합치기 (처음 한 번만)
    if not os.path.exists(MERGED):
        print('데이터 합치는 중...')
        subprocess.run([sys.executable, os.path.join(BASE, 'scripts', 'merge_plate_datasets.py')])
    print('합친 데이터:', os.listdir(MERGED))

    # 9. YOLO26n 학습 (COCO 사전학습 → 번호판 전이학습)
    model = YOLO(MODEL)
    model.train(
        data=os.path.join(MERGED, 'data.yaml'),
        epochs=30,
        imgsz=640,
        batch=16,
        workers=0,
        device=0 if torch.cuda.is_available() else 'cpu',
        project=SAVE_DIR,
        name=RUN_NAME,
        exist_ok=True,
    )

    # 10. 장면 사진 40장: 탐지 -> 잘라서 OCR
    det_model = YOLO(os.path.join(SAVE_DIR, RUN_NAME, 'weights', 'best.pt'))
    reader = easyocr.Reader(['ko', 'en'], gpu=torch.cuda.is_available())

    rows = []
    for name in sorted(os.listdir(SCENE_DIR)):
        if not name.endswith('.jpg'):
            continue
        img = read_image(os.path.join(SCENE_DIR, name))
        result = det_model(img, verbose=False)[0]
        if len(result.boxes) == 0:
            rows.append([name, '탐지 실패', ''])
            continue
        x1, y1, x2, y2 = map(int, result.boxes.xyxy[0].tolist())
        plate = img[y1:y2, x1:x2]
        text = re.sub(r'\s', '', ''.join(reader.readtext(plate, detail=0)))
        rows.append([name, f'{float(result.boxes.conf[0]):.2f}', text])

    scene_result = pd.DataFrame(rows, columns=['image', 'det_conf', 'ocr'])
    scene_result.to_csv(os.path.join(SAVE_DIR, f'scene_pipeline_result_{RUN_NAME}.csv'), index=False, encoding='utf-8-sig')
    print(scene_result.to_string())
    print('탐지 실패:', (scene_result['det_conf'] == '탐지 실패').sum(), '/', len(scene_result))