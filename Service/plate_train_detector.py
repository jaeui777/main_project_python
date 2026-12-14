# ~~ YOLO 번호판 탐지기를 학습하며, 실행 경로와 model/의 사전학습 가중치 경로를 연결합니다.
# 번호판 탐지 데이터 합치기 -> YOLO26n(최신 YOLO) 전이학습 -> 장면 사진 40장 탐지+OCR 테스트
# (예전 YOLOv8n 결과는 plate_baseline 폴더에 그대로 남아 있음)
# 실행: python -m Service.plate_train_detector
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import easyocr
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Service.plate_paths import REPO_ROOT, TRAIN_BASE, require_dir, require_file  # noqa: E402

MERGED = os.path.join(TRAIN_BASE, '05_detect_plate_merged')
DATA_YAML = os.path.join(MERGED, 'data.yaml')
SAVE_DIR = os.path.join(TRAIN_BASE, 'results', '현승')
SCENE_DIR = os.path.join(TRAIN_BASE, '04_scene_test_front', 'selected_test_40')
MODEL = os.path.join(REPO_ROOT, 'model', 'yolo26n.pt')  # 사전학습 가중치는 모델 폴더에 둔다.
RUN_NAME = 'plate_yolo26'  # 결과 폴더 이름 (YOLOv8n은 plate_baseline)


def read_image(path):
    # 한글 경로도 읽을 수 있게 numpy로 읽기
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    require_dir(TRAIN_BASE, '학습용 원본 데이터 (CHAGOK_TRAIN_DATA)')
    print('GPU 사용 가능:', torch.cuda.is_available())

    # 8. 탐지 데이터 합치기 (처음 한 번만)
    if not os.path.isdir(MERGED):
        merge_script = os.path.join(TRAIN_BASE, 'scripts', 'merge_plate_datasets.py')
        require_file(merge_script, '탐지 데이터 병합 스크립트')
        print('데이터 합치는 중...')
        subprocess.run([sys.executable, '-B', merge_script], cwd=TRAIN_BASE, check=True)
    require_file(DATA_YAML, '번호판 탐지 학습 설정')
    print('합친 데이터:', os.listdir(MERGED))

    # 9. YOLO26n 학습 (COCO 사전학습 → 번호판 전이학습)
    model = YOLO(MODEL)
    model.train(
        data=DATA_YAML,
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
    trained_weights = os.path.join(SAVE_DIR, RUN_NAME, 'weights', 'best.pt')
    require_file(trained_weights, '학습된 번호판 가중치')
    if not os.path.isdir(SCENE_DIR):
        print(f'장면 평가 사진 폴더가 없어 추가 평가를 건너뜁니다: {SCENE_DIR}')
        return
    det_model = YOLO(trained_weights)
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


if __name__ == '__main__':   # Windows에서 학습할 때 꼭 필요
    main()
