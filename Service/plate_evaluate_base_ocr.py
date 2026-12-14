# ~~ 기본 EasyOCR 정확도를 평가하며, 이동한 실행·데이터 경로를 연결합니다.
# 3일차 1단계: EasyOCR 번호판 글자 인식 채점 (readtext + 허용 글자 제한)
# 실행: python -m Service.plate_evaluate_base_ocr
import os
import sys
import re
import time
from pathlib import Path

import cv2
import easyocr
import numpy as np
import pandas as pd
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Service.plate_paths import TRAIN_BASE, require_dir, require_file  # noqa: E402

OCR_ROOT = os.path.join(TRAIN_BASE, '01_ocr_plate_aihub')
OCR_DIR = os.path.join(OCR_ROOT, 'OCR불일치수정_261025', '01.데이터', '2.Validation',
                      '원천데이터', '자동차번호판OCR데이터', '자동차번호판OCR데이터')
VALID_LABELS = os.path.join(OCR_ROOT, 'ocr_valid_labels.csv')
SAVE_DIR = os.path.join(TRAIN_BASE, 'results', '현승')
N = 1000   # 어제와 같은 1000장 (random_state=42)


def read_image(path):
    # Windows에서 한글 경로도 읽을 수 있게 numpy로 읽기
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

def main():
    require_dir(OCR_DIR, 'OCR 검증 사진')
    require_file(VALID_LABELS, 'OCR 검증 라벨 CSV')

    # 0. GPU 확인
    print('GPU 사용 가능:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))

    # 2. 이미지 폴더 확인 (10000이면 정상)
    print('이미지 수:', len(os.listdir(OCR_DIR)))

    # 3. 정답 CSV
    labels = pd.read_csv(VALID_LABELS)
    print(labels['plate_type'].value_counts())

    # 4~5. EasyOCR 채점
    reader = easyocr.Reader(['ko', 'en'], gpu=torch.cuda.is_available())
    test = labels.sample(N, random_state=42).reset_index(drop=True)
    allow = ''.join(sorted(set(''.join(labels['value']))))   # 정답에 나오는 글자만 허용

    preds, times = [], []
    for i, row in test.iterrows():
        start = time.time()
        texts = reader.readtext(read_image(os.path.join(OCR_DIR, row['image'])), detail=0, allowlist=allow)
        times.append(time.time() - start)
        preds.append(re.sub(r'\s', '', ''.join(texts)))
        if (i + 1) % 100 == 0:
            print(f'{i + 1}/{N}장 완료')

    test['pred'] = preds
    test['correct'] = test['pred'] == test['value']

    print('\n===== 결과 (어제 readtext: 26.9%) =====')
    print(f'전체 정확도: {test["correct"].mean():.3f}')
    print(test.groupby('plate_type')['correct'].mean().round(3))
    print(f'1장 평균 처리 시간: {sum(times) / len(times):.3f}초')

    # 6. 형식 규칙
    NEW = re.compile(r'^\d{2,3}[가-힣]\d{4}$')
    OLD = re.compile(r'^[가-힣]{2}\d{1,2}[가-힣]\d{4}$')
    test['valid_format'] = test['pred'].apply(lambda p: bool(NEW.match(p) or OLD.match(p)))
    print(f'형식 통과 비율: {test["valid_format"].mean():.3f}')
    print(f'형식 통과한 것 중 정확도: {test[test["valid_format"]]["correct"].mean():.3f}')

    # 7. 저장
    os.makedirs(SAVE_DIR, exist_ok=True)
    test.to_csv(os.path.join(SAVE_DIR, f'easyocr_allowlist_{N}.csv'), index=False, encoding='utf-8-sig')
    print('저장 완료:', SAVE_DIR)


if __name__ == '__main__':
    main()
