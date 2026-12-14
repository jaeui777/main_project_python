# ~~ AI Hub 사진과 JSON 정답을 OCR 학습 CSV로 모으며, 이동한 실행·데이터 경로를 연결합니다.
# OCR 전이학습 1단계: AI Hub Training 사진 + JSON 정답을 CSV 하나로 정리
# 실행: python -m Service.plate_build_ocr_training_labels
import json
import os
import sys
import unicodedata
from pathlib import Path

import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Service.plate_paths import TRAIN_BASE, require_dir  # noqa: E402

OCR_ROOT = Path(TRAIN_BASE) / '01_ocr_plate_aihub'
ROOT = OCR_ROOT / 'OCR불일치수정_261025'
IMG_ROOT = os.path.join(ROOT, '01.데이터', '1.Training', '원천데이터')
LBL_ROOT = os.path.join(ROOT, '추가_데이터_보완_건_211229(폴더구조수정)', '1.Training', '라벨링데이터')
OUT_CSV = OCR_ROOT / 'ocr_train_labels.csv'


def nfc(text):
    # 한글 자모가 분리 저장된 경우까지 같은 글자로 맞추기
    return unicodedata.normalize('NFC', text)


def find_value(obj):
    # JSON 안 어디에 있든 'value' 값을 찾기
    if isinstance(obj, dict):
        if isinstance(obj.get('value'), str):
            return obj['value']
        for v in obj.values():
            found = find_value(v)
            if found:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = find_value(v)
            if found:
                return found
    return None


def main():
    require_dir(IMG_ROOT, 'OCR 학습 사진')
    require_dir(LBL_ROOT, 'OCR 학습 라벨')
    print('1/2 사진 목록 읽는 중...', flush=True)
    # OCR 데이터 폴더를 옮겨도 같은 CSV를 쓸 수 있게 사진 경로를 상대 경로로 저장한다.
    images = {}
    for folder, _, files in os.walk(IMG_ROOT):
        for name in files:
            if name.lower().endswith(('.jpg', '.jpeg', '.png')):
                source = Path(folder) / name
                images[nfc(source.stem)] = source.relative_to(OCR_ROOT).as_posix()
    print('Training 사진 수:', len(images), flush=True)
    print('2/2 JSON 읽는 중... (5000개마다 진행 표시)', flush=True)

    rows, no_image, no_value, count = [], 0, 0, 0
    first = True
    for folder, _, files in os.walk(LBL_ROOT):
        for name in files:
            if not name.lower().endswith('.json'):
                continue
            count += 1
            if count % 5000 == 0:
                print(f'  JSON {count}개 읽음', flush=True)
            with open(os.path.join(folder, name), encoding='utf-8-sig') as f:
                data = json.load(f)
            if first:
                print('JSON 예시:', str(data)[:300], flush=True)
                first = False
            value = find_value(data)
            if not value:
                no_value += 1
                continue
            stem = nfc(os.path.splitext(name)[0])
            if stem not in images:
                no_image += 1
                continue
            rows.append([images[stem], nfc(value).replace(' ', '')])

    df = pd.DataFrame(rows, columns=['path', 'value'])
    df.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')
    print(f'짝 맞은 데이터: {len(df)}개 / 사진 없음: {no_image} / 정답 없음: {no_value}')
    print(df.head())
    print('저장 완료:', OUT_CSV)


if __name__ == '__main__':
    main()
