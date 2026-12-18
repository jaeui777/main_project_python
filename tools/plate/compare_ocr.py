# ~~ 같은 AI Hub 검증셋으로 OCR 엔진(서버 모델, PaddleOCR 한국어)의 정확도와 속도를 비교한다.
"""잘라낸 번호판 사진을 각 OCR로 읽어 정답과 비교한다.

실행 (venv-ocr 켠 상태, main_project_python 폴더에서):
    python -B -m tools.plate.compare_ocr                     # 모든 엔진, 1000장
    python -B -m tools.plate.compare_ocr --n 10000           # 검증셋 전체
    python -B -m tools.plate.compare_ocr --engines server   # 지금 서버 모델만
    python -B -m tools.plate.compare_ocr --engines paddle_full   # PaddleOCR 찾기+읽기 (기본 EasyOCR과 같은 조건)
    python -B -m tools.plate.compare_ocr --engines server paddle_ft   # 서버 모델과 Paddle 원본 비교 (runs/paddle_plate_rec/inference 필요)
결과 CSV: runs/ocr_compare/<엔진>.csv (틀린 것 확인용)
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Service.plate_paths import REPO_ROOT, TRAIN_BASE, require_dir, require_file  # noqa: E402

OCR_ROOT = Path(TRAIN_BASE) / '01_ocr_plate_aihub'
IMAGE_DIR = (OCR_ROOT / 'OCR불일치수정_261025' / '01.데이터' / '2.Validation'
             / '원천데이터' / '자동차번호판OCR데이터' / '자동차번호판OCR데이터')   # evaluate_base_ocr, train_ocr와 같은 폴더
LABELS = OCR_ROOT / 'ocr_valid_labels.csv'
OUT_DIR = Path(REPO_ROOT) / 'runs' / 'ocr_compare'
NEW = re.compile(r'^\d{2,3}[가-힣]\d{4}$')
OLD = re.compile(r'^[가-힣]{2}\d{1,2}[가-힣]\d{4}$')


def read_image(path):
    """한글 경로도 읽히게 imdecode 사용"""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


# ---------- 엔진: 사진 1장 → 글자 ----------
def make_server():
    """지금 서버가 쓰는 모델(model/plate의 ONNX)을 서버 코드 그대로. 사진 전체를 번호판 박스로 넘긴다."""
    from Service.plate_recognizer import PlateRecognizerOnnx
    model = PlateRecognizerOnnx()

    def read(img):
        h, w = img.shape[:2]
        return model.read_plate(img, (0, 0, w, h))[0]
    return read


def make_paddle():
    """PaddleOCR 한국어 인식 모델 (학습 없이 그대로)"""
    os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')
    from paddleocr import TextRecognition
    model = TextRecognition(model_name='korean_PP-OCRv5_mobile_rec', device='cpu')

    def read(img):
        result = model.predict(input=img, batch_size=1)
        return ''.join(res['rec_text'] for res in result)
    return read


def make_paddle_full():
    """PaddleOCR 글자 찾기 + 읽기 전체 (기본 EasyOCR readtext 27.8%와 같은 방식)"""
    os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')
    from paddleocr import PaddleOCR
    model = PaddleOCR(
        text_detection_model_name='PP-OCRv5_mobile_det',
        text_recognition_model_name='korean_PP-OCRv5_mobile_rec',
        use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
        device='cpu',
    )

    def read(img):
        h = img.shape[0]
        pieces = []
        for res in model.predict(img):
            for text, poly in zip(res['rec_texts'], res['rec_polys']):
                ys, xs = [pt[1] for pt in poly], [pt[0] for pt in poly]
                pieces.append((round(min(ys) / (h / 4)), min(xs), text))   # 윗줄 → 아랫줄, 왼쪽 → 오른쪽
        return ''.join(text for *_, text in sorted(pieces))
    return read


PADDLE_FT_DIR = Path(REPO_ROOT) / 'runs' / 'paddle_plate_rec' / 'inference'   # Colab에서 받은 inference 폴더


def make_paddle_ft():
    """Colab에서 번호판 8만 장으로 전이학습한 PaddleOCR 읽기 모델"""
    os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')
    require_dir(str(PADDLE_FT_DIR), '전이학습 PaddleOCR 모델(inference)')
    from paddleocr import TextRecognition
    model = TextRecognition(model_name='korean_PP-OCRv5_mobile_rec', model_dir=str(PADDLE_FT_DIR), device='cpu')

    def read(img):
        return ''.join(res['rec_text'] for res in model.predict(input=img, batch_size=1))
    return read


ENGINES = {'server': make_server, 'paddle': make_paddle, 'paddle_full': make_paddle_full, 'paddle_ft': make_paddle_ft}
ALLOW = None   # 정답에 나오는 글자만 남기기 (기본 EasyOCR의 allowlist와 같은 조건)


def evaluate(name, read, test):
    read(read_image(IMAGE_DIR / test['image'].iloc[0]))        # 첫 실행(모델 준비)은 시간에서 뺀다
    preds, times = [], []
    for i, file in enumerate(test['image'], 1):
        img = read_image(IMAGE_DIR / file)
        start = time.perf_counter()
        text = read(img) if img is not None else ''
        times.append(time.perf_counter() - start)
        text = re.sub(r'\s', '', text)
        if name == 'paddle_full':                               # PaddleOCR은 allowlist가 없어서 결과에서 거른다
            text = ''.join(c for c in text if c in ALLOW)
        preds.append(text)
        if i % 200 == 0:
            print(f'  {name}: {i}/{len(test)}장', flush=True)

    df = test.copy()
    df['pred'] = preds
    df['correct'] = df['pred'] == df['value']
    df['valid_format'] = df['pred'].apply(lambda p: bool(NEW.match(p) or OLD.match(p)))
    chars = sum(len(v) for v in df['value'])
    errors = sum(edit_distance(p, v) for p, v in zip(df['pred'], df['value']))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / f'{name}.csv', index=False, encoding='utf-8-sig')
    return {
        '엔진': name,
        '정확도(전체 일치)': round(df['correct'].mean(), 3),
        '글자 정확도': round(1 - errors / chars, 3),
        '형식 통과': round(df['valid_format'].mean(), 3),
        '1장 평균(ms)': round(sum(times) / len(times) * 1000, 1),
        **{f'{t} 정확도': round(v, 3) for t, v in df.groupby('plate_type')['correct'].mean().items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--engines', nargs='+', default=list(ENGINES), choices=list(ENGINES))
    parser.add_argument('--n', type=int, default=1000, help='검증셋에서 뽑을 장 수 (최대 10000)')
    args = parser.parse_args()

    require_dir(str(IMAGE_DIR), 'OCR 검증 사진')
    require_file(str(LABELS), 'OCR 검증 정답표')
    labels = pd.read_csv(LABELS, encoding='utf-8-sig')
    test = labels.sample(min(args.n, len(labels)), random_state=42).reset_index(drop=True)
    global ALLOW
    ALLOW = set(''.join(labels['value']))
    print(f'검증 사진 {len(test)}장으로 비교: {", ".join(args.engines)}', flush=True)

    rows = []
    for name in args.engines:
        print(f'\n===== {name} =====', flush=True)
        rows.append(evaluate(name, ENGINES[name](), test))

    pd.set_option('display.unicode.east_asian_width', True)   # 한글 폭을 2칸으로 계산해서 줄 맞춤
    print('\n===== 비교 결과 =====')
    print(pd.DataFrame(rows).set_index('엔진').T.to_string())
    print(f'\n틀린 것 확인: {OUT_DIR}')


if __name__ == '__main__':
    main()
