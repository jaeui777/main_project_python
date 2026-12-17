# ~~ PaddleOCR 전이학습 모델(ONNX로 바꾼 것)을 서버용 plate_ocr.onnx와 ocr_chars.json으로 배치한다.
"""PaddleOCR 번호판 읽기 모델을 model/plate에 넣는다.

순서 (venv-ocr 켠 상태, main_project_python 폴더에서):
    1) paddlex --install paddle2onnx
    2) paddlex --paddle2onnx --paddle_model_dir runs/paddle_plate_rec/inference --onnx_model_dir runs/paddle_plate_rec/onnx --opset_version 11
    3) python -B -m tools.plate.export_paddle_onnx
결과: model/plate/plate_ocr.onnx, model/plate/ocr_chars.json (plate_yolo.onnx는 그대로)
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Service.plate_paths import ONNX_DIR, ONNX_FILENAMES, REPO_ROOT, TRAIN_BASE, require_file  # noqa: E402

PADDLE_DIR = Path(REPO_ROOT) / 'runs' / 'paddle_plate_rec'
SRC_ONNX = PADDLE_DIR / 'onnx' / 'inference.onnx'
SRC_YML = PADDLE_DIR / 'inference' / 'inference.yml'
OCR_ROOT = Path(TRAIN_BASE) / '01_ocr_plate_aihub'
IMG_H, IMG_W = 48, 320          # PP-OCRv5 읽기 모델 입력 (inference.yml의 RecResizeImg)


def main():
    require_file(str(SRC_ONNX), 'PaddleOCR ONNX (2번 paddle2onnx 결과)')
    require_file(str(SRC_YML), 'PaddleOCR inference.yml')
    _, ocr_out, chars_out = (Path(ONNX_DIR) / name for name in ONNX_FILENAMES)

    # 글자 목록: CTC 빈칸 + 한국어 사전 + 띄어쓰기 (PaddleOCR CTCLabelDecode와 같은 순서)
    with open(SRC_YML, encoding='utf-8') as f:
        dictionary = yaml.safe_load(f)['PostProcess']['character_dict']
    chars = ['[blank]'] + list(dictionary) + [' ']

    # 번호판에 나오는 글자만 허용 (정답표가 없으면 숫자 + 한글 완성형)
    labels = [OCR_ROOT / 'ocr_train_labels.csv', OCR_ROOT / 'ocr_valid_labels.csv']
    if all(p.is_file() for p in labels):
        plate_chars = set(''.join(pd.concat([pd.read_csv(p, encoding='utf-8-sig')['value'] for p in labels])))
    else:
        plate_chars = {c for c in chars if c.isdigit() or '가' <= c <= '힣'}
    ignore = [i for i, c in enumerate(chars) if i and c not in plate_chars]
    print(f'글자 {len(chars)}개 중 번호판 글자 {len(chars) - 1 - len(ignore)}개만 허용')

    import onnxruntime as ort
    import numpy as np
    session = ort.InferenceSession(str(SRC_ONNX), providers=['CPUExecutionProvider'])
    out = session.run(None, {session.get_inputs()[0].name: np.zeros((1, 3, IMG_H, IMG_W), np.float32)})[0]
    if out.shape[-1] != len(chars):
        raise SystemExit(f'모델 출력 글자 수({out.shape[-1]})와 사전({len(chars)})이 달라요')

    Path(ONNX_DIR).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SRC_ONNX, ocr_out)
    with open(chars_out, 'w', encoding='utf-8') as f:
        json.dump({'engine': 'paddle', 'chars': chars, 'ignore': ignore, 'img_h': IMG_H, 'img_w': IMG_W},
                  f, ensure_ascii=False)
    print('완료 →', ocr_out, chars_out)


if __name__ == '__main__':
    main()
