# ~~ 탐지·OCR 가중치를 배포용 ONNX와 글자표로 변환하며, 이동한 데이터 경로를 연결합니다.
# 번호판 모델 2개를 ONNX로 변환 (torch가 설치된 PC에서 한 번만 실행)
#   영상 추가 학습 가중치 + OCR 가중치·라벨 → 배포 데이터의 results/현승/onnx
#   생성 파일: plate_yolo.onnx, plate_ocr.onnx, ocr_chars.json
# 학습한 사람(현승)만 실행 → 나온 onnx 폴더를 팀원·배포 서버에 공유
# 실행 (.venv를 켠 상태): python -m Service.plate_export_onnx
# 처음 한 번: pip install onnx onnxruntime
import json
import os
import shutil
import sys
from pathlib import Path

import easyocr
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from ultralytics import YOLO

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Service.plate_paths import BASE, BUNDLED_TRAIN_BASE, ONNX_DIR, ONNX_FILENAMES, TRAIN_BASE  # noqa: E402

YOLO_OUT, OCR_OUT, CHARS_OUT = (os.path.join(ONNX_DIR, name) for name in ONNX_FILENAMES)
IMG_H, IMG_W = 64, 256          # OCR 전이학습과 같은 입력 크기


def export_inputs():
    roots = tuple(dict.fromkeys((TRAIN_BASE, BUNDLED_TRAIN_BASE, BASE)))
    # 별도 학습 경로와 함께 받은 가중치를 확인하고 YOLO26 영상 모델을 우선한다.
    yolo_checkpoints = [
        os.path.join(root, 'results', '현승', run, 'weights', 'best.pt')
        for run in ('plate_video_ft26', 'plate_video_ft')
        for root in roots
    ]
    yolo = next((path for path in yolo_checkpoints if os.path.isfile(path)), None)
    if yolo is None:
        checked = '\n'.join(yolo_checkpoints)
        raise SystemExit(f'영상 번호판 모델 가중치가 없어요. 확인한 경로:\n{checked}')

    # OCR 모델과 허용 문자에 사용한 학습·검증 라벨은 같은 데이터 폴더에서 가져온다.
    missing = []
    for root in roots:
        ocr = os.path.join(root, 'results', '현승', 'ocr_finetune', 'best_ocr.pth')
        labels = os.path.join(root, '01_ocr_plate_aihub')
        train_labels = os.path.join(labels, 'ocr_train_labels.csv')
        valid_labels = os.path.join(labels, 'ocr_valid_labels.csv')
        absent = [path for path in (ocr, train_labels, valid_labels) if not os.path.isfile(path)]
        if not absent:
            return yolo, ocr, train_labels, valid_labels
        missing.extend(absent)
    checked = '\n'.join(missing)
    raise SystemExit(f'한 데이터 폴더에 OCR 가중치와 학습·검증 라벨 CSV가 모두 있어야 해요. 없는 파일:\n{checked}')


class OcrForExport(torch.nn.Module):
    """EasyOCR 인식 모델은 forward(이미지, 글자)를 받음 → 이미지 하나만 받도록 감싸기 (글자는 CTC라 안 씀)"""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        dummy = torch.zeros(x.shape[0], 1, dtype=torch.long)
        return self.net(x, dummy)


class MeanOverHeight(torch.nn.Module):
    """EasyOCR의 AdaptiveAvgPool2d((None, 1))은 ONNX로 못 바꿈 → 같은 계산(세로 방향 평균)으로 교체
    (입력 높이 64일 때 특징맵 높이가 3 → 3칸 평균 = AdaptiveAvgPool 결과와 똑같음)"""

    def forward(self, x):
        return x.mean(dim=3, keepdim=True)


if __name__ == '__main__':
    yolo_weights, ocr_weights, train_labels, valid_labels = export_inputs()
    os.makedirs(ONNX_DIR, exist_ok=True)

    # 1) YOLO → ONNX (ultralytics 기능 그대로, 640 입력 고정)
    print('YOLO 변환:', yolo_weights)
    exported = YOLO(yolo_weights).export(format='onnx', imgsz=640, opset=17)
    shutil.copy(exported, YOLO_OUT)

    # 2) OCR → ONNX (전이학습 가중치를 넣은 뒤 CPU에서 변환)
    print('OCR 변환:', ocr_weights)
    # quantize=False: CPU에서 켜면 EasyOCR이 모델을 자동 압축(양자화)해서 전이학습 가중치가 안 들어감 → 압축 끄기
    reader = easyocr.Reader(['ko', 'en'], gpu=False, quantize=False, verbose=False)
    net = reader.recognizer.module if hasattr(reader.recognizer, 'module') else reader.recognizer
    net.load_state_dict(torch.load(ocr_weights, map_location='cpu'))
    net.eval()
    model = OcrForExport(net).eval()
    sample = torch.rand(1, 1, IMG_H, IMG_W) * 2 - 1
    with torch.no_grad():
        want = model(sample).numpy()            # 원래 모델(교체 전) 결과 → 아래에서 ONNX와 비교
    net.AdaptiveAvgPool = MeanOverHeight()      # ONNX가 지원하는 연산으로 교체 (계산은 같음)
    torch.onnx.export(model, sample, OCR_OUT, input_names=['image'], output_names=['logits'],
                      opset_version=17, dynamic_axes={'image': {0: 'batch'}, 'logits': {0: 'batch'}},
                      dynamo=False)

    # 3) 글자 목록 + 번호판에 나오는 글자만 허용 (번호판 인식 서비스가 쓰는 규칙)
    converter = reader.converter
    chars = list(converter.character)
    labels = pd.concat([pd.read_csv(train_labels)['value'], pd.read_csv(valid_labels)['value']])
    allowed = {converter.dict[c] for c in set(''.join(labels)) if c in converter.dict}
    ignore = [i for i in range(1, len(chars)) if i not in allowed]
    with open(CHARS_OUT, 'w', encoding='utf-8') as f:
        json.dump({'chars': chars, 'ignore': ignore, 'img_h': IMG_H, 'img_w': IMG_W}, f, ensure_ascii=False)

    # 4) 변환이 맞는지 확인: torch 결과와 onnx 결과가 같은지
    got = ort.InferenceSession(OCR_OUT, providers=['CPUExecutionProvider']).run(None, {'image': sample.numpy()})[0]
    print('OCR 원래 모델 vs onnx 최대 차이:', float(np.abs(want - got).max()), '(0.001 아래면 정상)')
    print('완료 →', ONNX_DIR, os.listdir(ONNX_DIR))
