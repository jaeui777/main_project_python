# 번호판 모델 2개를 ONNX로 변환 (torch가 설치된 PC에서 한 번만 실행)
#   YOLO  : C:\chagokdata\results\현승\plate_video_ft26\weights\best.pt → onnx\plate_yolo.onnx
#   OCR   : C:\chagokdata\results\현승\ocr_finetune\best_ocr.pth        → onnx\plate_ocr.onnx
#   글자표: OCR 글자 목록 + 번호판에 안 나오는 글자 번호                  → onnx\ocr_chars.json
# 학습한 사람(현승)만 실행 → 나온 onnx 폴더를 팀원·배포 서버에 공유
# 실행 (main_project_python 폴더, .venv 켠 상태):  python 구현승/train/export_onnx.py
# 처음 한 번: pip install onnx onnxruntime
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 구현승 폴더
import easyocr  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from common.data_paths import BASE  # noqa: E402

RESULT = os.path.join(BASE, 'results', '현승')
YOLO_PT = os.path.join(RESULT, 'plate_video_ft26', 'weights', 'best.pt')
OCR_PTH = os.path.join(RESULT, 'ocr_finetune', 'best_ocr.pth')
LABEL_DIR = os.path.join(BASE, '01_ocr_plate_aihub')
OUT_DIR = os.path.join(RESULT, 'onnx')
IMG_H, IMG_W = 64, 256          # read_car_plates.py / ocr_finetune.py 와 같은 입력 크기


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
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1) YOLO → ONNX (ultralytics 기능 그대로, 640 입력 고정)
    print('YOLO 변환:', YOLO_PT)
    exported = YOLO(YOLO_PT).export(format='onnx', imgsz=640, opset=17)
    shutil.copy(exported, os.path.join(OUT_DIR, 'plate_yolo.onnx'))

    # 2) OCR → ONNX (전이학습 가중치를 넣은 뒤 CPU에서 변환)
    print('OCR 변환:', OCR_PTH)
    # quantize=False: CPU에서 켜면 EasyOCR이 모델을 자동 압축(양자화)해서 전이학습 가중치가 안 들어감 → 압축 끄기
    reader = easyocr.Reader(['ko', 'en'], gpu=False, quantize=False, verbose=False)
    net = reader.recognizer.module if hasattr(reader.recognizer, 'module') else reader.recognizer
    net.load_state_dict(torch.load(OCR_PTH, map_location='cpu'))
    net.eval()
    model = OcrForExport(net).eval()
    sample = torch.rand(1, 1, IMG_H, IMG_W) * 2 - 1
    with torch.no_grad():
        want = model(sample).numpy()            # 원래 모델(교체 전) 결과 → 아래에서 ONNX와 비교
    net.AdaptiveAvgPool = MeanOverHeight()      # ONNX가 지원하는 연산으로 교체 (계산은 같음)
    ocr_path = os.path.join(OUT_DIR, 'plate_ocr.onnx')
    torch.onnx.export(model, sample, ocr_path, input_names=['image'], output_names=['logits'],
                      opset_version=17, dynamic_axes={'image': {0: 'batch'}, 'logits': {0: 'batch'}},
                      dynamo=False)

    # 3) 글자 목록 + 번호판에 나오는 글자만 허용 (plate_model_onnx.py 가 쓰는 규칙)
    converter = reader.converter
    chars = list(converter.character)
    labels = pd.concat([pd.read_csv(os.path.join(LABEL_DIR, 'ocr_train_labels.csv'))['value'],
                        pd.read_csv(os.path.join(LABEL_DIR, 'ocr_valid_labels.csv'))['value']])
    allowed = {converter.dict[c] for c in set(''.join(labels)) if c in converter.dict}
    ignore = [i for i in range(1, len(chars)) if i not in allowed]
    with open(os.path.join(OUT_DIR, 'ocr_chars.json'), 'w', encoding='utf-8') as f:
        json.dump({'chars': chars, 'ignore': ignore, 'img_h': IMG_H, 'img_w': IMG_W}, f, ensure_ascii=False)

    # 4) 변환이 맞는지 확인: torch 결과와 onnx 결과가 같은지
    got = ort.InferenceSession(ocr_path, providers=['CPUExecutionProvider']).run(None, {'image': sample.numpy()})[0]
    print('OCR 원래 모델 vs onnx 최대 차이:', float(np.abs(want - got).max()), '(0.001 아래면 정상)')
    print('완료 →', OUT_DIR, os.listdir(OUT_DIR))
