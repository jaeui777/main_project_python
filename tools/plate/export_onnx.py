# ~~ 번호판 탐지(YOLO) 가중치를 배포용 plate_yolo.onnx로 변환한다. 글자 읽기는 export_paddle_onnx가 맡는다.
# 학습한 사람(현승)만 실행 → model/plate 파일을 팀원·배포 서버에 공유
# 실행 (torch·ultralytics가 있는 환경): python -B -m tools.plate.export_onnx
import os
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Service.plate_paths import ONNX_DIR, ONNX_FILENAMES, TRAIN_BASE  # noqa: E402

YOLO_OUT = os.path.join(ONNX_DIR, ONNX_FILENAMES[0])


def yolo_weights():
    """영상 추가 학습 가중치를 우선 사용 (YOLO26 → 예전 YOLOv8 순서)"""
    checked = [os.path.join(TRAIN_BASE, 'results', '현승', run, 'weights', 'best.pt')
               for run in ('plate_video_ft26', 'plate_video_ft')]
    found = next((path for path in checked if os.path.isfile(path)), None)
    if found is None:
        raise SystemExit('영상 번호판 모델 가중치가 없어요. 확인한 경로:\n' + '\n'.join(checked))
    return found


if __name__ == '__main__':
    weights = yolo_weights()
    os.makedirs(ONNX_DIR, exist_ok=True)
    print('YOLO 변환:', weights)
    exported = YOLO(weights).export(format='onnx', imgsz=640, opset=17)   # 640 입력 고정
    shutil.copy(exported, YOLO_OUT)
    print('완료 →', YOLO_OUT)
