# ~~ 배포 모델은 프로젝트 안 model/plate, 학습 데이터는 CHAGOK_TRAIN_DATA 또는 바탕화면 차곡 데이터에서 찾는다.
"""번호판 배포 모델, 학습 데이터, 저장소 내 시연 영상의 경로를 관리한다."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = str(PROJECT_ROOT)
VIDEO_DIR = PROJECT_ROOT / 'assets' / 'plate'
ENTRY_VIDEO = VIDEO_DIR / 'entry_camera.mp4'
EXIT_VIDEO = VIDEO_DIR / 'exit_camera.mp4'
PLATE_TRAINING_VIDEO = VIDEO_DIR / 'plate_training_demo.mp4'
PLATE_TRAINING_LABELS = VIDEO_DIR / 'plate_training_labels.csv'

# 배포 모델: 팀원 각자 model/plate에 파일 3개를 넣음 (*.onnx는 깃 제외)
ONNX_DIR = str(PROJECT_ROOT / 'model' / 'plate')
ONNX_FILENAMES = ('plate_yolo.onnx', 'plate_ocr.onnx', 'ocr_chars.json')


def absolute_path(path):
    """사용자 지정 상대 경로는 명령을 실행한 폴더와 무관하게 저장소에서 찾는다."""
    expanded = os.path.expanduser(os.path.expandvars(path))
    return os.path.abspath(os.path.join(REPO_ROOT, expanded))


# 학습 데이터 (현승만 사용): 환경변수 CHAGOK_TRAIN_DATA가 있으면 그 폴더, 없으면 바탕화면 '차곡 데이터'
if os.environ.get('CHAGOK_TRAIN_DATA'):
    TRAIN_BASE = absolute_path(os.environ['CHAGOK_TRAIN_DATA'])
else:
    TRAIN_BASE = os.path.join(os.path.expanduser('~'), 'Desktop', '차곡 데이터')


def require_dir(path, name):
    if not os.path.isdir(path):
        raise SystemExit(f'{name} 폴더가 없어요: {path}')


def require_file(path, name):
    if not os.path.isfile(path):
        raise SystemExit(f'{name} 파일이 없어요: {path}')


if __name__ == '__main__':
    print('번호판 배포 모델 (ONNX_DIR)    :', ONNX_DIR, flush=True)
    print('학습용 원본 데이터 (TRAIN_BASE):', TRAIN_BASE, flush=True)
    require_dir(ONNX_DIR, '번호판 배포 모델 (model/plate)')
