# ~~ 현재 저장소 안의 chagokdata도 자동 탐색하고 기존 배포·학습 경로를 지원한다.
"""번호판 배포 데이터, 학습 데이터, 저장소 내 시연 영상의 경로를 관리한다."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = str(PROJECT_ROOT)
VIDEO_DIR = PROJECT_ROOT / 'assets' / 'plate'
ENTRY_VIDEO = VIDEO_DIR / 'entry_camera.mp4'
EXIT_VIDEO = VIDEO_DIR / 'exit_camera.mp4'
PLATE_TRAINING_VIDEO = VIDEO_DIR / 'plate_training_demo.mp4'
PLATE_TRAINING_LABELS = VIDEO_DIR / 'plate_training_labels.csv'
DEFAULT_DIR = r'C:\chagokdata' if os.name == 'nt' else os.path.join(REPO_ROOT, 'chagokdata')
ONNX_SUBDIR = os.path.join('results', '현승', 'onnx')
ONNX_FILENAMES = ('plate_yolo.onnx', 'plate_ocr.onnx', 'ocr_chars.json')


def absolute_path(path):
    """사용자 지정 상대 경로는 명령을 실행한 폴더와 무관하게 저장소에서 찾는다."""
    expanded = os.path.expanduser(os.path.expandvars(path))
    return os.path.abspath(os.path.join(REPO_ROOT, expanded))


def has_onnx_models(root):
    return all(os.path.isfile(os.path.join(root, ONNX_SUBDIR, name)) for name in ONNX_FILENAMES)


def runtime_data_root(root):
    runtime = os.path.join(root, 'runtime')
    if has_onnx_models(runtime):
        return runtime
    if not has_onnx_models(root) and (os.path.isdir(runtime) or os.path.isdir(os.path.join(root, 'training'))):
        return runtime
    return root


def training_data_root(root):
    # CHAGOK_DATA에 runtime 경로를 직접 지정해도 같은 묶음의 training을 찾는다.
    bundle = os.path.dirname(root) if os.path.basename(root).casefold() == 'runtime' else root
    training = os.path.join(bundle, 'training')
    return training if os.path.isdir(training) else root


def deployment_root():
    configured = os.environ.get('CHAGOK_DATA')
    if configured:
        return absolute_path(configured)
    if has_onnx_models(runtime_data_root(DEFAULT_DIR)):
        return DEFAULT_DIR
    # ~~ 저장소 옆에 둔 기존 배포 경로 다음에 저장소 안의 chagokdata를 찾는다.
    nearby_roots = (
        str(PROJECT_ROOT.parent / 'chagokdata'),
        str(PROJECT_ROOT.parent / '차량번호판'),
        str(PROJECT_ROOT / 'chagokdata'),
    )
    for nearby in nearby_roots:
        if has_onnx_models(runtime_data_root(nearby)):
            return nearby
    # ~~ 실행 모델을 먼저 찾고, 학습 자료만 있는 묶음도 사용할 수 있게 한다.
    for nearby in nearby_roots:
        if runtime_data_root(nearby) != nearby:
            return nearby
    return DEFAULT_DIR


DATA_ROOT = deployment_root()
BASE = runtime_data_root(DATA_ROOT)
ONNX_DIR = os.path.join(BASE, ONNX_SUBDIR)
BUNDLED_TRAIN_BASE = training_data_root(DATA_ROOT)
desktop_data = os.path.join(os.path.expanduser('~'), 'Desktop', '차곡 데이터')
if os.environ.get('CHAGOK_TRAIN_DATA'):
    TRAIN_BASE = training_data_root(absolute_path(os.environ['CHAGOK_TRAIN_DATA']))
elif not os.path.isdir(os.path.join(BUNDLED_TRAIN_BASE, '05_detect_plate_merged')) and os.path.isdir(desktop_data):
    TRAIN_BASE = desktop_data
else:
    TRAIN_BASE = BUNDLED_TRAIN_BASE


def require_dir(path, name):
    if not os.path.isdir(path):
        raise SystemExit(f'{name} 폴더가 없어요: {path}')


def require_file(path, name):
    if not os.path.isfile(path):
        raise SystemExit(f'{name} 파일이 없어요: {path}')


if __name__ == '__main__':
    print('시연·API 데이터 (BASE)        :', BASE, flush=True)
    print('번호판 배포 모델 (ONNX_DIR)    :', ONNX_DIR, flush=True)
    print('학습용 원본 데이터 (TRAIN_BASE):', TRAIN_BASE, flush=True)
    require_dir(BASE, '시연·API 데이터 (CHAGOK_DATA)')
