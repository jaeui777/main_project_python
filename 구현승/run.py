# 번호판 파트 실행을 파일 하나로: 원하는 작업 번호만 고르면 순서대로 알아서 실행
#   python 구현승/run.py            → 메뉴에서 고르기
#   python 구현승/run.py demo       → 영상 시연: 입구·출구 영상 (탐지·추적 → OCR 투표 → 결과 영상)
#   python 구현승/run.py api        → 번호판 API 서버 켜기 (Ctrl+C로 끄기)
#   python 구현승/run.py test       → 서버 켜고 → 테스트하고 → 서버 끄기 (터미널 하나로)
#   python 구현승/run.py yolo26     → 최신 YOLO26으로 번호판 탐지 학습 + 영상 추가 학습
#   python 구현승/run.py lpr        → 입구·출구 단속카메라 영상(차 3대) 인식 확인
#   python 구현승/run.py all        → 영상 추가 학습 + 영상 시연 + API 테스트 전부
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

# .venv를 안 켜고 실행해도 main_project_python\.venv 파이썬으로 자동으로 다시 실행
VENV_PY = os.path.join(os.path.dirname(HERE), '.venv', 'Scripts', 'python.exe')
if os.path.exists(VENV_PY) and os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(VENV_PY):
    print('.venv 파이썬으로 다시 실행해요:', VENV_PY, flush=True)
    raise SystemExit(subprocess.call([VENV_PY, os.path.abspath(__file__)] + sys.argv[1:]))
PY = sys.executable          # 여기부터는 .venv 파이썬
HEALTH = 'http://127.0.0.1:8001/plate/health'
DEMO_VIDEOS = ['entry', 'exit']   # 시연할 영상 (demo_videos.py 이름, 예전 영상은 'vienna')

STEPS = {
    'train': ['train/video_finetune.py'],
    'yolo26': ['train/plate_detect_train.py', 'train/video_finetune.py'],
    'demo': ['demo/detect_cars.py', 'demo/read_car_plates.py', 'demo/ocr_video.py'],
    'lpr': ['tests/test_lpr_videos.py'],
}


def run_script(name, demo=None):
    print(f'\n========== {name}' + (f' ({demo})' if demo else '') + ' ==========', flush=True)
    t = time.time()
    env = dict(os.environ, DEMO=demo) if demo else None   # demo_videos.py가 어떤 영상을 쓸지
    code = subprocess.call([PY, os.path.join(HERE, name)], env=env)
    if code != 0:
        raise SystemExit(f'\n{name} 실행 중 오류가 났어요 (코드 {code}). 위 메시지를 확인하세요.')
    print(f'---------- {name} 끝 ({time.time() - t:.0f}초) ----------', flush=True)


def server_ready():
    try:
        with urllib.request.urlopen(HEALTH, timeout=2) as r:
            return b'ready' in r.read()
    except Exception:
        return False


def api_test():
    print('\n========== API 서버 켜는 중 ==========', flush=True)
    server = subprocess.Popen([PY, os.path.join(HERE, 'api', 'plate_api.py')])
    try:
        for _ in range(180):                     # 모델 불러오는 동안 최대 3분 기다림
            if server.poll() is not None:
                raise SystemExit('API 서버가 켜지다가 꺼졌어요. 위 오류 메시지를 확인하세요.')
            if server_ready():
                break
            time.sleep(1)
        else:
            raise SystemExit('API 서버가 3분 안에 준비되지 않았어요.')
        run_script('tests/test_plate_api.py')
    finally:
        server.terminate()
        server.wait()
        print('API 서버 끔', flush=True)


def run_demo():
    for demo in DEMO_VIDEOS:               # 입구 영상 → 출구 영상 차례로
        for s in STEPS['demo']:
            run_script(s, demo)


def main(choice):
    if choice == 'train':
        for s in STEPS['train']:
            run_script(s)
    elif choice == 'demo':
        run_demo()
    elif choice == 'api':
        subprocess.call([PY, os.path.join(HERE, 'api', 'plate_api.py')])
    elif choice == 'test':
        api_test()
    elif choice == 'yolo26':
        for s in STEPS['yolo26']:
            run_script(s)
    elif choice == 'lpr':
        for s in STEPS['lpr']:
            run_script(s)
    elif choice == 'all':
        for s in STEPS['train']:
            run_script(s)
        run_demo()
        api_test()
    else:
        raise SystemExit(f'모르는 작업이에요: {choice} (demo / api / test / train / yolo26 / lpr / all 중 하나)')
    print('\n완료!')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        main(sys.argv[1].lower())
    else:
        print('무엇을 실행할까요?')
        print('  1. demo   입구·출구 영상 시연 (탐지·추적 → OCR → 결과 영상)  약 3분')
        print('  2. api    번호판 API 서버 켜기 (Ctrl+C로 끄기)')
        print('  3. test   API 서버 켜고 테스트까지 한 번에              약 1분')
        print('  4. train  시연 영상으로 YOLO 추가 학습                 약 10분')
        print('  5. all    4 → 1 → 3 전부                               약 16분')
        print('  6. yolo26 최신 YOLO26으로 번호판 탐지 학습 + 영상 학습  약 30~40분')
        print('  7. lpr    입구·출구 단속카메라 영상(차 3대) 인식 확인    약 1분')
        pick = input('번호 입력: ').strip()
        main({'1': 'demo', '2': 'api', '3': 'test', '4': 'train', '5': 'all', '6': 'yolo26', '7': 'lpr'}.get(pick, pick))
