# 번호판 파트 실행을 파일 하나로: 원하는 작업 번호만 고르면 순서대로 알아서 실행
#   python 구현승/run.py            → 메뉴에서 고르기
#   python 구현승/run.py demo       → 영상 시연 (탐지·추적 → OCR 투표 → 결과 영상)
#   python 구현승/run.py api        → 번호판 API 서버 켜기 (Ctrl+C로 끄기)
#   python 구현승/run.py test       → 서버 켜고 → 테스트하고 → 서버 끄기 (터미널 하나로)
#   python 구현승/run.py yolo26     → 최신 YOLO26으로 번호판 탐지 학습 + 영상 추가 학습
#   python 구현승/run.py all        → 영상 추가 학습 + 영상 시연 + API 테스트 전부
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable          # 지금 켜져 있는 .venv 파이썬 그대로 사용
HEALTH = 'http://127.0.0.1:8001/plate/health'

STEPS = {
    'train': ['video_finetune.py'],
    'yolo26': ['plate_detect_train.py', 'video_finetune.py'],
    'demo': ['detect_cars.py', 'read_car_plates.py', 'ocr_video.py'],
}


def run_script(name):
    print(f'\n========== {name} ==========', flush=True)
    t = time.time()
    code = subprocess.call([PY, os.path.join(HERE, name)])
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
    server = subprocess.Popen([PY, os.path.join(HERE, 'plate_api.py')])
    try:
        for _ in range(180):                     # 모델 불러오는 동안 최대 3분 기다림
            if server.poll() is not None:
                raise SystemExit('API 서버가 켜지다가 꺼졌어요. 위 오류 메시지를 확인하세요.')
            if server_ready():
                break
            time.sleep(1)
        else:
            raise SystemExit('API 서버가 3분 안에 준비되지 않았어요.')
        run_script('test_plate_api.py')
    finally:
        server.terminate()
        server.wait()
        print('API 서버 끔', flush=True)


def main(choice):
    if choice == 'train':
        for s in STEPS['train']:
            run_script(s)
    elif choice == 'demo':
        for s in STEPS['demo']:
            run_script(s)
    elif choice == 'api':
        subprocess.call([PY, os.path.join(HERE, 'plate_api.py')])
    elif choice == 'test':
        api_test()
    elif choice == 'yolo26':
        for s in STEPS['yolo26']:
            run_script(s)
    elif choice == 'all':
        for s in STEPS['train'] + STEPS['demo']:
            run_script(s)
        api_test()
    else:
        raise SystemExit(f'모르는 작업이에요: {choice} (demo / api / test / train / yolo26 / all 중 하나)')
    print('\n완료!')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        main(sys.argv[1].lower())
    else:
        print('무엇을 실행할까요?')
        print('  1. demo   영상 시연 (탐지·추적 → OCR 투표 → 결과 영상)  약 2분')
        print('  2. api    번호판 API 서버 켜기 (Ctrl+C로 끄기)')
        print('  3. test   API 서버 켜고 테스트까지 한 번에              약 1분')
        print('  4. train  시연 영상으로 YOLO 추가 학습                 약 10분')
        print('  5. all    4 → 1 → 3 전부                               약 15분')
        print('  6. yolo26 최신 YOLO26으로 번호판 탐지 학습 + 영상 학습  약 30~40분')
        pick = input('번호 입력: ').strip()
        main({'1': 'demo', '2': 'api', '3': 'test', '4': 'train', '5': 'all', '6': 'yolo26'}.get(pick, pick))
