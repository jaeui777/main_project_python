# ~~ 번호판 서버·검사·학습 명령의 경로를 정리하고 차량별 스트리밍 실행을 연결합니다.
"""번호판 API, 샘플 영상 확인, 학습 메뉴를 제공한다.

실행: python -m Service.plate_commands [api|test|lpr|train|yolo26|onnx|stream]
스트리밍: python -m Service.plate_commands stream [영상경로] [--step N]
"""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if not __package__:
    sys.path.insert(0, str(ROOT))

from Service.server_config import PLATE_BASE_URL, TEAM_HOST, TEAM_PORT  # noqa: E402

APP_START = ROOT / 'AppStart.py'
VENV_PYTHON = ROOT / '.venv' / 'Scripts' / 'python.exe'
HEALTH = f'{PLATE_BASE_URL}/health'
STARTUP_TIMEOUT = 180

STEPS = {
    'train': ['plate_train_video_detector.py'],
    'yolo26': ['plate_train_detector.py', 'plate_train_video_detector.py'],
    'onnx': ['plate_export_onnx.py'],
    'lpr': ['plate_check_videos.py'],
}


def run_script(name, *arguments):
    print(f'\n========== {name} ==========', flush=True)
    started = time.monotonic()
    code = subprocess.call([sys.executable, '-B', HERE / name, *arguments], cwd=ROOT)
    if code:
        raise SystemExit(f'\n{name} 실행 중 오류가 났어요 (코드 {code}). 위 메시지를 확인하세요.')
    print(f'---------- {name} 끝 ({time.monotonic() - started:.0f}초) ----------', flush=True)


def port_is_open():
    with socket.socket() as connection:
        connection.settimeout(1)
        return connection.connect_ex((TEAM_HOST, TEAM_PORT)) == 0


def wait_for_plate_api(server):
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while not port_is_open():
        if server is not None and server.poll() is not None:
            raise SystemExit(f'통합 API 서버가 종료됐어요 (코드 {server.returncode}).')
        if time.monotonic() >= deadline:
            raise SystemExit(f'{TEAM_PORT}번에서 통합 API 서버가 준비되지 않았어요.')
        time.sleep(0.25)

    # 모델을 처음 불러오는 요청에 시간을 주고, HTTP 상태와 준비 응답을 함께 확인한다.
    try:
        with urlopen(HEALTH, timeout=max(1, deadline - time.monotonic())) as response:
            if response.status != 200:
                raise SystemExit(f'번호판 API 상태 확인 실패 (HTTP {response.status}).')
            status = json.load(response)
    except HTTPError as error:
        detail = error.read().decode('utf-8', errors='replace').strip()
        try:
            body = json.loads(detail)
            if isinstance(body, dict):
                detail = body.get('detail', detail)
        except ValueError:
            pass
        raise SystemExit(f'번호판 API 상태 확인 실패 (HTTP {error.code}). {detail}') from None
    except (URLError, TimeoutError, ValueError) as error:
        raise SystemExit(f'{HEALTH}에서 번호판 API의 상태를 확인하지 못했어요. {error}') from None

    if not isinstance(status, dict) or status.get('상태') != 'ready' or status.get('엔진') != 'onnx':
        raise SystemExit(f'번호판 ONNX 모델이 준비되지 않았어요. {status}')


def api_test():
    server = None
    try:
        if port_is_open():
            print(f'\n실행 중인 {TEAM_PORT}번 서버를 확인해요.', flush=True)
        else:
            print('\n========== 통합 API 서버 켜는 중 ==========', flush=True)
            server = subprocess.Popen([sys.executable, '-B', APP_START], cwd=ROOT)

        wait_for_plate_api(server)
        run_script('plate_check_api.py')
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            server.wait()
            print('테스트에서 켠 통합 API 서버를 껐어요.', flush=True)


def main(choice, *arguments):
    if choice in STEPS:
        for script in STEPS[choice]:
            run_script(script)
    elif choice == 'api':
        code = subprocess.call([sys.executable, '-B', APP_START], cwd=ROOT)
        if code:
            raise SystemExit(code)
    elif choice == 'test':
        api_test()
    elif choice == 'stream':
        run_script('plate_stream_client.py', *arguments)
    else:
        raise SystemExit(f'모르는 작업이에요: {choice} (api / test / lpr / train / yolo26 / onnx / stream 중 하나)')
    print('\n완료!')


if __name__ == '__main__':
    # 저장소에 Windows 가상환경이 있으면 그 환경에서 다시 실행한다.
    current_python = os.path.normcase(os.path.abspath(sys.executable))
    if VENV_PYTHON.is_file() and current_python != os.path.normcase(VENV_PYTHON):
        print('.venv 파이썬으로 다시 실행해요:', VENV_PYTHON, flush=True)
        raise SystemExit(subprocess.call(
            [VENV_PYTHON, '-B', '-m', 'Service.plate_commands', *sys.argv[1:]], cwd=ROOT,
        ))

    if len(sys.argv) > 1:
        main(sys.argv[1].lower(), *sys.argv[2:])
    else:
        print('무엇을 실행할까요?')
        print(f'  1. api    통합 API 서버 켜기 ({TEAM_PORT}번, Ctrl+C로 끄기)')
        print('  2. test   통합 API 서버에서 번호판 API 확인')
        print('  3. lpr    입구·출구 단속카메라 영상(차 3대) 인식 확인')
        print('  --- 아래는 다시 학습할 때만 (현승, torch 필요) ---')
        print('  4. train  시연 영상으로 YOLO 추가 학습                 약 10분')
        print('  5. yolo26 최신 YOLO26으로 번호판 탐지 학습 + 영상 학습  약 30~40분')
        print('  6. onnx   학습한 모델을 ONNX로 변환 (팀원 공유용)       약 1분')
        print('  7. stream 실행 중인 서버에서 차량별 번호판 결과 보기')
        pick = input('번호 입력: ').strip()
        choices = {'1': 'api', '2': 'test', '3': 'lpr', '4': 'train', '5': 'yolo26', '6': 'onnx', '7': 'stream'}
        main(choices.get(pick, pick))
