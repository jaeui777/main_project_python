# ~~ Spring 입출차 영상 연동을 검사하며, 이동한 실행·입력 경로를 연결합니다.
"""관리자로 로그인해 Spring에 입구와 출구 영상을 올려 확인한다.

실행: python -m Service.plate_check_spring
"""

import sys
import time
from pathlib import Path

import requests

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Service.plate_paths import ENTRY_VIDEO, EXIT_VIDEO  # noqa: E402
from Service.server_config import PLATE_BASE_URL  # noqa: E402

SPRING = 'http://localhost:8080'
LOGIN_ID, PASSWORD = 'admin01', '1234'  # 샘플 관리자 계정
TESTS = [
    ('entry', 'IN', ENTRY_VIDEO, ['12가3456', '34바5678', '78나9012']),
    ('exit', 'OUT', EXIT_VIDEO, ['78나9012', '34바5678', '12가3456']),
]


def main():
    health = requests.get(f'{PLATE_BASE_URL}/health', timeout=180)
    if health.status_code != 200:
        raise SystemExit(f'번호판 API가 준비되지 않았어요. HTTP {health.status_code}: {health.text[:500]}')
    status = health.json()
    if not isinstance(status, dict) or status.get('상태') != 'ready' or status.get('엔진') != 'onnx':
        raise SystemExit(f'번호판 ONNX 모델이 준비되지 않았어요. {status}')

    response = requests.post(
        f'{SPRING}/login_admin', json={'loginId': LOGIN_ID, 'password': PASSWORD}, timeout=10,
    )
    print('[로그인]', response.status_code)
    if response.status_code != 200:
        raise SystemExit('로그인 실패. 샘플 관리자 계정과 Spring 설정을 확인하세요.')
    headers = {'Authorization': f"Bearer {response.json()['token']}"}

    passed = True
    for endpoint, direction, path, answer in TESTS:
        started = time.monotonic()
        with path.open('rb') as stream:
            response = requests.post(
                f'{SPRING}/api/plate/{endpoint}', headers=headers,
                files={'file': (path.name, stream, 'video/mp4')}, timeout=180,
            )

        print(f'\n[{endpoint}] HTTP {response.status_code} ({time.monotonic() - started:.1f}초)')
        if response.status_code != 200:
            print(response.text[:500])
            passed = False
            continue

        body = response.json()
        cars = body['recognition']['차량목록']
        for car in cars:
            print(f"  {car['순서']}번 차: {car['번호판']}  {car['상태']}  ({car['표수']}표)")
        matches = body.get('direction') == direction and [car['번호판'] for car in cars] == answer
        passed &= matches
        print('  방향:', body.get('direction'), '/ 정답:', answer, '→', '성공' if matches else '다름')

    if not passed:
        raise SystemExit('Spring 입구·출구 영상 확인에 실패했어요.')


if __name__ == '__main__':
    try:
        main()
    except requests.RequestException as error:
        raise SystemExit(f'API 요청에 실패했어요. {error}') from None
