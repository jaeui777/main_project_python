# ~~ 샘플 영상으로 FastAPI의 사진·프레임·영상 API를 검사하며, 이동한 실행·입력 경로를 연결합니다.
"""통합 서버의 번호판 API를 샘플 입구 영상으로 확인한다.

실행: python -m Service.plate_check_api
"""

import json
import sys
from pathlib import Path

import cv2
import requests

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Service.plate_paths import ENTRY_VIDEO  # noqa: E402
from Service.plate_video_io import InvalidVideoError, open_video  # noqa: E402
from Service.server_config import PLATE_BASE_URL  # noqa: E402

SAMPLE_FRAMES = (10, 20, 25, 30, 35, 40)
EXPECTED = ['12가3456', '34바5678', '78나9012']
TIMEOUT = 180


def show(title, response):
    print(f'\n[{title}] HTTP {response.status_code}')
    try:
        body = response.json()
    except ValueError:
        raise SystemExit(f'JSON 응답을 받지 못했어요. {response.text[:500]}') from None
    print(json.dumps(body, ensure_ascii=False, indent=2))
    if response.status_code != 200 or not isinstance(body, dict):
        raise SystemExit(f'{title} 확인에 실패했어요.')
    return body


def sample_frames():
    frames = {}
    cap = open_video(str(ENTRY_VIDEO))
    try:
        for index in range(SAMPLE_FRAMES[-1] + 1):
            ok, frame = cap.read()
            if not ok:
                raise SystemExit(f'샘플 영상의 {index}번 프레임을 읽을 수 없어요.')
            if index in SAMPLE_FRAMES:
                encoded, jpg = cv2.imencode('.jpg', frame)
                if not encoded:
                    raise SystemExit(f'샘플 영상의 {index}번 프레임을 JPEG로 변환할 수 없어요.')
                frames[index] = jpg.tobytes()
    finally:
        cap.release()
    return frames


def main():
    health = show('health', requests.get(f'{PLATE_BASE_URL}/health', timeout=TIMEOUT))
    if health.get('상태') != 'ready' or health.get('엔진') != 'onnx':
        raise SystemExit('번호판 ONNX 모델이 준비되지 않았어요.')

    frames = sample_frames()
    image = show('image (1번 차 30프레임)', requests.post(
        f'{PLATE_BASE_URL}/image',
        files={'file': ('car.jpg', frames[30], 'image/jpeg')},
        timeout=TIMEOUT,
    ))

    files = [('files', (f'f{index}.jpg', frame, 'image/jpeg')) for index, frame in frames.items()]
    voted = show('frames (1번 차 6장)', requests.post(
        f'{PLATE_BASE_URL}/frames', files=files, timeout=TIMEOUT,
    ))

    with ENTRY_VIDEO.open('rb') as stream:
        video = show('video', requests.post(
            f'{PLATE_BASE_URL}/video',
            files={'file': (ENTRY_VIDEO.name, stream, 'video/mp4')},
            timeout=TIMEOUT,
        ))

    plates = [car['번호판'] for car in video['차량목록']]
    if [image.get('번호판'), voted.get('번호판')] != [EXPECTED[0]] * 2 or plates != EXPECTED:
        raise SystemExit(f'샘플 인식 결과가 정답과 달라요. 영상 정답: {EXPECTED}')


if __name__ == '__main__':
    try:
        main()
    except InvalidVideoError as error:
        raise SystemExit(str(error)) from None
    except requests.RequestException as error:
        raise SystemExit(f'{PLATE_BASE_URL}에 요청하지 못했어요. {error}') from None
