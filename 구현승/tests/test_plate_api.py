# 번호판 API 테스트: 서버를 켠 상태에서 다른 터미널로 실행
#   터미널 1: python 구현승/api/plate_api.py
#   터미널 2: python 구현승/tests/test_plate_api.py
import json
import os
import sys

import cv2
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 구현승 폴더 (common·demo·api 를 불러오기 위해)
from common.video_io import open_video  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 구현승 폴더
URL = 'http://127.0.0.1:8001/plate'
VIDEO = os.path.join(ROOT, 'video', 'lpr_entry.mp4')   # 입구 단속카메라 영상 (차 3대)


def show(title, r):
    print(f'\n[{title}] HTTP {r.status_code}')
    print(json.dumps(r.json(), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    show('health', requests.get(f'{URL}/health'))

    # 영상에서 1번 차 프레임 몇 장 꺼내기
    cap = open_video(VIDEO)
    frames = {}
    for i in range(50):
        ok, f = cap.read()
        if i in (10, 20, 25, 30, 35, 40):
            frames[i] = cv2.imencode('.jpg', f)[1].tobytes()
    cap.release()

    # 1) 사진 한 장 (정답 12가3456)
    show('image (1번 차 30프레임)', requests.post(f'{URL}/image', files={'file': ('car.jpg', frames[30], 'image/jpeg')}))

    # 2) 여러 장 투표 (정답 12가3456)
    files = [('files', (f'f{i}.jpg', b, 'image/jpeg')) for i, b in frames.items()]
    show('frames (1번 차 6장)', requests.post(f'{URL}/frames', files=files))

    # 3) 영상 전체 (정답 12가3456 → 34바5678 → 78나9012)
    with open(VIDEO, 'rb') as f:
        show('video', requests.post(f'{URL}/video', files={'file': ('demo.mp4', f, 'video/mp4')}))
