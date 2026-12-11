# 입구/출구 단속카메라 영상(lpr_entry, lpr_exit)으로 번호판 인식이 잘 되는지 확인
# 실행: python 구현승/tests/test_lpr_videos.py
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 구현승 폴더 (common·api 를 불러오기 위해)
from api.plate_api import create_model  # noqa: E402  (서버와 같은 ONNX 모델)
from common.data_paths import VIDEO_DIR  # noqa: E402

TESTS = {
    'lpr_entry.mp4': ['12가3456', '34바5678', '78나9012'],
    'lpr_exit.mp4':  ['78나9012', '34바5678', '12가3456'],
}

model = create_model()
print('엔진:', model.engine, '/ 장치:', model.device)
for name, answer in TESTS.items():
    t = time.time()
    res = model.recognize_video(os.path.join(VIDEO_DIR, name))
    got = [c['번호판'] for c in res['차량목록']]
    print(f'\n=== {name}  ({time.time() - t:.1f}초) ===')
    for c in res['차량목록']:
        print(f"  {c['순서']}번 차: {c['번호판']}  상태={c['상태']}  표수={c['표수']}/{c['읽은장수']}  {c['처음초']}~{c['마지막초']}초")
    print('  정답:', answer)
    print('  결과:', '성공' if got == answer else '다름')
