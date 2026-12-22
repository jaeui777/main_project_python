# ~~ 로컬 ONNX 입출구 영상 인식을 검사하며, 이동한 영상·인식기 경로를 연결합니다.
"""로컬 ONNX 모델로 입구와 출구 영상의 인식 결과를 확인한다.

실행: python -m tools.plate.check_videos
"""

import sys
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Service.plate_paths import ENTRY_VIDEO, EXIT_VIDEO  # noqa: E402
from Service.plate_recognizer import create_model  # noqa: E402
from Service.plate_video_io import InvalidVideoError  # noqa: E402

TESTS = {
    ENTRY_VIDEO: ['12가3456', '34바5678', '78나9012'],
    EXIT_VIDEO: ['78나9012', '34바5678', '12가3456'],
}


def main():
    model = create_model()
    print('엔진:', model.engine, '/ 장치:', model.device)
    passed = True
    for path, answer in TESTS.items():
        started = time.monotonic()
        result = model.recognize_video(str(path))   # 서버와 같은 기본 간격(DEFAULT_STEP)
        cars = result['차량목록']
        matches = [car['번호판'] for car in cars] == answer
        passed &= matches

        print(f'\n=== {path.name}  ({time.monotonic() - started:.1f}초) ===')
        for car in cars:
            print(
                f"{car['순서']}번 차: {car['번호판']}  상태={car['상태']}  "
                f"표수={car['표수']}/{car['읽은장수']}  {car['처음초']}~{car['마지막초']}초"
            )
        print('  정답:', answer)
        print('  결과:', '성공' if matches else '다름')

    if not passed:
        raise SystemExit('샘플 영상의 번호판 순서가 정답과 달라요.')


if __name__ == '__main__':
    try:
        main()
    except (FileNotFoundError, InvalidVideoError) as error:
        raise SystemExit(str(error)) from None
