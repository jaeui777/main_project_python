# 시연 영상 목록: 어떤 영상으로 시연할지 한 곳에서 관리
#   detect_cars.py, read_car_plates.py, ocr_video.py 가 여기 설정을 같이 씀
#   기본은 입구 영상(entry). 다른 영상은 run.py가 알아서 바꿔서 실행
#   (직접 바꿀 때 PowerShell: $env:DEMO='exit'  → 끝나면 Remove-Item Env:DEMO)
import os

HERE = os.path.dirname(os.path.abspath(__file__))

DEMOS = {
    # 입구 단속카메라 (AGH 주차장 영상 + 한국 번호판 합성, 차 3대)
    'entry': dict(video='lpr_entry.mp4', labels='lpr_entry_labels.csv', work_w=960,
                  answers=['12가3456', '34바5678', '78나9012']),
    # 출구 단속카메라 (같은 차들이 반대 순서로 나감)
    'exit': dict(video='lpr_exit.mp4', labels='lpr_exit_labels.csv', work_w=960,
                 answers=['78나9012', '34바5678', '12가3456']),
    # 예전 시연 영상 (비엔나 도로 영상, 차 2대)
    'vienna': dict(video='korean_plate_demo.mp4', labels='video_plate_labels.csv', work_w=1920,
                   answers=['12가3456', '34바5678']),
}

NAME = os.environ.get('DEMO', 'entry').lower()
if NAME not in DEMOS:
    raise SystemExit(f'모르는 시연 영상이에요: {NAME} ({" / ".join(DEMOS)} 중 하나)')
DEMO = DEMOS[NAME]
VIDEO_IN = os.path.join(HERE, 'video', DEMO['video'])
LABELS = os.path.join(HERE, 'video', DEMO['labels'])        # 정답 박스 (채점용)
WORK_W = DEMO['work_w']                                     # 이 폭으로 맞춰서 처리 (정답 박스와 같은 크기)
ANSWERS = {f'car{i + 1}': a for i, a in enumerate(DEMO['answers'])}   # 들어온 순서대로 정답
MAX_CARS = len(ANSWERS)
