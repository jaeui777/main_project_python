# 데이터 폴더 위치를 한 곳에서만 관리 (팀원 모두 같은 경로: C:\chagokdata)
#
# BASE       : 시연·API에 필요한 모델과 글자 목록 → C:\chagokdata
#              (현승에게 받은 chagokdata 묶음을 C:\chagokdata 에 그대로 풀기)
# TRAIN_BASE : 다시 학습할 때 쓰는 원본 데이터 (AI Hub 사진, YOLO 학습 데이터)
#              C:\chagokdata 에 학습 데이터(05_detect_plate_merged)까지 있으면 거기, 없으면 바탕화면\차곡 데이터
#
# 다른 위치를 쓰려면 PowerShell에서:  $env:CHAGOK_DATA="D:\chagokdata"
# 어느 폴더를 쓰는지 확인:            python 구현승/common/data_paths.py
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 구현승 폴더
VIDEO_DIR = os.path.join(ROOT, 'video')                               # 시연 영상 (깃에 같이 올라감)

DEFAULT_DIR = r'C:\chagokdata'

BASE = os.environ.get('CHAGOK_DATA') or DEFAULT_DIR
if not os.path.isdir(BASE):
    raise SystemExit(f'데이터 폴더가 없어요: {BASE}\n'
                     'C:\\chagokdata 폴더를 만들고 현승에게 받은 데이터를 넣으세요.')

_desktop_original = os.path.join(os.path.expanduser('~'), 'Desktop', '차곡 데이터')
if os.environ.get('CHAGOK_TRAIN_DATA'):
    TRAIN_BASE = os.environ['CHAGOK_TRAIN_DATA']
elif os.path.isdir(os.path.join(BASE, '05_detect_plate_merged')):
    TRAIN_BASE = BASE
elif os.path.isdir(_desktop_original):
    TRAIN_BASE = _desktop_original
else:
    TRAIN_BASE = BASE

if __name__ == '__main__':
    print('시연·API 데이터 (BASE)        :', BASE)
    print('학습용 원본 데이터 (TRAIN_BASE):', TRAIN_BASE)
