# OCR 결과를 영상에 보여주기: YOLO가 찾은 번호판 박스 + OCR이 읽은 번호 + 실시간 투표 결과
# 먼저 detect_cars.py → read_car_plates.py 를 실행해야 함 (그 결과 CSV를 사용)
# 실행: python 구현승/demo/ocr_video.py
import os
import sys
import re
import shutil
from collections import Counter

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 구현승 폴더 (common·demo·api 를 불러오기 위해)
from common.data_paths import BASE, VIDEO_DIR   # 데이터 폴더 위치는 common/data_paths.py 에서 관리
from common.demo_videos import NAME, VIDEO_IN, WORK_W
from common.video_io import VideoOut, open_video

RESULT = os.path.join(BASE, 'results', '현승', 'video_cars', NAME)
BOXES = os.path.join(RESULT, 'cars_boxes.csv')
VOTES = os.path.join(RESULT, 'ocr_votes.csv')
VIDEO_OUT = os.path.join(VIDEO_DIR, f'cars_ocr_result_{NAME}.mp4')
FONT = r'C:\Windows\Fonts\malgunbd.ttf'      # 한글 글씨용 (맑은 고딕 굵게)
if not os.path.exists(FONT):
    FONT = r'C:\Windows\Fonts\malgun.ttf'
K = max(0.6, WORK_W / 1920)   # 글씨·상자 크기 비율 (작은 영상이면 작게)
TOP = 50                      # 투표 패널 위치 (왼쪽 위 카메라 이름과 안 겹치게)
COLORS = {1: (255, 60, 60), 2: (60, 120, 255), 3: (60, 200, 60)}   # RGB


def pretty(num):
    """12가3456 → 12가 3456 (보기 좋게 한 칸 띄우기, 저장은 붙여서)"""
    m = re.match(r'^(.*[가-힣])(\d{4})$', num)
    return f'{m.group(1)} {m.group(2)}' if m else num


if __name__ == '__main__':
    boxes = pd.read_csv(BOXES)
    votes = pd.read_csv(VOTES)
    votes['car'] = votes['car'].str.replace('car', '').astype(int)
    votes['frame'] = votes['crop'].str.extract(r'(\d+)').astype(int)
    df = boxes.merge(votes[['car', 'frame', 'pred', 'valid_format']], on=['car', 'frame'], how='left')
    by_frame = {f: g for f, g in df.groupby('frame')}
    n_frames = df.groupby('car')['frame'].count().to_dict()   # 차별 전체 탐지 프레임 수

    font_big = ImageFont.truetype(FONT, int(40 * K))
    font_mid = ImageFont.truetype(FONT, int(30 * K))
    cap = open_video(VIDEO_IN)
    if not cap.isOpened():
        raise SystemExit(f'영상을 못 열었어요: {VIDEO_IN}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = None
    tally = {}            # 차별 지금까지의 투표 (형식에 맞는 것만)
    seen = Counter()      # 차별 지금까지 읽은 프레임 수
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (WORK_W, int(frame.shape[0] * WORK_W / frame.shape[1])))
        if writer is None:
            writer = VideoOut(VIDEO_OUT, fps, (frame.shape[1], frame.shape[0]))
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)

        # 1) 이번 프레임: YOLO 박스 + OCR이 이 프레임에서 읽은 글자
        for _, r in by_frame.get(idx, pd.DataFrame()).iterrows():
            car = int(r['car'])
            color = COLORS.get(car, (255, 200, 0))
            d.rectangle([r['x1'], r['y1'], r['x2'], r['y2']], outline=color, width=max(2, int(4 * K)))
            text = str(r['pred']) if isinstance(r['pred'], str) else '?'
            mark = '' if r['valid_format'] == True else ' (형식X)'
            label = f'{car}번 차  {text}{mark}'
            tw = d.textlength(label, font=font_mid)
            y = max(0, r['y1'] - int(45 * K))
            d.rectangle([r['x1'], y, r['x1'] + tw + 16, y + int(42 * K)], fill=color)
            d.text((r['x1'] + 8, y + int(3 * K)), label, font=font_mid, fill=(255, 255, 255))
            seen[car] += 1
            tally.setdefault(car, Counter())
            if r['valid_format'] == True:
                tally[car][r['pred']] += 1

        # 2) 왼쪽 위 패널: 차별 투표 현황 → 확정 번호
        lines = []
        for car in sorted(tally):
            if not tally[car]:
                continue
            best, cnt = tally[car].most_common(1)[0]
            need = max(3, int(n_frames[car] * 0.3 + 0.999))
            status = '확정' if cnt >= need else f'투표 중 {cnt}/{need}'
            lines.append((car, f'{car}번 차  {pretty(best)}   [{status}]'))
        if lines:
            h = int((20 + 52 * len(lines)) * K)
            overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
            ImageDraw.Draw(overlay).rectangle([20, TOP, 20 + int(740 * K), TOP + h], fill=(0, 0, 0, 160))
            img = Image.alpha_composite(img.convert('RGBA'), overlay).convert('RGB')
            d = ImageDraw.Draw(img)
            for i, (car, t) in enumerate(lines):
                d.text((40, TOP + int((12 + 52 * i) * K)), t, font=font_big, fill=COLORS.get(car, (255, 200, 0)))

        writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        idx += 1
        if idx % 50 == 0:
            print(f'  {idx}프레임 처리', flush=True)

    cap.release()
    writer.release()
    shutil.copy(VIDEO_OUT, os.path.join(RESULT, f'cars_ocr_result_{NAME}.mp4'))
    print('\n최종 결과')
    for car in sorted(tally):
        best, cnt = tally[car].most_common(1)[0]
        print(f'  {car}번 차: {best} ({cnt}표 / 읽은 프레임 {seen[car]}장)')
    print('OCR 결과 영상:', VIDEO_OUT)
