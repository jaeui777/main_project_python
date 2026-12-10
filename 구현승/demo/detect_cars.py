# 영상에서 차가 들어오는 순서대로 번호판 탐지: 첫 번째 차 → 나가면 바로 다음 차
# - 가장 가까운 차(가장 큰 번호판)를 고정하고, 그 차가 화면에서 나갈 때까지 그 번호판만 추적
# - 차가 나가면 다음으로 잡히는 차를 새로 고정 (다른 차 번호판은 그동안 무시)
# - 결과: 박스를 그린 영상, 차별 좌표 CSV, 차별 잘라낸 번호판 사진(crops/car1, car2 ...)
# 실행: python 구현승/demo/detect_cars.py   → 다음에 python 구현승/demo/read_car_plates.py
#
# 영상은 구현승/video/에 있음 (한글 경로는 video_io.py가 알아서 처리)
# 어떤 영상을 쓸지는 demo_videos.py에서 정함 (기본: 입구 영상 lpr_entry.mp4)
import os
import sys
import shutil

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 구현승 폴더 (common·demo·api 를 불러오기 위해)
from common.data_paths import BASE, VIDEO_DIR   # 데이터 폴더 위치는 common/data_paths.py 에서 관리
from common.demo_videos import ANSWERS, LABELS, MAX_CARS, NAME, VIDEO_IN, WORK_W
from common.video_io import VideoOut, open_video

# 있는 것 중 위에서부터 사용: YOLO26(최신) 영상 학습 > YOLO26 > YOLOv8 영상 학습 > YOLOv8
WEIGHT_CHOICES = ['plate_video_ft26', 'plate_yolo26', 'plate_video_ft', 'plate_baseline']
WEIGHTS = next((p for p in (os.path.join(BASE, 'results', '현승', n, 'weights', 'best.pt') for n in WEIGHT_CHOICES)
                if os.path.exists(p)), None)
if WEIGHTS is None:
    raise SystemExit('학습된 번호판 YOLO가 없어요. 먼저 python 구현승/plate_detect_train.py 를 실행하세요.')
VIDEO_OUT = os.path.join(VIDEO_DIR, f'cars_result_{NAME}.mp4')
SAVE_DIR = os.path.join(BASE, 'results', '현승', 'video_cars', NAME)

TILE = 640             # 조각 크기 (번호판이 크게 보이게 확대해서 찾기)
CONF = 0.4             # 이 점수 이상만 번호판으로 인정
START_FRAMES = 3       # 연속으로 이만큼 잡혀야 그 차로 고정 (우연한 오탐지 방지)
LOST_FRAMES = 15       # 고정한 번호판이 이만큼 연속으로 안 보이면 차가 나간 것으로 판단
COLORS = [(0, 0, 255), (255, 0, 0), (0, 200, 0), (0, 200, 255)]


def write_image(path, img):
    cv2.imencode('.jpg', img)[1].tofile(path)   # 한글 경로 저장용


def detect(model, frame):
    """프레임 전체 + 겹치는 조각들에서 번호판 찾기 → 원래 좌표로 합치기"""
    h, w = frame.shape[:2]
    crops, offsets = [frame], [(0, 0)]
    for y in sorted(set(list(range(0, h - TILE, TILE // 2)) + [h - TILE])):
        for x in sorted(set(list(range(0, w - TILE, TILE // 2)) + [w - TILE])):
            crops.append(frame[y:y + TILE, x:x + TILE])
            offsets.append((x, y))
    boxes, scores = [], []
    for result, (ox, oy) in zip(model(crops, imgsz=640, conf=CONF, verbose=False), offsets):
        for (x1, y1, x2, y2), s in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
            if (x2 - x1) / max(1, y2 - y1) < 1.5:    # 번호판은 가로로 긴 모양
                continue
            boxes.append([x1 + ox, y1 + oy, x2 + ox, y2 + oy])
            scores.append(s)
    if not boxes:
        return []
    b, s = torch.tensor(boxes), torch.tensor(scores)
    keep = torchvision.ops.nms(b, s, 0.3)
    return [(b[i].tolist(), float(s[i])) for i in keep]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-6)


def follow(prev, dets):
    """이전 위치와 가장 많이 겹치거나 가장 가까운 번호판 고르기 (같은 차인지 판단)"""
    best, best_score = None, 0
    pw = prev[2] - prev[0]
    pcx, pcy = (prev[0] + prev[2]) / 2, (prev[1] + prev[3]) / 2
    for box, s in dets:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        dist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
        score = iou(prev, box) + max(0, 1 - dist / (pw * 1.5))   # 겹침 + 가까움
        if score > best_score:
            best, best_score = (box, s), score
    return best if best_score > 0.2 else None


if __name__ == '__main__':
    crop_root = os.path.join(SAVE_DIR, 'crops')
    shutil.rmtree(crop_root, ignore_errors=True)        # 이전 실행 결과와 섞이지 않게
    print('시연 영상:', VIDEO_IN, f'(차 {MAX_CARS}대)', flush=True)
    print('사용 가중치:', WEIGHTS, flush=True)
    model = YOLO(WEIGHTS)
    cap = open_video(VIDEO_IN)
    if not cap.isOpened():
        raise SystemExit(f'영상을 못 열었어요: {VIDEO_IN} (영어 경로인지 확인)')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer, rows = None, []
    car_no = 1
    target, streak, lost, state = None, 0, 0, '찾는 중'
    last_box = None                                     # 직전 차가 마지막으로 보인 위치
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (WORK_W, int(frame.shape[0] * WORK_W / frame.shape[1])))
        if writer is None:
            writer = VideoOut(VIDEO_OUT, fps, (frame.shape[1], frame.shape[0]))

        hit = None
        if state != '끝':
            dets = detect(model, frame)
            if state == '찾는 중':
                # 직전 차가 마지막으로 있던 자리의 번호판은 후보에서 빼기 (같은 차를 다시 잡지 않게)
                if last_box is not None:
                    dets = [d for d in dets if iou(d[0], last_box) < 0.1]
                if dets:
                    cand = max(dets, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))
                    if target is not None and follow(target, [cand]):
                        streak += 1
                    else:
                        streak = 1
                    target = cand[0]
                    if streak >= START_FRAMES:
                        state, hit, lost = '추적 중', cand, 0
                        print(f'[{idx}프레임] {car_no}번째 차 번호판 고정', flush=True)
                else:
                    streak, target = 0, None
            else:
                hit = follow(target, dets)
                if hit:
                    target, lost = hit[0], 0
                else:
                    lost += 1
                    if lost >= LOST_FRAMES:
                        print(f'[{idx}프레임] {car_no}번째 차가 화면에서 나감', flush=True)
                        last_box = target
                        car_no += 1
                        target, streak, lost = None, 0, 0
                        state = '찾는 중' if car_no <= MAX_CARS else '끝'
                        if state == '찾는 중':
                            print(f'  → {car_no}번째 차 찾는 중', flush=True)

        if hit:
            x1, y1, x2, y2 = map(int, hit[0])
            color = COLORS[(car_no - 1) % len(COLORS)]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(frame, f'car {car_no}  {hit[1]:.2f}', (x1, max(30, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            # 나중에 OCR에 넣을 번호판 (위아래좌우 10% 여유)
            mx, my = int((x2 - x1) * 0.1), int((y2 - y1) * 0.1)
            crop = frame[max(0, y1 - my):y2 + my, max(0, x1 - mx):x2 + mx]
            car_dir = os.path.join(crop_root, f'car{car_no}')
            os.makedirs(car_dir, exist_ok=True)
            write_image(os.path.join(car_dir, f'frame_{idx:04d}.jpg'), crop)
            rows.append([car_no, idx, round(idx / fps, 2), x1, y1, x2, y2, round(hit[1], 3)])
        writer.write(frame)

        idx += 1
        if idx % 25 == 0:
            print(f'  {idx}/{total}프레임 처리 ({car_no}번째 차 {state})', flush=True)

    cap.release()
    writer.release()

    df = pd.DataFrame(rows, columns=['car', 'frame', 'sec', 'x1', 'y1', 'x2', 'y2', 'conf'])
    os.makedirs(SAVE_DIR, exist_ok=True)
    df.to_csv(os.path.join(SAVE_DIR, 'cars_boxes.csv'), index=False, encoding='utf-8-sig')
    shutil.copy(VIDEO_OUT, os.path.join(SAVE_DIR, f'cars_result_{NAME}.mp4'))
    print(f'\n전체 {idx}프레임')
    for car, g in df.groupby('car'):
        print(f'  {car}번째 차: {len(g)}프레임 탐지, {g["sec"].min()}초 ~ {g["sec"].max()}초, '
              f'평균 신뢰도 {g["conf"].mean():.2f}')

    # 정답 박스와 비교해서 채점 (번호판이 60% 이상 보이는 프레임 기준)
    if os.path.exists(LABELS):
        gt_all = pd.read_csv(LABELS)                   # 반쯤 가려진 것까지 전부 (엉뚱한 곳 판단용)
        gt = gt_all[gt_all['visible'] >= 0.6]
        print('\n[채점] 정답 박스와 겹침(IoU) 0.5 이상이면 맞게 찾은 것')
        for car_no_, name in enumerate(ANSWERS, start=1):
            g = gt[gt['car'] == name]
            g_all = gt_all[gt_all['car'] == name]
            mine = df[df['car'] == car_no_].set_index('frame')
            hitn = 0
            for _, r in g.iterrows():
                if r['frame'] in mine.index:
                    m = mine.loc[r['frame']]
                    if iou([m.x1, m.y1, m.x2, m.y2], [r.x1, r.y1, r.x2, r.y2]) >= 0.5:
                        hitn += 1
            wrong = sum(1 for f, m in mine.iterrows()
                        if not any(iou([m.x1, m.y1, m.x2, m.y2], [r.x1, r.y1, r.x2, r.y2]) >= 0.5
                                   for _, r in g_all[g_all['frame'] == f].iterrows()))
            print(f'  {car_no_}번째 차: 정답 {len(g)}프레임 중 {hitn}프레임 찾음 ({hitn / max(1, len(g)):.1%}), '
                  f'엉뚱한 곳 {wrong}프레임')
    print('결과 영상:', VIDEO_OUT)
    print('좌표·번호판 사진:', SAVE_DIR)
