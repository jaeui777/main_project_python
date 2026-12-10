# 영상 시연 마지막 단계: 차별 번호판 사진들을 전이학습한 OCR로 읽고, 차마다 여러 프레임 투표로 번호 확정
# 먼저 detect_cars.py를 실행해서 차별 번호판 사진(crops/car1, car2 ...)을 만들어야 함
# 실행: python 구현승/demo/read_car_plates.py   (영상·정답은 demo_videos.py 설정을 따름)
import os
import sys
import re
from collections import Counter

import cv2
import easyocr
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 구현승 폴더 (common·demo·api 를 불러오기 위해)
from common.demo_videos import ANSWERS, NAME

from common.data_paths import BASE   # 데이터 폴더 위치는 common/data_paths.py 에서 관리
CROP_ROOT = os.path.join(BASE, 'results', '현승', 'video_cars', NAME, 'crops')
OCR_WEIGHTS = os.path.join(BASE, 'results', '현승', 'ocr_finetune', 'best_ocr.pth')
LABEL_DIR = os.path.join(BASE, '01_ocr_plate_aihub')
SAVE_CSV = os.path.join(BASE, 'results', '현승', 'video_cars', NAME, 'ocr_votes.csv')

IMG_H, IMG_W = 64, 256       # ocr_finetune.py와 똑같은 전처리
NEW = re.compile(r'^\d{2,3}[가-힣]\d{4}$')
OLD = re.compile(r'^[가-힣]{2}\d{1,2}[가-힣]\d{4}$')


def read_gray(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def to_tensor(img):
    img = cv2.resize(img, (max(1, int(img.shape[1] * IMG_H / img.shape[0])), IMG_H))
    if img.shape[1] > IMG_W:
        img = cv2.resize(img, (IMG_W, IMG_H))
    pad = np.repeat(img[:, -1:], IMG_W - img.shape[1], axis=1)
    img = np.hstack([img, pad]).astype(np.float32) / 255.0
    return torch.from_numpy((img - 0.5) / 0.5).unsqueeze(0)


if __name__ == '__main__':
    # 1. EasyOCR 한국어 모델에 전이학습한 가중치 넣기
    reader = easyocr.Reader(['ko', 'en'], gpu=torch.cuda.is_available())
    model, converter, device = reader.recognizer, reader.converter, reader.device
    net = model.module if hasattr(model, 'module') else model
    net.load_state_dict(torch.load(OCR_WEIGHTS, map_location=device))
    model.eval()
    chars = converter.character

    # 2. 번호판에 나오는 글자만 허용 (학습 때와 같은 규칙)
    labels = pd.concat([pd.read_csv(os.path.join(LABEL_DIR, 'ocr_train_labels.csv'))['value'],
                        pd.read_csv(os.path.join(LABEL_DIR, 'ocr_valid_labels.csv'))['value']])
    allowed = {converter.dict[c] for c in set(''.join(labels)) if c in converter.dict}
    ignore = [i for i in range(1, len(chars)) if i not in allowed]

    # 3. 차마다, 프레임마다 읽기
    rows = []
    print('시연 영상:', NAME, '/ 정답:', ' → '.join(ANSWERS.values()), flush=True)
    cars = sorted(d for d in os.listdir(CROP_ROOT) if d.startswith('car'))
    with torch.no_grad():
        for car in cars:
            for name in sorted(n for n in os.listdir(os.path.join(CROP_ROOT, car)) if n.endswith('.jpg')):
                x = to_tensor(read_gray(os.path.join(CROP_ROOT, car, name))).unsqueeze(0).to(device)
                dummy = torch.zeros(1, 1, dtype=torch.long, device=device)
                preds = model(x, dummy)
                preds[:, :, ignore] = -1e9
                prob = preds.softmax(2).max(2).values[0]
                seq = preds.argmax(2)[0].cpu().numpy()
                text, prev = '', -1
                for idx in seq:
                    if idx != prev and idx != 0:
                        text += chars[idx]
                    prev = idx
                valid = bool(NEW.match(text) or OLD.match(text))
                rows.append([car, name, text, valid, round(float(prob.mean()), 3)])

    df = pd.DataFrame(rows, columns=['car', 'crop', 'pred', 'valid_format', 'conf'])
    df.to_csv(SAVE_CSV, index=False, encoding='utf-8-sig')

    # 4. 차마다 형식에 맞는 결과끼리 투표 → 최종 번호
    for car, g in df.groupby('car'):
        answer = ANSWERS.get(car, '')
        votes = Counter(g[g['valid_format']]['pred'])
        print(f'\n[{car}] 읽은 프레임 {len(g)}장, 형식에 맞는 결과 {int(g["valid_format"].sum())}장, '
              f'한 장씩 정답률 {(g["pred"] == answer).mean():.3f}')
        print('  투표 상위 3개:', votes.most_common(3))
        if votes:
            final, count = votes.most_common(1)[0]
            status = 'OK' if count >= max(3, len(g) * 0.3) else 'NEEDS_CHECK'
            mark = '맞음' if final == answer else '틀림'
            print(f'  최종 번호: {final} ({count}표, 상태 {status}) / 정답 {answer} → {mark}')
        else:
            print('  최종 번호: 없음 → NEEDS_CHECK')
    print('\n프레임별 결과:', SAVE_CSV)
