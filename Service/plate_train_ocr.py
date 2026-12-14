# ~~ 한국 번호판으로 OCR 모델을 추가 학습하며, 이동한 실행·데이터 경로를 연결합니다.
# OCR 전이학습 2단계: EasyOCR 한국어 인식 모델(korean_g2)을 번호판 사진으로 추가 학습
# 먼저 Service.plate_build_ocr_training_labels를 실행해서 ocr_train_labels.csv를 만들어야 함
# 실행: python -m Service.plate_train_ocr
import os
import sys
import time
from pathlib import Path, PureWindowsPath

import cv2
import easyocr
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, Dataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Service.plate_paths import TRAIN_BASE, require_dir, require_file  # noqa: E402

OCR_ROOT = Path(TRAIN_BASE) / '01_ocr_plate_aihub'
VALID_DIR = os.path.join(OCR_ROOT, 'OCR불일치수정_261025', '01.데이터', '2.Validation',
                         '원천데이터', '자동차번호판OCR데이터', '자동차번호판OCR데이터')
SAVE_DIR = os.path.join(TRAIN_BASE, 'results', '현승', 'ocr_finetune')
TRAIN_LABELS = OCR_ROOT / 'ocr_train_labels.csv'
VALID_LABELS = OCR_ROOT / 'ocr_valid_labels.csv'

EPOCHS = 5
BATCH = 64
LR = 3e-5   # 사전학습 모델이 망가지지 않게 작게 (1e-4는 loss가 다시 오름)
IMG_H, IMG_W = 64, 256   # EasyOCR 인식 모델 입력 높이 64 (번호판 사진 비율 1.5~3.5 -> 폭 100~220)


def read_gray(path):
    # Windows 한글 경로도 읽을 수 있게 numpy로 읽기
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def resize_h(img, h=IMG_H):
    return cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h))


def to_tensor(img):
    # 사진을 자르지 않고 높이 64로 맞추기 (AI Hub 사진은 번호판 주변 여백이 넓어서 비율로 두 줄 판단 불가)
    img = resize_h(img)
    if img.shape[1] > IMG_W:
        img = cv2.resize(img, (IMG_W, IMG_H))
    pad = np.repeat(img[:, -1:], IMG_W - img.shape[1], axis=1)   # 오른쪽은 마지막 열로 채우기
    img = np.hstack([img, pad]).astype(np.float32) / 255.0
    return torch.from_numpy((img - 0.5) / 0.5).unsqueeze(0)    # (1, 64, 512)


def training_image_path(value):
    """이전 절대 경로 라벨도 새 OCR 폴더에서 해당 사진을 찾는다."""
    path = Path(value)
    portable = PureWindowsPath(value)
    for index, part in enumerate(portable.parts):
        if part.casefold() == OCR_ROOT.name.casefold():
            relocated = OCR_ROOT.joinpath(*portable.parts[index + 1:])
            if relocated.is_file() or not path.is_file():
                return str(relocated)
            return str(path)
    if path.is_absolute() or portable.is_absolute():
        return str(path)
    return str(OCR_ROOT.joinpath(*portable.parts))


class PlateDataset(Dataset):
    def __init__(self, paths, labels):
        self.paths, self.labels = list(paths), list(labels)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return to_tensor(read_gray(self.paths[i])), self.labels[i]


def predict(model, loader, chars, ignore, device):
    # 학습한 방식 그대로 번호판 전체를 한 번에 읽기
    model.eval()
    results = []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            dummy = torch.zeros(images.size(0), 1, dtype=torch.long, device=device)
            preds = model(images, dummy)
            preds[:, :, ignore] = -1e9   # 번호판에 없는 글자는 아예 못 고르게 막기
            for seq in preds.argmax(2).cpu().numpy():
                text, prev = '', -1
                for idx in seq:
                    if idx != prev and idx != 0:   # 0 = 빈칸(blank)
                        text += chars[idx]
                    prev = idx
                results.append(text)
    model.train()
    return results


def score(df, preds, title):
    df = df.copy()
    df['pred'] = preds
    df['correct'] = df['pred'] == df['value']
    print(f'[{title}] 전체 정확도: {df["correct"].mean():.3f} |',
          ' '.join(f'{k} {v:.3f}' for k, v in df.groupby('plate_type')['correct'].mean().items()))
    print('   예시 (정답 → 예측):', ', '.join(f'{v}→{p}' for v, p in zip(df['value'][:5], df['pred'][:5])))
    return df


if __name__ == '__main__':
    require_file(TRAIN_LABELS, 'OCR 학습 라벨 CSV')
    require_file(VALID_LABELS, 'OCR 검증 라벨 CSV')
    require_dir(VALID_DIR, 'OCR 검증 사진')
    os.makedirs(SAVE_DIR, exist_ok=True)
    print('GPU 사용 가능:', torch.cuda.is_available())

    # 1. 사전학습된 EasyOCR 한국어 모델 불러오기 (전이학습 출발점)
    reader = easyocr.Reader(['ko', 'en'], gpu=torch.cuda.is_available())
    model, converter, device = reader.recognizer, reader.converter, reader.device
    chars = converter.character   # 0번은 blank

    # 2. 데이터 준비
    train = pd.read_csv(TRAIN_LABELS)
    valid = pd.read_csv(VALID_LABELS)
    train['path'] = train['path'].map(training_image_path)
    valid['path'] = valid['image'].apply(lambda n: os.path.join(VALID_DIR, n))

    # 모델 글자 사전에 없는 글자가 들어간 정답은 제외
    ok = train['value'].apply(lambda v: all(c in converter.dict for c in str(v)))
    print(f'학습 데이터: {ok.sum()}개 (글자 사전에 없는 {(~ok).sum()}개 제외)')
    train = train[ok]

    plate_chars = set(''.join(train['value']) + ''.join(valid['value']))
    allowed = {converter.dict[c] for c in plate_chars if c in converter.dict}
    ignore = [i for i in range(1, len(chars)) if i not in allowed]

    valid_1000 = valid.sample(1000, random_state=42).reset_index(drop=True)
    train_loader = DataLoader(PlateDataset(train['path'], train['value']), batch_size=BATCH,
                              shuffle=True, num_workers=0)
    valid_loader = DataLoader(PlateDataset(valid_1000['path'], valid_1000['value']),
                              batch_size=BATCH, num_workers=0)

    # 3. 학습 전 점수 (같은 방식으로 읽었을 때)
    score(valid_1000, predict(model, valid_loader, chars, ignore, device), '학습 전')

    # 4. 전이학습
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    best_acc = -1
    model.train()
    for epoch in range(1, EPOCHS + 1):
        start, total, recent = time.time(), 0, 0
        for step, (images, labels) in enumerate(train_loader, 1):
            images = images.to(device)
            dummy = torch.zeros(images.size(0), 1, dtype=torch.long, device=device)
            preds = model(images, dummy).log_softmax(2)
            targets, target_len = converter.encode(list(labels))
            targets, target_len = targets.long().to(device), target_len.long()
            input_len = torch.full((images.size(0),), preds.size(1), dtype=torch.long)
            loss = ctc(preds.permute(1, 0, 2), targets, input_len, target_len)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += loss.item()
            recent += loss.item()
            if step % 200 == 0:
                print(f'  epoch {epoch} step {step}/{len(train_loader)} '
                      f'최근 200스텝 loss {recent / 200:.4f} (에폭 평균 {total / step:.4f})', flush=True)
                recent = 0
        scheduler.step()

        result = score(valid_1000, predict(model, valid_loader, chars, ignore, device),
                       f'epoch {epoch} ({time.time() - start:.0f}초)')
        acc = result['correct'].mean()
        if acc > best_acc:
            best_acc = acc
            net = model.module if hasattr(model, 'module') else model
            torch.save(net.state_dict(), os.path.join(SAVE_DIR, 'best_ocr.pth'))
            result.to_csv(os.path.join(SAVE_DIR, 'valid_1000_result.csv'), index=False, encoding='utf-8-sig')
            print('  최고 점수 갱신 → best_ocr.pth 저장')

    # 5. 최고 모델로 Validation 전체 1만 장 채점
    net = model.module if hasattr(model, 'module') else model
    net.load_state_dict(torch.load(os.path.join(SAVE_DIR, 'best_ocr.pth'), map_location=device))
    all_loader = DataLoader(PlateDataset(valid['path'], valid['value']), batch_size=BATCH, num_workers=0)
    final = score(valid, predict(model, all_loader, chars, ignore, device), 'Validation 1만 장 최종')
    final.to_csv(os.path.join(SAVE_DIR, 'valid_all_result.csv'), index=False, encoding='utf-8-sig')
    print('완료:', SAVE_DIR)
