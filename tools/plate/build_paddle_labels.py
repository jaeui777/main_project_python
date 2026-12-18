# ~~ AI Hub OCR 정답표(csv)를 PaddleOCR 학습용 txt(사진경로<탭>정답)로 바꾼다.
"""PaddleOCR 읽기 모델 전이학습용 정답표를 만든다.

실행 (main_project_python 폴더에서, 아무 가상환경이나):
    python -B -m tools.plate.build_paddle_labels
    python -B -m tools.plate.build_paddle_labels --dict C:/Users/HS-KOO/PaddleOCR/<한국어 사전>.txt   # 사전에 없는 글자 확인
    python -B -m tools.plate.build_paddle_labels --pack   # Colab에 올릴 zip까지 만들기 (몇 분 걸림)
결과: 01_ocr_plate_aihub/paddle/train.txt, valid.txt (+ paddle_ocr_data.zip)
학습 설정의 data_dir에는 01_ocr_plate_aihub 폴더를 넣는다 (txt 안의 경로는 그 폴더 기준).
"""
import argparse
import sys
import zipfile
from pathlib import Path, PureWindowsPath

import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Service.plate_paths import TRAIN_BASE, require_dir, require_file  # noqa: E402

OCR_ROOT = Path(TRAIN_BASE) / '01_ocr_plate_aihub'
DATA = Path('OCR불일치수정_261025') / '01.데이터'
TRAIN_DIR = DATA / '1.Training' / '원천데이터' / '자동차번호판OCR데이터' / '자동차번호판OCR데이터'
VALID_DIR = DATA / '2.Validation' / '원천데이터' / '자동차번호판OCR데이터' / '자동차번호판OCR데이터'
OUT_DIR = OCR_ROOT / 'paddle'


def write(path, rows):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for image, value in rows:
            f.write(f'{image.as_posix()}\t{value}\n')
    print(f'{path.name}: {len(rows)}줄', flush=True)


def pack(rows):
    """txt 2개와 txt에 적힌 사진만 압축 없이 zip으로 묶는다 (사진은 이미 압축돼 있음, 한글 이름은 UTF-8로 저장)"""
    out = OUT_DIR / 'paddle_ocr_data.zip'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
        z.write(OUT_DIR / 'train.txt', 'paddle/train.txt')
        z.write(OUT_DIR / 'valid.txt', 'paddle/valid.txt')
        for i, (image, _) in enumerate(rows, 1):
            z.write(OCR_ROOT / image, image.as_posix())
            if i % 10000 == 0:
                print(f'  zip: {i}/{len(rows)}장', flush=True)
    print(f'zip 완료: {out} ({out.stat().st_size / 1e9:.2f} GB)', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pack', action='store_true', help='Colab 업로드용 zip 만들기')
    parser.add_argument('--dict', help='PaddleOCR 한국어 글자 사전 txt (있으면 빠진 글자를 알려 줌)')
    args = parser.parse_args()

    train_csv, valid_csv = OCR_ROOT / 'ocr_train_labels.csv', OCR_ROOT / 'ocr_valid_labels.csv'
    require_file(str(train_csv), 'OCR 학습 정답표')
    require_file(str(valid_csv), 'OCR 검증 정답표')
    require_dir(str(OCR_ROOT / VALID_DIR), 'OCR 검증 사진')

    train = pd.read_csv(train_csv, encoding='utf-8-sig')
    valid = pd.read_csv(valid_csv, encoding='utf-8-sig')
    # 학습 csv는 절대경로(Windows)라 파일 이름만 꺼내서 01_ocr_plate_aihub 기준 경로로 바꾼다
    train_rows = [(TRAIN_DIR / PureWindowsPath(p).name, v) for p, v in zip(train['path'], train['value'])]
    valid_rows = [(VALID_DIR / name, v) for name, v in zip(valid['image'], valid['value'])]

    missing = [p for p, _ in train_rows[:200] + valid_rows[:200] if not (OCR_ROOT / p).is_file()]
    if missing:
        raise SystemExit(f'학습 사진을 못 찾았어요 (예: {OCR_ROOT / missing[0]})')

    OUT_DIR.mkdir(exist_ok=True)
    write(OUT_DIR / 'train.txt', train_rows)
    write(OUT_DIR / 'valid.txt', valid_rows)
    print('data_dir로 쓸 폴더:', OCR_ROOT)

    chars = set(''.join(train['value']) + ''.join(valid['value']))
    print(f'정답에 나오는 글자 {len(chars)}개')
    if args.dict:
        with open(args.dict, encoding='utf-8') as f:
            known = {line.rstrip('\r\n') for line in f}
        lost = sorted(chars - known)
        print('사전에 없는 글자:', ''.join(lost) if lost else '없음 (그대로 학습 가능)')
    if args.pack:
        pack(train_rows + valid_rows)


if __name__ == '__main__':
    main()
