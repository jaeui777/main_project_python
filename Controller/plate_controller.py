"""차곡 공용 서버에서 번호판 사진·프레임·영상 인식 요청을 처리한다."""

if __name__ == '__main__':
    if not __package__:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from AppStart import main

    raise SystemExit(main())

import logging
import time
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from threading import Lock

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

from Service.plate.plate_recognizer import PlateRecognizerOnnx, create_model
from Service.plate.plate_video_io import InvalidVideoError

router = APIRouter(prefix='/plate', tags=['번호판'])
model: PlateRecognizerOnnx | None = None
_model_lock = Lock()
_logger = logging.getLogger(__name__)
_IMAGE_ERROR = '이미지 파일을 읽을 수 없어요. JPG 또는 PNG 파일을 올려 주세요.'


def get_model() -> PlateRecognizerOnnx:
    global model
    with _model_lock:
        if model is None:
            try:
                model = create_model()
            except FileNotFoundError as error:
                raise HTTPException(503, str(error)) from error
            except Exception as error:
                _logger.exception('번호판 모델 초기화 실패')
                raise HTTPException(
                    503, '번호판 모델을 불러올 수 없어요. ONNX 파일과 onnxruntime 설치를 확인하세요.'
                ) from error
        return model


def to_image(data: bytes):
    if not data:
        raise HTTPException(400, _IMAGE_ERROR)
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise HTTPException(400, _IMAGE_ERROR) from error
    if img is None:
        raise HTTPException(400, _IMAGE_ERROR)
    return img


# 모델 준비 상태, 실행 장치와 엔진 종류를 반환한다.
@router.get('/health')
def health():
    ready_model = get_model()
    return {'상태': 'ready', '장치': ready_model.device, '엔진': ready_model.engine}


# 사진 파일(file)을 받고 번호판과 탐지 좌표를 반환한다.
@router.post('/image')
def plate_image(file: UploadFile = File(...)):
    start = time.perf_counter()
    image = to_image(file.file.read())
    result = get_model().recognize_image(image)
    result['처리시간(초)'] = round(time.perf_counter() - start, 2)
    return result


# 여러 사진(files)을 받고 투표로 결정한 번호판과 후보를 반환한다.
@router.post('/frames')
def plate_frames(files: list[UploadFile] = File(...)):
    start = time.perf_counter()
    frames = [to_image(file.file.read()) for file in files]
    result = get_model().recognize_frames(frames)
    result['처리시간(초)'] = round(time.perf_counter() - start, 2)
    return result


# 영상(file)과 프레임 간격(step)을 받고 차량별 번호판 결과를 반환한다.
@router.post('/video')
def plate_video(file: UploadFile = File(...), step: int = 1):
    """step=2면 2프레임마다 1장만 처리한다."""
    start = time.perf_counter()
    suffix = Path(file.filename or '').suffix
    if len(suffix) > 10 or not (suffix.isascii() and suffix[1:].isalnum()):
        suffix = '.mp4'
    with TemporaryDirectory(prefix='plate_upload_') as directory:
        path = Path(directory) / ('input' + suffix)
        with path.open('wb') as upload:
            copyfileobj(file.file, upload)
        if path.stat().st_size == 0:
            raise HTTPException(400, '영상 파일이 비어 있어요.')
        try:
            result = get_model().recognize_video(path, step=max(1, step))
        except InvalidVideoError as error:
            raise HTTPException(400, str(error)) from error
    result['처리시간(초)'] = round(time.perf_counter() - start, 2)
    return result
