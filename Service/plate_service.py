# ~~ 컨트롤러에서 ONNX 모델 재사용·입력 변환·인식 호출을 옮겼다.
"""번호판 사진·프레임·영상 인식 요청의 처리 흐름을 담당한다."""

import logging
import time
from collections.abc import Callable, Iterable
from contextlib import closing, contextmanager
from threading import Lock
from typing import BinaryIO

import cv2
import numpy as np

from Service.plate_recognizer import DEFAULT_STEP, PlateRecognizerOnnx, create_model
from Service.plate_video_io import open_video, stage_video

_model: PlateRecognizerOnnx | None = None
_model_lock = Lock()
_logger = logging.getLogger(__name__)
_IMAGE_ERROR = '이미지 파일을 읽을 수 없어요. JPG 또는 PNG 파일을 올려 주세요.'


class PlateModelUnavailableError(RuntimeError):
    """번호판 모델을 준비할 수 없다."""


class InvalidImageError(ValueError):
    """이미지 데이터가 없거나 OpenCV에서 디코딩할 수 없다."""


def get_model() -> PlateRecognizerOnnx:
    global _model
    with _model_lock:
        if _model is None:
            try:
                _model = create_model()
            except FileNotFoundError as error:
                raise PlateModelUnavailableError(str(error)) from error
            except Exception as error:
                _logger.exception('번호판 모델 초기화 실패')
                raise PlateModelUnavailableError(
                    '번호판 모델을 불러올 수 없어요. ONNX 파일과 onnxruntime 설치를 확인하세요.'
                ) from error
        return _model


def _decode_image(data: bytes) -> np.ndarray:
    if not data:
        raise InvalidImageError(_IMAGE_ERROR)
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise InvalidImageError(_IMAGE_ERROR) from error
    if image is None:
        raise InvalidImageError(_IMAGE_ERROR)
    return image


def recognize_image(file: BinaryIO):
    start = time.perf_counter()
    image = _decode_image(file.read())
    result = get_model().recognize_image(image)
    result['처리시간(초)'] = round(time.perf_counter() - start, 2)
    return result


def recognize_frames(files: Iterable[BinaryIO]):
    start = time.perf_counter()
    frames = [_decode_image(file.read()) for file in files]
    result = get_model().recognize_frames(frames)
    result['처리시간(초)'] = round(time.perf_counter() - start, 2)
    return result


def recognize_video(file: BinaryIO, filename: str | None, step: int = DEFAULT_STEP):
    start = time.perf_counter()
    with stage_video(file, filename) as path:
        result = get_model().recognize_video(path, step=max(1, step))
    result['처리시간(초)'] = round(time.perf_counter() - start, 2)
    return result


@contextmanager
def stream_video_results(
    file: BinaryIO, filename: str | None, step: int = DEFAULT_STEP, *, checkpoint: Callable[[], None] | None = None,
):
    """업로드와 영상 캡처를 결과가 모두 전송될 때까지 유지한다."""
    with stage_video(file, filename, checkpoint=checkpoint) as path:
        model = get_model()
        if checkpoint is not None:
            checkpoint()
        capture = open_video(path)
        try:
            options = {'checkpoint': checkpoint} if checkpoint is not None else {}
            with closing(model.iter_capture_results(capture, step=max(1, step), **options)) as results:
                yield results
        finally:
            capture.release()
