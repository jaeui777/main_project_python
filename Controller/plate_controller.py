# ~~ 번호판 HTTP 요청과 오류 응답을 맡고 서비스 호출 및 차량별 NDJSON 스트림을 연결했다.
"""차곡 공용 서버에서 번호판 사진·프레임·영상 인식 요청을 처리한다."""

if __name__ == '__main__':
    if not __package__:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    from AppStart import main

    raise SystemExit(main())

import json
import logging
from contextlib import ExitStack, contextmanager

from anyio import CancelScope
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from Service import plate_service
from Service.plate_video_io import InvalidVideoError

router = APIRouter(prefix='/plate', tags=['번호판'])
_logger = logging.getLogger(__name__)


@contextmanager
def _plate_request():
    try:
        yield
    except (plate_service.InvalidImageError, InvalidVideoError) as error:
        raise HTTPException(400, str(error)) from error
    except plate_service.PlateModelUnavailableError as error:
        raise HTTPException(503, str(error)) from error


def _stream_events(results):
    try:
        for result in results:
            yield json.dumps({'종류': '차량', **result}, ensure_ascii=False) + '\n'
    except InvalidVideoError as error:
        yield json.dumps({'종류': '오류', '메시지': str(error)}, ensure_ascii=False) + '\n'
    except Exception:
        _logger.exception('번호판 스트리밍 분석 실패')
        yield json.dumps({'종류': '오류', '메시지': '영상 분석 중 오류가 났어요.'}, ensure_ascii=False) + '\n'


class _PlateStreamResponse(StreamingResponse):
    media_type = 'application/x-ndjson'

    def __init__(self, results, resources: ExitStack):
        super().__init__(_stream_events(results))
        self._resources = resources.pop_all()

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # 응답 도중 연결이 끊겨도 열린 영상과 업로드 임시 파일을 정리한다.
            with CancelScope(shield=True):
                await run_in_threadpool(self._resources.close)


# 모델 준비 상태, 실행 장치와 엔진 종류를 반환한다.
@router.get('/health')
def health():
    with _plate_request():
        ready_model = plate_service.get_model()
    return {'상태': 'ready', '장치': ready_model.device, '엔진': ready_model.engine}


# 사진 파일(file)을 받고 번호판과 탐지 좌표를 반환한다.
@router.post('/image')
def plate_image(file: UploadFile = File(...)):
    with _plate_request():
        return plate_service.recognize_image(file.file)


# 여러 사진(files)을 받고 투표로 결정한 번호판과 후보를 반환한다.
@router.post('/frames')
def plate_frames(files: list[UploadFile] = File(...)):
    with _plate_request():
        return plate_service.recognize_frames(file.file for file in files)


# 영상(file)과 프레임 간격(step)을 받고 차량별 번호판 결과를 반환한다.
@router.post('/video')
def plate_video(file: UploadFile = File(...), step: int = plate_service.DEFAULT_STEP):
    """step=2면 2프레임마다 1장만 처리한다."""
    with _plate_request():
        return plate_service.recognize_video(file.file, file.filename, step)


@router.post('/video/stream', response_class=_PlateStreamResponse, status_code=200)
def plate_video_stream(file: UploadFile = File(...), step: int = plate_service.DEFAULT_STEP):
    """차량 번호판을 확인할 때마다 NDJSON 이벤트를 한 줄씩 전송한다."""
    with _plate_request(), ExitStack() as resources:
        results = resources.enter_context(plate_service.stream_video_results(file.file, file.filename, step))
        return _PlateStreamResponse(results, resources)
