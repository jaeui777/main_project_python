# 번호판 인식 API 서버 (FastAPI) - 스프링이 사진/영상을 보내면 번호판 번호를 돌려줌
# 실행 (main_project_python 폴더에서):  python 구현승/api/plate_api.py
#   → http://127.0.0.1:8001/docs 에서 바로 테스트 가능 (훈석 주차면 API는 8000번, 이건 8001번)
#
# 주소
#   GET  /plate/health   서버·모델 상태 확인
#   POST /plate/image    사진 1장 (file)        → 가장 가까운 차 번호판
#   POST /plate/frames   사진 여러 장 (files)   → 같은 차 여러 장을 투표해서 확정 (더 정확)
#   POST /plate/video    영상 1개 (file)        → 들어온 순서대로 차마다 번호 확정
#
# 상태 값: OK(확정) / NEEDS_CHECK(형식이 안 맞거나 표가 부족 → 관리자 확인) / NOT_FOUND(번호판 못 찾음)
# 번호판은 띄어쓰기 없이 돌려줌 (예: 12가3456)
import os
import sys
import tempfile
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
import uvicorn
from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 구현승 폴더 (common·api 를 불러오기 위해)
from api.plate_model_onnx import PlateRecognizerOnnx  # noqa: E402  (ONNX, torch 없음)

PORT = 8001
router = APIRouter(prefix='/plate', tags=['번호판'])
model = None            # 서버가 켜질 때 한 번만 불러옴


def create_model():
    """C:\\chagokdata\\results\\현승\\onnx\\ 의 모델 3개로 번호판 인식 (torch 필요 없음)"""
    return PlateRecognizerOnnx()


def get_model():
    global model
    if model is None:
        model = create_model()
    return model


def to_image(data: bytes):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, '이미지 파일이 아니에요 (jpg, png 등)')
    return img


@router.get('/health')
def health():
    return {'상태': 'ready' if model is not None else 'loading', '장치': model.device if model else None,
            '엔진': model.engine if model else None}


@router.post('/image')
async def plate_image(file: UploadFile = File(...)):
    t = time.time()
    result = get_model().recognize_image(to_image(await file.read()))
    result['처리시간(초)'] = round(time.time() - t, 2)
    return result


@router.post('/frames')
async def plate_frames(files: list[UploadFile] = File(...)):
    t = time.time()
    frames = [to_image(await f.read()) for f in files]
    result = get_model().recognize_frames(frames)
    result['처리시간(초)'] = round(time.time() - t, 2)
    return result


@router.post('/video')
async def plate_video(file: UploadFile = File(...), step: int = 1):
    """step=2면 2프레임마다 1장만 봄 (빨라지지만 표 수는 줄어듦)"""
    t = time.time()
    suffix = os.path.splitext(file.filename or '')[1] or '.mp4'
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:   # 영어 경로 임시 파일
        tmp.write(await file.read())
        path = tmp.name
    try:
        result = get_model().recognize_video(path, step=max(1, step))
    finally:
        os.remove(path)
    result['처리시간(초)'] = round(time.time() - t, 2)
    return result


@asynccontextmanager
async def lifespan(app):
    get_model()          # 서버 켤 때 모델 미리 불러오기 (첫 요청이 느려지지 않게)
    yield


app = FastAPI(title='왔어? 번호판 인식 API', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
app.include_router(router)


if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=PORT)
