# ~~ 통합 FastAPI 진입점에서 평탄화한 서비스 경로를 사용하고 직접 실행 시 바이트코드 캐시 생성을 막는다.
"""Wook·훈석·번호판 라우터를 구성하는 공용 FastAPI 진입점.

`python AppStart.py`로 모든 라우터를 공용 포트에 등록한다. Swagger 경로는 `/swagger`다.
"""

import argparse
import sys

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from Controller.analysis_video_export_controller import router as analysis_video_export_router
from Controller.chatbot_controller import router as chatbot_router
from Controller.hoonseok_controller import router as hoonseok_router
from Controller.nagagi_controller import router as nagagi_router
from Controller.parking_controller import router as parking_router
from Controller.plate_controller import router as plate_router
from Controller.plate_scan_controller import router as plate_scan_router
from Controller.vehicle_parking_match_controller import router as vehicle_parking_match_router
from Controller.admin.wook_parking_only_controller import router as wook_parking_only_router
from Controller.admin.wook_seat_photo_controller import router as wook_seat_photo_router
from Controller.wook_analysis_controller_v2 import router as wook_analysis_v2_router
from Controller.wook_exit_controller import router as wook_exit_router
from Controller.wook_live_analysis_controller import router as wook_live_analysis_router
from Controller.report_controller import router as report_router
from Service.server_config import TEAM_HOST, TEAM_PORT


def create_app(*, hoonseok_only: bool = False) -> FastAPI:
    """통합 주차 분석과 기존 훈석 단독 실행을 지원한다."""
    app = FastAPI(
        title="차곡 - 훈석 주차 분석 API" if hoonseok_only else "차곡 - 주차 분석 API",
        docs_url="/docs" if hoonseok_only else "/swagger",
    )
    # 훈석 API는 브라우저에서 직접 호출할 수 있도록 기존 CORS 설정을 유지한다.
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )
    if not hoonseok_only:
        # Spring이 호출하는 Wook 경로 /check와 /parkseat를 공용 앱에 등록한다.
        app.include_router(parking_router)
        # 번호판 요청은 /plate 아래에서 처리하고 ONNX 모델은 요청이 들어올 때 불러온다.
        app.include_router(plate_router)
        app.include_router(plate_scan_router)
        app.include_router(vehicle_parking_match_router)
        app.include_router(wook_analysis_v2_router)
        app.include_router(wook_exit_router)
        app.include_router(nagagi_router)
        app.include_router(wook_live_analysis_router)
        app.include_router(analysis_video_export_router)
        app.include_router(wook_parking_only_router)
        app.include_router(wook_seat_photo_router)
        # 챗봇 요청은 /chatbot 아래에서 처리한다. (관리자 자동화 / 사용자 답변)
        app.include_router(chatbot_router)
        # AI 주간 리포트 요청은 /report 아래에서 처리한다.
        app.include_router(report_router)
        app.add_api_route("/docs", legacy_docs, methods=["GET"], include_in_schema=False)
    # 훈석 라우터는 /hoonseok 접두사를 사용해 사진 판정 경로를 구분한다.
    app.include_router(hoonseok_router)
    return app


def legacy_docs() -> RedirectResponse:
    """기존 번호판 문서 주소를 통합 Swagger로 연결한다."""
    return RedirectResponse("swagger")


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Wook·훈석·번호판 API를 {TEAM_PORT}번 포트에서 함께 실행합니다.")
    parser.add_argument(
        "mode", nargs="?", choices=["hoonseok"],
        help="hoonseok을 지정하면 훈석 API만 8002번 포트에서 실행합니다.",
    )
    args = parser.parse_args()
    # 기본 실행과 기존 번호판 실행 명령은 모두 Spring이 사용하는 같은 팀 서버를 시작한다.
    if args.mode == "hoonseok":
        uvicorn.run(create_app(hoonseok_only=True), host=TEAM_HOST, port=8002)
    else:
        uvicorn.run(app, host=TEAM_HOST, port=TEAM_PORT)


if __name__ == "__main__":
    main()
