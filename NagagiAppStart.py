"""공용 AppStart 또는 나가기(/nagagi/v1) 단독 앱을 실행하는 호환 진입점."""

from __future__ import annotations

import argparse
import sys

from fastapi import FastAPI
import uvicorn

if __name__ == "__main__":
    sys.dont_write_bytecode = True

import AppStart
from Controller.nagagi_controller import router as nagagi_router
from Service.server_config import TEAM_HOST, TEAM_PORT


def create_nagagi_app(*, nagagi_only: bool = False) -> FastAPI:
    """나가기 라우터가 포함된 통합 앱 또는 단독 나가기 앱을 생성한다."""
    if nagagi_only:
        app = FastAPI(title="차곡 - 나가기 출구 번호판 분석 API", docs_url="/swagger")
        app.include_router(nagagi_router)
        return app

    return AppStart.create_app()


app = create_nagagi_app()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="나가기(/nagagi/v1) 라우터가 포함된 FastAPI 서버를 실행합니다."
    )
    parser.add_argument("--host", default=TEAM_HOST, help=f"바인딩 호스트 (기본: {TEAM_HOST})")
    parser.add_argument("--port", type=int, default=TEAM_PORT, help=f"바인딩 포트 (기본: {TEAM_PORT})")
    parser.add_argument(
        "--nagagi-only",
        action="store_true",
        help="기존 라우터 없이 /nagagi/v1 라우터만 단독으로 실행합니다.",
    )
    args = parser.parse_args()
    target_app = create_nagagi_app(nagagi_only=args.nagagi_only)
    uvicorn.run(target_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
