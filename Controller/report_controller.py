"""AI 주간 리포트 API: Spring이 집계한 주간 숫자를 받아 요약문을 돌려준다."""

import logging

from fastapi import APIRouter, HTTPException

from Service.report_service import WeeklyStats, create_report

router = APIRouter(prefix="/report", tags=["AI 주간 리포트"])
logger = logging.getLogger("uvicorn.error")


# POST /report/weekly
# body: Spring의 WeeklyStatsDto → 응답: {"report": 요약문, "rules": [사용한 규정]}
@router.post("/weekly", summary="주간 숫자로 AI 요약 만들기")
def weekly_report(stats: WeeklyStats): # 받아온 JSON WeeklyStats(DTO) 클래스로 자동 변환
    try:
        return create_report(stats)
    except Exception as error:  # 키 없음, DB 꺼짐, Gemini 오류 등 원인은 서버 로그에 남김
        logger.exception("AI 주간 리포트 생성 실패")
        raise HTTPException(status_code=503, detail="AI 요약 생성을 실패했습니다.") from error