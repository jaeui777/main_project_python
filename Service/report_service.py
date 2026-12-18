# [1] 준비와 숫자의 모양 ==================================================================================

"""
AI 주간 리포트: 주간 숫자와 관련 규정을 프롬프트에 넣어 Gemini로 요약문을 만든다.

연습용 숫자로 확인할 때는 `python -m Service.report_service`를 실행한다.

[오류 발생 케이스]
KeyError: 'GEMINI_API_KEY'	.env에 키가 없거나 저장하지 않음
API key not valid	키가 틀렸거나 폐기됨
connection refused	Docker의 DB가 꺼져 있음

"""

import os
from datetime import datetime
from functools import lru_cache

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from Service.report_rag_service import ROOT, search_rules

MODEL_NAME = "gemini-3.5-flash-lite"
MIN_SCORE = 0.5  # 유사도가 이보다 낮은 규정은 관련이 없다고 보고 버린다
SAMPLE_FILE = ROOT / "assets" / "report" / "sample_stats.json"


# Spring의 WeeklyStatsDto와 같은 모양 (필드 이름도 같아야 한다)
class Compare(BaseModel): # BaseModel : Spring의 DTO 역할을 함, 모양이 다르면 오류를 내니 주의해야 함
    current: int
    last: int
    diff: int
    diffPercent: int | None  # 숫자이거나 값이 없을 수도 있다(Java로 치면 Integer), 지난주가 0이면 None


class WeeklyStats(BaseModel):
    branchName: str
    start: datetime = Field(alias="from")   # JSON의 from을 start로 받음  
                                            # from은 파이썬 예약어라 이름을 바꿔서 받는다
    to: datetime
    entries: Compare
    exits: Compare
    peakHour: int | None
    peakHourEntries: int
    avgParkedMinutes: int | None
    unpaidExits: int
    needsCheck: int


# [2] 숫자를 문장으로 ====================================================================================

# 숫자 → 문장 (LLM이 계산하지 않도록 완성된 문장으로 준다)
def day_text(day):
    return f"{day.month}월 {day.day}일({'월화수목금토일'[day.weekday()]})"


def compare_text(name, value):
    if value.last == 0:
        return f"- {name}: {value.current}대 (지난주 같은 기간 기록이 없어 비교할 수 없음)"
    
    if value.diff == 0:
        return f"- {name}: {value.current}대 (지난주 같은 기간과 같음)"
    
    word = "증가" if value.diff > 0 else "감소"
    return (f"- {name}: {value.current}대 (지난주 같은 기간 {value.last}대보다 "
            f"{abs(value.diff)}대 {word}, {abs(value.diffPercent)}% {word})")
                # abs(value.diff) : 부호를 뗀 값. -2 → "2대 감소"


def stats_text(stats):
    lines = [
        f"- 지점: {stats.branchName}",
        f"- 기간: {day_text(stats.start)} ~ {day_text(stats.to)}",
        compare_text("입차", stats.entries),
        compare_text("출차", stats.exits),
    ]
    if stats.peakHour is not None:
        lines.append(f"- 입차가 가장 많은 시간: {stats.peakHour}시 (입차 {stats.peakHourEntries}대)")
    if stats.avgParkedMinutes is not None:
        lines.append(f"- 평균 주차 시간: {stats.avgParkedMinutes}분")
    lines.append(f"- 미정산(미납) 출차: {stats.unpaidExits}대")
    lines.append(f"- 번호판 확인이 필요한 기록: {stats.needsCheck}건")
    return "\n".join(lines)

# 예상 결과 : - 입차: 120대 (지난주 같은 기간 100대보다 20대 증가, 20% 증가)


# [3] 검색어 고르기와 규정 검색 (R) ====================================================================================

# 이번 주 상황에 맞는 검색어 고르기 (사람이 묻는 게 아니라 코드가 정한다)
def choose_questions(stats):
    topics = [
        (stats.unpaidExits > 0, "미납 차량이 늘었을 때 조치"),
        (stats.needsCheck > 0, "번호판 수동 보정 방법"),
        (stats.peakHour is not None, "혼잡 시간대 유도 요원 배치"),
        (8 <= stats.start.day <= 14, "정기 휴점일 주차장 폐쇄"),  # 이번 주 월요일이 그 달의 둘째 주 월요일이라면?
        (stats.to.month == 12, "방문객이 집중되는 시기"),
        (stats.to.month == 12 and stats.to.day >= 20, "연말 운영시간 연장"),
    ]
    return [question for needed, question in topics if needed]


# 검색(R): 검색어마다 가장 가까운 규정 하나, 점수가 낮거나 겹치면 뺀다
def find_rules(stats):
    rules = {}
    for question in choose_questions(stats):
        for rule in search_rules(question):
            if rule["score"] >= MIN_SCORE:
                rules[rule["title"]] = rule # 제목이 같으면 덮어써서 중복을 없앰
    return list(rules.values())

# [4] 프롬프트 작성(A) ====================================================================================

'''
system: 지켜야 할 규칙
human: 이번 주 자료
'''

# 프롬프트(A): 숫자와 규정을 함께 넣는다
PROMPT = ChatPromptTemplate.from_messages([
    ("system", 
    """너는 백화점 주차장 관리자에게 주간 리포트를 써 주는 도우미다.
    두 문단으로 쓰고, 문단 사이는 한 줄 비운다.

    첫 문단: 이번 주 현황
    - 입차와 출차는 지난주보다 몇 대, 몇 % 변했는지 반드시 함께 쓴다.
    - 입차가 가장 많은 시간, 평균 주차 시간, 미정산 출차, 번호판 확인이 필요한 기록을 쓴다.

    둘째 문단: 관리자가 할 일
    - [운영 규정]을 그대로 베끼지 말고 이번 주 숫자와 연결해 쓴다. 예) 미정산 출차 ○대는 미납 차량으로 등록해야 합니다(제42조).
    - 미정산 출차가 1대 이상이면 제42조를, 번호판 확인이 필요한 기록이 1건 이상이면 제101조를 반드시 쓴다.
    - 나머지 규정은 이번 주에 해당할 때만 쓰고, 해당하지 않는 규정은 언급하지 않는다.
    - 쓸 조치가 하나도 없을 때만, 둘째 문단에 '이번 주에 따로 조치할 일은 없습니다.' 한 문장만 쓴다.

    지켜야 할 규칙
    1. [이번 주 숫자]에 있는 숫자만 그대로 쓴다. 새로 계산하거나 단위를 바꾸지 않는다.
    2. 숫자가 변한 원인이나 번호판을 잘못 인식한 원인(오염, 빗물, 역광 등)은 쓰지 않는다.
    3. 점유율은 주어지지 않으므로 혼잡 단계를 판단하지 않는다.
    4. 정기 휴점일은 지점마다 다를 수 있으므로 휴점했다고 단정하지 않는다.
    5. 전체 5~7문장, '~입니다'체로 쓴다. 인사말, 제목, 목록 기호, 굵은 글씨 없이 글만 쓴다."""
    ),
    ("human", """[이번 주 숫자]
{stats}

[운영 규정]
{rules}"""),
])

# [5] Gemini 호출 (G) ====================================================================================

# LLM은 처음 쓸 때 한 번만 준비한다 (키가 없는 팀원도 서버는 켤 수 있게)
@lru_cache(maxsize=1)
def get_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        api_key=os.environ["GEMINI_API_KEY"],
    )


# 생성(G): 프롬프트 → Gemini → 글자만 꺼내기
def create_report(stats):
    if stats.entries.current == 0 and stats.exits.current == 0:
        return {"report": "이번 주 입출차 기록이 아직 없습니다.", "rules": []}  # 쓸 내용이 없으면 LLM을 부르지 않는다

    rules = find_rules(stats)
    rules_text = "\n".join(f"- {rule['title']}: {rule['content']}" for rule in rules) or "관련 규정 없음"

    chain = PROMPT | get_llm() | StrOutputParser()
    report = chain.invoke({"stats": stats_text(stats), "rules": rules_text})
    return {"report": report.strip(), "rules": rules}

# [6] 연습용 숫자로 확인 ====================================================================================
if __name__ == "__main__":
    sample = WeeklyStats.model_validate_json(SAMPLE_FILE.read_text(encoding="utf-8"))
    result = create_report(sample)
    print("[사용한 규정]")
    for rule in result["rules"]:
        print("-", rule["title"], rule["score"])
    print("\n[AI 요약]")
    print(result["report"])
