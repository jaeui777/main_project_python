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


# 입차가 많은 요일·시간대 한 칸
class BusyTime(BaseModel):
    day: str  # "월요일"
    hour: int
    entries: int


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

    # 나중에 추가한 숫자: Spring이 예전 버전이라 보내지 않아도 요약은 만들 수 있게 기본값을 둔다
    parkedMinutes: Compare | None = None        # 평균 주차 시간(분) 비교
    paidFee: Compare | None = None              # 정산 요금(원) 비교
    unpaidFee: int = 0                          # 미정산 출차의 남은 요금(원)
    totalNeedsCheck: int = 0                    # 지난주 이전 입차까지 포함해 지금 확인이 필요한 전체 기록
    longParked: int = 0                         # 24시간 넘게 주차 중인 차량
    paidExits: Compare | None = None            # 요금을 낸 차량 수 비교
    freeExits: Compare | None = None            # 무료로 나간 차량 수 비교
    avgPaidFee: Compare | None = None           # 요금을 낸 차량의 평균 요금(원) 비교
    busyTimes: list[BusyTime] = []              # 입차가 많은 요일·시간대 상위 3개
    oldestNeedsCheck: datetime | None = None    # 확인이 필요한 기록 중 가장 오래된 입차 시각
    oldestLongParked: datetime | None = None    # 하루 넘게 주차 중인 차량 중 가장 오래된 입차 시각


# [2] 숫자를 문장으로 ====================================================================================

# 숫자 → 문장 (LLM이 계산하지 않도록 완성된 문장으로 준다)
def day_text(day):
    return f"{day.month}월 {day.day}일({'월화수목금토일'[day.weekday()]})"


def compare_text(name, value):
    if value.last == 0:
        return f"- {name}: {value.current}대 (지난주 같은 기간 기록이 없어 비교할 수 없음)"
    
    if value.diff == 0:  # 지난주 숫자도 같이 줘야 "0대, 0%"처럼 지어내지 않는다
        return f"- {name}: {value.current}대 (지난주 같은 기간 {value.last}대와 같음)"
    
    word = "증가" if value.diff > 0 else "감소"
    # 프롬프트 예시와 같은 "○대(○%) 증가" 모양 ("5대 증가, 7% 증가"로 주면 %를 빼먹었다)
    return (f"- {name}: {value.current}대 (지난주 같은 기간 {value.last}대보다 "
            f"{abs(value.diff)}대({abs(value.diffPercent)}%) {word})")
                # abs(value.diff) : 부호를 뗀 값. -2 → "2대 감소"


# 처리해야 할 확인 필요 기록 전체 (Spring이 예전 버전이면 이번 주 건수만 있다)
def all_needs_check(stats):
    return max(stats.needsCheck, stats.totalNeedsCheck)


# LLM에 주는 숫자. 할 일을 쓰는 데 필요 없는 정산 요금과 장기 주차(관련 규정 없음)는 넣지 않는다
# 확인 필요는 전체 건수 하나만 준다 ("이번 주 3건, 지난주 이전 2건"으로 나눠 주면 한쪽을 빼먹었다)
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
    lines.append(f"- 번호판 확인이 필요한 기록: {all_needs_check(stats)}건")
    return "\n".join(lines)

# 예상 결과 : - 입차: 120대 (지난주 같은 기간 100대보다 20대(20%) 증가)


# 첫 문단(이번 주 현황)은 숫자를 순서대로 나열할 뿐이라 LLM 없이 코드로 만든다
# (LLM에 맡기면 %를 빼먹거나 입차·출차 문장이 섞였다)
def compare_clause(subject, value, unit="대", particle="로"):
    # 끝에 "고" 또는 "습니다"를 붙여 쓰도록 어간까지만 만든다
    now = f"{subject} {value.current:,}{unit}{particle}"
    if value.last == 0:
        return f"{now} 지난주 같은 기간 기록이 없어 비교할 수 없"
    if value.diff == 0:
        return f"{now} 지난주 같은 기간과 같"
    word = "증가" if value.diff > 0 else "감소"
    return (f"{now} 지난주 같은 기간 {value.last:,}{unit}보다 "
            f"{abs(value.diff):,}{unit}({abs(value.diffPercent)}%) {word}했")


def summary_text(stats):
    sentences = [
        f"이번 주 {stats.branchName}의 {compare_clause('입차는', stats.entries)}고, "
        f"{compare_clause('출차는', stats.exits)}습니다."
    ]

    fee = stats.paidFee
    if fee is not None and fee.last > 0:
        sentences.append(f"{compare_clause('정산 요금은', fee, '원', '으로')}습니다.")
    elif fee is not None:  # 지난주에 받은 요금이 0원이면 비교하지 않는다
        sentences.append(f"정산 요금은 {fee.current:,}원입니다.")

    peak = f"입차가 가장 많은 시간은 {stats.peakHour}시(입차 {stats.peakHourEntries}대)" if stats.peakHour is not None else None
    parked = None  # 출차가 없으면 평균 주차 시간이 없다
    if stats.parkedMinutes is not None and stats.parkedMinutes.last > 0:
        parked = compare_clause("평균 주차 시간은", stats.parkedMinutes, "분", "으로") + "습니다"
    elif stats.avgParkedMinutes is not None:
        parked = f"평균 주차 시간은 {stats.avgParkedMinutes:,}분입니다"
    if peak and parked:
        sentences.append(f"{peak}이고, {parked}.")
    elif peak or parked:
        sentences.append(f"{peak}입니다." if peak else f"{parked}.")

    unpaid = f"{stats.unpaidExits}대" + (f"(남은 요금 {stats.unpaidFee:,}원)" if stats.unpaidFee > 0 else "")
    needs_check = f"{stats.needsCheck}건"
    if stats.totalNeedsCheck > stats.needsCheck:
        needs_check = f"모두 {stats.totalNeedsCheck}건(이번 주 {stats.needsCheck}건)"
    sentences.append(f"미정산 출차는 {unpaid}이고, 번호판 확인이 필요한 기록은 {needs_check}입니다.")
    if stats.longParked > 0:  # "24시간"이라고 쓰면 집계에 없는 숫자라 Spring 검증에서 걸린다
        sentences.append(f"하루 넘게 주차 중인 차량은 {stats.longParked}대입니다.")
    return " ".join(sentences)

# 예상 결과 : 이번 주 강남점의 입차는 120대로 지난주 같은 기간 100대보다 20대(20%) 증가했고, 출차는 ... 증가했습니다. 정산 요금은 630,000원으로 지난주 같은 기간 560,000원보다 70,000원(13%) 증가했습니다. 입차가 가장 많은 시간은 14시(입차 18대)이고, 평균 주차 시간은 95분으로 ... 증가했습니다. 미정산 출차는 5대(남은 요금 42,000원)이고, 번호판 확인이 필요한 기록은 모두 5건(이번 주 3건)입니다. 하루 넘게 주차 중인 차량은 1대입니다.


# 둘째 문단(눈여겨볼 점): 요금이 왜 변했는지, 언제 붐볐는지, 무엇이 오래 밀렸는지
# 숫자를 나눠 본 결과라 이것도 LLM 없이 코드로 만든다 (원인을 추측하지 않고 숫자만 말한다)
def change_clause(subject, value, unit, particle, about="", up="늘었", down="줄었"):
    # 끝에 "고" 또는 "습니다"를 붙여 쓰도록 어간까지만 만든다
    if value.diff == 0:
        return f"{subject} {about}{value.current:,}{unit}{particle} 같"
    word = up if value.diff > 0 else down
    return f"{subject} {about}{value.last:,}{unit}에서 {about}{value.current:,}{unit}{particle} {word}"


def fee_reason_text(stats):
    paid, free, average = stats.paidExits, stats.freeExits, stats.avgPaidFee
    if paid is None or free is None or average is None or stats.exits.current == 0:
        return []
    if stats.exits.last == 0:  # 비교할 지난주 출차가 없으면 이번 주 숫자만 쓴다
        return [f"요금을 낸 차량은 {paid.current}대이고, 무료로 나간 차량은 {free.current}대입니다."]

    sentences = [f"지난주 같은 기간과 비교하면 {change_clause('요금을 낸 차량은', paid, '대', '로')}고, "
                 f"{change_clause('무료로 나간 차량은', free, '대', '로')}습니다."]
    if average.current > 0 and average.last > 0:
        sentences.append(f"{change_clause('요금을 낸 차량의 평균 요금은', average, '원', '으로', '약 ', '올랐', '내렸')}습니다.")
    return sentences


def points_text(stats):
    sentences = fee_reason_text(stats)

    if stats.busyTimes:
        times = ", ".join(f"{b.day} {b.hour}시({b.entries}대)" for b in stats.busyTimes)
        sentences.append(f"입차가 몰린 때는 {times}입니다.")

    # 이번 주 전에 들어온 기록이 남아 있을 때만 말한다
    if stats.oldestNeedsCheck is not None and stats.oldestNeedsCheck < stats.start:
        sentences.append(f"번호판 확인이 필요한 기록 중 가장 오래된 것은 {day_text(stats.oldestNeedsCheck)}에 입차했습니다.")
    if stats.oldestLongParked is not None and stats.oldestLongParked < stats.start:
        sentences.append(f"하루 넘게 주차 중인 차량 중 가장 오래된 차량은 {day_text(stats.oldestLongParked)}에 입차했습니다.")
    return " ".join(sentences)

# 예상 결과 : 지난주 같은 기간과 비교하면 요금을 낸 차량은 8대에서 7대로 줄었고, 무료로 나간 차량은 9대에서 10대로 늘었습니다. 요금을 낸 차량의 평균 요금은 약 3,600원에서 약 2,900원으로 내렸습니다. 입차가 몰린 때는 월요일 14시(4대), 화요일 14시(4대)입니다. 번호판 확인이 필요한 기록 중 가장 오래된 것은 11월 26일(목)에 입차했습니다.


# [3] 검색어 고르기와 규정 검색 (R) ====================================================================================

# 연말 시즌인지 (제10조에 적힌 12월 20일~31일, 날짜가 없는 제98조에도 같은 기준을 쓴다)
def is_year_end(stats):
    return stats.to.month == 12 and stats.to.day >= 20


# 이번 주 상황에 맞는 검색어 고르기 (사람이 묻는 게 아니라 코드가 정한다)
def choose_questions(stats):
    topics = [
        (stats.unpaidExits > 0, "미납 차량이 늘었을 때 조치"),
        (all_needs_check(stats) > 0, "번호판 수동 보정 방법"),
        # 혼잡도(제97조)는 점유율로 판단하는데 주간 숫자에 점유율이 없어서 검색하지 않는다
        (8 <= stats.start.day <= 14, "정기 휴점일 주차장 폐쇄"),  # 이번 주 월요일이 그 달의 둘째 주 월요일이라면?
        (is_year_end(stats), "방문객이 집중되는 시기"),
        (is_year_end(stats), "연말 운영시간 연장"),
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


# 할 일에 꼭 써야 하는 조항 고르기 (AI에게 판단을 맡기면 빠뜨릴 때가 있어서 코드가 정한다)
def must_write(stats, rules):
    needed = {
        "제42조": stats.unpaidExits > 0,
        "제101조": all_needs_check(stats) > 0,
        "제98조": is_year_end(stats),
        "제10조": is_year_end(stats),
    }
    titles = [rule["title"].split()[0] for rule in rules]  # "제42조 미납 요금 및 …" → "제42조"
    return [title for title in titles if needed.get(title)]  # 검색된 조항 중에서만 고른다

# [4] 프롬프트 작성(A) ====================================================================================

'''
system: 지켜야 할 규칙
human: 이번 주 자료
'''

# 프롬프트(A): 숫자와 규정을 함께 넣고, 마지막 문단(관리자가 할 일)만 쓰게 한다
# 첫 문단(현황)은 summary_text(), 둘째 문단(눈여겨볼 점)은 points_text()가 코드로 만든다
NO_ACTION = "이번 주에 따로 조치할 일은 없습니다."

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
    """너는 백화점 주차장 관리자에게 주간 리포트의 '관리자가 할 일' 문단을 써 주는 도우미다.
    이번 주 현황 문단은 이미 따로 있으므로, 현황을 다시 정리하지 말고 할 일만 쓴다.

    쓰는 방법
    - 한 문단으로, 조치 하나에 한 문장씩 쓴다.
    - [운영 규정]을 그대로 베끼지 말고 이번 주 숫자와 연결해 아래 예시처럼 쓴다.
      예) 미정산 출차 ○대는 미납 차량으로 등록해야 합니다(제42조).
      예) 번호판 확인이 필요한 기록 ○건은 관리자 웹에서 원본 이미지를 확인해 수동 보정해야 합니다(제101조).
      예) 연말 시즌이므로 특별 교통 대책반을 가동해야 합니다(제98조).
      예) 연말 시즌이므로 지점장 승인을 받아 주차장 운영시간 연장을 검토해야 합니다(제10조).
    - [반드시 쓸 조항]에 있는 조항은 하나도 빼지 말고, 조항마다 한 문장씩 쓴다.
    - [반드시 쓸 조항]에 없는 규정은 이번 주에 해당할 때만 쓴다.
    - 0대, 0건인 항목과 해당하지 않는 규정은 아예 말하지 않는다.
    - 쓸 조치가 하나도 없으면 '이번 주에 따로 조치할 일은 없습니다.' 한 문장만 쓴다. 조치를 하나라도 썼으면 이 문장은 쓰지 않는다.

    지켜야 할 규칙
    1. [이번 주 숫자]에 있는 숫자만 그대로 쓴다. 새로 계산하거나 단위를 바꾸지 않는다.
    2. 숫자가 변한 원인이나 번호판을 잘못 인식한 원인은 쓰지 않는다.
    3. 정기 휴점일은 지점마다 다를 수 있으므로 휴점했다고 단정하지 않는다.
    4. 모든 문장은 '~입니다'체로 쓴다. 인사말, 제목, 목록 기호, 굵은 글씨 없이 글만 쓴다."""
    ),
    ("human", """[이번 주 숫자]
{stats}

[운영 규정]
{rules}

[반드시 쓸 조항]
{must}"""),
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


# 생성(G): 현황과 눈여겨볼 점은 코드로, 할 일은 프롬프트 → Gemini → 글자만 꺼내기
def create_report(stats):
    if stats.entries.current == 0 and stats.exits.current == 0:
        return {"report": "이번 주 입출차 기록이 아직 없습니다.", "rules": []}  # 쓸 내용이 없으면 LLM을 부르지 않는다

    rules = find_rules(stats)
    if rules:
        rules_text = "\n".join(f"- {rule['title']}: {rule['content']}" for rule in rules)
        chain = PROMPT | get_llm() | StrOutputParser()
        must_text = ", ".join(must_write(stats, rules)) or "없음"
        actions = chain.invoke({"stats": stats_text(stats), "rules": rules_text, "must": must_text}).strip()
    else:
        actions = NO_ACTION  # 연결할 규정이 없으면 할 일도 없으니 LLM을 부르지 않는다

    paragraphs = [summary_text(stats), points_text(stats), actions]
    return {"report": "\n\n".join(p for p in paragraphs if p), "rules": rules}

# [6] 연습용 숫자로 확인 ====================================================================================
if __name__ == "__main__":
    sample = WeeklyStats.model_validate_json(SAMPLE_FILE.read_text(encoding="utf-8"))
    result = create_report(sample)
    print("[사용한 규정]")
    for rule in result["rules"]:
        print("-", rule["title"], rule["score"])
    print("\n[AI 요약]")
    print(result["report"])
