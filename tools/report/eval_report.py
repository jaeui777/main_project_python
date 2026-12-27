"""
AI 주간 리포트 평가 스크립트: 같은 숫자로 여러 번 만들어 보고, 실패 유형별로 몇 번 나왔는지 센다.

프롬프트·temperature·검색어를 바꾸기 전과 후에 같은 명령으로 돌려서 숫자를 비교한다.

실행 (프로젝트 폴더에서, .venv 파이썬으로)
    python tools/report/eval_report.py --search                 # 검색만 확인 (Gemini 호출 없음, 무료)
    python tools/report/eval_report.py --runs 10                # 모든 시험 데이터 × 10번 생성
    python tools/report/eval_report.py --cases base --runs 3    # 시험 데이터 하나만
    python tools/report/eval_report.py --runs 10 --temperature 0.2   # temperature 바꿔서 비교

필요한 것: Docker의 DB(규정 저장됨), .env의 GEMINI_API_KEY (--search는 키 없이 가능)
결과 파일: tools/report/results/ (Git에서 제외)
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # Service 폴더를 import 할 수 있게
sys.stdout.reconfigure(encoding="utf-8")  # 윈도우 콘솔에서 한글이 깨지지 않게

from Service import report_service  # noqa: E402  (경로를 넣은 뒤에 import)
from Service.report_rag_service import get_embedding, search_rules  # noqa: E402
from Service.report_service import WeeklyStats, choose_questions, create_report  # noqa: E402

RESULT_DIR = Path(__file__).resolve().parent / "results"


# [1] 시험 데이터 ====================================================================================
# Spring이 보내는 WeeklyStatsDto와 같은 모양. 상황마다 하나씩.

def compare(current, last):
    diff = current - last
    percent = None if last == 0 else round(diff * 100 / last)  # Spring의 Compare.of()와 같은 계산
    return {"current": current, "last": last, "diff": diff, "diffPercent": percent}


def stats(start, to, entries, exits, unpaid, needs_check, peak_hour=14, peak_entries=18, avg_minutes=95,
          last_minutes=88, fee=(630000, 560000), unpaid_fee=None, old_check=0, long_parked=0,
          paid=(70, 64), free=(40, 40), average=(9000, 8800)):
    return {
        "branchName": "강남점",
        "from": f"{start}T00:00:00", "to": f"{to}T16:00:00",
        "entries": compare(*entries), "exits": compare(*exits),
        "peakHour": peak_hour, "peakHourEntries": peak_entries if peak_hour is not None else 0,
        "avgParkedMinutes": avg_minutes,
        "unpaidExits": unpaid, "needsCheck": needs_check,
        "parkedMinutes": None if avg_minutes is None or last_minutes is None else compare(avg_minutes, last_minutes),
        "paidFee": compare(*fee),
        "unpaidFee": unpaid * 8000 if unpaid_fee is None else unpaid_fee,
        "totalNeedsCheck": needs_check + old_check, "longParked": long_parked,
        "paidExits": compare(*paid), "freeExits": compare(*free), "avgPaidFee": compare(*average),
        "busyTimes": [{"day": "월요일", "hour": peak_hour, "entries": 9},
                      {"day": "화요일", "hour": 11, "entries": 6}] if peak_hour is not None else [],
        "oldestNeedsCheck": "2026-10-26T14:20:05" if old_check else None,
        "oldestLongParked": "2026-10-27T13:05:00" if long_parked else None,
    }


CASES = {
    # 이름: (설명, 숫자)
    "base": ("미납·확인 필요 있음, 증가, 12월 둘째 주",
             stats("2026-12-14", "2026-12-17", (120, 100), (115, 104), unpaid=5, needs_check=3,
                   old_check=2, long_parked=1)),
    "no_action": ("조치할 일 없음 (11월 셋째 주, 미납·확인 필요 0)",
                  stats("2026-11-16", "2026-11-18", (80, 75), (78, 70), unpaid=0, needs_check=0)),
    "decrease": ("감소, 미납만 있음 (11월)",
                 stats("2026-11-23", "2026-11-25", (60, 80), (58, 76), unpaid=2, needs_check=0,
                       last_minutes=120, fee=(210000, 480000),
                       paid=(30, 52), free=(26, 24), average=(7000, 9200))),
    "same": ("지난주와 같음, 확인 필요만 있음 (11월)",
             stats("2026-11-23", "2026-11-25", (70, 70), (65, 65), unpaid=0, needs_check=4,
                   last_minutes=95, fee=(300000, 300000),
                   paid=(40, 40), free=(25, 25), average=(7500, 7500))),
    "first_week": ("지난주 기록 없음 (비교 불가)",
                   stats("2026-11-02", "2026-11-04", (40, 0), (35, 0), unpaid=1, needs_check=1,
                         last_minutes=None, fee=(150000, 0),
                         paid=(20, 0), free=(14, 0), average=(7500, 0))),
    "old_check": ("이번 주 확인 필요는 0건, 지난주 이전 기록만 밀려 있음 (11월)",
                  stats("2026-11-16", "2026-11-18", (80, 75), (78, 70), unpaid=0, needs_check=0,
                        old_check=2, long_parked=3)),
    "holiday": ("둘째 주 월요일이 있는 주 (1월, 휴점 단정 금지 확인)",
                stats("2027-01-11", "2027-01-13", (90, 85), (88, 80), unpaid=0, needs_check=0)),
    "year_end": ("연말 (12월 20일 이후)",
                 stats("2026-12-21", "2026-12-23", (150, 120), (140, 118), unpaid=3, needs_check=2)),
    "year_end_quiet": ("연말인데 미납·확인 필요 0 (연말 조항만 써야 함)",
                       stats("2026-12-28", "2026-12-30", (90, 85), (88, 80), unpaid=0, needs_check=0)),
    "empty": ("이번 주 기록 0건 (LLM을 부르지 않아야 함)",
              stats("2026-11-30", "2026-11-30", (0, 50), (0, 48), unpaid=0, needs_check=0,
                    peak_hour=None, avg_minutes=None, fee=(0, 400000),
                    paid=(0, 30), free=(0, 18), average=(0, 8900))),
}


# [2] 실패 유형 확인 ====================================================================================

NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")  # Spring의 NUMBER와 같은 규칙
ARTICLE = re.compile(r"제\s?(\d+)조")
CAUSE_WORDS = ["오염", "빗물", "역광", "날씨", "조명", "각도", "먼지", "탓"]
FORMAT_MARKS = ["**", "##", "•"]

CHECKS = {
    "compare_missing": "지난주 비교(대수·%) 누락",
    "no_action_contradiction": "조치를 쓰고도 '조치할 일 없음'",
    "cause_guess": "원인 추측",
    "required_rule_missing": "필수 조항 누락 (미납→제42조, 확인 필요→제101조, 연말→제98조·제10조)",
    "unrelated_rule": "해당 없는 조항 언급",
    "extension_wording": "운영시간 연장을 의무로 쓰거나 세일 기간까지 베껴 씀 (제10조)",
    "congestion_level": "혼잡 단계 판단",
    "holiday_assert": "휴점 단정",
    "unknown_number": "집계에 없는 숫자 (Spring 검증 실패 → 재시도)",
    "sentence_count": "할 일 문장 수 1~4 아님",
    "backlog_missing": "할 일에 확인 필요 전체 건수가 없음",
    "paragraph_count": "문단 3개 아님 (현황, 눈여겨볼 점, 할 일)",
    "format_marks": "목록·굵은 글씨·제목 사용",
    "not_applicable_talk": "해당 없는 조치를 굳이 설명",
    "style_break": "'~입니다'체가 아닌 문장 (지시문 옮겨 적기 포함)",
}

# "~을 쓴다.", "수동 보정한다(제101조)."처럼 '~니다'가 아닌 '~다'로 끝나는 문장
STYLE_BREAK = re.compile(r"[^니]다(?=[.(]|$)")

# "혼잡도 조치는 해당하지 않습니다"처럼 안 할 일을 설명하는 문장
NOT_APPLICABLE = re.compile(r"해당하지 않|주어지지 않|생략합니다|필요가 없|수치는 없")


def numbers_in(text):
    # Spring의 numbersIn(): 쉼표 빼고, 앞의 0 빼기 ("1,200" → "1200", "05" → "5")
    return {re.sub(r"^0+(?=\d)", "", n.replace(",", "")) for n in NUMBER.findall(text)}


def check(report, raw, rules):
    """요약문 하나를 검사해서 {실패 유형: 근거} 를 돌려준다. 비어 있으면 통과."""
    s = WeeklyStats.model_validate(raw)
    found = {}
    cited = set(ARTICLE.findall(report))
    retrieved = {m for r in rules for m in ARTICLE.findall(r["title"])}

    # 지난주 비교: 이번 주 대수는 항상, 지난주가 있고 변했으면 변한 대수와 %까지
    missing = []
    for name, c in (("입차", s.entries), ("출차", s.exits)):
        need = [c.current]
        if c.last > 0 and c.diff != 0:
            need += [abs(c.diff), abs(c.diffPercent)]
        missing += [f"{name} {n}" for n in need if str(n) not in numbers_in(report)]
    if missing:
        found["compare_missing"] = ", ".join(missing)

    needs_check = report_service.all_needs_check(s)
    if "조치할 일은 없습니다" in report and (s.unpaidExits > 0 or needs_check > 0 or cited):
        found["no_action_contradiction"] = "조치 문장과 함께 나옴"

    causes = [w for w in CAUSE_WORDS if w in report]
    if causes:
        found["cause_guess"] = ", ".join(causes)

    need_rules = (["42"] if s.unpaidExits > 0 else []) + (["101"] if needs_check > 0 else [])
    if s.to.month == 12 and s.to.day >= 20:
        need_rules += ["98", "10"]
    if [a for a in need_rules if a not in cited]:
        found["required_rule_missing"] = ", ".join(f"제{a}조" for a in need_rules if a not in cited)

    # 검색되지 않은 조항, 또는 숫자가 0인데 언급한 조항
    unrelated = (cited - retrieved) | ({"42"} & cited if s.unpaidExits == 0 else set()) \
        | ({"101"} & cited if needs_check == 0 else set())
    if unrelated:
        found["unrelated_rule"] = ", ".join(f"제{a}조" for a in sorted(unrelated, key=int))

    # 제10조는 "연장할 수 있다"이므로 의무가 아니고, 세일 기간인지는 집계로 알 수 없다
    extension = re.search(r"연장해야|세일", report)
    if extension:
        found["extension_wording"] = extension.group()

    if re.search(r"\d\s?단계", report):
        found["congestion_level"] = re.search(r".{0,15}\d\s?단계.{0,10}", report).group()

    holiday = re.search(r"휴점(했|하였|일이었)|폐쇄(했|되었|하였)", report)
    if holiday:
        found["holiday_assert"] = holiday.group()

    # Spring findUnknownNumbers()와 같은 방식: 요약 숫자 - (보낸 숫자 + 규정 속 숫자)
    allowed = numbers_in(json.dumps(raw, ensure_ascii=False)) | numbers_in(str(rules))
    unknown = numbers_in(report) - allowed
    if unknown:
        found["unknown_number"] = ", ".join(sorted(unknown, key=float))

    actions = report.split("\n\n", 2)[-1]  # 앞의 두 문단은 코드가 만들므로 AI가 쓴 마지막 문단만 센다
    sentences = len(re.findall(r"[.!?](?=\s|$)", actions))  # "합니다(제42조)."처럼 괄호 뒤에 끝나는 문장도 센다
    if not 1 <= sentences <= 4:
        found["sentence_count"] = f"{sentences}문장"

    # 할 일에는 이번 주 건수가 아니라 밀린 기록까지 더한 전체 건수를 써야 한다
    if needs_check > 0 and str(needs_check) not in re.findall(r"(\d+)건", actions):
        found["backlog_missing"] = f"전체 {needs_check}건"

    paragraphs = len([p for p in re.split(r"\n\s*\n", report.strip()) if p.strip()])
    if paragraphs != 3:
        found["paragraph_count"] = f"{paragraphs}문단"

    marks = [m for m in FORMAT_MARKS if m in report] + (["- 목록"] if re.search(r"^\s*[-*]\s", report, re.M) else [])
    if marks:
        found["format_marks"] = ", ".join(marks)

    talk = NOT_APPLICABLE.search(report)
    if talk:
        found["not_applicable_talk"] = re.search(r"[^.]{0,25}" + re.escape(talk.group()) + r"[^.]{0,10}", report).group().strip()

    style = STYLE_BREAK.search(report)
    if style:
        found["style_break"] = report[max(0, style.start() - 20):style.end() + 1].strip()

    return found


# [3] 생성 실행 ====================================================================================

def use_llm(model, temperature):
    """--model, --temperature를 줬을 때만 report_service의 LLM 설정을 바꾼다 (원래 코드는 그대로)."""
    if model is None and temperature is None:
        return
    import os

    from langchain_google_genai import ChatGoogleGenerativeAI

    options = {"model": model or report_service.MODEL_NAME, "api_key": os.environ["GEMINI_API_KEY"]}
    if temperature is not None:
        options["temperature"] = temperature
    llm = ChatGoogleGenerativeAI(**options)
    report_service.get_llm = lambda: llm  # create_report()가 부르는 get_llm()을 바꿔 끼운다


def run_once(name, raw):
    for attempt in range(3):
        try:
            result = create_report(WeeklyStats.model_validate(raw))
            break
        except Exception as e:  # 한 번 실패해도 나머지는 계속 돌린다
            if "429" in str(e) and attempt < 2:  # 무료 사용량(분당 요청 수) 초과: 잠시 쉬고 다시
                time.sleep(30)
                continue
            return {"case": name, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    if name == "empty":  # 기록 0건은 LLM 없이 정해진 문장이 나와야 한다
        ok = result["report"] == "이번 주 입출차 기록이 아직 없습니다." and not result["rules"]
        return {"case": name, "report": result["report"], "rules": result["rules"],
                "fails": {} if ok else {"empty_not_skipped": "정해진 문장이 아님"}}
    return {"case": name, "report": result["report"], "rules": result["rules"],
            "fails": check(result["report"], raw, result["rules"])}


def evaluate(names, runs, workers):
    jobs = [(name, CASES[name][1]) for name in names for _ in range(1 if name == "empty" else runs)]
    get_embedding(["준비"])  # 임베딩 모델을 미리 불러 둔다 (여러 스레드가 동시에 처음 불러오면 import 오류가 남)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda job: run_once(*job), jobs))


# [4] 검색만 확인 (--search) ====================================================================================

# 검색어 → 나와야 하는 조항 (12/19 측정 기준)
EXPECTED = {
    "미납 차량이 늘었을 때 조치": "42",
    "번호판 수동 보정 방법": "101",
    "혼잡 시간대 유도 요원 배치": "97",
    "정기 휴점일 주차장 폐쇄": "9",
    "방문객이 집중되는 시기": "98",
    "연말 운영시간 연장": "10",
}


def search_report():
    # 모든 검색어가 나오도록 조건을 다 켠 숫자
    every = WeeklyStats.model_validate(stats("2026-12-14", "2026-12-21", (10, 5), (10, 5), unpaid=1, needs_check=1))
    lines = ["| 검색어 | 1등 (점수) | 2등 (점수) | 차이 | 기대 조항 | 결과 |", "|---|---|---|---|---|---|"]
    for question in choose_questions(every):
        top = search_rules(question, limit=3)
        first, second = top[0], top[1]
        gap = round(first["score"] - second["score"], 3)
        expected = EXPECTED.get(question, "?")
        hit = ARTICLE.findall(first["title"]) == [expected]
        passed = first["score"] >= report_service.MIN_SCORE
        result = ("정답" if hit else "오답") + ("" if passed else f", 기준({report_service.MIN_SCORE}) 미달로 버려짐")
        lines.append(f"| {question} | {first['title']} ({first['score']}) | {second['title']} ({second['score']}) "
                     f"| {gap} | 제{expected}조 | {result} |")
    lines.append("")
    lines.append("차이가 작을수록(예: 0.05 미만) 검색어 문구가 조금만 바뀌어도 다른 조항이 1등이 될 수 있어요.")
    return "\n".join(lines)


# [5] 결과 정리 ====================================================================================

def summary(results, names):
    labels = dict(CHECKS, empty_not_skipped="기록 0건인데 LLM 호출", error="실행 오류")
    keys = list(labels)
    lines = ["| 시험 데이터 | 실행 | 통과 | " + " | ".join(labels[k] for k in keys) + " |",
             "|---|---|---|" + "---|" * len(keys)]
    total = Counter()
    for name in names:
        rows = [r for r in results if r["case"] == name]
        count = Counter(k for r in rows for k in r.get("fails", {}))
        count["error"] = sum("error" in r for r in rows)
        passed = sum(not r.get("fails") and "error" not in r for r in rows)
        total.update(count)
        total["runs"] += len(rows)
        total["passed"] += passed
        lines.append(f"| {name} | {len(rows)} | {passed} | " + " | ".join(str(count[k] or "") for k in keys) + " |")
    lines.append(f"| **합계** | {total['runs']} | {total['passed']} | "
                 + " | ".join(str(total[k] or "") for k in keys) + " |")
    return "\n".join(lines)


def details(results):
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"### {i}. {r['case']}")
        if "error" in r:
            lines.append(f"오류: {r['error']}\n")
            continue
        fails = r["fails"]
        lines.append("실패: " + ("; ".join(f"{CHECKS.get(k, k)} ({v})" for k, v in fails.items()) if fails else "없음"))
        lines.append("검색된 조항: " + (", ".join(f"{x['title']} ({x['score']})" for x in r["rules"]) or "없음"))
        lines.append("")
        lines.append(r["report"])
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="AI 주간 리포트 평가")
    parser.add_argument("--runs", type=int, default=10, help="시험 데이터 하나당 생성 횟수 (기본 10)")
    parser.add_argument("--cases", nargs="*", choices=list(CASES), help="돌릴 시험 데이터 (기본: 전부)")
    parser.add_argument("--workers", type=int, default=2, help="동시에 보내는 요청 수 (기본 2, 무료 사용량 초과 방지)")
    parser.add_argument("--temperature", type=float, help="LLM temperature (기본: 코드 설정 그대로)")
    parser.add_argument("--model", help="LLM 모델 이름 (기본: report_service.MODEL_NAME)")
    parser.add_argument("--search", action="store_true", help="검색 점수만 확인 (Gemini 호출 없음)")
    args = parser.parse_args()

    RESULT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.search:
        text = search_report()
        print(text)
        path = RESULT_DIR / f"search_{stamp}.md"
        path.write_text(f"# 검색 점수 확인 ({stamp})\n\n{text}\n", encoding="utf-8")
        print(f"\n저장: {path}")
        return

    use_llm(args.model, args.temperature)
    names = args.cases or list(CASES)
    setting = (f"모델 {args.model or report_service.MODEL_NAME}, temperature "
               f"{args.temperature if args.temperature is not None else '기본값'}, 시험 데이터당 {args.runs}번")
    print(f"평가 시작: {setting}\n")

    results = evaluate(names, args.runs, args.workers)
    table = summary(results, names)
    print(table)

    cases_text = "\n".join(f"- `{n}`: {CASES[n][0]}" for n in names)
    path = RESULT_DIR / f"eval_{stamp}.md"
    path.write_text(f"# 주간 리포트 평가 ({stamp})\n\n{setting}\n\n## 시험 데이터\n{cases_text}\n\n"
                    f"## 요약\n{table}\n\n## 생성 결과\n{details(results)}", encoding="utf-8")
    print(f"\n저장: {path}  (실패한 문장은 이 파일에서 직접 읽어 보세요)")


if __name__ == "__main__":
    main()
