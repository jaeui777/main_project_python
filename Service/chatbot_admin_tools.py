"""관리자 챗봇 업무 도구 (chatbot_service.py 의 랭그래프 에이전트가 사용)

동작 원칙
- 실제 데이터는 Spring Boot 의 기존 API 를 '로그인한 관리자 권한'으로 호출해서만 가져온다.
  (Spring 이 담당 지점·관리자 여부를 검사하므로 다른 지점 데이터는 조회·변경되지 않는다)
- 관리자 토큰은 요청 문맥(_REQUESTS)에만 두고 LLM 메시지·체크포인트에는 넣지 않는다.
- 조회(READ)는 바로 결과를 돌려준다. 계산(합계·증감률 등)은 여기 파이썬 코드가 한다.
- 등록·수정·삭제는 여기서 실행하지 않는다. 실제 값을 확인한 뒤 '확인 카드(변경 요청 JSON)'만 만든다.
  관리자가 화면에서 [확인]을 누르면 Spring 이 다시 검증하고 기존 서비스 로직으로 실행한다.
- ID 는 LLM 이 만들지 않고, 이름(층·구역·회원·차량 번호)을 실제 조회 결과에서 찾아 바꾼다.
"""

import json
import os
import re
import threading
import time as time_module
from datetime import date, datetime, time, timedelta, timezone

import requests
from Service.payment_summary import summarize_payments
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

try:
    from zoneinfo import ZoneInfo
    KST = ZoneInfo("Asia/Seoul")
except Exception:  # tzdata 가 없는 윈도우 환경 대비 (한국은 서머타임이 없어 +9 고정과 같다)
    KST = timezone(timedelta(hours=9), "Asia/Seoul")

SPRING_API_BASE_URL = os.environ.get("SPRING_API_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
SPRING_TIMEOUT = 15
IMAGE_TTL_SECONDS = 30 * 60  # 첨부한 주차면 이미지를 구역 생성에 쓸 수 있는 시간

# 관리자 웹 실제 라우터 경로 (main_project_react/src/App.jsx)
ADMIN_PAGES = {
    '대시보드': '/dashboard',
    '실시간 점유 현황': '/occupancy',
    'CCTV 인식': '/cctv',
    '번호판 매칭': '/admin/vehicle-match',
    '위반 주차': '/violations',
    '전용 구역 현황': '/zones',
    '회원 조회': '/members',
    '등록 차량 목록': '/vehicles',
    '결제 내역': '/payments',
    '주차장 구역 면 관리': '/wook',
    '통계 리포트': '/reports',
    '설정': '/settings',
}
PAGE_ALIASES = {  # 관리자가 자주 쓰는 다른 이름
    '회원관리': '회원 조회', '회원': '회원 조회', '회원목록': '회원 조회',
    '차량': '등록 차량 목록', '차량관리': '등록 차량 목록', '등록차량': '등록 차량 목록',
    '결제': '결제 내역', '정산': '결제 내역', '매출': '결제 내역',
    '위반': '위반 주차', '위반차량': '위반 주차', '확인필요': '위반 주차',
    '점유': '실시간 점유 현황', '주차현황': '실시간 점유 현황', '빈자리': '실시간 점유 현황',
    'cctv': 'CCTV 인식', '번호판': '번호판 매칭', '전용구역': '전용 구역 현황', '전용면': '전용 구역 현황',
    '주차장관리': '주차장 구역 면 관리', '구역관리': '주차장 구역 면 관리', '주차면관리': '주차장 구역 면 관리',
    '층관리': '주차장 구역 면 관리', '리포트': '통계 리포트', '통계': '통계 리포트', '홈': '대시보드',
}

GRADE_LABEL = {'NORMAL': '일반', 'VIP': 'VIP'}
MEMBER_STATUS_LABEL = {'ACTIVE': '활성', 'DORMANT': '휴면', 'WITHDRAWN': '탈퇴'}
RECORD_STATUS_LABEL = {'ENTERED': '입차(자리 찾는 중)', 'PARKED': '주차 중', 'EXITED': '출차', 'NEEDS_CHECK': '확인 필요'}
PAYMENT_STATE_LABEL = {'UNPAID': '미정산', 'PAID': '정산 완료', 'FREE': '무료', None: '미정산'}
PAYMENT_STATUS_LABEL = {'READY': '결제 대기', 'PROCESSING': '승인 중', 'DONE': '결제 완료', 'FAILED': '실패', 'CANCELED': '취소'}
REGISTER_STATUS_LABEL = {'PENDING': '승인 대기', 'APPROVED': '승인', 'REJECTED': '반려'}
BRANCH_STATUS_LABEL = {'OPERATING': '운영', 'PAUSED': '일시 중지', 'CLOSED': '폐점'}
WEEKDAYS = '월화수목금토일'


# =====================================================================
# 1) 요청 문맥 : 한 번의 관리자 질문 동안만 유지 (thread_id 별)
# =====================================================================
_REQUESTS = {}       # thread_id -> {'token', 'actions', 'tables', 'navigate', 'cache'}
_IMAGES = {}         # thread_id -> (이미지 bytes, 저장 시각)
_LOCK = threading.Lock()


def begin_request(thread_id: str, token: str | None, image_bytes: bytes | None = None):
    with _LOCK:
        _REQUESTS[thread_id] = {'token': token, 'actions': [], 'tables': [], 'navigate': None, 'cache': {}}
        if image_bytes:
            _IMAGES[thread_id] = (image_bytes, time_module.time())


def end_request(thread_id: str) -> dict:
    with _LOCK:
        return _REQUESTS.pop(thread_id, None) or {'actions': [], 'tables': [], 'navigate': None}


def forget_thread(thread_id: str):
    with _LOCK:
        _IMAGES.pop(thread_id, None)


def _ctx(config: RunnableConfig) -> dict:
    thread_id = ((config or {}).get('configurable') or {}).get('thread_id')
    ctx = _REQUESTS.get(thread_id)
    if ctx is None:
        raise ToolFailure('관리자 인증 정보가 없습니다. 관리자 웹에서 다시 로그인한 뒤 이용해 주세요.')
    ctx['thread_id'] = thread_id
    return ctx


def _image_for(thread_id: str) -> bytes | None:
    with _LOCK:
        item = _IMAGES.get(thread_id)
        if item and time_module.time() - item[1] <= IMAGE_TTL_SECONDS:
            return item[0]
        _IMAGES.pop(thread_id, None)
        return None


# =====================================================================
# 2) Spring API 호출 (관리자 토큰으로 기존 API 사용)
# =====================================================================
class ToolFailure(Exception):
    """도구 실행 실패 (관리자에게 그대로 안내할 문장)"""


def spring_get(config: RunnableConfig, path: str, params: dict | None = None):
    ctx = _ctx(config)
    if not ctx.get('token'):
        raise ToolFailure('관리자 인증 정보가 없습니다. 관리자 웹에서 다시 로그인한 뒤 이용해 주세요.')
    cache_key = (path, json.dumps(params or {}, sort_keys=True, default=str))
    if cache_key in ctx['cache']:
        return ctx['cache'][cache_key]
    try:
        response = requests.get(SPRING_API_BASE_URL + path, params=params,
                                headers={'Authorization': f"Bearer {ctx['token']}"}, timeout=SPRING_TIMEOUT)
    except requests.RequestException as error:
        raise ToolFailure('업무 서버(Spring)에 연결할 수 없어 실제 데이터를 조회하지 못했습니다.') from error
    if response.status_code >= 400:
        try:
            message = response.json().get('message') or ''
        except ValueError:
            message = ''
        if response.status_code == 401:
            message = message or '로그인이 만료되었습니다. 다시 로그인해 주세요.'
        elif response.status_code == 403:
            message = message or '권한이 없습니다. 담당 지점의 데이터만 다룰 수 있습니다.'
        raise ToolFailure(f'데이터 조회 실패 ({response.status_code}): {message or "업무 서버 오류"}')
    data = response.json() if response.content else None
    ctx['cache'][cache_key] = data
    return data


def _run(func):
    """도구 공통 오류 처리 : 실패를 성공처럼 말하지 않도록 실패 문장을 돌려준다."""
    try:
        return func()
    except ToolFailure as error:
        return f'[실패] {error} (데이터는 변경되지 않았습니다)'
    except Exception as error:  # 예상하지 못한 오류도 관리자에게 실패로 안내
        return f'[실패] 처리 중 오류가 발생했습니다: {type(error).__name__} (데이터는 변경되지 않았습니다)'


def my_context(config: RunnableConfig) -> dict:
    """로그인한 관리자와 담당 지점 (/auth/user → /get_admin → /get_branch)"""
    user = spring_get(config, '/auth/user')
    if not user or user.get('role') != 'ROLE_ADMIN':
        raise ToolFailure('관리자 계정으로 로그인해야 사용할 수 있습니다.')
    admin = spring_get(config, '/get_admin', {'adminId': user['id']})
    branch = spring_get(config, '/get_branch', {'branchId': admin['branchId']})
    return {'adminId': admin['adminId'], 'adminName': admin.get('name'), 'branch': branch}


def add_table(config: RunnableConfig, title: str, columns: list[str], rows: list[list]):
    _ctx(config)['tables'].append({'title': title, 'columns': columns,
                                   'rows': [['' if cell is None else str(cell) for cell in row] for row in rows]})


def propose(config: RunnableConfig, action_type: str, params: dict, title: str, kind: str,
            rows: list[tuple[str, str]], warnings: list[str] | None = None, confirm_label: str = '확인') -> str:
    """변경 요청(확인 카드)을 만든다. 실제 변경은 관리자가 [확인]을 눌러야 Spring 에서 실행된다."""
    card = {'title': title, 'kind': kind, 'confirmLabel': confirm_label,
            'rows': [{'label': label, 'value': '' if value is None else str(value)} for label, value in rows],
            'warnings': warnings or []}
    _ctx(config)['actions'].append({'type': action_type, 'params': params, 'card': card})
    summary = ', '.join(f'{label}: {value}' for label, value in rows)
    return ('[확인 대기] 확인 카드를 화면에 표시했습니다. 아직 데이터는 변경되지 않았습니다. '
            f'관리자가 카드의 [{confirm_label}] 버튼을 눌러야 실제로 처리됩니다. 카드 내용 - {title} / {summary}'
            + (f' / 주의: {" ".join(warnings)}' if warnings else ''))


# =====================================================================
# 3) 자연어 값 변환 (날짜·시간·번호판·층·구역) — 한국 시간 기준
# =====================================================================
def now_kst() -> datetime:
    return datetime.now(KST)


def today_kst() -> date:
    return now_kst().date()


def week_start(day: date) -> date:
    return day - timedelta(days=day.weekday())  # 월요일


def date_label(day: date) -> str:
    return f'{day.isoformat()}({WEEKDAYS[day.weekday()]})'


def parse_date(text: str) -> date:
    """오늘·어제·그제, 2026-12-15, 2026.12.15, 2026년 12월 15일, 12월 15일, 12/15 → date"""
    value = (text or '').strip().replace(' ', '')
    today = today_kst()
    relative = {'오늘': 0, '금일': 0, '어제': 1, '전일': 1, '그제': 2, '그저께': 2, '엊그제': 2}
    for word, days in relative.items():
        if value == word or value.startswith(word):
            return today - timedelta(days=days)
    match = re.fullmatch(r'(\d{4})[-./년](\d{1,2})[-./월](\d{1,2})일?', value)
    if match:
        year, month, day = map(int, match.groups())
    else:
        match = re.fullmatch(r'(\d{1,2})[-./월](\d{1,2})일?', value)
        if not match:
            raise ToolFailure(f"'{text}' 을(를) 날짜로 이해하지 못했습니다. 예) 오늘, 어제, 12월 15일, 2026-12-15")
        month, day = map(int, match.groups())
        year = today.year
        try:
            if date(year, month, day) > today:  # 연도 없이 미래 날짜를 말하면 작년으로 본다
                year -= 1
        except ValueError:
            pass
    try:
        return date(year, month, day)
    except ValueError as error:
        raise ToolFailure(f"'{text}' 은(는) 존재하지 않는 날짜입니다.") from error


def parse_time(text: str) -> time:
    """오후 9시, 오전 10시 30분, 9시 반, 21:00, 21시, 정오 → time (오전·오후가 없는 1~11시는 되묻는다)"""
    value = (text or '').strip().replace(' ', '')
    if value in ('정오', '낮12시'):
        return time(12, 0)
    if value in ('자정', '밤12시', '0시', '00:00'):
        return time(0, 0)
    meridiem = None
    for word, kind in (('오전', 'am'), ('새벽', 'am'), ('아침', 'am'), ('오후', 'pm'), ('저녁', 'pm'), ('밤', 'pm'), ('낮', 'pm')):
        if value.startswith(word):
            meridiem, value = kind, value[len(word):]
            break
    match = re.fullmatch(r'(\d{1,2}):(\d{2})(?::\d{2})?', value) or re.fullmatch(r'(\d{1,2})시(?:(\d{1,2})분|(반))?', value)
    if not match:
        raise ToolFailure(f"'{text}' 을(를) 시간으로 이해하지 못했습니다. 예) 오후 9시, 오전 10시 30분, 21:00")
    hour = int(match.group(1))
    minute = 30 if (match.lastindex or 0) >= 3 and match.group(3) else int(match.group(2) or 0)
    if hour > 23 or minute > 59:
        raise ToolFailure(f"'{text}' 은(는) 올바른 시간이 아닙니다.")
    if meridiem == 'pm' and hour < 12:
        hour += 12
    elif meridiem == 'am' and hour == 12:
        hour = 0
    elif meridiem is None and ':' not in (text or '') and 1 <= hour <= 11:
        raise ToolFailure(f"'{text}' 이 오전인지 오후인지 알려 주세요. 예) 오전 9시, 오후 9시")
    return time(hour, minute)


def time_label(value) -> str:
    if value is None:
        return '-'
    parsed = value if isinstance(value, time) else time.fromisoformat(str(value))
    return parsed.strftime('%H:%M')


def normalize_plate(text: str) -> str:
    return re.sub(r'\s+', '', text or '')


PLATE_PATTERN = re.compile(r'^\d{2,3}[가-힣]\d{4}$')


def check_plate(text: str) -> str:
    plate = normalize_plate(text)
    if not PLATE_PATTERN.match(plate):
        raise ToolFailure(f"'{text}' 은(는) 올바른 차량 번호 형식이 아닙니다. 예) 12가3456, 123가4567")
    return plate


def normalize_floor(text: str) -> str:
    value = re.sub(r'\s+', '', text or '').upper()
    value = re.sub(r'층$', '', value)
    match = re.fullmatch(r'지하(\d+)', value)
    if match:
        value = f'B{match.group(1)}'
    return value


def normalize_zone(text: str) -> str:
    value = re.sub(r'\s+', '', text or '').upper()
    return re.sub(r'(구역|존|ZONE)$', '', value) or value


def won(amount) -> str:
    return f'{int(amount or 0):,}원'


def fmt_dt(value) -> str:
    if not value:
        return '-'
    try:  # '11-23' 처럼 쓰면 LLM 이 월·일을 헷갈릴 수 있어 '11월 23일 12:20' 형식으로 쓴다.
        parsed = datetime.fromisoformat(str(value))
        return f'{parsed.month}월 {parsed.day}일 {parsed:%H:%M}'
    except ValueError:
        return str(value)


def diff_text(current, last, unit='건') -> str:
    if current is None or last is None:
        return '-'
    diff = current - last
    sign = '+' if diff > 0 else ''
    percent = '비교 불가(지난주 0)' if last == 0 else f'{sign}{round(diff * 100 / last)}%'
    return f'{sign}{diff:,}{unit} ({percent})'


# =====================================================================
# 4) 이름 → 실제 ID 변환 (층·구역·주차면 위치)
# =====================================================================
def find_floor(config: RunnableConfig, branch_id: int, floor_name: str) -> dict:
    floors = spring_get(config, '/get_floorAll', {'branchId': branch_id}) or []
    target = normalize_floor(floor_name)
    for floor in floors:
        if normalize_floor(floor['floorName']) == target:
            return floor
    names = ', '.join(floor['floorName'] for floor in floors) or '없음'
    raise ToolFailure(f"'{floor_name}' 층을 찾을 수 없습니다. 등록된 층: {names}")


def find_zone(config: RunnableConfig, floor: dict, zone_name: str) -> dict:
    zones = spring_get(config, '/get_zone', {'floorId': floor['floorId']}) or []
    target = normalize_zone(zone_name)
    for zone in zones:
        if normalize_zone(zone['zoneName']) == target:
            return zone
    names = ', '.join(zone['zoneName'] for zone in zones) or '없음'
    raise ToolFailure(f"{floor['floorName']}층에서 '{zone_name}' 구역을 찾을 수 없습니다. 등록된 구역: {names}")


def seat_locations(config: RunnableConfig, branch_id: int) -> dict:
    """seatId → 'B1 A구역 A-03' (층 → 구역 → 주차면 순서로 실제 조회)"""
    locations = {}
    for floor in spring_get(config, '/get_floorAll', {'branchId': branch_id}) or []:
        for zone in spring_get(config, '/get_zone', {'floorId': floor['floorId']}) or []:
            for seat in spring_get(config, '/get_seats', {'zoneId': zone['zoneId']}) or []:
                locations[seat['seatId']] = f"{floor['floorName']} {zone['zoneName']}구역 {seat['seatNo']}"
    return locations


MAX_PERIOD_DAYS = 92      # 기간 조회 최대 일수 (결제는 하루씩 조회하므로 너무 길면 느려진다)
RECORD_API_DAYS = 31      # Spring /get_recordAll 이 한 번에 허용하는 최대 일수
MAX_TABLE_RECORDS = 200   # 채팅 표에 표시할 최대 기록 수


def parse_month(text: str) -> tuple[date, date] | None:
    """11월, 2026년 11월, 2026-11, 이번 달, 지난달 → (1일, 말일). 월 표현이 아니면 None"""
    value = re.sub(r'\s+', '', text or '')
    today = today_kst()
    if value in ('이번달', '이달', '당월'):
        year, month = today.year, today.month
    elif value in ('지난달', '저번달', '전월'):
        last = today.replace(day=1) - timedelta(days=1)
        year, month = last.year, last.month
    else:
        match = re.fullmatch(r'(?:(\d{4})년|(작년|올해))?(\d{1,2})월(?:달)?', value) or re.fullmatch(r'(\d{4})()[-./](\d{1,2})', value)
        if not match:
            return None
        month = int(match.group(3))
        if not 1 <= month <= 12:
            raise ToolFailure(f"'{text}' 은(는) 존재하지 않는 달입니다.")
        if match.group(1):
            year = int(match.group(1))
        elif match.group(2):
            year = today.year - (match.group(2) == '작년')
        else:  # 연도 없이 아직 오지 않은 달을 말하면 작년으로 본다
            year = today.year - (month > today.month)
    start = date(year, month, 1)
    next_month = (start + timedelta(days=31)).replace(day=1)
    return start, next_month - timedelta(days=1)


def parse_period(start_text: str, end_text: str = '') -> tuple[date, date]:
    """시작·종료 표현 → (시작일, 종료일). 종료가 비면 시작 표현의 하루 또는 한 달 전체. 미래는 오늘까지로 자른다."""
    first = parse_month(start_text) or (parse_date(start_text),) * 2
    last = (parse_month(end_text) or (parse_date(end_text),) * 2) if (end_text or '').strip() else first
    start, end = first[0], min(last[1], today_kst())
    if start > today_kst():
        raise ToolFailure('아직 오지 않은 기간은 조회할 수 없습니다.')
    if start > end:
        raise ToolFailure('조회 시작일이 종료일보다 늦습니다.')
    if (end - start).days >= MAX_PERIOD_DAYS:
        raise ToolFailure(f'한 번에 최대 {MAX_PERIOD_DAYS}일까지 조회할 수 있습니다. 기간을 나누어 요청해 주세요.')
    return start, end


def fetch_records(config: RunnableConfig, start: date, end: date) -> list[dict]:
    """담당 지점의 주차 기록 (입차 시각 기준, 빠른 순). Spring 제한에 맞춰 31일씩 나누어 조회한다."""
    records = []
    while start <= end:
        until = min(start + timedelta(days=RECORD_API_DAYS - 1), end)
        records += spring_get(config, '/get_recordAll', {'from': start.isoformat(), 'to': until.isoformat()}) or []
        start = until + timedelta(days=1)
    return sorted(records, key=lambda r: r.get('entryTime') or '')


def record_row(record: dict, locations: dict) -> list[str]:
    """표 한 줄: 입차, 출차, 위치, 상태, 정산, 요금"""
    return [fmt_dt(record.get('entryTime')), fmt_dt(record.get('exitTime')),
            locations.get(record.get('seatId'), '미확인' if record.get('seatId') else '-'),
            RECORD_STATUS_LABEL.get(record.get('status'), record.get('status')),
            PAYMENT_STATE_LABEL.get(record.get('paymentState'), record.get('paymentState')),
            won(record['feeAmount']) if record.get('feeAmount') is not None else '-']


def mask_phone(phone: str | None) -> str:
    digits = re.sub(r'\D', '', phone or '')
    return f'{digits[:3]}-****-{digits[-4:]}' if len(digits) >= 8 else '-'


# =====================================================================
# 5) READ 도구
# =====================================================================
@tool
def get_branch_info(config: RunnableConfig) -> str:
    """로그인한 관리자의 담당 지점 정보(지점명, 주소, 운영 시작·종료 시간, 운영 상태)를 조회할 때 사용합니다.
    예) '우리 지점 운영 시간 알려줘', '지금 운영 중이야?', '강남점 몇 시에 닫아?'."""
    def work():
        me = my_context(config)
        branch = me['branch']
        add_table(config, f"{branch['name']} 지점 정보", ['지점', '주소', '운영 시간', '상태'],
                  [[branch['name'], branch.get('address') or '-',
                    f"{time_label(branch['openTime'])} ~ {time_label(branch['closeTime'])}",
                    BRANCH_STATUS_LABEL.get(branch['status'], branch['status'])]])
        return (f"담당 지점: {branch['name']} (코드 {branch['branchCode']}), 주소: {branch.get('address') or '-'}, "
                f"운영 시간: {time_label(branch['openTime'])} ~ {time_label(branch['closeTime'])}, "
                f"상태: {BRANCH_STATUS_LABEL.get(branch['status'], branch['status'])}")
    return _run(work)


@tool
def get_weekly_report(config: RunnableConfig) -> str:
    """이번 주 주차장 운영 현황을 분석하거나 지난주와 비교할 때 사용합니다.
    예) '이번 주 운영 현황 분석해줘', '지난주와 비교해서 이번 주 상황 알려줘', '주간 리포트'.
    입차·출차 수와 증감, 가장 붐빈 시간대, 평균 주차 시간, 미정산 출차, 확인 필요(위반 의심) 건수,
    현재 점유율, 이번 주/지난주 결제 금액을 실제 DB 에서 조회해 계산된 값으로 돌려줍니다."""
    def work():
        me = my_context(config)
        stats = spring_get(config, '/get_weeklyStats')
        dash = spring_get(config, '/get_dashboard', {'period': 'today'})
        today = today_kst()
        this_start = week_start(today)
        last_start = this_start - timedelta(days=7)

        def payment_sum(start: date, days: int):
            payments = []
            for offset in range(days):
                payments.extend(spring_get(config, '/get_paymentAll',
                    {'date': (start + timedelta(days=offset)).isoformat()}) or [])
            return summarize_payments(payments)

        days = (today - this_start).days + 1
        pay_now = payment_sum(this_start, days)
        pay_last = payment_sum(last_start, days)
        seat = dash.get('seat') or {}
        total_seats = seat.get('total') or 0
        occupancy = f"{round((seat.get('occupied') or 0) * 100 / total_seats)}%" if total_seats else '주차면 없음'
        entries, exits = stats['entries'], stats['exits']
        peak = f"{stats['peakHour']}시대 ({stats['peakHourEntries']}건)" if stats.get('peakHour') is not None else '기록 없음'
        avg = f"{stats['avgParkedMinutes']}분" if stats.get('avgParkedMinutes') is not None else '출차 기록 없음'

        rows = [
            ['입차 수', f"{entries['current']:,}건", f"{entries['last']:,}건", diff_text(entries['current'], entries['last'])],
            ['출차 수', f"{exits['current']:,}건", f"{exits['last']:,}건", diff_text(exits['current'], exits['last'])],
            ['결제 완료 금액', won(pay_now['total']), won(pay_last['total']), diff_text(pay_now['total'], pay_last['total'], '원')],
            ['결제 완료 건수', f"{pay_now['count']:,}건", f"{pay_last['count']:,}건", diff_text(pay_now['count'], pay_last['count'])],
            ['쿠폰 할인액(매출 제외)', won(pay_now['discount']), won(pay_last['discount']), diff_text(pay_now['discount'], pay_last['discount'], '원')],
            ['쿠폰 정산 건수', f"{pay_now['coupon_count']:,}건", f"{pay_last['coupon_count']:,}건", diff_text(pay_now['coupon_count'], pay_last['coupon_count'])],
            ['결제 실패/취소', f"{pay_now['failed']}/{pay_now['canceled']}건", f"{pay_last['failed']}/{pay_last['canceled']}건", '-'],
            ['가장 붐빈 입차 시간대', peak, '-', '-'],
            ['평균 주차 시간(출차 기준)', avg, '-', '-'],
            ['미정산 출차', f"{stats['unpaidExits']:,}건", '-', '-'],
            ['확인 필요(이번 주 입차 중)', f"{stats['needsCheck']:,}건", '-', '-'],
            ['현재 점유율', f"{occupancy} ({seat.get('occupied', 0)}/{total_seats}면)", '-', '-'],
        ]
        period = f"이번 주 {date_label(this_start)} ~ 지금 / 지난주 {date_label(last_start)} ~ 같은 요일·시각"
        add_table(config, f"{me['branch']['name']} 주간 운영 현황 ({period})", ['항목', '이번 주', '지난주', '증감'], rows)
        lines = [f"지점: {me['branch']['name']}", f"기간: {period}",
                 '결제 금액은 실결제액만 매출로 합산. 완료 건수에는 무료쿠폰 0원 정산도 포함. 결제 요청 생성일 기준, 같은 요일 수(일 단위)로 비교'] + \
                [f'{r[0]}: 이번 주 {r[1]}, 지난주 {r[2]}, 증감 {r[3]}' for r in rows]
        return '\n'.join(lines)
    return _run(work)


@tool
def get_remaining_seats(floor_name: str = '', zone_name: str = '', config: RunnableConfig = None) -> str:
    """지금 남은 주차면(빈자리)을 조회할 때 사용합니다. 로그인한 관리자의 담당 지점 기준입니다.
    예) '지금 빈자리 몇 개야?', '주차 가능한 공간 알려줘', 'B2층 빈자리', 'B1층 A구역 남은 자리'.
    floor_name: 층 이름(예: 'B2', 'B2층', '지하 2층'). 지점 전체면 빈 문자열.
    zone_name: 구역 이름(예: 'A', 'A구역'). 층 전체면 빈 문자열. 구역을 주면 층도 반드시 필요합니다.
    사용 중지된 층·구역·주차면은 기존 대시보드와 같이 집계에서 제외됩니다."""
    def work():
        me = my_context(config)
        branch = me['branch']
        dash = spring_get(config, '/get_dashboard', {'period': 'today'})
        remain = spring_get(config, '/get_remainSeats', {'branchId': branch['branchId']})
        notice = '' if branch['status'] == 'OPERATING' else \
            f" (지점 상태가 '{BRANCH_STATUS_LABEL.get(branch['status'])}'이라 주차 가능 잔여면은 0으로 집계됩니다)"

        if zone_name and not floor_name:
            raise ToolFailure('구역을 조회하려면 층 이름도 알려 주세요. 예) B1층 A구역')
        if zone_name:
            floor = find_floor(config, branch['branchId'], floor_name)
            zone = find_zone(config, floor, zone_name)
            if not floor.get('active') or not zone.get('active'):
                return f"{floor['floorName']}층 {zone['zoneName']}구역은 사용 중지 상태라 주차 가능 면에서 제외됩니다."
            seats = [s for s in spring_get(config, '/get_seats', {'zoneId': zone['zoneId']}) or [] if s.get('active')]
            empty = [s['seatNo'] for s in seats if s.get('occupancyStatus') == 'EMPTY']
            occupied = sum(1 for s in seats if s.get('occupancyStatus') == 'OCCUPIED')
            unknown = len(seats) - len(empty) - occupied
            add_table(config, f"{floor['floorName']}층 {zone['zoneName']}구역 주차면", ['전체', '사용 중', '빈자리', '확인 불가'],
                      [[len(seats), occupied, len(empty), unknown]])
            return (f"{branch['name']} {floor['floorName']}층 {zone['zoneName']}구역: 전체 {len(seats)}면, 사용 중 {occupied}면, "
                    f"빈자리 {len(empty)}면, 확인 불가 {unknown}면. 빈자리 번호: {', '.join(empty) or '없음'}{notice}")

        floors = dash.get('floors') or []
        if floor_name:
            target = normalize_floor(floor_name)
            matched = [f for f in floors if normalize_floor(f['floorName']) == target]
            if not matched:
                find_floor(config, branch['branchId'], floor_name)  # 층이 아예 없으면 등록된 층 목록을 안내
                return f"{floor_name} 층은 사용 중지 상태라 주차 가능 면에서 제외됩니다."
            floors = matched
        rows = [[f['floorName'], f['total'], f['occupied'], f['empty'], f['unknown']] for f in floors]
        if not floor_name:
            seat = dash.get('seat') or {}
            rows.append(['합계', seat.get('total', 0), seat.get('occupied', 0), seat.get('empty', 0), seat.get('unknown', 0)])
        add_table(config, f"{branch['name']} 실시간 주차면 현황", ['층', '전체', '사용 중', '빈자리', '확인 불가'], rows)
        lines = [f'{r[0]}: 전체 {r[1]}면, 사용 중 {r[2]}면, 빈자리 {r[3]}면, 확인 불가 {r[4]}면' for r in rows]
        if not floor_name:
            lines.append(f'주차 가능 잔여면(운영 중 지점 기준, /get_remainSeats): {remain["remainingSeats"]}면{notice}')
        return f"{branch['name']} 실시간 주차면 현황\n" + '\n'.join(lines)
    return _run(work)


@tool
def get_vehicle_records(plate_number: str, start_date: str = '', end_date: str = '',
                        config: RunnableConfig = None) -> str:
    """특정 차량 번호의 입출차(주차) 기록을 조회할 때 사용합니다. 기본 기간은 이번 주 월요일 ~ 오늘입니다.
    예) '123가4567 차량의 이번 주 입출차 기록', '12가3456 이번 주에 언제 방문했어?'.
    plate_number: 차량 번호(띄어쓰기는 자동 무시, 예: '12가3456').
    start_date, end_date: 기간을 직접 말한 경우만 '11월', '지난달', '어제', '12월 15일', '2026-12-15' 형식으로 전달. 이번 주면 둘 다 빈 문자열.
    한 달 또는 하루만이면 end_date 는 빈 문자열, '12월 1일부터 지금까지'면 end_date 는 '오늘'."""
    def work():
        plate = check_plate(plate_number)
        me = my_context(config)
        today = today_kst()
        start, end = parse_period(start_date or week_start(today).isoformat(),
                                  end_date or ('' if start_date else today.isoformat()))
        records = fetch_records(config, start, end)
        mine = [r for r in records if normalize_plate(r.get('plateNumber')) == plate]
        period = f'{date_label(start)} ~ {date_label(end)}'
        if not mine:
            return (f"{plate} 차량의 {me['branch']['name']} 입출차 기록이 {period} 기간에 없습니다. "
                    '(입차 시각 기준, 담당 지점 기록만 조회됩니다)')
        locations = seat_locations(config, me['branch']['branchId']) if any(r.get('seatId') for r in mine) else {}
        rows = [record_row(r, locations) for r in mine]
        add_table(config, f'{plate} 입출차 기록 ({period})', ['입차', '출차', '위치', '상태', '정산', '요금'], rows)
        lines = [f'입차 {r[0]} / 출차 {r[1]} / 위치 {r[2]} / 상태 {r[3]} / 정산 {r[4]} / 요금 {r[5]}' for r in rows]
        return f"{plate} 차량 {me['branch']['name']} 기록 {len(rows)}건 ({period}, 입차 시각 기준)\n" + '\n'.join(lines)
    return _run(work)


@tool
def get_period_report(start_date: str, end_date: str = '', config: RunnableConfig = None) -> str:
    """특정 달이나 기간의 운영 현황(입차·출차 수, 매출, 평균 주차 시간, 붐비는 시간대, 날짜별 내역)을 조회할 때 사용합니다.
    예) '11월 데이터 보여줘', '지난달 매출', '11월 1일부터 15일까지 현황', '10월부터 11월까지 비교'.
    start_date: '11월', '2026년 11월', '지난달', '이번 달', '11월 1일', '2026-11-01' 처럼 말한 표현 그대로.
    end_date: 기간의 끝('11월 15일', '11월' 등). 한 달 또는 하루만 조회하면 빈 문자열. 한 번에 최대 92일.
    '이번 주'와 '지난주' 비교는 get_weekly_report 를 사용합니다."""
    def work():
        start, end = parse_period(start_date, end_date)
        me = my_context(config)
        records = fetch_records(config, start, end)
        days = {}
        day = start
        while day <= end:
            summary = summarize_payments(spring_get(config, '/get_paymentAll', {'date': day.isoformat()}))
            days[day.isoformat()] = {'entries': 0, 'paid': summary['count'], 'amount': summary['total'],
                                   'discount': summary['discount'], 'coupon_count': summary['coupon_count']}
            day += timedelta(days=1)
        hours, minutes = {}, []
        for r in records:
            entry = datetime.fromisoformat(r['entryTime'])
            days[entry.date().isoformat()]['entries'] += 1
            hours[entry.hour] = hours.get(entry.hour, 0) + 1
            if r.get('exitTime'):
                minutes.append((datetime.fromisoformat(r['exitTime']) - entry).total_seconds() / 60)
        period = f'{date_label(start)} ~ {date_label(end)}'
        paid, amount = sum(d['paid'] for d in days.values()), sum(d['amount'] for d in days.values())
        if not records and not paid:
            return f"{me['branch']['name']} {period} 기간에는 주차 기록과 결제 완료 내역이 없습니다."
        peak = min(hours, key=lambda h: (-hours[h], h)) if hours else None
        unpaid = sum(1 for r in records if r.get('exitTime') and r.get('feeAmount') is not None and r.get('paymentState') == 'UNPAID')
        rows = [['입차', f'{len(records):,}건'],
                ['그중 출차 완료', f'{len(minutes):,}건'],
                ['결제 완료 금액', won(amount)],
                ['결제 완료 건수', f'{paid:,}건'],
                ['쿠폰 할인액(매출 제외)', won(sum(d['discount'] for d in days.values()))],
                ['쿠폰 정산 건수', f"{sum(d['coupon_count'] for d in days.values()):,}건"],
                ['가장 붐빈 입차 시간대', f'{peak}시대 ({hours[peak]}건)' if hours else '기록 없음'],
                ['평균 주차 시간', f'{round(sum(minutes) / len(minutes))}분' if minutes else '출차 기록 없음'],
                ['미정산 출차', f'{unpaid:,}건'],
                ['확인 필요', f"{sum(1 for r in records if r.get('status') == 'NEEDS_CHECK'):,}건"]]
        add_table(config, f"{me['branch']['name']} 운영 현황 ({period})", ['항목', '값'], rows)
        daily = [[date_label(date.fromisoformat(key)), f"{d['entries']}건", f"{d['paid']}건", won(d['amount'])]
                 for key, d in days.items() if d['entries'] or d['paid']]
        add_table(config, '날짜별 내역 (기록이 있는 날)', ['날짜', '입차', '결제 완료', '결제 금액'], daily)
        return '\n'.join([f"{me['branch']['name']} {period} (주차 기록은 입차 시각, 결제는 요청 생성일 기준. 매출은 실결제액, 완료 건수에는 0원 쿠폰 정산 포함)"]
                         + [f'{r[0]}: {r[1]}' for r in rows]
                         + ['날짜별:'] + [f'{r[0]} 입차 {r[1]}, 결제 {r[2]} {r[3]}' for r in daily])
    return _run(work)


@tool
def get_parking_records(start_date: str, end_date: str = '', config: RunnableConfig = None) -> str:
    """특정 달이나 기간의 전체 차량 입출차 기록 '목록'을 보여줄 때 사용합니다. 차량 번호를 몰라도 됩니다.
    예) '11월 입출차 기록 다 보여줘', '11월 20일 들어온 차량 목록'. 차량 하나만 찾으면 get_vehicle_records 를 사용합니다.
    start_date, end_date: get_period_report 와 같은 형식. 한 달 또는 하루만이면 end_date 는 빈 문자열."""
    def work():
        start, end = parse_period(start_date, end_date)
        me = my_context(config)
        records = fetch_records(config, start, end)
        period = f'{date_label(start)} ~ {date_label(end)}'
        if not records:
            return f"{me['branch']['name']} {period} 기간에 입출차 기록이 없습니다. (입차 시각 기준)"
        shown = records[:MAX_TABLE_RECORDS]
        locations = seat_locations(config, me['branch']['branchId']) if any(r.get('seatId') for r in shown) else {}
        limit = f', 처음 {len(shown)}건만 표시' if len(shown) < len(records) else ''
        add_table(config, f"{me['branch']['name']} 입출차 기록 ({period}, 전체 {len(records)}건{limit})",
                  ['차량 번호', '입차', '출차', '위치', '상태', '정산', '요금'],
                  [[r.get('plateNumber') or '-', *record_row(r, locations)] for r in shown])
        return (f"{me['branch']['name']} {period} 입출차 기록 전체 {len(records)}건 중 {len(shown)}건을 화면 표에 표시했습니다."
                + (' 나머지는 기간을 나누어 요청하면 볼 수 있다고 안내하세요.' if limit else ''))
    return _run(work)


@tool
def get_daily_payment_total(date_text: str, config: RunnableConfig = None) -> str:
    """특정 날짜의 결제 금액(매출)과 결제 건수를 조회할 때 사용합니다. 담당 지점 기준입니다.
    예) '12월 15일 총결제 금액', '어제 매출 얼마야?', '오늘 결제된 금액'.
    date_text: '오늘', '어제', '12월 15일', '2026-12-15' 처럼 관리자가 말한 날짜 표현 그대로.
    결제 완료(DONE)만 매출로 합산하고 대기·승인 중·실패·취소는 따로 셉니다."""
    def work():
        day = parse_date(date_text)
        me = my_context(config)
        payments = spring_get(config, '/get_paymentAll', {'date': day.isoformat()}) or []
        groups = {status: {'count': 0, 'amount': 0} for status in PAYMENT_STATUS_LABEL}
        for payment in payments:
            group = groups.setdefault(payment.get('status'), {'count': 0, 'amount': 0})
            group['count'] += 1
            group['amount'] += int(payment.get('amount') or 0)
        rows = [[PAYMENT_STATUS_LABEL.get(status, status), f"{g['count']}건", won(g['amount'])]
                for status, g in groups.items() if g['count']]
        done = groups['DONE']
        summary = summarize_payments(payments)
        rows.extend([['쿠폰 정산(완료 건수에 포함)', f"{summary['coupon_count']}건", won(0)],
                     ['쿠폰 할인(매출 제외)', '-', won(summary['discount'])]])
        if rows:
            add_table(config, f"{me['branch']['name']} {date_label(day)} 결제 현황", ['상태', '건수', '금액'], rows)
        detail = ', '.join(f'{r[0]} {r[1]}({r[2]})' for r in rows) or '결제 내역 없음'
        return (f"{me['branch']['name']} {date_label(day)} 총결제 금액(결제 완료 기준): {won(done['amount'])}, "
                f"결제 완료 {done['count']}건. 상태별: {detail}. (결제 요청 생성 시각 기준. 매출은 DONE의 실결제액만 합산하며, 할인액은 매출에서 제외. 완료 건수에는 무료쿠폰 0원 정산 포함)")
    return _run(work)


# =====================================================================
# 6) CREATE / UPDATE / DELETE 도구 — 확인 카드만 만든다 (실행은 관리자 확인 후 Spring)
# =====================================================================
@tool
def create_zone(floor_name: str, zone_name: str, without_image: bool = False,
                config: RunnableConfig = None) -> str:
    """새 주차 구역을 만들 때 사용합니다. 첨부한 주차장 사진이 있으면 사진에서 주차면을 인식해 함께 등록합니다.
    예) '해당 이미지를 B3에 C구역으로 추가해줘', 'B2층에 D구역 만들어줘'.
    floor_name: 이미 등록된 층 이름(예: 'B3'). zone_name: 새 구역 이름(예: 'C', 1~10자).
    구역 이름을 말하지 않았으면 이 도구를 부르지 말고 관리자에게 먼저 물어보세요.
    without_image: 관리자가 사진 없이 구역만 만들라고 한 경우에만 True.
    실제 생성은 하지 않고 확인 카드를 만듭니다."""
    def work():
        me = my_context(config)
        ctx = _ctx(config)
        floor = find_floor(config, me['branch']['branchId'], floor_name)
        name = normalize_zone(zone_name)
        if not name or len(name) > 10:
            raise ToolFailure('구역 이름은 1~10자여야 합니다.')
        for zone in spring_get(config, '/get_zone', {'floorId': floor['floorId']}) or []:
            if normalize_zone(zone['zoneName']) == name:
                state = '사용 중' if zone.get('active') else '사용 중지'
                return f"{floor['floorName']}층에 이미 '{zone['zoneName']}' 구역이 있습니다({state}). 새로 만들지 않았습니다."
        seat_nos = []
        warnings = []
        image = None if without_image else _image_for(ctx['thread_id'])
        if image:
            from Service import parking_seat_service  # YOLO 모델은 구역 생성 요청 때만 불러온다
            try:
                detected = parking_seat_service.detect_parking_spaces_bytes(image)
            except (FileNotFoundError, ValueError) as error:
                raise ToolFailure(f'첨부 이미지에서 주차면을 인식하지 못했습니다: {error}') from error
            except ImportError as error:  # ultralytics·torch 가 설치되지 않은 서버
                raise ToolFailure(f'주차면 인식 모델을 실행할 수 없습니다(서버에 {error.name or "YOLO"} 패키지 미설치). '
                                  '사진 없이 구역만 만들지 알려 주세요.') from error
            for bay in (detected.get('left') or []) + (detected.get('right') or []):
                padded = f"{int(bay['id']):02d}"
                prefixed = f'{name}-{padded}'
                seat_nos.append(prefixed if len(prefixed) <= 10 else padded)
            if not seat_nos:
                raise ToolFailure('첨부 이미지에서 주차면을 찾지 못했습니다. 다른 사진을 첨부하거나 사진 없이 구역만 만들지 알려 주세요.')
        else:
            warnings.append('첨부된 주차장 사진이 없어 주차면 없이 구역만 생성됩니다. 주차면은 [주차장 · 구역 · 면] 화면에서 추가할 수 있습니다.')
        rows = [('지점', me['branch']['name']), ('층', floor['floorName']), ('구역명', name),
                ('등록할 주차면', f'{len(seat_nos)}개'),
                ('주차면 번호', ', '.join(seat_nos) if seat_nos else '-')]
        if not floor.get('active'):
            warnings.append(f"{floor['floorName']}층은 현재 사용 중지 상태입니다.")
        return propose(config, 'CREATE_ZONE',
                       {'floorId': floor['floorId'], 'floorName': floor['floorName'], 'zoneName': name,
                        'description': None, 'seatNos': seat_nos},
                       '주차 구역 생성', 'CREATE', rows, warnings, '생성 확인')
    return _run(work)


@tool
def update_member_grade(member_keyword: str, grade: str, config: RunnableConfig = None) -> str:
    """회원 등급을 바꿀 때 사용합니다. 예) '홍길동 회원을 VIP 등급으로 변경해줘', 'hong01 회원을 일반 등급으로'.
    member_keyword: 회원 아이디(loginId) 또는 이름. 이름이 같은 회원이 여러 명이면 후보를 보여주고 아이디를 다시 물어보세요.
    grade: 바꿀 등급. 'VIP' 또는 '일반'(NORMAL) 두 가지만 있습니다.
    실제 변경은 하지 않고 확인 카드를 만듭니다."""
    def work():
        key = (grade or '').strip().upper().replace(' ', '')
        target = {'VIP': 'VIP', '브이아이피': 'VIP', 'NORMAL': 'NORMAL', '일반': 'NORMAL', '노멀': 'NORMAL', '기본': 'NORMAL'}.get(key)
        if target is None:
            raise ToolFailure(f"'{grade}' 등급은 없습니다. 회원 등급은 일반(NORMAL), VIP 두 가지입니다.")
        keyword = (member_keyword or '').strip()
        if not keyword:
            raise ToolFailure('등급을 바꿀 회원의 이름이나 아이디를 알려 주세요.')
        members = spring_get(config, '/get_memberAll') or []
        matched = [m for m in members if (m.get('loginId') or '').lower() == keyword.lower()] or \
                  [m for m in members if (m.get('name') or '') == keyword]
        if not matched:
            return f"'{keyword}' 회원을 찾을 수 없습니다. 이름 또는 아이디를 정확히 알려 주세요."
        if len(matched) > 1:
            add_table(config, f"'{keyword}' 회원 후보", ['아이디', '이름', '전화번호', '등급', '상태'],
                      [[m['loginId'], m['name'], mask_phone(m.get('phone')), GRADE_LABEL.get(m['grade']),
                        MEMBER_STATUS_LABEL.get(m['status'])] for m in matched])
            ids = ', '.join(m['loginId'] for m in matched)
            return f"'{keyword}' 이름의 회원이 {len(matched)}명입니다({ids}). 어느 회원인지 아이디로 다시 알려 주세요. 아무것도 변경하지 않았습니다."
        member = matched[0]
        if member['status'] == 'WITHDRAWN':
            return f"{member['name']}({member['loginId']}) 회원은 탈퇴 회원이라 등급을 변경할 수 없습니다."
        if member['grade'] == target:
            return f"{member['name']}({member['loginId']}) 회원은 이미 {GRADE_LABEL[target]} 등급입니다. 변경하지 않았습니다."
        rows = [('회원명', member['name']), ('회원 ID', member['loginId']),
                ('회원 상태', MEMBER_STATUS_LABEL.get(member['status'])),
                ('현재 등급', GRADE_LABEL.get(member['grade'])), ('변경 등급', GRADE_LABEL[target])]
        return propose(config, 'UPDATE_MEMBER_GRADE',
                       {'memberId': member['memberId'], 'loginId': member['loginId'],
                        'beforeGrade': member['grade'], 'afterGrade': target},
                       '회원 등급 변경', 'UPDATE', rows, [], '변경 확인')
    return _run(work)


@tool
def update_branch_hours(open_time: str = '', close_time: str = '', config: RunnableConfig = None) -> str:
    """로그인한 관리자 담당 지점의 운영 시간(상시)을 바꿀 때 사용합니다.
    예) '운영 종료 시간을 오후 9시로', '영업 시작을 오전 10시로', '운영 시간을 오전 9시부터 오후 10시까지로'.
    open_time: 새 시작 시간 표현(예: '오전 10시'), 바꾸지 않으면 빈 문자열.
    close_time: 새 종료 시간 표현(예: '오후 9시'), 바꾸지 않으면 빈 문자열.
    시간은 관리자가 말한 표현 그대로 전달하세요. '9시'처럼 오전·오후가 없으면 임의로 '오후'를 붙이지 말고 그대로 넘기면
    도구가 오전/오후를 되묻습니다. (24시간 표기 '21시', '21:00' 은 그대로 사용 가능)
    '오늘만', '내일 하루만' 같은 일회성 변경은 지원하지 않으므로 이 도구를 부르지 말고 지원하지 않는다고 안내하세요.
    실제 변경은 하지 않고 확인 카드를 만듭니다."""
    def work():
        if not open_time and not close_time:
            raise ToolFailure('바꿀 운영 시작 시간 또는 종료 시간을 알려 주세요.')
        new_open = parse_time(open_time) if open_time else None
        new_close = parse_time(close_time) if close_time else None
        me = my_context(config)
        branch = me['branch']
        before_open, before_close = time.fromisoformat(branch['openTime']), time.fromisoformat(branch['closeTime'])
        after_open, after_close = new_open or before_open, new_close or before_close
        if after_open >= after_close:
            raise ToolFailure(f'운영 시작({time_label(after_open)})이 종료({time_label(after_close)})보다 빨라야 합니다. 자정을 넘는 운영 시간은 지원하지 않습니다.')
        if (after_open, after_close) == (before_open, before_close):
            return f"{branch['name']} 운영 시간은 이미 {time_label(before_open)}~{time_label(before_close)} 입니다. 변경하지 않았습니다."
        rows = [('지점', branch['name']),
                ('현재 운영 시간', f'{time_label(before_open)} ~ {time_label(before_close)}'),
                ('변경 운영 시간', f'{time_label(after_open)} ~ {time_label(after_close)}'),
                ('적용 방식', '상시 변경')]
        return propose(config, 'UPDATE_BRANCH_HOURS',
                       {'branchId': branch['branchId'], 'beforeOpenTime': before_open.isoformat(),
                        'beforeCloseTime': before_close.isoformat(),
                        'openTime': new_open.isoformat() if new_open else None,
                        'closeTime': new_close.isoformat() if new_close else None},
                       '지점 운영 시간 변경', 'UPDATE', rows,
                       ['특정 날짜만 바꾸는 일회성 변경은 지원하지 않으며, 확인하면 이후 계속 적용됩니다.'], '변경 확인')
    return _run(work)


@tool
def deactivate_zone(floor_name: str, zone_name: str, config: RunnableConfig = None) -> str:
    """주차 구역을 사용 중지(비활성화)할 때 사용합니다. 데이터는 삭제하지 않습니다.
    예) 'B2층 A구역을 비활성화해줘', 'B3층 C구역 공사 중이니까 사용 중지해줘'.
    floor_name: 층 이름(예: 'B2'). zone_name: 구역 이름(예: 'A').
    실제 변경은 하지 않고 확인 카드를 만듭니다."""
    def work():
        me = my_context(config)
        floor = find_floor(config, me['branch']['branchId'], floor_name)
        zone = find_zone(config, floor, zone_name)
        if not zone.get('active'):
            return f"{floor['floorName']}층 {zone['zoneName']}구역은 이미 비활성화되어 있습니다. 변경하지 않았습니다."
        seats = spring_get(config, '/get_seats', {'zoneId': zone['zoneId']}) or []
        occupied = sum(1 for s in seats if s.get('occupancyStatus') == 'OCCUPIED')
        warnings = ['비활성화된 구역의 주차면은 잔여면·대시보드 집계에서 제외됩니다. 데이터는 삭제되지 않으며 [주차장 · 구역 · 면] 화면에서 다시 사용으로 바꿀 수 있습니다.']
        if occupied:
            warnings.insert(0, f'현재 이 구역에 점유 중인 주차면이 {occupied}개 있습니다. 기존 정책상 비활성화는 가능하며 주차 기록은 그대로 유지됩니다.')
        rows = [('지점', me['branch']['name']), ('층', floor['floorName']), ('구역', zone['zoneName']),
                ('주차면 수', f'{len(seats)}면'), ('현재 점유', f'{occupied}면'),
                ('현재 상태', '사용 중'), ('변경 상태', '사용 중지(비활성화)')]
        return propose(config, 'DEACTIVATE_ZONE',
                       {'zoneId': zone['zoneId'], 'floorName': floor['floorName'], 'zoneName': zone['zoneName']},
                       '주차 구역 비활성화', 'UPDATE', rows, warnings, '비활성화 확인')
    return _run(work)


@tool
def delete_chat_history(config: RunnableConfig = None) -> str:
    """관리자 본인의 챗봇 대화 기록을 모두 지울 때 사용합니다.
    예) '현재 대화 기록 삭제해줘', '지금까지 나눈 대화 초기화해줘'.
    실제 삭제는 하지 않고 확인 카드를 만듭니다. 다른 관리자의 대화는 삭제할 수 없습니다."""
    def work():
        _ctx(config)
        rows = [('삭제 대상', '로그인한 관리자 본인의 챗봇 대화 전체'), ('영향', '대화 기억(체크포인트)과 채팅 화면이 초기화됩니다')]
        return propose(config, 'RESET_CHAT', {}, '챗봇 대화 기록 삭제', 'DELETE', rows,
                       ['삭제한 대화는 복구할 수 없습니다. 업무 데이터(회원·차량·주차 기록)는 삭제되지 않습니다.'], '삭제 확인')
    return _run(work)


@tool
def delete_registered_vehicle(plate_number: str, member_keyword: str = '', config: RunnableConfig = None) -> str:
    """차량 등록 정보를 삭제(회원과 차량의 등록 관계 해제)할 때 사용합니다.
    예) '123가4567 차량 등록 정보를 삭제해줘', '12가3456 차량 등록을 해제해줘'.
    차량 자체·입출차 기록·결제 기록·회원 정보는 지우지 않고 등록 관계만 해제합니다.
    plate_number: 차량 번호(띄어쓰기 무시). member_keyword: 같은 차량이 여러 회원에게 등록된 경우에만 회원 아이디나 이름.
    실제 삭제는 하지 않고 확인 카드를 만듭니다."""
    def work():
        plate = check_plate(plate_number)
        registers = [r for r in (spring_get(config, '/get_registerAll') or []) if normalize_plate(r.get('plateNumber')) == plate]
        if member_keyword:
            keyword = member_keyword.strip()
            registers = [r for r in registers
                         if (r.get('loginId') or '').lower() == keyword.lower() or r.get('memberName') == keyword]
        if not registers:
            return f'{plate} 차량의 회원 등록 정보가 없습니다' + (f" ('{member_keyword}' 회원 기준)" if member_keyword else '') + '. 변경하지 않았습니다.'
        if len(registers) > 1:
            add_table(config, f'{plate} 등록 회원 후보', ['회원 아이디', '회원명', '등록 상태', '등록일'],
                      [[r['loginId'], r['memberName'], REGISTER_STATUS_LABEL.get(r['status']), fmt_dt(r.get('registeredAt'))]
                       for r in registers])
            return f'{plate} 차량이 {len(registers)}명의 회원에게 등록되어 있습니다. 어느 회원의 등록을 해제할지 아이디로 알려 주세요. 아무것도 변경하지 않았습니다.'
        reg = registers[0]
        vehicle = spring_get(config, '/get_vehicle', {'vehicleId': reg['vehicleId']}) or {}
        warnings = ['회원-차량 등록 관계만 삭제됩니다. 차량 정보·입출차 기록·결제 기록·회원 정보는 유지됩니다.',
                    '해제 후 이 차량은 출차 정산 때 회원 등급 무료 시간이 적용되지 않습니다(비회원 차량).',
                    '현재 주차 중(출차 전)인 차량은 등록을 해제할 수 없습니다.']
        if vehicle.get('seatId'):
            return f'{plate} 차량은 현재 주차 중이라 등록을 해제할 수 없습니다. 출차 후 다시 요청해 주세요. 변경하지 않았습니다.'
        rows = [('차량 번호', reg['plateNumber']), ('회원', f"{reg['memberName']} ({reg['loginId']})"),
                ('등록 상태', REGISTER_STATUS_LABEL.get(reg['status'])), ('등록일', fmt_dt(reg.get('registeredAt'))),
                ('처리 방식', '등록 해제 (차량·기록 유지)')]
        return propose(config, 'DELETE_REGISTER',
                       {'registerId': reg['registerId'], 'vehicleId': reg['vehicleId'],
                        'memberId': reg['memberId'], 'plateNumber': reg['plateNumber']},
                       '차량 등록 해제', 'DELETE', rows, warnings, '삭제 확인')
    return _run(work)


# =====================================================================
# 7) 페이지 이동
# =====================================================================
def resolve_page(page_name: str) -> str | None:
    value = (page_name or '').strip()
    compact = value.replace(' ', '').replace('·', '').replace('페이지', '').replace('화면', '').lower()
    for name in ADMIN_PAGES:
        if name.replace(' ', '').lower() == compact:
            return name
    for alias, name in PAGE_ALIASES.items():
        if alias.lower() == compact:
            return name
    for name in ADMIN_PAGES:  # 부분 일치 (예: '결제내역페이지')
        if compact and (compact in name.replace(' ', '').lower() or name.replace(' ', '').lower() in compact):
            return name
    return None


@tool
def move_page(page_name: str, config: RunnableConfig = None) -> str:
    """관리자가 특정 관리 페이지(화면)로 이동해달라고 요청할 때 사용합니다. page_name 은 페이지 이름입니다.
    예) '회원관리 페이지로 이동해줘' → '회원 조회', '결제 내역 화면 열어줘' → '결제 내역'.
    가능한 페이지: 대시보드, 실시간 점유 현황, CCTV 인식, 번호판 매칭, 위반 주차, 전용 구역 현황, 회원 조회,
    등록 차량 목록, 결제 내역, 주차장 구역 면 관리, 통계 리포트, 설정"""
    name = resolve_page(page_name)
    if name is None:
        return f'이동 가능한 페이지가 아닙니다. 가능한 페이지: {list(ADMIN_PAGES.keys())}'
    try:
        _ctx(config)['navigate'] = ADMIN_PAGES[name]
    except ToolFailure:
        pass
    return f'이동경로:{ADMIN_PAGES[name]} ({name} 화면으로 이동합니다)'


ADMIN_TOOLS = [get_branch_info, get_weekly_report, get_remaining_seats, get_vehicle_records, get_daily_payment_total,
               get_period_report, get_parking_records,
               create_zone, update_member_grade, update_branch_hours, deactivate_zone,
               delete_chat_history, delete_registered_vehicle, move_page]
