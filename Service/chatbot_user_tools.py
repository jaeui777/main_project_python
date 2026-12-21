"""회원 전용 조회 도구. 관리자용 도구 목록과 대화 상태를 공유하지 않는다."""
import os
import re

import requests


def wants_parking(text):
    # 지금 필요한 자리 추천은 규정 검색 없이 처리한다. 차량 ID와 권한은 질문에서 추출하지 않는다.
    q = re.sub(r"\s+", "", text.lower())
    if re.search(r"무료|요금|할인|주차시간|주차혜택|규정|위반|주차했|주차된|운영시간|등록", q):
        return False
    return bool(re.search(
        r"(주차|빈공간|자리|주차면).*(추천|좋을|가까운|남았|찾아|가능한곳)"
        r"|어디.*(주차|대면|댈까|세우|세울)|주차.*어디.*(할|하|좋|가능)"
        r"|빈자리|빈주차면|자리좀찾아|추천.*(주차면|주차자리)"
        r"|(입구|출입구|엘리베이터|가까운|가까이|근처).*(자리|주차할곳)"
        r"|주차할(곳|자리|데)|어디가좋(을까|아).*주차", q
    ))


def location(text):
    # 차량 ID는 실내 좌표가 아니다. 사용자가 밝힌 현재 층과 구역만 위치 기준으로 사용한다.
    q = text.upper()
    floor = re.search(r"(?:B\s*|지하\s*)(\d+)|(\d+)\s*(?:층|F)", q)
    zone = re.search(r"([A-Z])\s*구역", q)
    level = None
    if floor:
        level = f"B{floor[1]}" if floor[1] else f"{floor[2]}F"
    return level, zone[1] if zone else None


def access_point(spot):
    # 구역 설명에 명시된 정보만 사용한다. 임의의 거리나 보행 시간을 생성하지 않는다.
    desc = re.sub(r"\s+", "", spot.get("description") or "")
    if re.search(r"폐쇄|공사|멀리|먼곳|이용불가|인접하지", desc):
        return ""
    if re.search(r"(백화점|매장|본관|몰)(연결)?(출입구|입구|연결통로|직결)", desc):
        return "백화점 연결 입구"
    if re.search(r"(엘리베이터|승강기)(인접|앞|근처|직결)", desc):
        return "엘리베이터 인접"
    return ""


MESSAGES = {
    "NO_VEHICLE": "본인 명의로 승인된 등록 차량을 선택해 주세요.",
    "NO_ENTRY": "선택한 차량의 입차 기록이 없습니다. 입차 후 다시 요청해 주세요.",
    "SELECT_VEHICLE": "입차 중인 차량이 여러 대입니다. 앱에서 차량을 선택해 주세요.",
    "CHECK_ENTRY": "입차 상태를 확인 중입니다. 차량 인식이 완료되면 다시 시도해 주세요.",
    "PARKED": "이미 주차가 완료된 차량입니다. 앱의 내 차 찾기에서 주차 위치를 확인해 주세요.",
    "CLOSED": "현재 해당 지점은 운영 중이 아닙니다.",
    "NO_EMPTY": "현재 이 지점에서 이용 가능한 일반 빈자리가 확인되지 않습니다.",
    "STALE": "최근 점유 정보가 확인되지 않아 빈자리를 추천할 수 없습니다. 현장 전광판을 확인해 주세요.",
}
UNAVAILABLE = "현재 주차 현황을 조회할 수 없습니다. 잠시 후 다시 시도해 주세요."


def recommend(text, snapshot):
    status = snapshot["status"]
    if status != "OK":
        return MESSAGES.get(status, UNAVAILABLE), []
    floor, zone = location(text)
    spots = snapshot["spots"]
    if not spots:
        return MESSAGES["NO_EMPTY"], []

    def rank(spot):
        same_floor = spot["floor"].upper() == floor
        same_zone = same_floor and spot["zone"].upper() == zone
        access = access_point(spot)
        # 같은 층·구역을 우선하고 그 안에서 입구, 승강기, 기타 순으로 비교한다.
        return (not same_floor, not same_zone, 0 if access.startswith("백화점") else 1 if access else 2,
                spot["floor"], spot["zone"], spot["seatNo"])

    best = sorted(spots, key=rank)[:3]
    first = best[0]
    reason = access_point(first)
    place = f"{snapshot['branch']} {first['floor']} {first['zone']}구역 {first['seatNo']}"
    intro = ""
    if floor and first["floor"].upper() != floor:
        intro = f"{floor}에 확인된 일반 빈자리가 없어 다른 층을 안내합니다. "
    if not floor:
        intro = "차량의 실내 위치는 확인되지 않아 입차 지점 기준으로 안내합니다. "
    answer = intro + f"추천 주차면은 {place}입니다."
    if reason:
        answer += f" 구역 안내에 ‘{reason}’으로 표시된 곳입니다."
    if not floor:
        answer += " 현재 위치를 ‘B2 A구역에서 자리 추천’처럼 알려주시면 해당 위치를 우선합니다."
    answer += " 예약된 자리가 아니므로 이동 전 현장 표시를 확인해 주세요."
    return answer, [{k: spot[k] for k in ("seatId", "floor", "zone", "seatNo", "detectedAt")}
                    for spot in best]


def recommend_parking(text, token, vehicle_id=None):
    if not token:
        return "앱에서 회원 로그인 후 이용해 주세요.", []
    base = os.getenv("SPRING_API_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
    try:
        # 요청별 JWT는 이 HTTP 호출에만 사용한다. 모델과 대화 기록에는 전달하지 않는다.
        response = requests.get(
            base + "/chatbot/user/parking",
            headers={"Authorization": f"Bearer {token}"},
            params={"vehicleId": vehicle_id} if vehicle_id is not None else {},
            timeout=(3, 6), allow_redirects=False,
        )
        if response.status_code in (401, 403):
            return "회원 인증을 확인할 수 없습니다. 다시 로그인해 주세요.", []
        if response.status_code != 200:
            return UNAVAILABLE, []
        return recommend(text, response.json())
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
        # 조회 실패 시 규정 문서나 모델로 빈자리를 추정하지 않는다.
        return UNAVAILABLE, []
