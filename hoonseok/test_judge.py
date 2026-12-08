"""
판정 함수(judge)만 가짜 데이터로 시험 (모델 파일 없어도 실행됨)
실행: python hoonseok/test_judge.py
"""
import os  # 경로
import sys  # import 경로 추가

import numpy as np  # 배열

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 이 폴더의 hoonseok.py 를 찾게
from hoonseok import CODE_TEXT, judge  # 판정 함수 가져오기


def rect(x1, y1, x2, y2):
    """사각형 주차면 만들기"""
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)


# 가짜 주차면 3칸 (가로로 나란히, 폭 100, 높이 200), 모델은 셋 다 '빈자리'(0) 로 봤다고 가정
spaces = [
    {"polygon": rect(0, 0, 100, 200), "score": 0.9, "cls": 0},  # 0번 칸
    {"polygon": rect(100, 0, 200, 200), "score": 0.9, "cls": 0},  # 1번 칸
    {"polygon": rect(200, 0, 300, 200), "score": 0.9, "cls": 0},  # 2번 칸
]

# 가짜 차 4대 (바닥 영역 = 박스 아래 1/4)
cars = [
    [10, 50, 90, 190],  # 차0: 0번 칸 안에 쏙 → 정상
    [150, 50, 250, 190],  # 차1: 1번 칸 50% + 2번 칸 50% → 두 칸 걸침
    [10, 300, 90, 400],  # 차2: 주차면 아래 통로 → 구역 외 주차
    [95, 50, 195, 190],  # 차3: 0번 칸 5%만 스침 + 1번 칸 95% → 후하게 정상
]
expected = ["NORMAL", "2SLOT", "NOPARK", "NORMAL"]  # 기대 결과

results, states = judge(cars, spaces)  # 판정 실행
ok = True  # 전체 통과 여부
for i, (res, exp) in enumerate(zip(results, expected)):  # 차마다 확인
    ratios = ", ".join(f"{v:.0%}" for v in res["ratios"])  # 칸별 겹침 비율
    mark = "통과" if res["code"] == exp else "실패"  # 맞았는지
    ok &= res["code"] == exp  # 하나라도 틀리면 실패
    print(f"차{i}: {CODE_TEXT[res['code']]:<8} 겹친칸={res['spaces']}  칸별겹침=[{ratios}]  기대={exp} → {mark}")

print("주차면 상태(바로잡은 뒤):", states)  # 0 빈자리, 1 주차됨
ok &= states == [1, 1, 1]  # 0,1,2 칸 모두 차가 30% 이상 올라가 있어서 주차됨이어야 함

empty_results, _ = judge(cars[:1], [])  # 주차면이 하나도 없을 때
print("주차면 없음:", CODE_TEXT[empty_results[0]["code"]])  # 판정 불가 여야 함
ok &= empty_results[0]["code"] == "UNKNOWN"

from hoonseok import remove_duplicate_spaces  # 중복 주차면 정리 함수
dup = spaces + [{"polygon": rect(5, 5, 100, 200), "score": 0.5, "cls": 1}]  # 0번 칸을 한 번 더 잡은 가짜
print("중복 정리:", len(dup), "칸 →", len(remove_duplicate_spaces(dup)), "칸")  # 4 → 3 이어야 함
ok &= len(remove_duplicate_spaces(dup)) == 3

print("\n전체 결과:", "모두 통과 ✅" if ok else "실패 있음 ❌")  # 최종
sys.exit(0 if ok else 1)  # 실패면 오류 코드
