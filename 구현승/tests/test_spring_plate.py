# Spring 연동 테스트: 관리자 로그인 → /api/plate/entry, /api/plate/exit 에 영상 올리기
# 먼저 켜둘 것: 번호판 서버(python 구현승/run.py → 2번), PostgreSQL, Spring(8080)
# 실행: python 구현승/tests/test_spring_plate.py
import os
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 구현승 폴더
SPRING = 'http://localhost:8080'
LOGIN_ID, PASSWORD = 'admin01', '1234'     # 샘플 관리자 계정
TESTS = [('entry', 'lpr_entry.mp4', ['12가3456', '34바5678', '78나9012']),
         ('exit', 'lpr_exit.mp4', ['78나9012', '34바5678', '12가3456'])]

if __name__ == '__main__':
    # 1) 번호판 서버가 켜져 있는지
    try:
        requests.get('http://127.0.0.1:8001/plate/health', timeout=3)
    except Exception:
        raise SystemExit('번호판 서버(8001)가 꺼져 있어요. python 구현승/run.py → 2번으로 먼저 켜세요.')

    # 2) 관리자 로그인 → 토큰
    r = requests.post(f'{SPRING}/login_admin', json={'loginId': LOGIN_ID, 'password': PASSWORD}, timeout=10)
    print('[로그인]', r.status_code, r.text[:200])
    if r.status_code != 200:
        raise SystemExit('로그인 실패: 비밀번호(PASSWORD)나 샘플 데이터가 들어갔는지 확인하세요.')
    headers = {'Authorization': f"Bearer {r.json()['token']}"}

    # 3) 입구·출구 영상 올리기
    for direction, name, answer in TESTS:
        t = time.time()
        with open(os.path.join(ROOT, 'video', name), 'rb') as f:
            r = requests.post(f'{SPRING}/api/plate/{direction}', headers=headers,
                              files={'file': (name, f, 'video/mp4')}, timeout=180)
        print(f'\n[{direction}] HTTP {r.status_code} ({time.time() - t:.1f}초)')
        if r.status_code != 200:
            print(r.text[:500])
            continue
        body = r.json()
        cars = body['recognition']['차량목록']
        for c in cars:
            print(f"  {c['순서']}번 차: {c['번호판']}  {c['상태']}  ({c['표수']}표)")
        got = [c['번호판'] for c in cars]
        print('  방향:', body.get('direction'), '/ 정답:', answer, '→', '성공' if got == answer else '다름')
