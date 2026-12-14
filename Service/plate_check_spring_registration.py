# ~~ Spring 차량 등록·승인·반려 흐름을 검사하며, 검사 모듈 실행 위치를 옮겼습니다.
# 차량 등록 승인 API 테스트 (Spring 8080이 켜져 있어야 함)
#   회원 user01이 차 2대 등록 → 관리자 admin01이 대기 목록 확인 → 1대 승인, 1대 반려
# 실행: python -m Service.plate_check_spring_registration
# pending 인수를 붙이면 차량 2대를 등록하고 승인 대기로 남긴다.
import random
import sys

import requests

SPRING = 'http://localhost:8080'
MEMBER = ('user01', '1234')
ADMIN = ('admin01', '1234')


def login(path, login_id, password):
    r = requests.post(f'{SPRING}/{path}', json={'loginId': login_id, 'password': password}, timeout=10)
    if r.status_code != 200:
        raise SystemExit(f'[{path}] 로그인 실패 {r.status_code} {r.text[:200]}')
    return {'Authorization': f"Bearer {r.json()['token']}"}


def check(title, r, expect=200):
    ok = r.status_code == expect
    print(f"{'성공' if ok else '실패'}  {title}: HTTP {r.status_code} (기대 {expect})")
    if not ok:
        print('   ', r.text[:300])
    return r


if __name__ == '__main__':
    member, admin = login('login_member', *MEMBER), login('login_admin', *ADMIN)

    # 1) 회원이 차 2대 등록 (번호판은 매번 새로 만들어서 중복 방지)
    plates = [f'{random.randint(10, 99)}테{random.randint(1000, 9999)}' for _ in range(2)]
    for p in plates:
        check(f'회원 차량 등록 {p}', requests.post(f'{SPRING}/post_vehicle', headers=member,
              json={'plateNumber': p, 'vehicleSize': '중형', 'vehicleType': 'NORMAL'}), 201)

    if len(sys.argv) > 1 and sys.argv[1] == 'pending':
        raise SystemExit('승인 대기 2건을 만들었어요. 관리자 화면(차량 등록 승인)에서 확인하세요.')

    # 2) 관리자: 대기 개수 / 대기 목록
    count = check('대기 개수', requests.get(f'{SPRING}/get_registerPendingCount', headers=admin)).json()
    print('    대기 개수:', count)
    pending = check('대기 목록', requests.get(f'{SPRING}/get_registerAll', headers=admin,
                    params={'status': 'PENDING'})).json()
    mine = {r['plateNumber']: r for r in pending if r['plateNumber'] in plates}
    print('    방금 등록한 차가 대기 목록에 있음:', sorted(mine) == sorted(plates))

    # 3) 회원은 관리자 API를 못 써야 함
    check('회원이 관리자 목록 조회 (막혀야 함)', requests.get(f'{SPRING}/get_registerAll', headers=member), 403)

    # 4) 1대 승인, 1대 반려
    a, b = mine[plates[0]], mine[plates[1]]
    r = check(f'승인 {a["plateNumber"]}', requests.patch(f'{SPRING}/patch_registerStatus', headers=admin,
              params={'registerId': a['registerId']}, json={'status': 'APPROVED'}))
    print('    상태:', r.json().get('status'))
    check('반려 사유 없이 반려 (막혀야 함)', requests.patch(f'{SPRING}/patch_registerStatus', headers=admin,
          params={'registerId': b['registerId']}, json={'status': 'REJECTED'}), 400)
    r = check(f'반려 {b["plateNumber"]}', requests.patch(f'{SPRING}/patch_registerStatus', headers=admin,
              params={'registerId': b['registerId']}, json={'status': 'REJECTED', 'rejectReason': '테스트 반려'}))
    print('    상태:', r.json().get('status'), '/ 사유:', r.json().get('rejectReason'))
    check('이미 처리한 신청 다시 승인 (막혀야 함)', requests.patch(f'{SPRING}/patch_registerStatus', headers=admin,
          params={'registerId': a['registerId']}, json={'status': 'APPROVED'}), 409)

    # 5) 전체 목록 상태별 개수
    allr = check('전체 목록', requests.get(f'{SPRING}/get_registerAll', headers=admin)).json()
    for s in ('PENDING', 'APPROVED', 'REJECTED'):
        print(f'    {s}: {sum(1 for r in allr if r["status"] == s)}건')
