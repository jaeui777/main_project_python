from importlib.util import find_spec

from hoonseok.hoonseok import router as hoonseok_router
from wook.park import parkseat
from wook.wook_v2 import app, main

# 과거 체크아웃에만 있는 숫자 생성 API는 모듈이 있을 때 등록한다.
if find_spec("wook.check") is not None:
    from wook.check import check as generate_number

    app.add_api_route("/check", generate_number, methods=["GET"])
app.add_api_route("/parkseat", parkseat, methods=["POST"])
app.include_router(hoonseok_router)


if __name__ == "__main__":
    main()


#     """Detect parking bays with best.onnx and check occupancy in a video."""

# # VEHICLE_MODEL_PATH = PROJECT_ROOT / "model" / "yolo11n.pt"
# # COCO car, motorcycle, bus, truck
# # best.onnx: ParkingSpace
# # ByteTrack은 초기화할 때 프로세스 전역 ID 카운터를 재설정한다.

# """Update occupancy and return whether a new parking event was confirmed."""
# """Find parking bays in sampled frames and assign IDs for this video."""

# # 차량 상부가 뒤쪽 주차면을 가리는 영향을 줄이기 위해 하단 1/4을 사용한다.
# # 자동 검출된 주차면끼리 겹치는 부분을 두 번째 면의 점유로 중복 계산하지 않는다.

# """Read the end-to-end flag used by newer ONNX exports."""
# """Detect parking bays, track vehicles, and write the annotated MP4."""

# # 새 추적 ID는 주차면 구성이 같고 위치가 가까운 차량과 비교한다.
# # 관측이 끊긴 시간만큼 정지 시간 계산을 늦춘다.
# # 짧게 가려진 차량은 마지막 점유를 유지한다.

# # 주차 시간은 영상 시간 3초를 기준으로 했다. 카메라와 주차장에 맞춰 조정할지 결정해야 한다.
# # 한 차가 주차면을 벗어났다가 다시 주차하면 이력에 한 건 더 쌓인다. 출차 시각도 남길지 결정해야 한다.
# # 결과의 차량 ID는 영상 한 편에서만 유효하다. 0.3초를 넘겨 사라지거나 연결 후보가 여러 대면 새 ID로 집계될 수 있다.
# # 차량 추적이 끊기면 마지막 점유를 0.3초까지 유지한다. 이 구간에 영상이 끝나면 마지막 점유가 결과에 남는다.
# # 종료 직전에 멈춰 3초를 채우지 못한 차량은 점유 이력에 포함되지 않는다. 이런 주차면을 예약 또는 점유 중으로 볼지 정해야 한다.
# # 차량 하단의 15% 이상이 각 주차면의 구별되는 부분에 들어오면 점유로 본다. 카메라 각도에 맞춰 이 값을 조정할 수 있다.
# # 샘플링한 프레임에서 계속 가려진 주차면은 자동 인식 결과에서 빠질 수 있다.
# # 주차면 ID는 영상별로 부여한다. 카메라가 움직이면 고정 좌표가 어긋날 수 있다.
# # 빈 영상, 손상된 영상, FPS가 없는 파일, 지원하지 않는 코덱은 사용자에게 어떤 오류를 돌려줄지 정해야 한다.
# # 가중치가 없고 인터넷 연결이 안 되는 경우 및 저장 디스크가 부족한 경우의 처리는 별도로 정해야 한다.
# # 결과 영상에는 원본 음성이 포함되지 않는다. 영상의 가변 프레임 간격은 출력에서 고정 FPS로 저장된다.
# # 존재하지 않는 영상 ID의 응답과 저장된 MP4 파일의 보관 기간을 정해야 한다.