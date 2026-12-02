import cv2
import torch
from ultralytics import YOLO

from config import FRAME_INDEX, MODEL_PATH, OUTPUT_PATH, VIDEO_PATH


def main():
    capture = cv2.VideoCapture(str(VIDEO_PATH))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"영상 파일을 열 수 없습니다. {VIDEO_PATH}")

        if FRAME_INDEX > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, FRAME_INDEX)

        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"{FRAME_INDEX}번 프레임을 읽을 수 없습니다.")
    finally:
        capture.release()

    model = YOLO(str(MODEL_PATH))
    car_ids = [number for number, name in model.names.items() if name == "car"]
    if not car_ids:
        raise ValueError("모델에 car 클래스가 없습니다.")

    device = 0 if torch.cuda.is_available() else "cpu"
    result = model.predict(frame, classes=car_ids, conf=0.25, device=device)[0]

    ok, jpg = cv2.imencode(".jpg", result.plot())
    if not ok:
        raise RuntimeError("결과를 JPG로 변환할 수 없습니다.")
    OUTPUT_PATH.write_bytes(jpg.tobytes())

    print(f"실행 장치 {device}, 탐지 차량 {len(result.boxes)}대")
    print(f"저장 위치 {OUTPUT_PATH}")


if __name__ == "__main__":
    main()