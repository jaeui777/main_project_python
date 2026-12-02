from pathlib import Path

# 사용모델, 비디오 경로 지정


MODEL_PATH = Path("models/yolo11n.pt")
VIDEO_PATH = Path("../사용데이터셋/parking.mp4")
OUTPUT_PATH = Path("outputs/baseline.jpg")
FRAME_INDEX = 0

MODEL_PATH = Path("models/yolo11m.pt")
OUTPUT_PATH = Path("outputs/baseline_yolo11m.jpg")