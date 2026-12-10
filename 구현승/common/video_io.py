# Windows OpenCV는 경로에 한글(예: 구현승 폴더)이 있으면 영상을 못 열고 못 씀
# → 한글 경로면 영어 경로인 임시 폴더로 복사해서 열고, 저장할 때도 임시 폴더에 쓴 다음 옮김
import os
import shutil
import tempfile

import cv2


def _is_ascii(path):
    return all(ord(c) < 128 for c in os.path.abspath(path))


def open_video(path):
    """한글 경로여도 열리는 VideoCapture"""
    if not os.path.exists(path):
        raise SystemExit(f'영상 파일이 없어요: {path}')
    if not _is_ascii(path):
        tmp = os.path.join(tempfile.gettempdir(), f'plate_in_{os.getpid()}{os.path.splitext(path)[1]}')
        shutil.copy(path, tmp)
        path = tmp
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f'영상을 못 열었어요: {path}')
    return cap


class VideoOut:
    """한글 경로에도 저장되는 VideoWriter (임시 폴더에 쓰고 release 때 옮김)"""

    def __init__(self, path, fps, size):
        self.path = path
        self.tmp = os.path.join(tempfile.gettempdir(), f'plate_out_{os.getpid()}_{os.path.basename(path)}')
        if _is_ascii(self.tmp) is False:
            raise SystemExit('임시 폴더 경로에도 한글이 있어요. 영상 저장 위치를 영어 경로로 바꿔주세요.')
        self.writer = cv2.VideoWriter(self.tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)

    def write(self, frame):
        self.writer.write(frame)

    def release(self):
        self.writer.release()
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        shutil.move(self.tmp, self.path)
