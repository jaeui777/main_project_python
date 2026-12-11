"""OpenCV로 영상을 열고 한글 경로가 지원되지 않을 때 임시 경로를 사용한다."""

import os
import shutil
import tempfile
from contextlib import ExitStack

import cv2


class InvalidVideoError(ValueError):
    """파일이 없거나 OpenCV에서 영상을 열 수 없다."""


def _is_ascii(path):
    return all(ord(c) < 128 for c in os.path.abspath(path))


def _open_capture(path):
    try:
        capture = cv2.VideoCapture(os.fspath(path))
    except cv2.error as error:
        raise InvalidVideoError('영상 파일을 읽을 수 없어요.') from error
    if not capture.isOpened():
        capture.release()
        raise InvalidVideoError('영상 파일을 읽을 수 없어요.')
    return capture


class _TemporaryCapture:
    def __init__(self, capture, cleanup):
        self.capture = capture
        self.cleanup = cleanup

    def __getattr__(self, name):
        return getattr(self.capture, name)

    def release(self):
        try:
            self.capture.release()
        finally:
            self.cleanup.close()


def open_video(path):
    """한글 경로가 열리지 않으면 임시 파일을 사용하고 release()에서 정리한다."""
    if not os.path.isfile(path):
        raise InvalidVideoError(f'영상 파일이 없어요: {path}')
    try:
        return _open_capture(path)
    except InvalidVideoError:
        if _is_ascii(path) or not _is_ascii(tempfile.gettempdir()):
            raise
    with ExitStack() as cleanup:
        directory = cleanup.enter_context(tempfile.TemporaryDirectory(prefix='plate_in_'))
        temporary_path = os.path.join(directory, 'input' + os.path.splitext(path)[1])
        shutil.copyfile(path, temporary_path)
        return _TemporaryCapture(_open_capture(temporary_path), cleanup.pop_all())


class VideoOut:
    """한글 경로에도 저장되는 VideoWriter (임시 폴더에 쓰고 release 때 옮김)"""

    def __init__(self, path, fps, size):
        self.path = path
        self.directory = tempfile.TemporaryDirectory(prefix='plate_out_')
        self.tmp = os.path.join(self.directory.name, 'output' + os.path.splitext(path)[1])
        if _is_ascii(self.tmp) is False:
            self.directory.cleanup()
            raise SystemExit('임시 폴더 경로에도 한글이 있어요. 영상 저장 위치를 영어 경로로 바꿔주세요.')
        self.writer = cv2.VideoWriter(self.tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)

    def write(self, frame):
        self.writer.write(frame)

    def release(self):
        self.writer.release()
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            shutil.move(self.tmp, self.path)
        finally:
            self.directory.cleanup()
