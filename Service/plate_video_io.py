# ~~ 영상 입출력을 맡으며, 파일 끝까지 이어지는 MP4도 샘플의 실제 위치를 검사한다.
"""OpenCV로 영상을 열고 한글 경로가 지원되지 않을 때 임시 경로를 사용한다."""

import os
import shutil
import tempfile
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from itertools import chain, pairwise
from pathlib import Path
from struct import Struct, unpack
from typing import BinaryIO, Protocol

import cv2
from pydantic import BaseModel


_INCOMPLETE_VIDEO = '영상 파일이 중간에서 끊겼어요. 원본 영상을 다시 올려 주세요.'


class InvalidVideoError(ValueError):
    """파일이 없거나 OpenCV에서 영상을 열 수 없다."""


class VideoProgress(Protocol):
    def ready(self) -> None: ...
    def vehicle(self, vehicle: BaseModel, result: str) -> None: ...
    def checkpoint(self) -> None: ...


@contextmanager
def stage_video(file: BinaryIO, filename: str | None, *, checkpoint: Callable[[], None] | None = None):
    """업로드를 인식에 사용할 임시 파일에 저장하고 분석 후 정리한다."""
    suffix = Path(filename or '').suffix
    if len(suffix) > 10 or not (suffix.isascii() and suffix[1:].isalnum()):
        suffix = '.mp4'
    with tempfile.TemporaryDirectory(prefix='plate_upload_') as directory:
        path = Path(directory) / ('input' + suffix)
        with path.open('wb') as upload:
            for block in iter(lambda: file.read(shutil.COPY_BUFSIZE), b''):
                if checkpoint is not None:
                    checkpoint()
                upload.write(block)
        if checkpoint is not None:
            checkpoint()
        if path.stat().st_size == 0:
            raise InvalidVideoError('영상 파일이 비어 있어요.')
        yield path


def _is_ascii(path):
    return all(ord(c) < 128 for c in os.path.abspath(path))


def _read_at(video, offset, size):
    video.seek(offset)
    return video.read(size)


def _mp4_boxes(video, start, end):
    while start + 8 <= end:
        size, kind = unpack('>I4s', _read_at(video, start, 8))
        payload = start + 8
        through_eof = size == 0
        if through_eof:
            size = end - start
        elif size == 1:
            if payload + 8 > end:
                raise InvalidVideoError(_INCOMPLETE_VIDEO)
            size, = unpack('>Q', _read_at(video, payload, 8))
            payload += 8
        if start + size < payload:
            raise InvalidVideoError('영상 파일 형식을 읽을 수 없어요.')
        if start + size > end:
            raise InvalidVideoError(_INCOMPLETE_VIDEO)
        yield kind, (payload, start + size), through_eof
        start += size


def _mp4_child(video, parent, name):
    if parent is not None:
        return next((box for kind, box, _ in _mp4_boxes(video, *parent) if kind == name), None)
    return None


def _local_mp4_data(video, minf):
    dref = _mp4_child(video, _mp4_child(video, minf, b'dinf'), b'dref')
    if dref is None or dref[1] - dref[0] < 8:
        return False
    start, end = dref
    flags, count = unpack('>II', _read_at(video, start, 8))
    if flags != 0 or count == 0:
        return False
    found = 0
    for kind, (payload, stop), _ in _mp4_boxes(video, start + 8, end):
        # 외부 파일을 참조하는 트랙의 오프셋은 이 파일의 크기와 비교할 수 없다.
        if kind != b'url ' or stop - payload < 4 or _read_at(video, payload, 4) != b'\0\0\0\1':
            return False
        found += 1
    return found == count


def _mp4_table(video, box, row):
    if box is None or box[1] - box[0] < 8:
        return None
    start, end = box
    flags, count = unpack('>II', _read_at(video, start, 8))
    if flags != 0 or end - start - 8 != count * row.size:
        return None
    return start + 8, count


def _mp4_rows(video, position, count, layout):
    # 여러 표를 함께 읽되 큰 영상을 위해 메모리에 올리는 행 수를 제한한다.
    for start in range(0, count, 4096):
        size = min(4096, count - start) * layout.size
        yield from layout.iter_unpack(_read_at(video, position + start * layout.size, size))


def _mp4_track_crosses_eof(video, track, size):
    minf = _mp4_child(video, _mp4_child(video, track, b'mdia'), b'minf')
    if not _local_mp4_data(video, minf):
        return False
    table = _mp4_child(video, minf, b'stbl')
    offsets_box = _mp4_child(video, table, b'co64')
    offset_layout = Struct('>Q') if offsets_box is not None else Struct('>I')
    if offsets_box is None:
        offsets_box = _mp4_child(video, table, b'stco')
    offsets_table = _mp4_table(video, offsets_box, offset_layout)
    run_layout = Struct('>III')
    runs_table = _mp4_table(video, _mp4_child(video, table, b'stsc'), run_layout)
    sizes_box = _mp4_child(video, table, b'stsz')
    if offsets_table is None or runs_table is None or sizes_box is None or sizes_box[1] - sizes_box[0] < 12:
        return False

    size_start, size_end = sizes_box
    flags, fixed_size, sample_count = unpack('>III', _read_at(video, size_start, 12))
    if flags != 0 or size_end - size_start - 12 != (0 if fixed_size else sample_count * 4):
        return False
    sizes = _mp4_rows(video, size_start + 12, sample_count, Struct('>I'))
    offsets = _mp4_rows(video, *offsets_table, offset_layout)
    runs = _mp4_rows(video, *runs_table, run_layout)
    chunk_end = offsets_table[1] + 1
    next_chunk, samples_read = 1, 0
    crosses_eof = False

    # stsc는 같은 샘플 개수를 가지는 연속 청크를 묶어 기록한다.
    for (first, per_chunk, _), (last, _, _) in pairwise(chain(runs, [(chunk_end, 0, 0)])):
        if first != next_chunk or not first < last <= chunk_end or per_chunk == 0:
            return False
        samples_read += (last - first) * per_chunk
        if samples_read > sample_count:
            return False
        for _ in range(first, last):
            offset, = next(offsets)
            length = per_chunk * fixed_size if fixed_size else sum(next(sizes)[0] for _ in range(per_chunk))
            crosses_eof |= offset + length > size
        next_chunk = last
    return next_chunk == chunk_end and samples_read == sample_count and crosses_eof


def _check_mp4_media(video, movie, size):
    if _mp4_child(video, movie, b'mvex') is not None:
        return
    if any(_mp4_track_crosses_eof(video, track, size) for kind, track, _ in _mp4_boxes(video, *movie) if kind == b'trak'):
        raise InvalidVideoError(_INCOMPLETE_VIDEO)


def _check_container_size(path):
    """파일 안에 명시된 크기로 확인 가능한 잘림만 판별한다."""
    with open(path, 'rb') as video:
        size = os.fstat(video.fileno()).st_size
        header = video.read(12)
        if header[:4] == b'RIFF' and header[8:12] == b'AVI ':
            if int.from_bytes(header[4:8], 'little') + 8 > size:
                raise InvalidVideoError(_INCOMPLETE_VIDEO)
        elif header[4:8] == b'ftyp':
            movie = None
            fragmented = False
            for kind, box, through_eof in _mp4_boxes(video, 0, size):
                if kind == b'moov':
                    movie = box
                elif kind == b'moof':
                    fragmented = True
                elif kind == b'mdat' and through_eof and movie is not None and not fragmented:
                    _check_mp4_media(video, movie, size)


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
        _check_container_size(path)
    except OSError as error:
        raise InvalidVideoError('영상 파일을 읽을 수 없어요.') from error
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
