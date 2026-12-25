"""Wook 실시간 분석 전용 영상 입출력 및 PTS 정규화 리더.

- 업로드 임시 파일 저장/정리(중단 시 즉시 정리)를 담당한다.
- PyAV가 설치된 경우 PyAV 컨테이너에서 실제 frame.pts를 직접 읽는다.
- PyAV가 없을 때는 OpenCV FFMPEG의 실제 프레임 타임스탬프와 MP4 컨테이너(stts/ctts/mdhd)
  검증을 함께 사용하여 첫 표시 프레임 기준 0ms로 정규화된 PTS를 제공한다.
- 가변 FPS(VFR)나 검증되지 않은 타임스탬프에서 임의로 frame_index/fps를 만들어 내지 않는다.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import isfinite
import os
from pathlib import Path
import shutil
from struct import unpack
import tempfile
from typing import Any, BinaryIO, Protocol

import cv2
import numpy as np

from Service import plate_video_io
from Service.plate_video_io import InvalidVideoError
from Service.wook_live_models import WookLiveDisconnected, WookLiveError

try:
    import av as _pyav  # type: ignore[import-not-found]
except ImportError:
    _pyav = None

_MP4_CONTAINER_BOXES = frozenset({b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts"})
_CFR_DELTA_TOLERANCE_MS = 2.0


@dataclass
class LiveVideoFrame:
    """디코딩된 영상 프레임과 원본 인덱스·정규화 PTS(ms)."""

    frame_index: int
    pts_ms: int
    width: int
    height: int
    _decode_bgr: Callable[[], np.ndarray]
    duration_ms: int | None = None
    _bgr: np.ndarray | None = field(default=None, repr=False)

    def to_bgr(self) -> np.ndarray:
        if self._bgr is None:
            bgr = self._decode_bgr()
            if bgr is None or bgr.size == 0:
                raise WookLiveError(
                    code="INVALID_VIDEO",
                    message="영상 프레임을 디코딩할 수 없습니다.",
                    fatal=True,
                )
            self._bgr = bgr
            self.height, self.width = int(bgr.shape[0]), int(bgr.shape[1])
        return self._bgr


class LiveVideoReader(Protocol):
    """요청별 영상 프레임 스트림 리더 인터페이스."""

    def iter_frames(self, *, checkpoint: Callable[[], None] | None = None) -> Iterator[LiveVideoFrame]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class Mp4TimingInfo:
    """MP4 컨테이너 박스(mdhd/stts/ctts/elst/mvex)에서 추출한 타이밍 정보."""

    is_mp4: bool
    is_vfr: bool | None = None
    pts_ms_table: tuple[float, ...] | None = None
    total_samples: int | None = None
    duration_ms: int | None = None


@contextmanager
def stage_live_video(
    file_stream: BinaryIO,
    filename: str | None,
    *,
    checkpoint: Callable[[], None] | None = None,
) -> Iterator[Path]:
    """업로드 영상을 임시 폴더에 저장하고 중단·완료·오류 시 반드시 정리한다."""
    suffix = Path(filename or "").suffix
    if len(suffix) > 10 or not (suffix.isascii() and suffix.startswith(".") and suffix[1:].isalnum()):
        suffix = ".mp4"

    with tempfile.TemporaryDirectory(prefix="wook_live_upload_") as directory:
        path = Path(directory) / ("input" + suffix)
        total_bytes = 0
        try:
            with path.open("wb") as target:
                while True:
                    if checkpoint is not None:
                        checkpoint()
                    chunk = file_stream.read(shutil.COPY_BUFSIZE)
                    if not chunk:
                        break
                    target.write(chunk)
                    total_bytes += len(chunk)
        except WookLiveError:
            raise
        except (OSError, ValueError) as exc:
            raise WookLiveError(
                code="UPLOAD_ERROR",
                message="업로드된 영상 파일을 읽는 중 오류가 발생했습니다.",
                fatal=True,
            ) from exc

        if checkpoint is not None:
            checkpoint()
        if total_bytes == 0:
            raise WookLiveError(
                code="UPLOAD_ERROR",
                message="업로드된 영상 파일이 비어 있습니다.",
                fatal=True,
            )
        yield path


def _iter_mp4_boxes_from_file(video: BinaryIO, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    pos = start
    while pos + 8 <= end:
        video.seek(pos)
        header = video.read(8)
        if len(header) < 8:
            break
        size, kind = unpack(">I4s", header)
        payload = pos + 8
        if size == 0:
            size = end - pos
        elif size == 1:
            if payload + 8 > end:
                break
            ext = video.read(8)
            if len(ext) < 8:
                break
            (size,) = unpack(">Q", ext)
            payload += 8
        if pos + size < payload or pos + size > end:
            break
        yield kind, payload, pos + size
        pos += size


def _find_mp4_child(video: BinaryIO, start: int, end: int, name: bytes) -> tuple[int, int] | None:
    for kind, payload, stop in _iter_mp4_boxes_from_file(video, start, end):
        if kind == name:
            return payload, stop
    return None


def _inspect_mp4_timing(path: Path) -> Mp4TimingInfo:
    """MP4 비디오 트랙의 VFR 여부와 컨테이너 표시 시각 테이블(ms, 첫 프레임 0 기준)을 조사한다."""
    try:
        with path.open("rb") as video:
            size = os.fstat(video.fileno()).st_size
            if size < 12:
                return Mp4TimingInfo(is_mp4=False)
            head = video.read(12)
            if head[4:8] != b"ftyp":
                return Mp4TimingInfo(is_mp4=False)

            moov: tuple[int, int] | None = None
            fragmented = False
            for kind, payload, stop in _iter_mp4_boxes_from_file(video, 0, size):
                if kind == b"moov":
                    moov = (payload, stop)
                elif kind == b"moof":
                    fragmented = True
            if moov is None:
                return Mp4TimingInfo(is_mp4=True)
            if fragmented or _find_mp4_child(video, *moov, b"mvex") is not None:
                return Mp4TimingInfo(is_mp4=True, is_vfr=None, pts_ms_table=None)

            for kind, trak_start, trak_end in _iter_mp4_boxes_from_file(video, *moov):
                if kind != b"trak":
                    continue
                mdia = _find_mp4_child(video, trak_start, trak_end, b"mdia")
                if mdia is None:
                    continue
                hdlr = _find_mp4_child(video, *mdia, b"hdlr")
                if hdlr is None or hdlr[1] - hdlr[0] < 12:
                    continue
                video.seek(hdlr[0] + 8)
                if video.read(4) != b"vide":
                    continue

                mdhd = _find_mp4_child(video, *mdia, b"mdhd")
                if mdhd is None or mdhd[1] - mdhd[0] < 20:
                    return Mp4TimingInfo(is_mp4=True)
                video.seek(mdhd[0])
                mdhd_ver = video.read(1)[0]
                if mdhd_ver == 0:
                    video.seek(mdhd[0] + 12)
                    (timescale,) = unpack(">I", video.read(4))
                elif mdhd_ver == 1 and mdhd[1] - mdhd[0] >= 28:
                    video.seek(mdhd[0] + 20)
                    (timescale,) = unpack(">I", video.read(4))
                else:
                    return Mp4TimingInfo(is_mp4=True)
                if timescale <= 0:
                    return Mp4TimingInfo(is_mp4=True)

                minf = _find_mp4_child(video, *mdia, b"minf")
                stbl = _find_mp4_child(video, *minf, b"stbl") if minf else None
                stts = _find_mp4_child(video, *stbl, b"stts") if stbl else None
                if stts is None or stts[1] - stts[0] < 8:
                    return Mp4TimingInfo(is_mp4=True)

                video.seek(stts[0])
                _, entry_count = unpack(">II", video.read(8))
                if stts[1] - stts[0] - 8 < entry_count * 8:
                    return Mp4TimingInfo(is_mp4=True)

                deltas: list[tuple[int, int]] = []
                distinct_nonzero_deltas: set[int] = set()
                total_samples = 0
                total_ticks = 0
                for _ in range(entry_count):
                    sample_count, sample_delta = unpack(">II", video.read(8))
                    if sample_count > 0:
                        deltas.append((sample_count, sample_delta))
                        total_samples += sample_count
                        total_ticks += sample_count * sample_delta
                        if sample_delta > 0:
                            distinct_nonzero_deltas.add(sample_delta)

                is_vfr = len(distinct_nonzero_deltas) > 1
                mp4_duration_ms = (
                    int(round((total_ticks * 1000.0) / float(timescale)))
                    if total_ticks > 0
                    else None
                )

                # 너무 긴 영상은 메모리를 과도하게 쓰지 않도록 컨테이너 표 생성을 제한한다.
                if total_samples <= 0 or total_samples > 200_000:
                    return Mp4TimingInfo(
                        is_mp4=True,
                        is_vfr=is_vfr,
                        pts_ms_table=None,
                        total_samples=total_samples if total_samples > 0 else None,
                        duration_ms=mp4_duration_ms,
                    )

                # 복잡한 edit list(elst)가 있는 경우 컨테이너 표 대신 디코더 PTS를 우선한다.
                edts = _find_mp4_child(video, trak_start, trak_end, b"edts")
                if edts is not None:
                    elst = _find_mp4_child(video, *edts, b"elst")
                    if elst is not None and elst[1] - elst[0] >= 8:
                        video.seek(elst[0])
                        _, elst_count = unpack(">II", video.read(8))
                        if elst_count > 0:
                            return Mp4TimingInfo(
                                is_mp4=True,
                                is_vfr=is_vfr,
                                pts_ms_table=None,
                                total_samples=None,
                                duration_ms=None,
                            )

                dts_ticks: list[int] = []
                acc = 0
                for sample_count, sample_delta in deltas:
                    for _ in range(sample_count):
                        dts_ticks.append(acc)
                        acc += sample_delta

                ctts_offsets: list[int] | None = None
                ctts = _find_mp4_child(video, *stbl, b"ctts") if stbl else None
                if ctts is not None and ctts[1] - ctts[0] >= 8:
                    video.seek(ctts[0])
                    ctts_vf, ctts_count = unpack(">II", video.read(8))
                    ctts_ver = (ctts_vf >> 24) & 0xFF
                    if ctts[1] - ctts[0] - 8 >= ctts_count * 8:
                        fmt = ">Ii" if ctts_ver == 1 else ">II"
                        offsets: list[int] = []
                        for _ in range(ctts_count):
                            cnt, off = unpack(fmt, video.read(8))
                            offsets.extend([off] * cnt)
                        if len(offsets) == total_samples:
                            ctts_offsets = offsets

                if ctts_offsets is not None:
                    pts_ticks = sorted(d + o for d, o in zip(dts_ticks, ctts_offsets, strict=True))
                else:
                    pts_ticks = dts_ticks

                if not pts_ticks:
                    return Mp4TimingInfo(is_mp4=True, is_vfr=is_vfr, pts_ms_table=None)

                origin_tick = pts_ticks[0]
                pts_table = tuple(((tick - origin_tick) * 1000.0) / float(timescale) for tick in pts_ticks)
                return Mp4TimingInfo(
                    is_mp4=True,
                    is_vfr=is_vfr,
                    pts_ms_table=pts_table,
                    total_samples=total_samples,
                    duration_ms=mp4_duration_ms,
                )
    except OSError:
        return Mp4TimingInfo(is_mp4=False)
    return Mp4TimingInfo(is_mp4=False)


class _PyAvVideoReader:
    """PyAV 컨테이너에서 프레임별 실제 PTS를 직접 읽는 리더."""

    def __init__(self, path: Path) -> None:
        if _pyav is None:
            raise RuntimeError("PyAV가 설치되어 있지 않습니다.")
        try:
            self._container = _pyav.open(os.fspath(path))
        except Exception as exc:
            raise WookLiveError(
                code="INVALID_VIDEO",
                message="영상 파일을 열 수 없습니다.",
                fatal=True,
            ) from exc

        video_streams = [s for s in self._container.streams if s.type == "video"]
        if not video_streams:
            self.close()
            raise WookLiveError(
                code="INVALID_VIDEO",
                message="영상에 비디오 스트림이 없습니다.",
                fatal=True,
            )
        self._stream = video_streams[0]
        self._closed = False
        raw_frames = getattr(self._stream, "frames", 0) or 0
        self.total_frames: int | None = int(raw_frames) if isinstance(raw_frames, int) and raw_frames > 0 else None
        self.duration_ms: int | None = self._extract_stream_duration_ms()

    def _extract_stream_duration_ms(self) -> int | None:
        s_dur = getattr(self._stream, "duration", None)
        s_tb = getattr(self._stream, "time_base", None)
        if isinstance(s_dur, int) and s_dur > 0 and s_tb is not None:
            val = float(s_dur * s_tb) * 1000.0
            if isfinite(val) and val > 0.0:
                return int(round(val))
        c_dur = getattr(self._container, "duration", None)
        if isinstance(c_dur, int) and c_dur > 0:
            return int(round(c_dur / 1000.0))
        return None

    def iter_frames(self, *, checkpoint: Callable[[], None] | None = None) -> Iterator[LiveVideoFrame]:
        origin_ms: float | None = None
        prev_raw_ms: float | None = None
        prev_norm_ms = 0
        frame_index = 0
        try:
            frame_iter = iter(self._container.decode(self._stream))
        except Exception as exc:
            raise WookLiveError(
                code="INVALID_VIDEO",
                message="영상 스트림 디코더를 초기화하는 중 오류가 발생했습니다.",
                fatal=True,
            ) from exc

        while True:
            if checkpoint is not None:
                checkpoint()
            try:
                av_frame = next(frame_iter)
            except StopIteration:
                break
            except (WookLiveError, WookLiveDisconnected):
                raise
            except Exception as exc:
                raise WookLiveError(
                    code="INVALID_VIDEO",
                    message="영상 프레임을 디코딩하는 중 오류가 발생했습니다.",
                    fatal=True,
                ) from exc

            pts = av_frame.pts
            time_base = av_frame.time_base or self._stream.time_base
            if pts is None or time_base is None:
                raise WookLiveError(
                    code="INVALID_VIDEO_TIMESTAMPS",
                    message="영상 프레임에 유효한 표시 시각(PTS)이 없습니다.",
                    fatal=True,
                )
            raw_ms = float(pts * time_base) * 1000.0
            if not isfinite(raw_ms):
                raise WookLiveError(
                    code="INVALID_VIDEO_TIMESTAMPS",
                    message="영상 프레임 표시 시각(PTS)이 유한하지 않습니다.",
                    fatal=True,
                )
            if origin_ms is None:
                origin_ms = raw_ms
                prev_raw_ms = raw_ms
                norm_ms = 0
            else:
                assert prev_raw_ms is not None
                if raw_ms < prev_raw_ms - 1e-3:
                    raise WookLiveError(
                        code="INVALID_VIDEO_TIMESTAMPS",
                        message="영상 프레임 표시 시각(PTS)이 역전되어 동기화할 수 없습니다.",
                        fatal=True,
                    )
                prev_raw_ms = raw_ms
                norm_ms = max(prev_norm_ms, int(round(raw_ms - origin_ms)))
            prev_norm_ms = norm_ms

            frame_dur_ms: int | None = None
            raw_dur = getattr(av_frame, "duration", None)
            if isinstance(raw_dur, int) and raw_dur > 0:
                d_val = float(raw_dur * time_base) * 1000.0
                if isfinite(d_val) and d_val > 0.0:
                    frame_dur_ms = max(1, int(round(d_val)))

            yield LiveVideoFrame(
                frame_index=frame_index,
                pts_ms=norm_ms,
                width=int(av_frame.width),
                height=int(av_frame.height),
                _decode_bgr=lambda frame=av_frame: frame.to_ndarray(format="bgr24"),
                duration_ms=frame_dur_ms,
            )
            frame_index += 1

        if frame_index == 0:
            raise WookLiveError(
                code="INVALID_VIDEO",
                message="읽을 수 있는 영상 프레임이 없습니다.",
                fatal=True,
            )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._container.close()
            except Exception:
                pass


class _OpenCvVideoReader:
    """OpenCV FFMPEG 캡처에서 실제 프레임 타임스탬프를 검증·정규화해 읽는 리더."""

    def __init__(self, path: Path) -> None:
        self._timing = _inspect_mp4_timing(path)
        try:
            self._cap = plate_video_io.open_video(os.fspath(path))
        except InvalidVideoError as exc:
            raise WookLiveError(
                code="INVALID_VIDEO",
                message=str(exc),
                fatal=True,
            ) from exc
        self._closed = False
        self.total_frames: int | None = self._timing.total_samples
        self.duration_ms: int | None = self._timing.duration_ms

    def iter_frames(self, *, checkpoint: Callable[[], None] | None = None) -> Iterator[LiveVideoFrame]:
        raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps_valid = isfinite(raw_fps) and raw_fps > 0.0
        expected_cfr_step_ms = (1000.0 / raw_fps) if fps_valid else None
        reported_w = int(round(float(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)))
        reported_h = int(round(float(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)))

        origin_ms: float | None = None
        prev_raw_ms: float | None = None
        observed_deltas: list[float] = []
        consecutive_cfr_fallbacks = 0
        frame_index = 0

        while True:
            if checkpoint is not None:
                checkpoint()
            try:
                grabbed = bool(self._cap.grab())
            except cv2.error as exc:
                raise WookLiveError(
                    code="INVALID_VIDEO",
                    message="영상 프레임을 읽을 수 없습니다.",
                    fatal=True,
                ) from exc
            if not grabbed:
                break

            raw_pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
            raw_valid = isfinite(raw_pos_ms) and raw_pos_ms >= 0.0

            if origin_ms is None:
                if raw_valid:
                    origin_ms = raw_pos_ms
                    prev_raw_ms = raw_pos_ms
                    norm_ms = 0
                elif self._timing.pts_ms_table and len(self._timing.pts_ms_table) > 0:
                    origin_ms = self._timing.pts_ms_table[0]
                    prev_raw_ms = origin_ms
                    norm_ms = 0
                else:
                    raise WookLiveError(
                        code="INVALID_VIDEO_TIMESTAMPS",
                        message="첫 프레임의 표시 시각(PTS)을 확인할 수 없습니다.",
                        fatal=True,
                    )
            else:
                assert prev_raw_ms is not None
                if raw_valid and raw_pos_ms > prev_raw_ms:
                    delta_ms = raw_pos_ms - prev_raw_ms
                    observed_deltas.append(delta_ms)
                    prev_raw_ms = raw_pos_ms
                    consecutive_cfr_fallbacks = 0
                    norm_ms = max(0, int(round(raw_pos_ms - origin_ms)))
                elif (
                    self._timing.pts_ms_table is not None
                    and frame_index < len(self._timing.pts_ms_table)
                    and self._timing.pts_ms_table[frame_index] > (prev_raw_ms - origin_ms)
                ):
                    container_norm_ms = self._timing.pts_ms_table[frame_index]
                    delta_ms = container_norm_ms - (prev_raw_ms - origin_ms)
                    observed_deltas.append(delta_ms)
                    prev_raw_ms = origin_ms + container_norm_ms
                    consecutive_cfr_fallbacks = 0
                    norm_ms = max(0, int(round(container_norm_ms)))
                elif self._can_use_verified_cfr_step(
                    expected_cfr_step_ms=expected_cfr_step_ms,
                    observed_deltas=observed_deltas,
                    consecutive_fallbacks=consecutive_cfr_fallbacks,
                ):
                    assert expected_cfr_step_ms is not None
                    prev_raw_ms = prev_raw_ms + expected_cfr_step_ms
                    consecutive_cfr_fallbacks += 1
                    norm_ms = max(0, int(round(prev_raw_ms - origin_ms)))
                else:
                    raise WookLiveError(
                        code="INVALID_VIDEO_TIMESTAMPS",
                        message="가변 FPS 또는 손상된 타임스탬프 영상에서 실제 프레임 PTS를 검증할 수 없습니다.",
                        fatal=True,
                    )

            def _retrieve_current() -> np.ndarray:
                try:
                    ok, frame = self._cap.retrieve()
                except cv2.error as exc:
                    raise WookLiveError(
                        code="INVALID_VIDEO",
                        message="영상 프레임을 디코딩할 수 없습니다.",
                        fatal=True,
                    ) from exc
                if not ok or frame is None:
                    raise WookLiveError(
                        code="INVALID_VIDEO",
                        message="영상 프레임을 디코딩할 수 없습니다.",
                        fatal=True,
                    )
                return frame

            yield LiveVideoFrame(
                frame_index=frame_index,
                pts_ms=norm_ms,
                width=reported_w,
                height=reported_h,
                _decode_bgr=_retrieve_current,
            )
            frame_index += 1

        if frame_index == 0:
            raise WookLiveError(
                code="INVALID_VIDEO",
                message="읽을 수 있는 영상 프레임이 없습니다.",
                fatal=True,
            )

    def _can_use_verified_cfr_step(
        self,
        *,
        expected_cfr_step_ms: float | None,
        observed_deltas: list[float],
        consecutive_fallbacks: int,
    ) -> bool:
        """검증된 고정 FPS 영상의 마지막 프레임 1건 누락 등 극히 제한된 경우에만 1스텝 보정한다."""
        if expected_cfr_step_ms is None or self._timing.is_vfr is True:
            return False
        if consecutive_fallbacks >= 1 or len(observed_deltas) < 2:
            return False
        return all(abs(d - expected_cfr_step_ms) <= _CFR_DELTA_TOLERANCE_MS for d in observed_deltas)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._cap.release()
            except Exception:
                pass


@contextmanager
def open_live_video(path: Path, *, prefer_pyav: bool = True) -> Iterator[LiveVideoReader]:
    """컨테이너 무결성 확인 후 PyAV(설치 시) 또는 OpenCV 리더를 열고 종료 시 반드시 닫는다."""
    if not path.is_file():
        raise WookLiveError(
            code="INVALID_VIDEO",
            message=f"영상 파일을 찾을 수 없습니다: {path}",
            fatal=True,
        )
    try:
        plate_video_io._check_container_size(os.fspath(path))
    except (InvalidVideoError, OSError) as exc:
        raise WookLiveError(
            code="INVALID_VIDEO",
            message=str(exc) if isinstance(exc, InvalidVideoError) else "영상 파일을 읽을 수 없습니다.",
            fatal=True,
        ) from exc

    reader: LiveVideoReader
    if prefer_pyav and _pyav is not None:
        reader = _PyAvVideoReader(path)
    else:
        reader = _OpenCvVideoReader(path)
    try:
        yield reader
    finally:
        reader.close()
