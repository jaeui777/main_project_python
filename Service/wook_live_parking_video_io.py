"""Wook 실시간 주차분석 전용 영상 입출력, H.264/faststart MP4 인코더, 결과 파일 저장소.

- PyAV(FFmpeg libx264)를 우선 사용하여 원본 CFR/VFR PTS를 정확히 보존하고
  브라우저 호환 H.264(yuv420p) + faststart(moov 선배치) MP4를 스트리밍 인코딩한다.
- 전체 프레임을 메모리에 쌓지 않고 한 프레임씩 디코딩·그리기·인코딩한다.
- 인코더 종료와 완성 컨테이너 검증이 끝난 뒤에만 결과 파일을 원자적으로 확정한다.
- 연결 종료·오류 시 임시 파일, 부분 결과 파일, 영상 핸들, 서브프로세스를 즉시 정리한다.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from math import isfinite
import os
from pathlib import Path
import re
import shutil
import tempfile
from threading import Lock
import time
from typing import BinaryIO, Literal, Protocol
from uuid import uuid4

import cv2
import numpy as np

from Service import plate_video_io
from Service.plate_video_io import InvalidVideoError
from Service.wook_live_parking_models import (
    EncodedVideoArtifact,
    WookLiveParkingDisconnected,
    WookLiveParkingError,
)

try:
    import av as _pyav  # type: ignore[import-not-found]
except ImportError:
    _pyav = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULT_DIR = PROJECT_ROOT / "assets" / "runs" / "wook_live_parking"
DEFAULT_RESULT_TTL_SEC = 1800  # 30분 보관 후 정리
DEFAULT_MAX_STORED_RESULTS = 64
_RESULT_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_MS_TIME_BASE = Fraction(1, 1000)


@dataclass
class DecodedInputFrame:
    """입력 영상의 단일 프레임과 원본 인덱스·정규화 PTS(ms)."""

    frame_index: int
    pts_ms: int
    duration_ms: int | None
    width: int
    height: int
    _decode_bgr: Callable[[], np.ndarray]
    _bgr: np.ndarray | None = field(default=None, repr=False)

    def to_bgr(self) -> np.ndarray:
        if self._bgr is None:
            bgr = self._decode_bgr()
            if bgr is None or bgr.size == 0:
                raise WookLiveParkingError(
                    code="INVALID_VIDEO",
                    message="영상 프레임을 디코딩할 수 없습니다.",
                )
            self._bgr = bgr
            self.height, self.width = int(bgr.shape[0]), int(bgr.shape[1])
        return self._bgr


@dataclass(frozen=True)
class VideoInputMetadata:
    width: int
    height: int
    total_frames: int | None
    avg_fps: float | None


class InputVideoReader(Protocol):
    @property
    def metadata(self) -> VideoInputMetadata: ...
    def iter_frames(self, *, checkpoint: Callable[[], None] | None = None) -> Iterator[DecodedInputFrame]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class VerifiedMp4Info:
    width: int
    height: int
    duration_ms: int
    frame_count: int
    codec_name: str
    pix_fmt: str
    faststart: bool


@contextmanager
def stage_uploaded_video(
    file_stream: BinaryIO,
    filename: str | None,
    *,
    prefix: str = "wook_live_parking_in_",
    checkpoint: Callable[[], None] | None = None,
) -> Iterator[Path]:
    """업로드된 바이너리를 임시 폴더에 저장하고 중단·오류·완료 시 반드시 삭제한다."""
    suffix = Path(filename or "").suffix
    if len(suffix) > 10 or not (suffix.isascii() and suffix.startswith(".") and suffix[1:].isalnum()):
        suffix = ".mp4"

    with tempfile.TemporaryDirectory(prefix=prefix) as directory:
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
        except (WookLiveParkingError, WookLiveParkingDisconnected):
            raise
        except (OSError, ValueError) as exc:
            raise WookLiveParkingError(
                code="UPLOAD_ERROR",
                message="업로드된 영상 파일을 읽는 중 오류가 발생했습니다.",
            ) from exc

        if checkpoint is not None:
            checkpoint()
        if total_bytes == 0:
            raise WookLiveParkingError(
                code="UPLOAD_ERROR",
                message="업로드된 영상 파일이 비어 있습니다.",
            )
        yield path


def check_h264_encoder_available() -> Literal["pyav"]:
    """현재 환경에서 브라우저 호환 H.264(libx264) PyAV 인코더 사용 가능 여부를 확인한다."""
    if _pyav is not None:
        try:
            codec = _pyav.Codec("libx264", "w")
            if codec is not None:
                return "pyav"
        except Exception:
            pass
    raise WookLiveParkingError(
        code="ENCODER_UNAVAILABLE",
        message="브라우저 호환 H.264(libx264) 인코더를 사용할 수 없습니다. PyAV(av) 패키지를 확인해 주세요.",
    )


class _PyAvInputVideoReader:
    """PyAV 컨테이너에서 프레임별 실제 PTS와 길이를 정확히 읽어 내는 리더."""

    def __init__(self, path: Path) -> None:
        if _pyav is None:
            raise WookLiveParkingError(
                code="DECODER_UNAVAILABLE",
                message="PyAV 디코더를 사용할 수 없습니다.",
            )
        try:
            self._container = _pyav.open(os.fspath(path), mode="r")
        except Exception as exc:
            raise WookLiveParkingError(
                code="INVALID_VIDEO",
                message="영상 파일을 열 수 없습니다.",
            ) from exc

        video_streams = [s for s in self._container.streams if s.type == "video"]
        if not video_streams:
            self.close()
            raise WookLiveParkingError(
                code="INVALID_VIDEO",
                message="영상 파일에 비디오 스트림이 없습니다.",
            )
        self._stream = video_streams[0]
        self._closed = False

        raw_frames = getattr(self._stream, "frames", 0) or 0
        total_frames = int(raw_frames) if isinstance(raw_frames, int) and raw_frames > 0 else None
        avg_rate = getattr(self._stream, "average_rate", None)
        avg_fps = float(avg_rate) if avg_rate is not None and float(avg_rate) > 0 else None
        ctx = self._stream.codec_context
        self._metadata = VideoInputMetadata(
            width=int(getattr(ctx, "width", 0) or 0),
            height=int(getattr(ctx, "height", 0) or 0),
            total_frames=total_frames,
            avg_fps=avg_fps,
        )

    @property
    def metadata(self) -> VideoInputMetadata:
        return self._metadata

    def iter_frames(self, *, checkpoint: Callable[[], None] | None = None) -> Iterator[DecodedInputFrame]:
        origin_ms: float | None = None
        prev_raw_ms: float | None = None
        prev_norm_ms = 0
        frame_index = 0
        try:
            frame_iter = iter(self._container.decode(self._stream))
        except Exception as exc:
            raise WookLiveParkingError(
                code="INVALID_VIDEO",
                message="영상 스트림 디코더를 초기화하는 중 오류가 발생했습니다.",
            ) from exc

        while True:
            if checkpoint is not None:
                checkpoint()
            try:
                av_frame = next(frame_iter)
            except StopIteration:
                break
            except (WookLiveParkingError, WookLiveParkingDisconnected):
                raise
            except Exception as exc:
                raise WookLiveParkingError(
                    code="INVALID_VIDEO",
                    message="영상 프레임을 디코딩하는 중 오류가 발생했습니다.",
                ) from exc

            pts = av_frame.pts
            time_base = av_frame.time_base or self._stream.time_base
            if pts is None or time_base is None:
                raise WookLiveParkingError(
                    code="INVALID_VIDEO_TIMESTAMPS",
                    message="영상 프레임에 유효한 표시 시각(PTS)이 없습니다.",
                )
            raw_ms = float(pts * time_base) * 1000.0
            if not isfinite(raw_ms):
                raise WookLiveParkingError(
                    code="INVALID_VIDEO_TIMESTAMPS",
                    message="영상 프레임 표시 시각(PTS)이 유한하지 않습니다.",
                )
            if origin_ms is None:
                origin_ms = raw_ms
                prev_raw_ms = raw_ms
                norm_ms = 0
            else:
                assert prev_raw_ms is not None
                if raw_ms < prev_raw_ms - 1e-3:
                    raise WookLiveParkingError(
                        code="INVALID_VIDEO_TIMESTAMPS",
                        message="영상 프레임 표시 시각(PTS)이 역전되어 처리할 수 없습니다.",
                    )
                prev_raw_ms = raw_ms
                norm_ms = max(prev_norm_ms, int(round(raw_ms - origin_ms)))
            prev_norm_ms = norm_ms

            dur_ms: int | None = None
            raw_dur = getattr(av_frame, "duration", None)
            if raw_dur is not None and raw_dur > 0:
                d_val = float(raw_dur * time_base) * 1000.0
                if isfinite(d_val) and d_val > 0:
                    dur_ms = max(1, int(round(d_val)))

            yield DecodedInputFrame(
                frame_index=frame_index,
                pts_ms=norm_ms,
                duration_ms=dur_ms,
                width=int(av_frame.width),
                height=int(av_frame.height),
                _decode_bgr=lambda frame=av_frame: frame.to_ndarray(format="bgr24"),
            )
            frame_index += 1

        if frame_index == 0:
            raise WookLiveParkingError(
                code="INVALID_VIDEO",
                message="읽을 수 있는 영상 프레임이 없습니다.",
            )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._container.close()
            except Exception:
                pass


@contextmanager
def open_input_video(path: Path) -> Iterator[InputVideoReader]:
    """컨테이너 무결성을 확인한 뒤 입력 영상을 열고 종료 시 반드시 닫는다."""
    if not path.is_file():
        raise WookLiveParkingError(
            code="INVALID_VIDEO",
            message=f"영상 파일을 찾을 수 없습니다: {path}",
        )
    try:
        plate_video_io._check_container_size(os.fspath(path))
    except (InvalidVideoError, OSError) as exc:
        raise WookLiveParkingError(
            code="INVALID_VIDEO",
            message=str(exc) if isinstance(exc, InvalidVideoError) else "영상 파일을 읽을 수 없습니다.",
        ) from exc

    reader = _PyAvInputVideoReader(path)
    try:
        yield reader
    finally:
        reader.close()


def _pad_to_even_dimensions(bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w == target_w and h == target_h:
        return bgr
    pad_right = max(0, target_w - w)
    pad_bottom = max(0, target_h - h)
    return cv2.copyMakeBorder(bgr, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def _check_mp4_faststart(path: Path) -> bool:
    """MP4 최상위 박스를 스캔해 moov가 mdat 앞에 위치하는지(faststart) 확인한다."""
    try:
        with path.open("rb") as f:
            size = os.fstat(f.fileno()).st_size
            pos = 0
            moov_pos: int | None = None
            mdat_pos: int | None = None
            while pos + 8 <= size:
                f.seek(pos)
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                box_size = int.from_bytes(hdr[:4], "big")
                box_type = hdr[4:8]
                if box_size == 0:
                    box_size = size - pos
                elif box_size == 1:
                    ext = f.read(8)
                    if len(ext) < 8:
                        break
                    box_size = int.from_bytes(ext, "big")
                if box_size < 8 or pos + box_size > size:
                    break
                if box_type == b"moov" and moov_pos is None:
                    moov_pos = pos
                elif box_type == b"mdat" and mdat_pos is None:
                    mdat_pos = pos
                pos += box_size
            return moov_pos is not None and mdat_pos is not None and moov_pos < mdat_pos
    except OSError:
        return False


def verify_encoded_mp4(path: Path, *, fallback_duration_ms: int = 0) -> VerifiedMp4Info:
    """인코더 종료 후 생성된 MP4가 실제 H.264/yuv420p/faststart 재생 가능 파일인지 검증한다."""
    if not path.is_file() or path.stat().st_size == 0:
        raise WookLiveParkingError(
            code="ENCODING_FAILED",
            message="결과 MP4 파일이 정상적으로 생성되지 않았습니다.",
        )
    if _pyav is None:
        raise WookLiveParkingError(
            code="ENCODER_UNAVAILABLE",
            message="결과 MP4 검증에 필요한 PyAV를 사용할 수 없습니다.",
        )

    faststart = _check_mp4_faststart(path)
    try:
        with _pyav.open(os.fspath(path), mode="r") as container:
            video_streams = [s for s in container.streams if s.type == "video"]
            if not video_streams:
                raise WookLiveParkingError(
                    code="ENCODING_FAILED",
                    message="생성된 MP4에 비디오 스트림이 없습니다.",
                )
            vs = video_streams[0]
            codec_name = str(vs.codec_context.name or "").lower()
            if codec_name != "h264":
                raise WookLiveParkingError(
                    code="ENCODING_FAILED",
                    message=f"브라우저 호환 H.264 코덱이 아닙니다: {codec_name}",
                )

            frame_count = 0
            first_pix_fmt = ""
            width = int(vs.codec_context.width or 0)
            height = int(vs.codec_context.height or 0)
            for decoded in container.decode(vs):
                if frame_count == 0:
                    first_pix_fmt = str(decoded.format.name or "")
                    width = int(decoded.width)
                    height = int(decoded.height)
                frame_count += 1
                # 첫 프레임 디코딩 + 스트림 헤더 검증으로 손상 여부 확인
                break

            if frame_count == 0 or width <= 0 or height <= 0:
                raise WookLiveParkingError(
                    code="ENCODING_FAILED",
                    message="생성된 MP4에서 디코딩 가능한 프레임이 없습니다.",
                )
            if first_pix_fmt != "yuv420p":
                raise WookLiveParkingError(
                    code="ENCODING_FAILED",
                    message=f"브라우저 호환 픽셀 형식(yuv420p)이 아닙니다: {first_pix_fmt}",
                )

            duration_ms = 0
            if vs.duration is not None and vs.time_base is not None:
                d_val = float(vs.duration * vs.time_base) * 1000.0
                if isfinite(d_val) and d_val > 0:
                    duration_ms = int(round(d_val))
            elif container.duration is not None and container.duration > 0:
                duration_ms = int(round(container.duration / 1000.0))
            if duration_ms <= 0:
                duration_ms = max(1, int(fallback_duration_ms))

            reported_frames = int(vs.frames) if getattr(vs, "frames", 0) else frame_count
            return VerifiedMp4Info(
                width=width,
                height=height,
                duration_ms=duration_ms,
                frame_count=reported_frames,
                codec_name=codec_name,
                pix_fmt=first_pix_fmt,
                faststart=faststart,
            )
    except WookLiveParkingError:
        raise
    except Exception as exc:
        raise WookLiveParkingError(
            code="ENCODING_FAILED",
            message=f"결과 MP4 파일 검증에 실패했습니다: {exc}",
        ) from exc


class H264Mp4Writer:
    """PyAV libx264 기반으로 원본 PTS(CFR/VFR)와 faststart를 보존해 MP4를 스트리밍 인코딩한다."""

    def __init__(self, tmp_path: Path, *, width: int, height: int) -> None:
        if _pyav is None:
            raise WookLiveParkingError(
                code="ENCODER_UNAVAILABLE",
                message="PyAV(libx264) 인코더를 사용할 수 없습니다.",
            )
        if width <= 0 or height <= 0:
            raise WookLiveParkingError(
                code="INVALID_VIDEO",
                message="인코딩할 영상 해상도가 유효하지 않습니다.",
            )
        self.tmp_path = tmp_path
        self.source_width = width
        self.source_height = height
        # yuv420p는 짝수 해상도가 필수이므로 홀수 해상도만 최소 1px 패딩한다.
        self.encoded_width = width + (width % 2)
        self.encoded_height = height + (height % 2)
        self._closed = False
        self._finished = False
        self._frames_written = 0
        self._last_pts_ms: int | None = None
        self._last_delta_ms: int = 40

        try:
            self._container = _pyav.open(
                os.fspath(tmp_path),
                mode="w",
                options={"movflags": "+faststart"},
            )
            self._stream = self._container.add_stream("libx264")
            ctx = self._stream.codec_context
            ctx.width = self.encoded_width
            ctx.height = self.encoded_height
            ctx.pix_fmt = "yuv420p"
            ctx.time_base = _MS_TIME_BASE
            ctx.max_b_frames = 0
            ctx.options = {"preset": "veryfast", "crf": "23"}
            self._stream.time_base = _MS_TIME_BASE
        except Exception as exc:
            self.abort()
            raise WookLiveParkingError(
                code="ENCODER_UNAVAILABLE",
                message=f"H.264 인코더를 초기화할 수 없습니다: {exc}",
            ) from exc

    def write_frame(self, bgr: np.ndarray, pts_ms: int) -> None:
        if self._closed:
            raise WookLiveParkingError(
                code="ENCODING_FAILED",
                message="이미 종료된 인코더에는 프레임을 기록할 수 없습니다.",
            )
        safe_pts = max(0, int(pts_ms))
        if self._last_pts_ms is not None:
            if safe_pts <= self._last_pts_ms:
                safe_pts = self._last_pts_ms + 1
            self._last_delta_ms = safe_pts - self._last_pts_ms
        self._last_pts_ms = safe_pts

        frame_bgr = _pad_to_even_dimensions(bgr, self.encoded_width, self.encoded_height)
        try:
            av_frame = _pyav.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
            av_frame.pts = safe_pts
            av_frame.time_base = _MS_TIME_BASE
            for packet in self._stream.encode(av_frame):
                self._container.mux(packet)
            self._frames_written += 1
        except Exception as exc:
            self.abort()
            raise WookLiveParkingError(
                code="ENCODING_FAILED",
                message=f"결과 영상 프레임 인코딩 중 오류가 발생했습니다: {exc}",
            ) from exc

    def finish(self, *, last_frame_duration_ms: int | None = None) -> VerifiedMp4Info:
        """인코더를 플러시하고 컨테이너를 정상 종료한 뒤 결과 MP4 재생 가능성을 검증한다."""
        if self._closed:
            raise WookLiveParkingError(
                code="ENCODING_FAILED",
                message="인코더가 이미 종료되었습니다.",
            )
        if self._frames_written <= 0:
            self.abort()
            raise WookLiveParkingError(
                code="ENCODING_FAILED",
                message="인코딩된 프레임이 없어 결과 MP4를 생성할 수 없습니다.",
            )

        try:
            for packet in self._stream.encode(None):
                self._container.mux(packet)
            self._container.close()
            self._closed = True
        except Exception as exc:
            self.abort()
            raise WookLiveParkingError(
                code="ENCODING_FAILED",
                message=f"결과 MP4 마무리에 실패했습니다: {exc}",
            ) from exc

        tail_dur = last_frame_duration_ms if (last_frame_duration_ms and last_frame_duration_ms > 0) else self._last_delta_ms
        fallback_dur = (self._last_pts_ms or 0) + max(1, tail_dur)
        try:
            verified = verify_encoded_mp4(self.tmp_path, fallback_duration_ms=fallback_dur)
        except Exception:
            self._remove_tmp()
            raise
        if not verified.faststart:
            self._remove_tmp()
            raise WookLiveParkingError(
                code="ENCODING_FAILED",
                message="결과 MP4에 faststart(moov 선배치)가 적용되지 않았습니다.",
            )
        self._finished = True
        return verified

    def abort(self) -> None:
        """중단·실패 시 인코더 핸들을 닫고 불완전한 임시 MP4를 즉시 삭제한다."""
        if not self._closed:
            self._closed = True
            container = getattr(self, "_container", None)
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass
        if not self._finished:
            self._remove_tmp()

    def _remove_tmp(self) -> None:
        try:
            self.tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


@dataclass
class _StoredResultEntry:
    artifact: EncodedVideoArtifact
    created_at: float


class LiveParkingResultStore:
    """서버 생성 result_id로 완성된 MP4만 보관·조회·삭제하고 만료 파일을 정리한다."""

    def __init__(
        self,
        *,
        base_dir: Path | None = None,
        ttl_sec: float | None = None,
        max_results: int = DEFAULT_MAX_STORED_RESULTS,
    ) -> None:
        env_dir = os.getenv("WOOK_LIVE_PARKING_RESULT_DIR")
        resolved_dir = base_dir or (Path(env_dir.strip()) if env_dir and env_dir.strip() else DEFAULT_RESULT_DIR)
        self._base_dir = resolved_dir.resolve()
        if ttl_sec is not None:
            self._ttl_sec = max(1.0, float(ttl_sec))
        else:
            raw_ttl = os.getenv("WOOK_LIVE_PARKING_RESULT_TTL_SEC")
            try:
                parsed_ttl = float(raw_ttl) if raw_ttl else float(DEFAULT_RESULT_TTL_SEC)
            except ValueError:
                parsed_ttl = float(DEFAULT_RESULT_TTL_SEC)
            self._ttl_sec = max(1.0, parsed_ttl)
        self._max_results = max(1, int(max_results))
        self._lock = Lock()
        self._entries: dict[str, _StoredResultEntry] = {}

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def _ensure_dir(self) -> None:
        self._base_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def validate_result_id(result_id: str) -> str | None:
        if not isinstance(result_id, str):
            return None
        cleaned = result_id.strip().lower()
        return cleaned if _RESULT_ID_PATTERN.fullmatch(cleaned) else None

    def _safe_path_for_id(self, result_id: str) -> Path | None:
        valid = self.validate_result_id(result_id)
        if valid is None:
            return None
        candidate = (self._base_dir / f"{valid}.mp4").resolve()
        if candidate.parent != self._base_dir:
            return None
        return candidate

    def reserve_temp_path(self) -> Path:
        """허용된 결과 디렉터리 내에 인코딩 전용 임시 파일 경로를 생성한다."""
        self._ensure_dir()
        return self._base_dir / f".tmp_{uuid4().hex}.mp4"

    def commit_result(
        self,
        tmp_path: Path,
        *,
        width: int,
        height: int,
        duration_ms: int,
    ) -> EncodedVideoArtifact:
        """검증이 완료된 임시 MP4를 서버 발급 result_id 경로로 원자 이동하고 등록한다."""
        self._ensure_dir()
        result_id = uuid4().hex
        final_path = self._safe_path_for_id(result_id)
        assert final_path is not None

        try:
            os.replace(tmp_path, final_path)
        except OSError as exc:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise WookLiveParkingError(
                code="ENCODING_FAILED",
                message="완성된 결과 MP4를 저장할 수 없습니다.",
            ) from exc

        artifact = EncodedVideoArtifact(
            result_id=result_id,
            path=final_path,
            width=int(width),
            height=int(height),
            duration_ms=max(1, int(duration_ms)),
            mime_type="video/mp4",
        )
        now = time.time()
        with self._lock:
            self._entries[result_id] = _StoredResultEntry(artifact=artifact, created_at=now)
            self._cleanup_locked(now)
        return artifact

    def get_video_path(self, result_id: str) -> Path | None:
        """보관 중이고 유효한 완성 MP4 경로만 반환한다."""
        valid = self.validate_result_id(result_id)
        if valid is None:
            return None
        now = time.time()
        with self._lock:
            self._cleanup_locked(now)
            entry = self._entries.get(valid)
            if entry is not None:
                if entry.artifact.path.is_file():
                    return entry.artifact.path
                self._entries.pop(valid, None)
                return None

        # 프로세스 재시작 등으로 메모리에 없더라도 만료되지 않은 허용 경로 파일은 안전하게 확인한다.
        candidate = self._safe_path_for_id(valid)
        if candidate is None or not candidate.is_file():
            return None
        try:
            age = now - candidate.stat().st_mtime
        except OSError:
            return None
        if age > self._ttl_sec:
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                pass
            return None
        return candidate

    def delete_result(self, result_id: str) -> bool:
        """결과 MP4를 삭제한다. 이미 삭제되었어도 예외 없이 False를 반환한다."""
        valid = self.validate_result_id(result_id)
        if valid is None:
            return False
        removed = False
        with self._lock:
            entry = self._entries.pop(valid, None)
            if entry is not None:
                try:
                    if entry.artifact.path.exists():
                        entry.artifact.path.unlink(missing_ok=True)
                        removed = True
                except OSError:
                    pass
        candidate = self._safe_path_for_id(valid)
        if candidate is not None and candidate.is_file():
            try:
                candidate.unlink(missing_ok=True)
                removed = True
            except OSError:
                pass
        return removed

    def sweep_expired(self) -> int:
        now = time.time()
        with self._lock:
            return self._cleanup_locked(now)

    def _cleanup_locked(self, now: float) -> int:
        removed_count = 0
        expired_ids = [
            rid for rid, entry in self._entries.items() if (now - entry.created_at) > self._ttl_sec
        ]
        for rid in expired_ids:
            entry = self._entries.pop(rid, None)
            if entry is not None:
                try:
                    entry.artifact.path.unlink(missing_ok=True)
                    removed_count += 1
                except OSError:
                    pass

        # 최대 보관 개수를 초과하면 오래된 결과부터 정리해 디스크 누적을 방지한다.
        if len(self._entries) > self._max_results:
            ordered = sorted(self._entries.items(), key=lambda kv: kv[1].created_at)
            excess = len(self._entries) - self._max_results
            for rid, entry in ordered[:excess]:
                self._entries.pop(rid, None)
                try:
                    entry.artifact.path.unlink(missing_ok=True)
                    removed_count += 1
                except OSError:
                    pass

        # 만료된 디스크 잔여 파일 및 고아 임시 파일 정리
        if self._base_dir.is_dir():
            for child in self._base_dir.iterdir():
                if not child.is_file() or child.suffix.lower() != ".mp4":
                    continue
                try:
                    age = now - child.stat().st_mtime
                except OSError:
                    continue
                if child.name.startswith(".tmp_"):
                    if age > max(600.0, self._ttl_sec):
                        try:
                            child.unlink(missing_ok=True)
                            removed_count += 1
                        except OSError:
                            pass
                elif age > self._ttl_sec and child.stem not in self._entries:
                    try:
                        child.unlink(missing_ok=True)
                        removed_count += 1
                    except OSError:
                        pass
        return removed_count


_default_result_store = LiveParkingResultStore()


def get_result_store() -> LiveParkingResultStore:
    return _default_result_store
