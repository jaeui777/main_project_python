"""나가기(Nagagi) 출구 번호판 분석 서비스 단위 테스트 (외부 ONNX 모델 미사용)."""

from __future__ import annotations

import io
from pathlib import Path
from threading import Barrier, Lock
import time
import unittest

import numpy as np

from Service import nagagi_plate_service
from Service.nagagi_models import NagagiError, NagagiPlateConfig
from Service.wook_live_video_io import LiveVideoFrame


def _encode_frame(index: int, width: int = 640, height: int = 360) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[0, 0, 0] = index % 256
    frame[0, 0, 1] = index // 256
    return frame


def _decode_frame_index(frame: np.ndarray) -> int:
    return int(frame[0, 0, 0]) + int(frame[0, 0, 1]) * 256


class _FakeVideoReader:
    def __init__(self, pts_ms_list: list[int], *, total_frames: int | None = None) -> None:
        self._pts = pts_ms_list
        self.total_frames = total_frames
        self.frames_yielded = 0
        self.closed = False

    def iter_frames(self, *, checkpoint=None):
        for idx, pts_ms in enumerate(self._pts):
            if checkpoint is not None:
                checkpoint()
            self.frames_yielded += 1
            yield LiveVideoFrame(
                frame_index=idx,
                pts_ms=pts_ms,
                width=640,
                height=360,
                _decode_bgr=lambda i=idx: _encode_frame(i),
            )

    def close(self) -> None:
        self.closed = True


class _FakePlateRecognizer:
    """테스트 전용 번호판 탐지/OCR 주입기."""

    def __init__(
        self,
        dets_by_frame: dict[int, list[tuple[list[float], float]]],
        ocr_by_frame: dict[int, tuple[str, bool] | tuple[str, bool, float | None]],
    ) -> None:
        self._dets_by_frame = dets_by_frame
        self._ocr_by_frame = ocr_by_frame
        self.ocr_call_frames: list[int] = []

    def fit_frame(self, bgr: np.ndarray) -> np.ndarray:
        return bgr

    def detect_plates(self, frame: np.ndarray, *, target_box=None, adaptive_tiling=True):
        return list(self._dets_by_frame.get(_decode_frame_index(frame), []))

    def read_plate(self, frame: np.ndarray, box: list[float]):
        fidx = _decode_frame_index(frame)
        self.ocr_call_frames.append(fidx)
        return self._ocr_by_frame.get(fidx, ("", False))


class _RecordingEmitter:
    def __init__(self, reader: _FakeVideoReader | None = None) -> None:
        self.events: list[tuple[str, dict, int]] = []
        self._reader = reader

    def checkpoint(self) -> None:
        return None

    def emit(self, event_type: str, data: dict) -> None:
        yielded = self._reader.frames_yielded if self._reader is not None else 0
        self.events.append((event_type, dict(data), yielded))


class NagagiPlateServiceTest(unittest.TestCase):
    def test_multi_vehicle_early_confirm_dedup_unreadable_same_plate_passages_and_last_flush(self):
        # frame_step=1, start_hits=2, min_votes=3, lost_frames=3
        # 차량 1 (frames 0..10): "12가3456" — frame 1에서 승격+OCR1, frame 2 OCR2, frame 3 OCR3 -> 즉시 확정!
        #         frames 4..10 계속 화면에 남아있어도 plate_confirmed 재발행 및 추가 OCR 없음!
        # 공백 (frames 11..13): lost_frames=3 도달 -> 차량 1 종료
        # 차량 2 (frames 14..18): 판독 실패("", False) -> 공백(frames 19..21)에서 plate_unreadable 발행
        # 차량 3 (frames 22..26): 차량 1과 동일한 번호판 "12가3456"의 별도 통과 -> 임의로 합치지 않고 새 detectionId 발행!
        # 공백 (frames 27..29): 차량 3 종료
        # 차량 4 (frames 30..32): 영상 종료 시점에 아직 2표만 모인 미확정 마지막 차량 -> EOF flush로 plate_unreadable 발행!
        pts = [i * 100 for i in range(33)]
        box = [200.0, 150.0, 320.0, 190.0]

        dets: dict[int, list[tuple[list[float], float]]] = {}
        ocr: dict[int, tuple[str, bool]] = {}

        for i in range(0, 11):
            dets[i] = [(box, 0.92)]
            ocr[i] = ("12가3456", True)
        for i in range(14, 19):
            dets[i] = [(box, 0.85)]
            ocr[i] = ("", False)
        for i in range(22, 27):
            dets[i] = [(box, 0.91)]
            ocr[i] = ("12가3456", True)
        for i in range(30, 33):
            dets[i] = [(box, 0.88)]
            ocr[i] = ("56나7890", True)  # frame 31, 32 => 2표만 누적 후 EOF

        reader = _FakeVideoReader(pts, total_frames=len(pts))
        recognizer = _FakePlateRecognizer(dets, ocr)
        emitter = _RecordingEmitter(reader)
        cfg = NagagiPlateConfig(
            frame_step=1,
            start_hits=2,
            lost_frames=3,
            min_votes=3,
            vote_ratio=0.30,
            max_ocr_runs=12,
            progress_min_frame_step=10,
            progress_min_interval_sec=0.0,
        )

        nagagi_plate_service.analyze_nagagi_video_reader(
            session_id="sess-multi",
            reader=reader,
            recognizer=recognizer,
            emitter=emitter,
            config=cfg,
        )

        types = [et for et, _, _ in emitter.events]
        self.assertEqual(types[0], "started")
        self.assertEqual(types[-1], "completed")

        # 1) 차량 1: 전체 영상(33프레임) 종료 전에 frame 3(yielded=4)에서 즉시 확정되고, frames 4..10 중복 확정·추가 OCR 없음
        confirmed = [(data, yielded) for et, data, yielded in emitter.events if et == "plate_confirmed"]
        self.assertEqual(len(confirmed), 2)
        c1_data, c1_yielded = confirmed[0]
        self.assertEqual(c1_data["plateNumber"], "12가3456")
        self.assertEqual(c1_data["videoTimeMs"], 300)
        self.assertIsNone(c1_data["confidence"])
        self.assertEqual(c1_yielded, 4)  # 전체 33프레임 중 4번째 프레임에서 즉시 송신
        self.assertEqual([f for f in recognizer.ocr_call_frames if f <= 10], [1, 2, 3])

        # 2) 차량 3: 동일 번호판("12가3456")이지만 별도 통과이므로 서로 다른 detectionId로 발행됨
        c3_data, c3_yielded = confirmed[1]
        self.assertEqual(c3_data["plateNumber"], "12가3456")
        self.assertNotEqual(c3_data["detectionId"], c1_data["detectionId"])
        self.assertLess(c3_yielded, len(pts))

        # 3) 차량 2(판독 실패) + 차량 4(마지막 차량 EOF flush 미확정) -> plate_unreadable 2건
        unreadable = [data for et, data, _ in emitter.events if et == "plate_unreadable"]
        self.assertEqual(len(unreadable), 2)
        self.assertIsNone(unreadable[0]["plateNumber"])
        self.assertEqual(unreadable[0]["reason"], "OCR_READ_FAILED")
        self.assertIsNone(unreadable[1]["plateNumber"])
        self.assertEqual(unreadable[1]["reason"], "VIDEO_END_UNCONFIRMED")

        # 4) progress: 0~1 범위, 단조 비감소
        progress_vals = [data["progress"] for et, data, _ in emitter.events if et == "progress"]
        self.assertGreaterEqual(len(progress_vals), 2)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in progress_vals))
        self.assertEqual(progress_vals, sorted(progress_vals))

        # 5) completed 요약 카운트 일치
        completed_data = emitter.events[-1][1]
        self.assertEqual(
            completed_data,
            {
                "detectedVehicleCount": 4,
                "confirmedCount": 2,
                "unreadableCount": 2,
            },
        )

    def test_progress_null_when_total_frames_unknown_and_explicit_ocr_confidence(self):
        pts = [0, 100, 200, 300, 400]
        box = [100.0, 100.0, 220.0, 140.0]
        dets = {i: [(box, 0.99)] for i in range(5)}
        ocr = {i: ("34다5678", True, 0.84) for i in range(5)}

        reader = _FakeVideoReader(pts, total_frames=None)
        recognizer = _FakePlateRecognizer(dets, ocr)
        emitter = _RecordingEmitter(reader)
        cfg = NagagiPlateConfig(
            frame_step=1,
            start_hits=2,
            min_votes=3,
            progress_min_frame_step=2,
            progress_min_interval_sec=0.0,
        )

        nagagi_plate_service.analyze_nagagi_video_reader(
            session_id="sess-null-total",
            reader=reader,
            recognizer=recognizer,
            emitter=emitter,
            config=cfg,
        )

        self.assertIsNone(emitter.events[0][1]["totalFrames"])
        progress_events = [data for et, data, _ in emitter.events if et == "progress"]
        self.assertGreater(len(progress_events), 0)
        for p in progress_events:
            self.assertIsNone(p["totalFrames"])
            self.assertIsNone(p["progress"])

        confirmed = [data for et, data, _ in emitter.events if et == "plate_confirmed"]
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(confirmed[0]["confidence"], 0.84)

    def test_stage_video_rejects_empty_unsupported_and_ignores_unsafe_filename(self):
        # 1) 빈 파일 -> 400 EMPTY_VIDEO_FILE
        with self.assertRaises(NagagiError) as ctx_empty:
            with nagagi_plate_service.stage_nagagi_video(io.BytesIO(b""), "exit.mp4"):
                pass
        self.assertEqual(ctx_empty.exception.status_code, 400)
        self.assertEqual(ctx_empty.exception.code, "EMPTY_VIDEO_FILE")

        # 2) 지원하지 않는 확장자 -> 415 UNSUPPORTED_VIDEO_FORMAT
        with self.assertRaises(NagagiError) as ctx_ext:
            with nagagi_plate_service.stage_nagagi_video(io.BytesIO(b"hello"), "notes.txt"):
                pass
        self.assertEqual(ctx_ext.exception.status_code, 415)
        self.assertEqual(ctx_ext.exception.code, "UNSUPPORTED_VIDEO_FORMAT")

        # 3) 확장자 위장(JSON 내용을 .mp4로 업로드) -> 415 UNSUPPORTED_VIDEO_FORMAT
        with self.assertRaises(NagagiError) as ctx_magic:
            with nagagi_plate_service.stage_nagagi_video(io.BytesIO(b'{"not":"video"}'), "fake.mp4"):
                pass
        self.assertEqual(ctx_magic.exception.status_code, 415)
        self.assertEqual(ctx_magic.exception.code, "UNSUPPORTED_VIDEO_FORMAT")

        # 4) 경로 탐색 filename("../../evil.mp4")이어도 안전 경로(input.mp4) 사용 및 종료 시 정리
        staged_path: Path | None = None
        with nagagi_plate_service.stage_nagagi_video(io.BytesIO(b"\x00\x00\x00\x18ftypmp42"), "../../evil.mp4") as p:
            staged_path = p
            self.assertEqual(p.name, "input.mp4")
            self.assertTrue(p.is_file())
        assert staged_path is not None
        self.assertFalse(staged_path.exists())
        self.assertFalse(staged_path.parent.exists())

    def test_shared_model_adapter_serializes_concurrent_calls(self):
        # _SharedPlateModelAdapter가 기존 모델의 동시 read_plate 호출을 직렬화하는지 검증
        active = 0
        max_concurrent = 0
        probe_lock = Lock()
        barrier = Barrier(2)

        class _MockSharedOnnxModel:
            def read_plate(self, _img, _box):
                nonlocal active, max_concurrent
                with probe_lock:
                    active += 1
                    max_concurrent = max(max_concurrent, active)
                time.sleep(0.03)
                with probe_lock:
                    active -= 1
                return "12가3456", True

        adapter = nagagi_plate_service._SharedPlateModelAdapter(_MockSharedOnnxModel(), Lock())
        frame = _encode_frame(0)

        import threading

        def worker():
            barrier.wait()
            adapter.read_plate(frame, [0.0, 0.0, 100.0, 40.0])

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        self.assertEqual(max_concurrent, 1)


if __name__ == "__main__":
    unittest.main()
