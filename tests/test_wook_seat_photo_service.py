from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
from threading import Barrier, Lock
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from PIL import Image

from Service import parking_seat_service
from Service.admin import wook_seat_photo_service
from Service.admin.wook_seat_photo_service import (
    WookSeatPhotoConfig,
    WookSeatPhotoError,
    analyze_wook_seat_photo_bytes,
    normalize_wook_seat_photo_result,
    read_bounded_upload_bytes,
    validate_wook_seat_photo_request,
)


def _make_image_bytes(width: int = 800, height: int = 600, *, fmt: str = "PNG", color=(80, 90, 100)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format=fmt)
    return buf.getvalue()


class _FakeTensor:
    def __init__(self, data):
        self._data = data

    def cpu(self):
        return self

    def tolist(self):
        return list(self._data)


def _make_yolo_result(boxes_with_conf: list[tuple[float, list[float]]]):
    if not boxes_with_conf:
        return [SimpleNamespace(boxes=None, masks=None)]
    confs = [c for c, _ in boxes_with_conf]
    xyxys = [b for _, b in boxes_with_conf]
    return [
        SimpleNamespace(
            boxes=SimpleNamespace(conf=_FakeTensor(confs), xyxy=_FakeTensor(xyxys)),
            masks=None,
        )
    ]


class WookSeatPhotoServiceTest(unittest.TestCase):
    def test_split_half_coordinates_mapped_to_original_and_unknown_status_preserved(self):
        # 원본 800x600 이미지를 좌(0..400), 우(400..800)로 분할 추론한 뒤 원본 좌표로 복원되는지 검증
        image_bytes = _make_image_bytes(800, 600, fmt="PNG")
        call_index = 0

        class FakeDetectModel:
            task = "detect"

            def predict(self, crop, **kwargs):
                nonlocal call_index
                call_index += 1
                # classes=[0, 1]로 empty/occupied 모두 검출하는지 확인
                self.last_classes = kwargs.get("classes")
                if call_index == 1:
                    # 좌측 반쪽(0..400): 아래쪽(y=380..500)이 1번, 위쪽(y=120..240)이 2번
                    return _make_yolo_result(
                        [
                            (0.91, [40.0, 120.0, 220.0, 240.0]),
                            (0.84, [40.0, 380.0, 220.0, 500.0]),
                        ]
                    )
                # 우측 반쪽(로컬 x=120..300 -> 원본 x=520..700)
                return _make_yolo_result([(0.88, [120.0, 360.0, 300.0, 480.0])])

        fake_model = FakeDetectModel()
        analysis_id = str(uuid4())
        with patch.object(parking_seat_service, "get_model", return_value=fake_model):
            res = analyze_wook_seat_photo_bytes(
                image_bytes=image_bytes,
                analysis_id=analysis_id,
                zone_id=123,
                zone_name="A",
            )

        self.assertEqual(fake_model.last_classes, [0, 1])
        self.assertEqual(res.analysis_id, analysis_id)
        self.assertEqual(res.zone_id, 123)
        self.assertEqual(res.zone_name, "A")
        self.assertEqual(res.image_size.width, 800)
        self.assertEqual(res.image_size.height, 600)
        self.assertEqual(res.total_bays, 3)
        self.assertEqual(len(res.seats), res.total_bays)
        self.assertEqual(res.warnings, [])

        # 정렬 일관성: 좌측 아래->위 (left-01, left-02), 우측 (right-11)
        self.assertEqual([s.detected_id for s in res.seats], ["left-01", "left-02", "right-11"])
        self.assertEqual([s.seat_no for s in res.seats], ["A-01", "A-02", "A-11"])
        self.assertEqual([s.row for s in res.seats], ["left", "left", "right"])
        # available=True가 EMPTY로 바뀌지 않고 항상 UNKNOWN 유지
        self.assertTrue(all(s.occupancy_status == "UNKNOWN" for s in res.seats))
        # 실제 모델 confidence가 보존됨
        self.assertEqual([s.confidence for s in res.seats], [0.84, 0.91, 0.88])

        # 우측 좌표가 +400(midpoint) 변환되어 원본 x 범위 [520, 700] 안에 있어야 함
        right_seat = res.seats[2]
        xs = [pt[0] for pt in right_seat.polygon]
        ys = [pt[1] for pt in right_seat.polygon]
        self.assertEqual(min(xs), 520)
        self.assertEqual(max(xs), 700)
        self.assertEqual(min(ys), 360)
        self.assertEqual(max(ys), 480)

    def test_two_different_photos_never_accumulate_or_mix_results(self):
        img1 = _make_image_bytes(600, 400, color=(10, 10, 10))
        img2 = _make_image_bytes(800, 600, color=(200, 200, 200))

        class FakeModel:
            task = "detect"

            def predict(self, crop, **kwargs):
                # 첫 번째 사진(어두운 픽셀)은 좌측 2면, 두 번째 사진(밝은 픽셀)은 좌측 1면만 반환
                mean_val = float(crop.mean())
                if mean_val < 100:
                    if crop.shape[1] == 300 and int(crop[0, 0, 0]) == 10:
                        return _make_yolo_result(
                            [(0.9, [20.0, 80.0, 120.0, 160.0]), (0.85, [20.0, 200.0, 120.0, 280.0])]
                        )
                    return _make_yolo_result([])
                return _make_yolo_result([(0.95, [30.0, 100.0, 150.0, 220.0])])

        aid1, aid2 = str(uuid4()), str(uuid4())
        with patch.object(parking_seat_service, "get_model", return_value=FakeModel()):
            r1 = analyze_wook_seat_photo_bytes(image_bytes=img1, analysis_id=aid1, zone_id=1, zone_name="A")
            r2 = analyze_wook_seat_photo_bytes(image_bytes=img2, analysis_id=aid2, zone_id=2, zone_name="B")

        self.assertEqual(r1.analysis_id, aid1)
        self.assertEqual(r2.analysis_id, aid2)
        self.assertEqual(r1.total_bays, 4)
        self.assertEqual(r2.total_bays, 2)
        self.assertEqual(r1.image_size.width, 600)
        self.assertEqual(r2.image_size.width, 800)
        self.assertTrue(all(s.seat_no.startswith("A-") for s in r1.seats))
        self.assertTrue(all(s.seat_no.startswith("B-") for s in r2.seats))

    def test_side_bay_limit_exceeded_emits_warning_without_breaking_numbering(self):
        # 좌측에 12개의 유효 후보가 검출된 경우: 1~10번 규칙을 깨지 않고 경고(SIDE_BAY_LIMIT_EXCEEDED)를 발행해야 함
        image_bytes = _make_image_bytes(1000, 1400)
        left_boxes = [
            (0.95 - i * 0.01, [40.0, 40.0 + i * 105.0, 280.0, 120.0 + i * 105.0])
            for i in range(12)
        ]

        class FakeCrowdedModel:
            task = "detect"

            def __init__(self):
                self.calls = 0

            def predict(self, crop, **kwargs):
                self.calls += 1
                return _make_yolo_result(left_boxes if self.calls == 1 else [])

        with patch.object(parking_seat_service, "get_model", return_value=FakeCrowdedModel()):
            res = analyze_wook_seat_photo_bytes(
                image_bytes=image_bytes,
                analysis_id=str(uuid4()),
                zone_id=7,
                zone_name="C",
            )

        self.assertEqual(res.total_bays, 10)
        self.assertEqual(len(res.seats), 10)
        self.assertEqual(len({s.detected_id for s in res.seats}), 10)
        self.assertEqual(len({s.seat_no for s in res.seats}), 10)
        self.assertEqual([w.code for w in res.warnings], ["SIDE_BAY_LIMIT_EXCEEDED"])
        self.assertIn("12", res.warnings[0].message)
        self.assertIn("2", res.warnings[0].message)

    def test_zero_detections_returns_empty_seats_with_explicit_warning(self):
        image_bytes = _make_image_bytes(640, 480)

        class EmptyModel:
            task = "detect"

            def predict(self, crop, **kwargs):
                return _make_yolo_result([])

        with patch.object(parking_seat_service, "get_model", return_value=EmptyModel()):
            res = analyze_wook_seat_photo_bytes(
                image_bytes=image_bytes,
                analysis_id=str(uuid4()),
                zone_id=9,
                zone_name="D",
            )

        self.assertEqual(res.total_bays, 0)
        self.assertEqual(res.seats, [])
        self.assertEqual([w.code for w in res.warnings], ["NO_SEATS_DETECTED"])

    def test_normalizer_filters_invalid_polygons_duplicates_and_out_of_range_ids(self):
        raw = {
            "max_bays_per_side": 10,
            "detected_counts": {"left": 3, "right": 2},
            "left": [
                # 정상 다각형 (경계 밖 약간 초과 -> 클램핑 후 유효)
                {"id": 1, "available": True, "confidence": 0.92, "polygon": [[-5, 100], [150, 100], [150, 200], [-5, 200]]},
                # 면적 0 다각형 -> 제외
                {"id": 2, "available": True, "confidence": 0.80, "polygon": [[10, 10], [10, 10], [10, 10]]},
                # 중복 겹침 다각형 -> 제외
                {"id": 3, "available": True, "confidence": 0.75, "polygon": [[0, 100], [150, 100], [150, 200], [0, 200]]},
                # 좌측 번호 규칙(1..10) 벗어난 ID -> 임의 번호 허용 금지
                {"id": 11, "available": True, "confidence": 0.70, "polygon": [[10, 300], [150, 300], [150, 400], [10, 400]]},
            ],
            "right": [
                # NaN 포함 -> 제외
                {"id": 11, "available": True, "confidence": 0.80, "polygon": [[float("nan"), 10], [500, 10], [500, 100]]},
                # 정상 우측 (confidence 없음 -> None, 임의 숫자 생성 금지)
                {"id": 12, "available": True, "polygon": [[500, 100], [650, 100], [650, 200], [500, 200]]},
            ],
        }
        res = normalize_wook_seat_photo_result(
            raw_detection=raw,
            analysis_id=str(uuid4()),
            zone_id=5,
            zone_name="A구역",
            image_width=800,
            image_height=600,
        )
        self.assertEqual(res.total_bays, 2)
        self.assertEqual([s.seat_no for s in res.seats], ["A-01", "A-12"])
        self.assertEqual([s.detected_id for s in res.seats], ["left-01", "right-12"])
        self.assertEqual(res.seats[0].polygon[0], [0, 100])
        self.assertIsNone(res.seats[1].confidence)
        self.assertTrue(all(s.occupancy_status == "UNKNOWN" for s in res.seats))
        warning_codes = {w.code for w in res.warnings}
        self.assertIn("INVALID_POLYGON_DROPPED", warning_codes)
        self.assertIn("DUPLICATE_SEAT_REMOVED", warning_codes)
        self.assertIn("NUMBERING_RULE_OUT_OF_RANGE", warning_codes)

    def test_validation_errors_for_metadata_size_format_dimensions_and_missing_model(self):
        # 1) 잘못된 UUID / zone_id / zone_name -> 400
        for kwargs, expected_code in (
            ({"analysis_id": "not-a-uuid", "zone_id": 1, "zone_name": "A"}, "INVALID_ANALYSIS_ID"),
            ({"analysis_id": str(uuid4()), "zone_id": 0, "zone_name": "A"}, "INVALID_ZONE_ID"),
            ({"analysis_id": str(uuid4()), "zone_id": 1, "zone_name": "   "}, "INVALID_ZONE_NAME"),
        ):
            with self.assertRaises(WookSeatPhotoError) as ctx:
                validate_wook_seat_photo_request(**kwargs)
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(ctx.exception.code, expected_code)

        # 2) 스트림 크기 초과 -> 전체를 다 읽지 않고 즉시 413
        class CountingStream:
            def __init__(self, total: int):
                self.remaining = total
                self.bytes_read = 0

            def read(self, n: int = -1) -> bytes:
                take = self.remaining if n < 0 else min(n, self.remaining)
                self.remaining -= take
                self.bytes_read += take
                return b"x" * take

        big_stream = CountingStream(5_000_000)
        with self.assertRaises(WookSeatPhotoError) as ctx:
            read_bounded_upload_bytes(big_stream, max_bytes=2048)
        self.assertEqual(ctx.exception.status_code, 413)
        self.assertEqual(ctx.exception.code, "FILE_TOO_LARGE")
        self.assertLessEqual(big_stream.bytes_read, 4096)

        # 3) 빈 파일 -> 422
        with self.assertRaises(WookSeatPhotoError) as ctx:
            analyze_wook_seat_photo_bytes(
                image_bytes=b"", analysis_id=str(uuid4()), zone_id=1, zone_name="A"
            )
        self.assertEqual(ctx.exception.status_code, 422)
        self.assertEqual(ctx.exception.code, "EMPTY_IMAGE")

        # 4) 지원하지 않는 형식 (GIF / PDF) -> 415
        gif_bytes = _make_image_bytes(100, 100, fmt="GIF")
        for bad_bytes in (gif_bytes, b"%PDF-1.7\nfake"):
            with self.assertRaises(WookSeatPhotoError) as ctx:
                analyze_wook_seat_photo_bytes(
                    image_bytes=bad_bytes, analysis_id=str(uuid4()), zone_id=1, zone_name="A"
                )
            self.assertEqual(ctx.exception.status_code, 415)
            self.assertEqual(ctx.exception.code, "UNSUPPORTED_IMAGE_FORMAT")

        # 5) 손상 이미지 -> 422
        with self.assertRaises(WookSeatPhotoError) as ctx:
            analyze_wook_seat_photo_bytes(
                image_bytes=b"\x89PNG\r\n\x1a\ncorrupted-payload",
                analysis_id=str(uuid4()),
                zone_id=1,
                zone_name="A",
            )
        self.assertEqual(ctx.exception.status_code, 422)
        self.assertEqual(ctx.exception.code, "CORRUPT_IMAGE")

        # 6) 너무 작은 이미지 & 극단적 비율 -> 422
        small_img = _make_image_bytes(32, 32)
        with self.assertRaises(WookSeatPhotoError) as ctx:
            analyze_wook_seat_photo_bytes(
                image_bytes=small_img, analysis_id=str(uuid4()), zone_id=1, zone_name="A"
            )
        self.assertEqual(ctx.exception.status_code, 422)
        self.assertEqual(ctx.exception.code, "IMAGE_TOO_SMALL")

        wide_img = _make_image_bytes(1200, 64)
        with self.assertRaises(WookSeatPhotoError) as ctx:
            analyze_wook_seat_photo_bytes(
                image_bytes=wide_img, analysis_id=str(uuid4()), zone_id=1, zone_name="A"
            )
        self.assertEqual(ctx.exception.status_code, 422)
        self.assertEqual(ctx.exception.code, "EXTREME_ASPECT_RATIO")

        # 7) 모델 없음 -> 503 (내부 경로 미노출)
        missing_cfg = WookSeatPhotoConfig(model_path=Path("C:/secret/internal/nonexistent_slot.onnx"))
        with self.assertRaises(WookSeatPhotoError) as ctx:
            analyze_wook_seat_photo_bytes(
                image_bytes=_make_image_bytes(200, 200),
                analysis_id=str(uuid4()),
                zone_id=1,
                zone_name="A",
                config=missing_cfg,
            )
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertEqual(ctx.exception.code, "MODEL_UNAVAILABLE")
        self.assertNotIn("secret", ctx.exception.message)
        self.assertNotIn("nonexistent_slot.onnx", ctx.exception.message)

    def test_shared_model_cache_loads_once_and_lock_serializes_concurrent_inference(self):
        load_calls = 0
        active_predicts = 0
        max_concurrent_predicts = 0
        state_lock = Lock()
        start_barrier = Barrier(3, timeout=5.0)

        class SharedFakeModel:
            task = "detect"

            def predict(self, crop, **kwargs):
                nonlocal active_predicts, max_concurrent_predicts
                with state_lock:
                    active_predicts += 1
                    max_concurrent_predicts = max(max_concurrent_predicts, active_predicts)
                time.sleep(0.02)
                with state_lock:
                    active_predicts -= 1
                return _make_yolo_result([(0.9, [30.0, 100.0, 150.0, 220.0])])

        def fake_load(path):
            nonlocal load_calls
            load_calls += 1
            return SharedFakeModel()

        img = _make_image_bytes(640, 480)
        cfg = WookSeatPhotoConfig(model_path=Path("fake-shared-slot.onnx"))

        def worker(idx: int):
            aid = str(uuid4())
            start_barrier.wait()
            res = analyze_wook_seat_photo_bytes(
                image_bytes=img,
                analysis_id=aid,
                zone_id=idx + 1,
                zone_name=f"Z{idx + 1}",
                config=cfg,
            )
            return aid, res

        with (
            patch.dict(parking_seat_service._MODEL_CACHE, {}, clear=True),
            patch.object(parking_seat_service, "load_parking_model", side_effect=fake_load),
        ):
            with ThreadPoolExecutor(max_workers=3) as pool:
                outcomes = list(pool.map(worker, range(3)))

        self.assertEqual(load_calls, 1)
        self.assertEqual(max_concurrent_predicts, 1)
        for aid, res in outcomes:
            self.assertEqual(res.analysis_id, aid)
            self.assertEqual(res.total_bays, 2)


if __name__ == "__main__":
    unittest.main()
