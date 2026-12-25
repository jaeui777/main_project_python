import asyncio
import io
import json
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi import FastAPI
from PIL import Image

import AppStart
from Controller import parking_controller
from Controller.admin import wook_seat_photo_controller
from Service import parking_seat_service
from Service.admin import wook_seat_photo_service
from Service.admin.wook_seat_photo_service import WookSeatPhotoConfig


def _make_image_bytes(width: int = 800, height: int = 600, *, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(110, 120, 130)).save(buf, format=fmt)
    return buf.getvalue()


def _build_multipart(
    fields: dict[str, str],
    *,
    file_bytes: bytes | None = None,
    filename: str = "lot.png",
    content_type: str = "image/png",
) -> bytes:
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--boundary\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode("utf-8")
        )
    if file_bytes is not None:
        parts.append(
            (
                f'--boundary\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8")
            + file_bytes
            + b"\r\n"
        )
    parts.append(b"--boundary--\r\n")
    return b"".join(parts)


class _FakeTensor:
    def __init__(self, data):
        self._data = data

    def cpu(self):
        return self

    def tolist(self):
        return list(self._data)


def _fake_model_for_controller():
    class FakeModel:
        task = "detect"

        def predict(self, crop, **kwargs):
            return [
                SimpleNamespace(
                    boxes=SimpleNamespace(
                        conf=_FakeTensor([0.92]),
                        xyxy=_FakeTensor([[40.0, 200.0, 200.0, 360.0]]),
                    ),
                    masks=None,
                )
            ]

    return FakeModel()


class WookSeatPhotoControllerTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(wook_seat_photo_controller.router)
        self.app.include_router(parking_controller.router)

    async def _post(
        self,
        path: str,
        fields: dict[str, str],
        *,
        file_bytes: bytes | None = None,
        filename: str = "lot.png",
        content_type: str = "image/png",
        extra_headers: list[tuple[bytes, bytes]] | None = None,
    ):
        body = _build_multipart(fields, file_bytes=file_bytes, filename=filename, content_type=content_type)
        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "http.request", "body": body, "more_body": False})
        response = SimpleNamespace(status=None, headers={}, body=b"")

        async def send(message):
            if message["type"] == "http.response.start":
                response.status = message["status"]
                response.headers = dict(message["headers"])
            elif message.get("body"):
                response.body += message["body"]

        headers = [(b"content-type", b"multipart/form-data; boundary=boundary")]
        if extra_headers:
            headers.extend(extra_headers)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "query_string": b"",
            "headers": headers,
        }
        await asyncio.wait_for(self.app(scope, incoming.get, send), timeout=10)
        response.json = json.loads(response.body.decode("utf-8"))
        return response

    async def test_analyze_success_accepts_mismatched_content_type_and_runs_in_threadpool(self):
        # Content-Type이 application/octet-stream이고 확장자가 .bin이어도 실제 PNG이면 정상 처리
        analysis_id = str(uuid4())
        loop_thread = get_ident()
        worker_threads: list[int] = []

        base_model = _fake_model_for_controller()

        class ThreadRecordingModel:
            task = "detect"

            def predict(self, crop, **kwargs):
                worker_threads.append(get_ident())
                return base_model.predict(crop, **kwargs)

        with patch.object(parking_seat_service, "get_model", return_value=ThreadRecordingModel()):
            res = await self._post(
                "/admin/wook-seat-photo/analyze",
                {"analysis_id": analysis_id, "zone_id": "123", "zone_name": "A"},
                file_bytes=_make_image_bytes(800, 600, fmt="PNG"),
                filename="../../evil.bin",
                content_type="application/octet-stream",
            )

        self.assertEqual(res.status, 200)
        self.assertTrue(worker_threads)
        self.assertNotEqual(worker_threads[0], loop_thread)

        data = res.json
        self.assertEqual(
            set(data.keys()),
            {"analysis_id", "zone_id", "zone_name", "image_size", "total_bays", "seats", "warnings"},
        )
        self.assertEqual(data["analysis_id"], analysis_id)
        self.assertEqual(data["zone_id"], 123)
        self.assertEqual(data["zone_name"], "A")
        self.assertEqual(data["image_size"], {"width": 800, "height": 600})
        self.assertEqual(data["total_bays"], len(data["seats"]))
        self.assertEqual(data["total_bays"], 2)
        self.assertTrue(all(seat["occupancy_status"] == "UNKNOWN" for seat in data["seats"]))
        self.assertEqual([seat["row"] for seat in data["seats"]], ["left", "right"])
        self.assertEqual([seat["seat_no"] for seat in data["seats"]], ["A-01", "A-11"])

    async def test_error_responses_follow_uniform_contract_without_leaking_internals(self):
        # 1) 필수 필드 누락(FastAPI RequestValidationError) -> 400 + {code, message, details}
        res_missing = await self._post(
            "/admin/wook-seat-photo/analyze",
            {"analysis_id": str(uuid4()), "zone_name": "A"},
            file_bytes=_make_image_bytes(200, 200),
        )
        self.assertEqual(res_missing.status, 400)
        self.assertEqual(set(res_missing.json.keys()), {"code", "message", "details"})
        self.assertEqual(res_missing.json["code"], "INVALID_REQUEST")

        # 2) 잘못된 UUID -> 400
        res_uuid = await self._post(
            "/admin/wook-seat-photo/analyze",
            {"analysis_id": "bad-uuid", "zone_id": "10", "zone_name": "A"},
            file_bytes=_make_image_bytes(200, 200),
        )
        self.assertEqual(res_uuid.status, 400)
        self.assertEqual(res_uuid.json["code"], "INVALID_ANALYSIS_ID")

        # 3) 크기 초과 -> 413
        small_limit = WookSeatPhotoConfig(max_upload_bytes=128)
        with patch.object(wook_seat_photo_service, "get_wook_seat_photo_config", return_value=small_limit):
            res_big = await self._post(
                "/admin/wook-seat-photo/analyze",
                {"analysis_id": str(uuid4()), "zone_id": "10", "zone_name": "A"},
                file_bytes=_make_image_bytes(400, 400),
            )
        self.assertEqual(res_big.status, 413)
        self.assertEqual(res_big.json["code"], "FILE_TOO_LARGE")

        # 4) 지원하지 않는 형식 (GIF를 .jpg로 위장) -> 415
        res_gif = await self._post(
            "/admin/wook-seat-photo/analyze",
            {"analysis_id": str(uuid4()), "zone_id": "10", "zone_name": "A"},
            file_bytes=_make_image_bytes(200, 200, fmt="GIF"),
            filename="fake.jpg",
            content_type="image/jpeg",
        )
        self.assertEqual(res_gif.status, 415)
        self.assertEqual(res_gif.json["code"], "UNSUPPORTED_IMAGE_FORMAT")

        # 5) 손상 이미지 -> 422
        res_corrupt = await self._post(
            "/admin/wook-seat-photo/analyze",
            {"analysis_id": str(uuid4()), "zone_id": "10", "zone_name": "A"},
            file_bytes=b"\xff\xd8\xff\xe0broken-jpeg",
            filename="broken.jpg",
            content_type="image/jpeg",
        )
        self.assertEqual(res_corrupt.status, 422)
        self.assertEqual(res_corrupt.json["code"], "CORRUPT_IMAGE")

        # 6) 모델 없음 -> 503 (내부 파일 경로 미노출)
        missing_model_cfg = WookSeatPhotoConfig(model_path=Path("C:/private/model/missing.onnx"))
        with patch.object(wook_seat_photo_service, "get_wook_seat_photo_config", return_value=missing_model_cfg):
            res_model = await self._post(
                "/admin/wook-seat-photo/analyze",
                {"analysis_id": str(uuid4()), "zone_id": "10", "zone_name": "A"},
                file_bytes=_make_image_bytes(200, 200),
            )
        self.assertEqual(res_model.status, 503)
        self.assertEqual(res_model.json["code"], "MODEL_UNAVAILABLE")
        self.assertNotIn("private", res_model.body.decode("utf-8"))
        self.assertNotIn("missing.onnx", res_model.body.decode("utf-8"))

        # 7) 예상치 못한 내부 오류 -> 500 (스택 트레이스/내부 예외 문구 미노출)
        with patch.object(
            parking_seat_service,
            "detect_parking_spaces_image_detailed",
            side_effect=RuntimeError("C:/secret/traceback/boom"),
        ):
            res_err = await self._post(
                "/admin/wook-seat-photo/analyze",
                {"analysis_id": str(uuid4()), "zone_id": "10", "zone_name": "A"},
                file_bytes=_make_image_bytes(200, 200),
            )
        self.assertEqual(res_err.status, 500)
        self.assertEqual(res_err.json["code"], "INTERNAL_ERROR")
        self.assertNotIn("secret", res_err.body.decode("utf-8"))
        self.assertNotIn("Traceback", res_err.body.decode("utf-8"))

    async def test_legacy_parkseat_response_and_error_format_preserved(self):
        with patch.object(parking_seat_service, "get_model", return_value=_fake_model_for_controller()):
            res = await self._post(
                "/parkseat",
                {"zone": "A"},
                file_bytes=_make_image_bytes(800, 600, fmt="PNG"),
            )
        self.assertEqual(res.status, 200)
        self.assertEqual(res.json["zone"], "A")
        self.assertEqual(res.json["image_size"], {"width": 800, "height": 600})
        self.assertEqual(res.json["total_bays"], 2)
        self.assertEqual(res.json["available_bays"], 2)
        self.assertEqual(len(res.json["left"]), 1)
        self.assertEqual(len(res.json["right"]), 1)
        self.assertTrue(res.json["left"][0]["available"])

        # 기존 /parkseat 오류 형식({"detail": ...})이 변경되지 않았음을 확인
        res_bad = await self._post("/parkseat", {"zone": "A"}, file_bytes=b"")
        self.assertEqual(res_bad.status, 400)
        self.assertIn("detail", res_bad.json)

    def test_app_start_registers_new_seat_photo_and_existing_routes(self):
        app = AppStart.create_app()
        openapi_paths = app.openapi()["paths"]
        self.assertIn("/admin/wook-seat-photo/analyze", openapi_paths)
        self.assertIn("post", openapi_paths["/admin/wook-seat-photo/analyze"])
        self.assertIn("/parkseat", openapi_paths)
        self.assertIn("/check", openapi_paths)
        self.assertIn("/wook-analysis/v2/parking", openapi_paths)
        self.assertIn("/admin/wook-parking-only/analyze", openapi_paths)


if __name__ == "__main__":
    unittest.main()
