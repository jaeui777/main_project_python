"""실제 HTTP 전송에서 출구 번호판 NDJSON 본문이 잘리지 않는지 검증한다."""

from contextlib import contextmanager
import http.client
import json
import socket
from threading import Thread
import time
import unittest
from unittest.mock import patch

from fastapi import FastAPI
import uvicorn

from Controller import nagagi_controller
from Service import nagagi_plate_service
from Service.nagagi_models import NagagiError


class NagagiHttpStreamTest(unittest.TestCase):
    @contextmanager
    def _server(self):
        app = FastAPI()
        app.include_router(nagagi_controller.router)
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(
            app, lifespan="off", http="h11", access_log=False, log_level="critical",
        ))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not server.started and thread.is_alive() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(server.started, "HTTP 테스트 서버가 시작되지 않았습니다.")
            yield port
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            listener.close()

    def _post(self, port, session_id="http-stream"):
        body = (
            f'--boundary\r\nContent-Disposition: form-data; name="sessionId"\r\n\r\n{session_id}\r\n'
            '--boundary\r\nContent-Disposition: form-data; name="file"; filename="exit.mp4"\r\n'
            'Content-Type: video/mp4\r\n\r\n'
        ).encode() + b"\x00\x00\x00\x18ftypmp42mockvideo\r\n--boundary--\r\n"
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            connection.request("POST", "/nagagi/v1/plate/stream", body, {
                "Content-Type": "multipart/form-data; boundary=boundary",
                "Accept": "application/x-ndjson",
            })
            response = connection.getresponse()
            return response.status, {key.lower(): value for key, value in response.getheaders()}, response.read()
        finally:
            connection.close()

    @contextmanager
    def _fake_video(self, _path):
        yield object()

    def test_http_client_receives_completed_event(self):
        def analyze(*, emitter, **_kwargs):
            emitter.emit("started", {"totalFrames": 2})
            emitter.emit("plate_confirmed", {
                "detectionId": "http-car-1", "plateNumber": "12가3456", "videoTimeMs": 100,
            })
            emitter.emit("completed", {"detectedVehicleCount": 1, "confirmedCount": 1, "unreadableCount": 0})

        with (
            patch.object(nagagi_plate_service, "load_shared_plate_recognizer", return_value=object()),
            patch.object(nagagi_plate_service, "open_nagagi_video", side_effect=self._fake_video),
            patch.object(nagagi_plate_service, "analyze_nagagi_video_reader", side_effect=analyze),
            self._server() as port,
        ):
            status, headers, body = self._post(port)

        self.assertEqual(status, 200)
        events = [json.loads(line) for line in body.splitlines()]
        self.assertEqual([event["type"] for event in events], ["started", "plate_confirmed", "completed"])
        self.assertNotIn("content-length", headers)
        self.assertEqual(headers.get("transfer-encoding"), "chunked")
        self.assertEqual(events[1]["data"]["plateNumber"], "12가3456")

    def test_http_client_receives_mid_stream_error(self):
        def analyze(*, emitter, **_kwargs):
            emitter.emit("started", {"totalFrames": 2})
            raise NagagiError(status_code=400, code="INVALID_VIDEO", message="영상 디코딩 실패")

        with (
            patch.object(nagagi_plate_service, "load_shared_plate_recognizer", return_value=object()),
            patch.object(nagagi_plate_service, "open_nagagi_video", side_effect=self._fake_video),
            patch.object(nagagi_plate_service, "analyze_nagagi_video_reader", side_effect=analyze),
            self._server() as port,
        ):
            status, _headers, body = self._post(port)

        self.assertEqual(status, 200)
        events = [json.loads(line) for line in body.splitlines()]
        self.assertEqual([event["type"] for event in events], ["started", "error"])
        self.assertEqual(events[-1]["data"]["code"], "INVALID_VIDEO")

    def test_http_validation_error_keeps_json_content_length(self):
        with self._server() as port:
            status, headers, body = self._post(port, session_id=" ")

        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["code"], "INVALID_SESSION_ID")
        self.assertEqual(int(headers["content-length"]), len(body))


if __name__ == "__main__":
    unittest.main()
