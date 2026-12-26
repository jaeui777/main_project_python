# 나가기(Nagagi) 출구 번호판 분석 Python 연동 가이드

기본 `python AppStart.py` 진입점에 `/nagagi/v1/plate/stream` 라우터가 등록되어 있습니다. 관리자 웹의 **분석하기 > 출차 번호판 인식**은 Spring을 통해 이 API를 호출합니다.

## 1. 기본 통합 서버 실행

```powershell
python AppStart.py
```

## 2. 호환 진입점 및 단독 실행

`NagagiAppStart.py`도 같은 통합 앱을 사용하며 라우터를 중복 등록하지 않습니다. 단독 실행과 포트 지정도 지원합니다.

```powershell
# 기존 통합 라우터 + /nagagi/v1 함께 실행 (기본 127.0.0.1:8000)
python NagagiAppStart.py

# 다른 포트 지정 실행
python NagagiAppStart.py --port 8005

# /nagagi/v1만 단독 실행
python NagagiAppStart.py --nagagi-only --port 8005
```

## 3. API 계약

- **Endpoint**: `POST /nagagi/v1/plate/stream`
- **Request (`multipart/form-data`)**
  - `file`: 출구 차량 번호판 영상 파일 1개
  - `sessionId`: Spring이 발급한 세션 ID
- **Response (`200 OK`, `Content-Type: application/x-ndjson; charset=utf-8`)**
  - 이벤트 1건당 JSON 1줄, 확정 즉시 전송 (`Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`).
- **스트리밍 시작 전 오류 (`4xx`/`5xx`, `application/json`)**
  - `{ "code": "...", "message": "...", "details": { ... } }` (`details`는 필요 시만 포함)
  - `400`: `INVALID_SESSION_ID`, `MISSING_VIDEO_FILE`, `EMPTY_VIDEO_FILE`, `VIDEO_OPEN_FAILED`
  - `413`: `VIDEO_TOO_LARGE`
  - `415`: `UNSUPPORTED_VIDEO_FORMAT`
  - `503`: `MODEL_UNAVAILABLE`

### 공통 NDJSON Envelope

```json
{"schemaVersion":1,"sessionId":"sess-001","seq":1,"type":"started","data":{"totalFrames":300}}
```

### 이벤트 예시

```json
{"schemaVersion":1,"sessionId":"sess-001","seq":1,"type":"started","data":{"totalFrames":300}}
{"schemaVersion":1,"sessionId":"sess-001","seq":2,"type":"plate_confirmed","data":{"detectionId":"nagagi-sess-001-v1","plateNumber":"12가3456","videoTimeMs":1250,"confidence":null}}
{"schemaVersion":1,"sessionId":"sess-001","seq":3,"type":"progress","data":{"processedFrames":100,"totalFrames":300,"progress":0.3333,"videoTimeMs":4000}}
{"schemaVersion":1,"sessionId":"sess-001","seq":4,"type":"plate_unreadable","data":{"detectionId":"nagagi-sess-001-v2","plateNumber":null,"videoTimeMs":5400,"reason":"OCR_READ_FAILED"}}
{"schemaVersion":1,"sessionId":"sess-001","seq":5,"type":"completed","data":{"detectedVehicleCount":2,"confirmedCount":1,"unreadableCount":1}}
```

스트리밍 중 오류 발생 시 (치명 `error` 이후 `completed` 미송신):

```json
{"schemaVersion":1,"sessionId":"sess-001","seq":3,"type":"error","data":{"code":"INVALID_VIDEO","message":"영상 프레임을 디코딩하는 중 오류가 발생했습니다.","fatal":true}}
```

## 4. Spring 연동 시 주의사항

- **요금 시각 기준**: `videoTimeMs`는 영상 내 표시 위치 메타데이터이며 요금 산정 시각이 아닙니다. Spring이 `plate_confirmed` 이벤트를 최초 수신하는 시점의 Spring 서버 `Clock`으로 `recognizedAt`을 확정하세요.
- **연결 소유권**: React는 Spring만 호출하고, Spring 백그라운드 작업이 Python `/nagagi/v1/plate/stream` 연결을 유지합니다. Spring이 연결을 유지하는 동안 React 페이지 이동과 무관하게 분석이 끝까지 진행되며, Spring이 명시적으로 연결을 끊으면 Python은 체크포인트에서 디코딩·추론을 중단하고 임시 파일을 즉시 정리합니다.
- **중복 차량 통과**: 번호판 문자열이 같더라도 서로 다른 통과는 별도 `detectionId`로 송신되므로, Spring은 `sessionId + detectionId` 기준으로 멱등 처리하세요.
