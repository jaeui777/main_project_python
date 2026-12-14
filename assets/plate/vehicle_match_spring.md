# 번호판 스캔·주차 영상 매칭 API

관리자 JWT로 Spring에 번호판 영상을 먼저 올리고, 스캔 응답을 받은 뒤 같은 세션 ID로 주차 영상을 올립니다. Spring은 두 요청을 Python으로 각각 전달하고, 분석이 끝나면 Python의 JSON을 해당 요청의 응답으로 반환합니다.

| 순서 | 프론트에서 Spring으로 | Spring에서 Python으로 |
| --- | --- | --- |
| 1. 번호판 영상 스캔 | `POST /api/vehicle-match/{sessionId}/scan` | `POST /vehicle-match/{session_id}/scan` |
| 2. 주차 영상 분석 | `POST /api/vehicle-match/{sessionId}/parking` | `POST /vehicle-match/{session_id}/parking` |

- 두 요청 모두 `Authorization: Bearer <관리자 JWT>`와 `multipart/form-data`의 `file` 필드가 필요합니다.
- `sessionId`는 영상 한 쌍을 연결하는 문자열입니다. 예를 들어 프론트에서 `crypto.randomUUID()`로 한 번 만든 값을 두 URL에 사용합니다. Python 경로 변수의 이름은 `session_id`입니다.
- 스캔 요청에는 양의 정수 쿼리 `step`을 선택적으로 넣습니다. 생략하면 `1`로 모든 프레임을 검사합니다. `?step=2`는 두 프레임마다 한 장을 검사합니다.

## 스캔 응답

아래 예에서 첫 번호판은 확인됐고, 둘째 차량은 OCR에 실패했습니다. 실패도 FIFO 큐의 한 자리를 차지합니다.

```json
{
  "session_id": "4ada3829-eade-4ea0-8f18-b67b8c15fe3a",
  "scan_results": {"1": "12가3456", "2": "error"},
  "vehicles": [
    {
      "order": 1,
      "plate": "12가3456",
      "ocr_candidate": "12가3456",
      "ocr_status": "OK",
      "votes": 3,
      "frames_read": 3,
      "first_seen_sec": 0.08,
      "last_read_sec": 0.16
    },
    {
      "order": 2,
      "plate": null,
      "ocr_candidate": null,
      "ocr_status": "NEEDS_CHECK",
      "votes": 0,
      "frames_read": 3,
      "first_seen_sec": 6.68,
      "last_read_sec": 6.76
    }
  ]
}
```

- `scan_results`는 이 요청에서 얻은 세션 내 스캔 순번별 결과입니다. JSON 객체의 키는 `"1"`과 같은 문자열입니다.
- `vehicles`는 스캔 순번대로 정렬된 배열입니다. `ocr_candidate`는 최다 득표 후보이며 `plate`는 확인된 번호판 또는 `null`입니다. `votes`는 후보의 득표 수, `frames_read`는 OCR을 시도한 프레임 수입니다.
- 시간은 해당 영상의 시작 기준 초입니다. `first_seen_sec`는 인식 구간의 시작, `last_read_sec`는 OCR에 사용한 마지막 프레임 시각입니다.

## 주차 응답

아래 예에는 번호판이 확인된 첫 차량, OCR에 실패한 둘째 차량, 큐가 비어 번호판을 배정하지 못한 셋째 차량이 차례로 들어 있습니다.

새 ID의 검출 박스가 기존 차량과 크게 겹치면 해당 프레임에서는 한 번만 집계합니다. 기존 검출이 사라진 뒤 같은 차량으로 재연결되면 이미 배정된 번호판을 유지합니다. 실제 검출이 누적 0.5초 이상 확인된 차량을 최초 관측 순서대로 매칭합니다.

```json
{
  "session_id": "4ada3829-eade-4ea0-8f18-b67b8c15fe3a",
  "matches": {"1": "12가3456", "2": "error", "3": "unmatched"},
  "vehicles": [
    {
      "entry_order": 1,
      "scan_order": 1,
      "plate": "12가3456",
      "match_status": "MATCHED",
      "vehicle_id": 1,
      "track_id": 1,
      "track_ids": [1],
      "first_frame": 35,
      "last_frame": 960,
      "first_seen_sec": 1.4,
      "last_seen_sec": 38.4,
      "last_box": [120.0, 180.0, 210.0, 310.0],
      "parking_status": "PARKED",
      "parking_result": "주차됨",
      "parking_space_ids": ["P03"],
      "stationary_sec": 32.1,
      "tracking_status": "TRACKED",
      "tracking_gaps": [],
      "identity_uncertain": false,
      "possible_vehicle_ids": []
    },
    {
      "entry_order": 2,
      "scan_order": 2,
      "plate": null,
      "match_status": "OCR_ERROR",
      "vehicle_id": 2,
      "track_id": 4,
      "track_ids": [2, 4],
      "first_frame": 166,
      "last_frame": 960,
      "first_seen_sec": 6.64,
      "last_seen_sec": 38.4,
      "last_box": [220.0, 180.0, 320.0, 310.0],
      "parking_status": "WRONG_PARKING",
      "parking_result": "주차 잘못됨",
      "parking_space_ids": ["P04", "P05"],
      "stationary_sec": 25.2,
      "tracking_status": "RECOVERED",
      "tracking_gaps": [
        {"last_seen_sec": 9.0, "duration_sec": 0.2, "recovered": true, "exceeded_grace": false}
      ],
      "identity_uncertain": false,
      "possible_vehicle_ids": []
    },
    {
      "entry_order": 3,
      "scan_order": null,
      "plate": null,
      "match_status": "QUEUE_EMPTY",
      "vehicle_id": 3,
      "track_id": 3,
      "track_ids": [3],
      "first_frame": 950,
      "last_frame": 960,
      "first_seen_sec": 38.0,
      "last_seen_sec": 38.4,
      "last_box": [620.0, 460.0, 740.0, 610.0],
      "parking_status": "NOT_PARKED",
      "parking_result": "주차 안됨",
      "parking_space_ids": [],
      "stationary_sec": 0.4,
      "tracking_status": "TRACKED",
      "tracking_gaps": [],
      "identity_uncertain": false,
      "possible_vehicle_ids": []
    }
  ],
  "remaining_plates": {}
}
```

| 필드 | 의미 |
| --- | --- |
| `matches` | 주차 영상의 등장 순번별 번호판입니다. 값은 번호판 문자열, `error`, `unmatched` 중 하나입니다. |
| `vehicles[].entry_order`, `scan_order` | 이번 주차 영상의 1부터 시작하는 등장 순번과 소비한 세션 스캔 순번입니다. 큐를 소비하지 않았다면 `scan_order`는 `null`입니다. |
| `vehicles[].match_status` | `MATCHED`는 번호판 배정, `OCR_ERROR`는 OCR 실패 순번 소비, `QUEUE_EMPTY`는 큐 소진, `TRACK_UNCERTAIN`은 기존 차량과 구별하기 어려워 배정을 보류한 상태입니다. |
| `vehicles[].vehicle_id`, `track_id`, `track_ids` | 영상 내 차량 식별자, 마지막 ByteTrack ID, 연결된 ByteTrack ID 목록입니다. 배열과 ID는 분석한 주차 영상 범위에서 사용합니다. |
| `vehicles[].first_frame`, `last_frame`, `first_seen_sec`, `last_seen_sec`, `last_box` | 1부터 세는 최초·최종 프레임, 영상 시작 기준 초, 최종 박스 `[x1, y1, x2, y2]` 픽셀 좌표입니다. |
| `vehicles[].parking_status`, `parking_result` | 코드와 표시 문구입니다. 한 주차면에서 2초 이상 정차하면 `PARKED` / 주차됨, 여러 주차면에 걸쳐 2초 이상 정차하면 `WRONG_PARKING` / 주차 잘못됨, 그 외에는 `NOT_PARKED` / 주차 안됨입니다. |
| `vehicles[].parking_space_ids`, `stationary_sec` | 마지막으로 확정된 주차면 ID와 관측된 정차 시간(초)입니다. |
| `vehicles[].tracking_status`, `tracking_gaps` | 추적 상태는 `TRACKED`, `RECOVERED`, `LOST` 중 하나입니다. 끊김별로 직전 관측 시각, 끊김 시간(초), 복구 여부, 0.2초 초과 여부를 반환합니다. |
| `vehicles[].identity_uncertain`, `possible_vehicle_ids` | 기존 차량과 연결이 불확실한지와 가능한 기존 차량 ID 목록입니다. |
| `remaining_plates` | 이번 주차 요청이 끝난 뒤 큐에 남은 번호판을 세션 스캔 순번별로 반환합니다. |

## HTTP 상태와 실행 설정

| 상태 | 의미 |
| --- | --- |
| `200` | 영상 분석 완료. `error`, `unmatched` 같은 차량별 결과도 분석이 완료되면 본문에 담깁니다. |
| `400` | 빈 파일 또는 읽을 수 없는 영상입니다. |
| `401`, `403` | Spring에서 인증에 실패했거나 관리자 권한이 부족합니다. |
| `404` | 세션에 완료된 스캔이 없어서 주차 요청을 처리할 수 없습니다. |
| `409` | 같은 세션의 스캔 또는 주차 분석이 진행 중입니다. |
| `422` | Python의 요청 필드 또는 쿼리 검증에 실패했습니다. |
| `503` | Python에서 분석 모델을 사용할 수 없습니다. |
| `502`, `504` | Spring에서 Python 연결·응답 처리 실패, 또는 응답 시간 초과가 발생했습니다. |

- Spring은 `PLATE_API_BASE_URL`로 Python 주소를 지정합니다. 기본값은 `http://127.0.0.1:8000`입니다.
- Spring의 기본 업로드 한도는 파일당 50MB, 요청당 51MB입니다. 각각 `PLATE_VIDEO_MAX_FILE_SIZE`와 `PLATE_VIDEO_MAX_REQUEST_SIZE`로 설정합니다.
- Spring의 Python 응답 대기 설정은 `app.vehicle-match-api.read-timeout`이며 기본값은 `PT45M`입니다. 정상이면 두 요청 모두 분석을 마친 뒤 한 번씩 응답합니다.
- 큐는 Python 프로세스 메모리에 있습니다. 두 요청은 같은 Python 인스턴스와 워커에 도착해야 하며, Python을 재시작하면 비워집니다.
- Spring은 요청을 한 번만 전달합니다. 연결이 끊기거나 시간이 초과되면 Python에서 요청을 완료했을 가능성이 있습니다. 같은 파일을 그대로 다시 보내기 전에 해당 요청 결과를 확인하세요.
- FIFO 배정은 두 영상의 실제 차량 등장 순서가 같다는 가정으로 동작합니다.
