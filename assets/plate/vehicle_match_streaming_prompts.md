# 번호판 매칭 스트리밍 구현 프롬프트

각 코드 블록을 해당 저장소의 코딩 에이전트에 붙여넣으세요. 세 프롬프트는 같은 API 계약을 사용합니다. 통합 확인은 Python, Spring, React 순서로 진행하면 됩니다.

두 영상 업로드 후 Python이 차량별 OCR 결과를 생성하는 즉시 Spring을 거쳐 React에 표시합니다. 스캔이 완료되면 주차 분석을 시작하고, 관측 기준을 충족한 차량의 현재 매칭 결과와 이후 변경을 표시합니다. 기존 주차 결과는 후속 프레임의 차량 재식별과 주차 위치에 따라 바뀔 수 있으므로 진행 중에는 잠정 결과로 표시합니다. 완료 이벤트에는 기존 최종 JSON 전체를 담습니다. 분석에 걸리는 총 시간은 모델 처리에 따르며 이 변경의 목표는 첫 결과가 보이기까지의 대기 시간을 줄이는 것입니다.

## 1. Python · `main_project_python`

```text
차곡 FastAPI의 번호판 스캔과 주차 매칭 결과를 영상 분석 중에 차량 단위로 보내도록 코드를 수정해 줘. 기존 JSON API와 새 스트리밍 API가 동일한 최종 결과를 생성해야 해.

Controller/plate_scan_controller.py, Controller/vehicle_parking_match_controller.py, Service/plate_scan_service.py, Service/vehicle_parking_match_service.py, Service/parking_video_service.py, Service/vehicle_match_session.py부터 확인해 줘. Controller/plate_controller.py의 /plate/video/stream과 Service/plate_service.py의 stream_video_results를 재사용할 수 있는지 살펴봐.

API 계약

- POST /vehicle-match/{session_id}/scan/stream은 multipart의 file과 기존 step 쿼리(기본 1, 최소 1)를 받는다.
- POST /vehicle-match/{session_id}/parking/stream은 multipart의 file을 받는다. Spring이 같은 session_id로 스캔 완료 후 호출한다.
- 성공 응답은 application/x-ndjson이다. UTF-8 JSON 객체 하나를 직렬화한 뒤 LF(\n) 하나로 끝낸다. 각 줄 형식은 {"type":"이벤트명","session_id":"세션 ID","data":{...}}다.
- scan_vehicle의 data는 {"vehicle":ScanVehicle,"result":"번호판 또는 error"}다. vehicle은 기존 scan.vehicles 배열의 항목과 같은 구조이고 order는 기존 세션 스캔 순번이다. 그 차량의 OCR 결과가 생성되면 즉시 보낸다.
- scan_complete의 data는 기존 PlateScanReport 전체다. 세션의 스캔 큐가 커밋된 후 한 번 보낸다.
- parking_vehicle의 data는 {"vehicle":VehicleMatch,"result":"번호판 또는 error 또는 unmatched"}다. vehicle은 기존 parking.vehicles 배열의 항목과 같은 구조다. 이 이벤트는 잠정 스냅샷이며 동일 차량의 update는 같은 vehicle_id로 보낸다. entry_order는 진행 중 달라질 수 있다.
- parking_complete의 data는 기존 ParkingMatchResponse 전체다. 기존 규칙으로 최종 분석 및 큐 갱신이 끝난 후 한 번 보낸다.
- 헤더를 보내기 전에 확인한 요청 오류는 기존 HTTP 상태와 detail로 반환한다. 헤더를 보낸 뒤 분석 실패 시 error의 data로 {"stage":"scan 또는 parking","status":503,"message":"사용자용 메시지"}를 보내고 종료한다. status에는 실제 오류에 맞는 HTTP 상태 코드를 넣고 필요하면 detail을 추가한다. 오류 이후 완료 이벤트를 보내지 않는다.

구현 요구사항

1. 스캔은 기존 OCR iterator가 차량 한 대의 결과를 돌려주는 지점에서 ScanVehicle을 구성하고 같은 객체를 보고서 누적과 scan_vehicle 송신에 사용해 줘. OCR 실패도 기존대로 큐에서 한 자리를 차지하게 해 줘. 영상 전체를 리스트로 읽은 다음 이벤트를 내보내는 방식은 첫 결과를 앞당길 수 없다.
2. 주차는 현재 _ArrivalObservations.finish()에서 on_arrival을 호출하므로 그 콜백만 연결하면 모든 이벤트가 영상 마지막에 나온다. 주차면 검출과 추적 알고리즘을 유지하면서 프레임 처리 중 기존 누적 관측 기준(0.5초)을 충족한 차량의 첫 스냅샷을 보내는 경로를 추가해 줘. 이후 번호판 배정, 등장 순서, 주차 상태·주차면, 재식별 등 화면에서 의미 있는 상태가 바뀔 때만 해당 차량 스냅샷을 다시 보내 줘. last_frame, 박스 좌표, 정차 시간의 매 프레임 변화만으로 이벤트를 보내지 마.
3. 잠정 배정은 스캔 큐의 읽기 전용 스냅샷을 사용해 줘. 현재 기준을 충족한 차량을 기존 최초 관측 순서와 연결 후보 규칙으로 순회하고, 먼저 관측된 차량이 늦게 기준을 넘거나 연결 후보가 달라지면 영향을 받은 기존 차량도 같은 vehicle_id로 갱신해 줘. 확정용 큐는 지금처럼 영상 종료 시 최종 차량 목록으로 한 번만 소비해 줘. 순간 오검출, 겹치는 추적 ID, 끊김 후 재연결, OCR 실패와 빈 큐, TRACK_UNCERTAIN 처리는 기존과 일치시켜 줘. 최종 report는 기존 빌더를 공유하고 기존 필드, 값, 순서와 remaining_plates를 보존해 줘.
4. 기존 POST /vehicle-match/{session_id}/scan 및 /parking의 JSON 응답과 HTTP 상태를 유지해 줘. /plate/video/stream의 별도 이벤트 형식도 유지해 줘. 같은 session_id의 동시 요청 잠금과 실패 시 큐 롤백을 보존해 줘. 특히 error 처리로 예외를 삼키기 전에 세션 컨텍스트가 예외로 종료되게 하고, 완료 이벤트는 세션 컨텍스트를 정상적으로 빠져나온 뒤 보내 줘.
5. 추론은 이벤트 루프를 막지 않는 방식으로 수행해 줘. iterator나 유한 크기 큐를 사용하고, 응답을 보내는 동안 영상 파일이 유효하도록 관리해 줘. 클라이언트 연결이 끊기면 가능한 프레임 경계에서 분석을 중단하고 작업 종료 시 캡처, 임시 파일, 세션 잠금과 기존 TRACKING_LOCK을 정리해 줘. 커밋 전 중단된 작업의 큐 상태는 롤백해 줘.

tests/test_vehicle_arrival_matching.py의 가짜 프레임을 활용해 분석을 끝내기 전에 scan_vehicle와 parking_vehicle를 각각 받을 수 있는지 테스트해 줘. 같은 초기 큐와 입력으로 독립 세션에서 기존 JSON 응답과 스트림 완료 응답이 같은지 비교하고, 재연결에서 같은 vehicle_id를 쓰는지와 실패·연결 중단 시 정리 및 큐 롤백도 확인해 줘. 변경 파일과 실행한 테스트 결과를 알려 줘.
```

## 2. Spring · `chagok_java`

```text
차곡 Spring MVC에서 React가 영상 두 개를 한 번 올리면 Python의 차량별 NDJSON을 실시간으로 중계하도록 코드를 수정해 줘. 기존 분석은 VehicleMatchController와 VehicleMatchService가 scan → parking 순서로 호출한 뒤 {"result":{"session_id":...,"scan":...,"parking":...}}를 반환한다. 이 JSON API와 기존 단계별 API는 계속 지원해 줘.

src/main/java/com/example/chagok/ 아래의 Parking_record/controller/VehicleMatchController.java, Parking_record/service/VehicleMatchService.java, config/SecurityConfig.java를 확인해 줘. Python 기본 URL과 파일 용량 제한, 기존 관리자 JWT와 CORS 구성을 재사용해 줘.

API 계약

- React에서 POST /api/vehicle-match/analyze/stream을 호출한다. 기존 분석과 동일한 multipart 필드 plateVideo, parkingVideo를 받으며 Authorization: Bearer <관리자 JWT>가 필요하다. 한 파일이라도 누락되거나 비어 있으면 기존처럼 거절한다.
- Spring이 UUID 하나를 생성한다. Python POST /vehicle-match/{session_id}/scan/stream?step=1에 번호판 영상, POST /vehicle-match/{session_id}/parking/stream에 주차 영상을 각각 file 필드로 전달한다. 유효한 scan_complete를 받은 뒤 주차 요청을 시작한다. 각 단계는 한 번만 호출하고 앱에서 자동 재시도하지 않는다.
- 성공 응답의 Content-Type은 application/x-ndjson이다. UTF-8 JSON 한 객체와 LF(\n) 하나가 한 이벤트다. 모든 줄은 {"type":"이벤트명","session_id":"세션 ID","data":{...}} 형식이다.
- Python scan_vehicle의 data는 {"vehicle":ScanVehicle,"result":"번호판 또는 error"}, scan_complete의 data는 기존 PlateScanReport 전체다. 두 이벤트는 같은 형식으로 React에 중계한다.
- Python parking_vehicle의 data는 {"vehicle":VehicleMatch,"result":"번호판 또는 error 또는 unmatched"}다. 잠정 결과이며 같은 vehicle_id가 갱신될 수 있다. 그대로 React에 중계한다.
- Python parking_complete의 data는 기존 ParkingMatchResponse 전체다. Spring은 보관한 scan_complete.data와 parking_complete.data를 조합해서 React에 complete를 한 번 보낸다. complete의 data는 기존 /analyze 응답 본문과 동일한 {"result":{"session_id":...,"scan":...,"parking":...}}다. Python parking_complete는 Spring에서 소비한다.
- 정상 종료는 React에 complete 한 번을 보낸 후 연결을 닫는 것이다. 실패는 응답 커밋 전에는 기존 HTTP 상태와 오류 본문을 사용하고, 커밋 후에는 error를 한 번 보낸다. error의 data는 {"stage":"scan 또는 parking","status":502,"message":"사용자용 메시지"} 형식이며 실제 실패에 맞는 status와 필요 시 detail을 담는다. Python이 error를 보내면 그 내용을 전달한다. 성공 이벤트 없이 EOF, 잘못된 NDJSON/응답 유형, 세션 ID 불일치는 업스트림 오류로 처리한다.

구현 요구사항

1. 기존 sendVideo의 readAllBytes()는 JSON 전용 경로에 그대로 두고, 스트리밍 경로는 Python 응답 바디를 열린 범위 안에서 UTF-8 한 줄씩 읽어 줘. 예를 들어 RestClient.exchange 콜백 안에서 읽고 이벤트마다 응답에 쓰고 flush해 줘. HTTP 청크 경계를 이벤트 경계로 가정하지 말고 개행으로 분리해 줘. 스트림 전체를 byte 배열이나 문자열에 모으지 말고, 최종 조합에 필요한 단계별 보고서만 보관해 줘. 완료 본문에서 Python JSON 필드와 수치 정밀도를 그대로 보존해 줘.
2. 새 경로를 SecurityConfig에서 기존 분석과 동일한 관리자 권한으로 보호해 줘. multipart 검증, 업스트림 상태와 오류 본문의 전달, 연결 실패(502)와 응답 시간 초과(504)의 기존 동작을 응답 커밋 시점에 맞춰 유지해 줘. 스캔 실패 시 주차 요청은 실행하지 마.
3. 기존 Spring MVC 구조에 맞는 스트리밍 응답을 사용해 줘. 비동기 방식을 쓴다면 multipart 파일의 수명이 분석 종료까지 유지되는지 확인하고 필요한 경우 디스크에 보관한 뒤 성공·실패·타임아웃·연결 중단 시 정리해 줘. 기존 Python read-timeout 설정과 Spring 응답의 타임아웃이 긴 분석을 허용하는지 확인해 줘. 브라우저 연결이 끊기면 업스트림 바디를 닫고 아직 시작하지 않은 단계는 요청하지 마.
4. 각 이벤트가 브라우저까지 바로 도달하도록 flush하고 스트리밍 경로에 캐시와 프록시 버퍼링이 적용되는지 확인해 줘. 저장소에 해당 배포 설정이 있다면 이 경로에 필요한 부분만 조정해 줘. 기존 POST /api/vehicle-match/analyze와 /api/vehicle-match/{sessionId}/scan, /parking의 동작은 보존해 줘.

VehicleMatchAnalyzeTest의 가짜 Python 서버를 활용해 줘. 완료 이벤트를 테스트가 신호를 준 뒤에만 내보내도록 만들어서, 신호를 주기 전에 실제 HTTP 클라이언트가 첫 줄을 받는지 확인해 줘. 스캔 완료 전 주차 미호출, 양쪽의 동일한 UUID, 완료 JSON 동등성, 스캔 오류 시 주차 미호출, 스트림 중간 오류·EOF, 관리자 권한과 기존 JSON 경로도 검증해 줘. 변경 파일과 실행한 테스트 결과를 알려 줘.
```

## 3. React · `main_project_react`

```text
차곡 React의 /admin/vehicle-match에서 두 영상 업로드 후 번호판 및 주차 매칭 결과가 차량별로 도착하는 즉시 화면에 반영되도록 코드를 수정해 줘. src/api/vehicleMatchApi.js와 src/pages/VehicleMatchPage.jsx를 중심으로 수정하고, 기존 파일 선택 UI와 완료 후 JSON 결과 카드의 내용을 유지해 줘. src/api/client.js에서 VITE_API_URL, JWT와 401 처리를 확인하고 src/api/notificationApi.js의 스트림 읽기 패턴을 참고해 줘.

API 계약

- Spring POST /api/vehicle-match/analyze/stream에 FormData로 plateVideo와 parkingVideo를 한 번 업로드한다. Authorization: Bearer <관리자 JWT>, Accept: application/x-ndjson을 보낸다. 브라우저가 multipart boundary를 만들도록 Content-Type은 직접 지정하지 않는다.
- 성공 응답은 application/x-ndjson이다. UTF-8 JSON 객체 한 줄이 LF(\n)로 끝난다. 모든 이벤트는 {"type":"이벤트명","session_id":"세션 ID","data":{...}} 형식이다.
- scan_vehicle의 data는 {"vehicle":ScanVehicle,"result":"번호판 또는 error"}다. vehicle.order로 추가·갱신한다. scan_complete의 data는 최종 PlateScanReport 전체이며, 해당 스캔 목록을 확정한 뒤 주차 분석 상태로 바꾼다.
- parking_vehicle의 data는 {"vehicle":VehicleMatch,"result":"번호판 또는 error 또는 unmatched"}다. vehicle.vehicle_id로 추가·갱신하고 entry_order로 정렬한다. 같은 vehicle_id가 여러 번 올 수 있고 entry_order는 바뀔 수 있다. 이 단계의 매칭과 주차 상태는 잠정이라고 표시한다.
- complete의 data는 {"result":{"session_id":...,"scan":...,"parking":...}}다. data.result로 최종 데이터를 교체하고 기존 JSON 결과 카드에는 이 객체 전체를 표시한다.
- error의 data는 {"stage":"scan 또는 parking","status":502,"message":"사용자용 메시지"} 형식이며 status 값은 오류에 따라 달라지고 detail이 추가될 수 있다. 받은 차량을 미완료로 표시하며 성공 처리를 하지 않는다.

구현 요구사항

1. 기본 EventSource는 사용하지 말고 fetch와 response.body 리더로 multipart POST의 응답을 읽어 줘. UTF-8 스트리밍 디코더와 줄 버퍼로 한글 번호판이 청크 중간에서 잘리는 경우, 한 청크에 줄이 여러 개 있는 경우, 줄 하나가 여러 청크에 걸치는 경우를 처리해 줘. 완성된 줄만 JSON으로 파싱하고 complete 없이 끝나거나 응답 유형·이벤트 형식·세션 ID가 잘못되면 오류로 표시해 줘. HTTP 오류일 땐 기존 message/detail과 401 로그인 이동 동작을 보존해 줘.
2. 분석 중에는 기존 페이지에서 번호판 스캔과 주차 영상 분석 진행 상태를 보여 주고, scan_vehicle부터 도착한 결과를 누적해서 바로 표시해 줘. 차량별 번호판, 매칭 상태, 주차 판정과 주차면을 알아볼 수 있게 표시하고 OCR 실패, 번호판 없음, 추적 불확실을 구분해 줘. scan_complete로 스캔 결과를, complete로 스캔과 주차 결과를 각각 확정 데이터로 교체해 줘. 완료 전에 matches나 remaining_plates를 프런트에서 최종값으로 계산할 필요는 없어.
3. 이중 제출을 막고, 새 제출을 시작하면 이전 결과와 오류를 초기화해 줘. AbortController를 화면 이탈에 연결하고, 이전 요청이 새 화면이나 새 요청의 상태를 바꾸지 않게 해 줘. 네트워크 오류와 서버 error 이벤트를 안내하고 같은 영상 POST를 자동으로 다시 실행하지 마.

tests/vehicle_match_browser.py 또는 기존 브라우저 테스트에서 가짜 Spring 서버가 첫 NDJSON 줄을 flush한 뒤 최종 줄을 보류하도록 수정해 줘. 최종 응답을 풀기 전에 첫 차량이 화면에 표시되는지, 같은 주차 vehicle_id의 갱신이 중복 행을 만들지 않는지, 한글과 청크 경계를 처리하는지, complete에서 기존 JSON 전체가 표시되는지 확인해 줘. HTTP 오류, 스트림 중간 error, 완료 없는 EOF도 확인하고 npm test와 npm run build를 실행해 줘. 변경 파일과 실행한 테스트 결과를 알려 줘.
```
