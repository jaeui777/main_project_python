<!-- # ~~ 훈석 API 실행 문서를 assets로 이동하고 Service의 새 추론·판정 파일 경로를 반영했다. -->
# 훈석 차량·주차면 분석 API

## 실행

프로젝트 루트에서 다음 명령을 실행한다. Windows에서 `python` 명령이 Microsoft Store 별칭으로 연결되면 `py -3.12`를 사용한다.

```powershell
py -3.12 -m pip install fastapi uvicorn python-multipart numpy opencv-python-headless onnxruntime pillow
py -3.12 AppStart.py
```

Swagger는 `http://127.0.0.1:8000/swagger`에 있다. **훈석 - 차량 및 주차면 분석** 항목에서 `Try it out`을 누르고 사진을 올린다. 팀 앱과 같은 8000번 포트를 사용한다. 위 패키지 목록은 훈석 이미지 분석 API의 실행 환경이다. 다른 팀 API의 영상 모델이나 라이브러리는 해당 팀의 실행 방법을 따른다.

## 모델 파일

| 위치 | ONNX 메타데이터 | 역할 |
| --- | --- | --- |
| `model/car_seg.onnx` | `segment`, `car`, 1280² 입력, 탐지+마스크 출력 | 차량 외곽선 |
| `model/car_obb.onnx` | `obb`, `small vehicle`, 1024² 입력, 회전 박스 출력 | 차량 보완 탐지 |
| `model/slot.onnx` | `detect`, `empty` / `occupied`, 640² 입력, 탐지 출력 | 주차면 좌표와 상태 |
| `model/best (4).onnx` | `segment`, `empty` / `occupied`, 640² 입력 | 기존 주차면 모델 보관 |
| `model/car.onnx` | `detect`, COCO 80개 클래스, 640² 입력 | 기존 차량 탐지 모델 보관 |

Git에서 `*.onnx`를 제외하므로 새 체크아웃에서는 운영용 세 파일을 별도로 받아 같은 경로에 배치한다. 운영 모델은 첫 분석 요청에서 프로세스당 한 번씩 로드하며 CPU ONNX Runtime 세션을 재사용한다. 파일 또는 모델 형식에 문제가 있으면 해당 요청의 503 응답에 모델 이름이 들어간다.

## API 명세

| 메서드 및 경로 | 성공 응답 |
| --- | --- |
| `POST /hoonseok/analyze` | `application/json` |
| `POST /hoonseok/analyze/image` | `image/jpeg`로 표시한 탐지 및 주차 배치 |

두 API는 `multipart/form-data`의 `file` 필드로 JPG 또는 PNG 주차장 사진 한 장을 받는다. 파일 한도는 15 MiB와 3천만 픽셀이다. 기본 판정은 차량 영역의 아래쪽 40%를 사용하고, 가장 많이 겹친 주차면 밖으로 나온 비율이 0.30 이상이면 선 침범 후보로 분류한다.

| JSON 키 | 내용 |
| --- | --- |
| `사진크기`, `촬영각도`, `foot`, `overline_ratio` | 이미지의 `[너비, 높이]`와 적용한 판정 기준 |
| `요약` | `전체주차면`, `빈자리`, `주차됨`, `차량수`, `위반수`, `violation_candidate_count` |
| `주차면[]` | `번호`, `상태` 및 `status`(`empty` / `occupied`), `신뢰도`, `다각형`, `bbox` |
| `차량[]`의 탐지 필드 | `번호`, `좌표`, 대표 탐지의 `신뢰도`, `source`, `label`, `segmentation_polygon`, `obb_polygon`, `obb_confidence` |
| `차량[]`의 판정 필드 | `판정`, `코드`, `위반`, `violation_status`, `겹친주차면`, `배정칸`, `칸밖비율`, `footprint_polygon`, `slot_overlaps` |
| `motion_status`, `inference`, `처리시간ms` | 정지 여부 확인 상태, 모델별 탐지 및 앙상블 집계, 분석 시간 |

좌표는 EXIF 회전을 반영한 이미지의 왼쪽 위를 원점으로 하는 픽셀 단위 실수다. 박스는 `[x1, y1, x2, y2]`, 다각형은 `[[x, y], ...]`다. `obb_polygon`은 이미지 끝에 걸쳐도 네 꼭짓점을 그대로 반환한다. 마스크나 회전 박스가 없는 차량은 해당 필드가 `null`이다. 차량 번호와 주차면 번호는 각각 응답 안에서 0부터 부여한다.

`slot_overlaps`는 교집합이 양수인 주차면별로 `slot_id`, `intersection_area_px2`, `vehicle_containment`(교집합 ÷ 판정용 차량 영역), `slot_coverage`(교집합 ÷ 주차면 영역)를 반환한다. 판정용 차량 영역은 `footprint_polygon`으로 확인할 수 있다. `칸밖비율`은 가장 많이 겹친 칸의 차량 포함률을 1에서 뺀 값이다. 판정 가능한 주차면이나 차량 영역이 없으면 `null`이다.

`코드`는 `NORMAL`(정상 배치), `OVERLINE`(주차선 침범), `2SLOT`(두 칸 걸침), `NOPARK`(주차면 밖), `UNKNOWN`(판정 불가) 중 하나다. 정지 여부는 `motion_status: "unverified"`다. `OVERLINE`, `2SLOT`, `NOPARK`는 `violation_status: "candidate"`로 집계한다. 단일 사진의 `위반`과 `위반수`는 각각 `false`, `0`이며, 실제 위반 확정에는 프레임 간 동일 차량 추적과 정지 시간 확인이 필요하다. 주차면 상태와 신뢰도는 주차면 모델의 결과를 사용한다.

이미지를 디코딩할 수 없으면 400, 크기 제한 초과는 413, `file` 누락은 422다. 추론 실패는 500의 `detail.code: "MODEL_INFERENCE_FAILED"`, 모델 파일 누락 또는 로드 실패는 503의 `MODEL_MISSING` 또는 `MODEL_LOAD_FAILED`다. 모델 오류에는 `detail.model`도 포함된다.

## Spring Boot 호출 예시

같은 호스트의 Spring Boot에서 기존 `RestTemplate`으로 파일을 전달하는 예시다. 아래 `image`는 Spring 컨트롤러가 전달받은 `MultipartFile`이고, `pythonBaseUrl` 기본값은 `http://127.0.0.1:8000`이다.

```java
ByteArrayResource resource = new ByteArrayResource(image.getBytes()) {
    @Override
    public String getFilename() {
        return image.getOriginalFilename() == null ? "parking.png" : image.getOriginalFilename();
    }
};

MultiValueMap<String, Object> form = new LinkedMultiValueMap<>();
form.add("file", resource);

HttpHeaders headers = new HttpHeaders();
headers.setContentType(MediaType.MULTIPART_FORM_DATA);
ResponseEntity<JsonNode> response = restTemplate.postForEntity(
    pythonBaseUrl + "/hoonseok/analyze", new HttpEntity<>(form, headers), JsonNode.class);
JsonNode body = response.getBody();
```

`JsonNode`를 사용할 때는 `body.path("요약").path("빈자리").asInt()`처럼 읽을 수 있다. DTO로 매핑한다면 `@JsonProperty("주차면")`처럼 응답 키를 명시한다. Spring과 Python의 실행 호스트가 다른 배포에서는 팀 앱의 바인딩 주소와 `pythonBaseUrl`을 배포 환경에 맞춘다.

## 후처리 설정 위치

`Service/hoonseok_inference.py`에서 모델별 신뢰도, NMS, 차량 면적·종횡비, 앙상블 IoU 0.50 및 IoS 0.70을 조정한다. 각 모델에서 종횡비와 크기, 이미지 안 중심점을 검사하고 일반 또는 회전 NMS를 적용한다. Segmentation 외곽선의 볼록 껍질과 OBB의 교집합으로 중복을 찾고 IoU 또는 IoS 조건을 통과한 쌍을 겹침이 큰 순서대로 병합한다. 유효한 Segmentation 외곽선으로 판정하고 함께 매칭된 OBB의 꼭짓점과 신뢰도도 유지한다.

`Service/hoonseok_service.py`에서 주차면 최소 겹침, 두 칸에 걸친 비율, 촬영 각도별 바닥 영역, 주차선 침범 후보 임계값을 관리한다. 탐지 및 판정 임계값은 데이터 검증으로 조정할 초기값이다. 주차선 근처의 판정은 `slot.onnx`가 반환하는 축 정렬 박스로 근사한다.
