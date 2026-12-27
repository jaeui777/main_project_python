<div align="center">

<img src="assets/readme/banner.png" alt="차곡 ChaGok 대표 이미지" width="100%">

# 차곡 ChaGok · AI 서버

**CCTV 영상 AI 분석 기반 스마트 주차 관제 플랫폼**

CCTV 영상 하나로 입출차부터 주차면 점유, 위반 감지, 정산까지 관리합니다

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?logo=onnx&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO26-111F68)
![PaddleOCR](https://img.shields.io/badge/PaddleOCR-0062B0)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)

</div>

<br>

## 📌 프로젝트 소개

백화점·대형 주차장에서는 빈자리를 찾느라 헤매고, 입출차 기록과 정산을 사람이 일일이 확인해야 합니다.
**차곡**은 주차장에 이미 설치된 CCTV 영상을 AI(YOLO 객체 탐지, OCR, 추적)로 분석해 이 과정을 자동화합니다.

- 🚗 **입출차 자동 기록**: 입구·출구 카메라에서 번호판을 읽어 입출차 시각을 저장
- 🅿️ **실시간 주차면 현황**: 층별 빈자리와 점유 상태를 관제 화면에 표시
- 🚨 **위반 주차 감지**: 통로·장애인 구역 등 위반 차량을 찾아 관리자에게 알림
- 💳 **앱 사전 정산**: 회원 앱에서 미리 정산하고 출차 시 자동 처리
- 🤖 **AI 챗봇·주간 리포트**: 주차장 운영 데이터를 바탕으로 질문에 답하고 리포트 작성

이 저장소는 차곡의 **AI 서버(FastAPI)** 입니다. 모든 모델은 ONNX로 변환해 **GPU 없이 CPU만으로** 동작합니다.

<br>

## 👥 팀원 및 역할

| 이름 | 담당 | 주요 작업 |
|:---:|:---|:---|
| **최정우** | 팀장 · 백엔드 · 앱 | JWT·Spring Security, Flutter ↔ Spring 연동, CI/CD·AWS, 쿠폰 실시간 발급 |
| **구현승** | AI (번호판) · 정산 | 번호판 탐지 모델 학습, 번호판 OCR 전이학습, 다중 프레임 투표 인식, 번호판 인식 API, 주차 정산·토스 결제 연동 |
| **서현욱** | AI (차량 추적) | 차량 추적, 번호판 ↔ 차량 추적 ID 매핑, FastAPI 기반 API 통합, 회원 알림 전송(FCM) |
| **안훈석** | AI (주차면) | 주차면 인식 및 점유 판별, 차량 탐지·SEG OBB 모델 앙상블, RAG 기반 AI 챗봇, 관리자 업무 자동화 |
| **임준희** | 백엔드 (관리자) | 관리자 웹 백엔드 로직, 대시보드 현황 API, 실시간 알림·대시보드 업데이트(SSE), AI 주간 리포트 |

<br>

## 🏗️ 서비스 아키텍처

<img src="assets/readme/architecture.png" alt="차곡 서비스 아키텍처" width="100%">

| 구분 | 구성 |
|---|---|
| 회원 앱 | Flutter · 주차 현황 확인, 사전 정산(토스페이먼츠) |
| 관리자 웹 | React · CCTV 관제, 대시보드, 위반 기록 |
| 업무 서버 | Spring Boot · 회원·차량·주차 기록·정산 |
| **AI 서버 (이 저장소)** | FastAPI · 번호판 인식, 차량 추적, 주차면 판정, 챗봇, 리포트 |
| 데이터 | PostgreSQL + pgvector, Firebase FCM, Gemini API |

<br>

## ✨ 주요 기능

### 1. 번호판 인식 (입출차)

<img src="assets/readme/screen_cctv.png" alt="입출차 번호판 인식 화면" width="100%">

영상의 프레임마다 번호판을 찾고 같은 차를 따라가며 여러 번 읽은 뒤, **다수결 투표**로 번호를 확정합니다.

```
번호판 탐지(YOLO26n) → 같은 차 추적 → 글자 인식(PaddleOCR) → 다수결 투표 → 형식 검사 → DB 저장
```

- **추적**: 번호판이 폭의 절반 이상 한 번에 움직이면 다른 차로 판단해 앞차·뒤차가 섞이지 않음
- **투표**: 3표 이상이면서 읽은 횟수의 30% 이상 나온 번호만 확정
- **형식 검사**: 번호판 형식에 맞지 않거나 표가 부족하면 `NEEDS_CHECK`로 관리자에게 넘김

| 항목 | 결과 |
|---|---|
| 번호판 탐지 (YOLO26n) | mAP50 **0.976** |
| OCR 정확도 (번호판 단위) | 기성 EasyOCR 27.8% → EasyOCR 전이학습 72.2% → **PaddleOCR 전이학습 84.2%** |
| OCR 정확도 (글자 단위) | 70.5% → 92.0% → **96.8%** |
| 입출차 샘플 영상 | 6대 모두 정답, 영상 1개 약 24초 (CPU) |

### 2. 주차면 점유 현황

<img src="assets/readme/screen_occupancy.png" alt="층별 주차면 점유 현황 화면" width="100%">

주차장 CCTV 사진에서 주차면과 차량을 찾아 칸마다 점유 여부를 판정하고, 층별 현황을 관제 화면에 표시합니다.

### 3. 위반 주차 감지

<img src="assets/readme/screen_violation.png" alt="위반 주차 감지 화면" width="100%">

통로 주차 등 위반 차량을 감지하고, 번호판 인식과 연결해 차량을 특정한 뒤 이동 요청·단속으로 이어집니다.

### 4. AI 챗봇 · 주간 리포트

- **RAG 챗봇**: 운영 규정과 주차 데이터를 pgvector로 검색해 회원·관리자 질문에 답변
- **AI 주간 리포트**: 한 주의 주차 통계를 요약해 관리자용 리포트 작성

<br>

## 🔌 API

서버를 켠 뒤 `http://127.0.0.1:8000/swagger`에서 전체 API를 확인할 수 있습니다.

| 경로 | 설명 |
|---|---|
| `POST /plate/video` | 입출차 영상에서 번호판 인식 (차량별 번호·상태·표수) |
| `POST /plate/image`, `POST /plate/frames` | 사진 한 장 / 여러 장으로 번호판 인식 |
| `POST /plate/video/stream` | 영상 인식 결과를 확정되는 순서대로 전송 |
| `GET /plate/health` | 번호판 모델 상태 확인 |
| `POST /vehicle-match/...` | 번호판 ↔ 주차 차량 매칭 |
| `GET /check`, `POST /parkseat` | 주차면 위치·점유 확인 |
| `POST /hoonseok/analyze` | 사진으로 주차면 + 차량 위반 판정 |
| `POST /chatbot/user`, `POST /chatbot/admin` | 회원 답변 / 관리자 업무 자동화 챗봇 |
| `POST /report/weekly` | AI 주간 리포트 생성 |

<br>

## 📂 폴더 구조

```
main_project_python/
├─ AppStart.py          # 통합 FastAPI 진입점 (8000번 포트)
├─ Controller/          # API 라우터 (번호판, 주차면, 매칭, 챗봇, 리포트)
├─ Service/             # 인식·판정·챗봇 로직
├─ model/               # ONNX 모델 (번호판, 차량, 주차면, 리포트)
├─ assets/              # 샘플 영상·라벨, 운영 규정, README 이미지
├─ tools/               # 학습·변환·검사 스크립트 (plate, report)
├─ tests/               # 테스트
└─ requirements.txt
```

<br>

## 🚀 실행 방법

```bash
# 1. 가상환경 만들기
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate

# 2. 패키지 설치
pip install -r requirements.txt

# 3. 서버 실행
python AppStart.py            # http://127.0.0.1:8000/swagger
```

`.env` 파일에 아래 값을 넣어야 챗봇·리포트 기능이 동작합니다. (`.env`는 커밋하지 않습니다)

```
DATABASE_URL=postgresql://...
GEMINI_API_KEY=...
EMBEDDING_MODEL_PATH=.../model/report_model.onnx
```

번호판 인식 결과만 빠르게 확인하려면:

```bash
python -m tools.plate.check_videos
```

<br>

## 🔗 관련 저장소

| 저장소 | 설명 |
|---|---|
| `main_project_python` | AI 서버 (이 저장소) |
| `chagok_java` | Spring Boot 업무 서버 |
| `main_project_react` | 관리자 웹 |
| `chagok_flutter` | 회원 앱 |
