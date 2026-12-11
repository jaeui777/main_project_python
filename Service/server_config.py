"""통합 FastAPI 서버와 번호판 테스트가 공유하는 로컬 주소."""

TEAM_HOST = "127.0.0.1"
TEAM_PORT = 8000
TEAM_BASE_URL = f"http://{TEAM_HOST}:{TEAM_PORT}"
PLATE_BASE_URL = f"{TEAM_BASE_URL}/plate"
