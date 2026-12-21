"""챗봇 API (2026B_Python/day267AG copy 2/Controller.py 코드 기반)

사용하려면 AppStart.py 에 아래 두 줄을 추가하세요.
    from Controller.chatbot_controller import router as chatbot_router
    app.include_router(chatbot_router)      # create_app() 안, 다른 include_router 옆
"""

from fastapi import APIRouter, Header, HTTPException
router = APIRouter(prefix="/chatbot", tags=["챗봇 - 관리자 자동화 / 사용자 답변"])
from Service.chatbot_service import (
    ingest_doc, search_chunks,
    user_chat,
    admin_chat, admin_delete, admin_history )


# ---------------- 공통 : 참고 자료 ----------------

# POST /chatbot/ingest   body: {"contents": "참고할 원문"}
# ★ 참고 자료가 정해지면 원문을 여기로 넣어서 벡터 DB 에 저장합니다.
@router.post("/ingest")
async def ingest( body: dict ):
    return ingest_doc( body['contents'] )

# POST /chatbot/search   body: {"contents": "질문"}   (저장된 자료가 잘 찾아지는지 확인용)
@router.post("/search")
async def search( body: dict ) :
    contents = body['contents']
    results = search_chunks( contents )
    return {'질문':contents,'결과':results}


# ---------------- 사용자 : 답변만 ----------------

# POST /chatbot/user   body: {"contents": "질문", "history": [{"role": "user"|"assistant", "content": "..."}] (선택),
#                            "parking": [{"지점": "판교점", "상태": "운영 중", "이용가능빈자리": 12, "층별": [...]}] (선택)}
@router.post("/user")
def user(body: dict):
    contents = str(body.get("contents") or "").strip()
    if not contents or len(contents) > 1000:
        raise HTTPException(400, "질문은 1~1000자로 입력해 주세요.")
    history = body.get("history") or []
    if not isinstance(history, list) or len(history) > 6 or any(
            not isinstance(item, dict) or item.get("role") not in ("user", "assistant")
            or not isinstance(item.get("content"), str) or len(item["content"]) > 4000
            for item in history):
        raise HTTPException(400, "이전 대화 형식이 올바르지 않습니다.")
    # parking : Spring 이 질문할 때마다 집계한 지점·층·구역별 실시간 주차면 현황 (회원 정보 없음)
    parking = body.get("parking") or []
    if not isinstance(parking, list) or len(parking) > 100 or any(
            not isinstance(item, dict) or not isinstance(item.get("지점"), str) for item in parking):
        raise HTTPException(400, "주차 현황 형식이 올바르지 않습니다.")
    try:
        return user_chat(contents, history, parking)
    except Exception as error: # Gemini 호출 실패 등 — 원인 종류만 알려주고 성공처럼 응답하지 않는다.
        raise HTTPException(status_code=500, detail=f"챗봇 처리 중 오류가 발생했습니다 ({type(error).__name__}).")


# ---------------- 관리자 : CRUD 업무 자동화 ----------------
# ★ 관리자 API 는 Spring 중계(/chatbot/admin, 관리자 로그인 확인)를 통해서만 호출합니다.
#   - X-Chatbot-Key 헤더 : .env 의 CHATBOT_INTERNAL_KEY 와 같아야 함 (브라우저 직접 호출·인증 우회 차단)
#   - thread_id          : Spring 이 로그인한 관리자 ID 로 정함 (admin-관리자ID)
#   - Authorization      : 관리자 JWT. 도구가 Spring 기존 API 를 같은 권한으로 호출할 때만 사용
#   (동기 함수로 두어 FastAPI 가 스레드에서 실행 → Gemini 응답을 기다리는 동안 다른 요청을 막지 않음)
import base64, binascii, hmac, os
from Service.chatbot_service import admin_note

def check_internal_key( key ) :
    expected = os.environ.get("CHATBOT_INTERNAL_KEY", "")
    if not expected :
        raise HTTPException( status_code=503 , detail="CHATBOT_INTERNAL_KEY 가 설정되지 않았습니다." )
    if not key or not hmac.compare_digest( key , expected ) :
        raise HTTPException( status_code=403 , detail="허용되지 않은 호출입니다. 관리자 웹(Spring)을 통해 이용해 주세요." )

def bearer_token( authorization ) :
    if authorization and authorization.lower().startswith("bearer ") :
        return authorization[7:].strip()
    return None

# POST /chatbot/admin?thread_id=admin-1   body: {"contents": "회원관리 페이지로 이동해줘", "image_base64": "(선택)"}
@router.post("/admin")
def admin( body: dict , thread_id: str ,
           x_chatbot_key: str | None = Header(None) , authorization: str | None = Header(None) ):
    check_internal_key( x_chatbot_key )
    contents = str( body.get('contents') or '' ).strip()
    if not contents :
        raise HTTPException( status_code=400 , detail="contents 가 필요합니다." )
    image_bytes = None
    if body.get('image_base64') :
        try :
            image_bytes = base64.b64decode( body['image_base64'] , validate=True )
        except (binascii.Error, ValueError) :
            raise HTTPException( status_code=400 , detail="첨부 이미지 형식이 올바르지 않습니다." )
    try :
        return admin_chat( contents, thread_id , bearer_token( authorization ) , image_bytes )
    except Exception as error : # Gemini 호출 실패 등 — 원인 종류만 알려주고 성공처럼 응답하지 않는다.
        raise HTTPException( status_code=500 , detail=f"챗봇 처리 중 오류가 발생했습니다 ({type(error).__name__})." )

# DELETE /chatbot/admin?thread_id=admin-1   (대화기록 삭제)
@router.delete("/admin")
def admin_remove( thread_id: str , x_chatbot_key: str | None = Header(None) ) :
    check_internal_key( x_chatbot_key )
    return admin_delete( thread_id )

# GET /chatbot/admin?thread_id=admin-1   (대화기록 전체 조회)
@router.get("/admin")
def admin_list( thread_id: str , x_chatbot_key: str | None = Header(None) ) :
    check_internal_key( x_chatbot_key )
    return admin_history( thread_id )

# POST /chatbot/admin/note?thread_id=admin-1   body: {"contents": "[처리 완료] ..."}  (확인 카드 처리 결과 기록)
@router.post("/admin/note")
def admin_add_note( body: dict , thread_id: str , x_chatbot_key: str | None = Header(None) ) :
    check_internal_key( x_chatbot_key )
    return admin_note( thread_id , str( body.get('contents') or '' ) )
