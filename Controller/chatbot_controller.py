"""챗봇 API (2026B_Python/day267AG copy 2/Controller.py 코드 기반)

사용하려면 AppStart.py 에 아래 두 줄을 추가하세요.
    from Controller.chatbot_controller import router as chatbot_router
    app.include_router(chatbot_router)      # create_app() 안, 다른 include_router 옆
"""

from fastapi import APIRouter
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

# POST /chatbot/user   body: {"contents": "질문"}
@router.post("/user")
async def user( body: dict ) :
    return user_chat( body['contents'] )


# ---------------- 관리자 : CRUD 업무 자동화 ----------------

# POST /chatbot/admin?thread_id=방번호   body: {"contents": "회원관리 페이지로 이동해줘"}
@router.post("/admin")
async def admin( body: dict , thread_id ):
    return admin_chat( body['contents'], thread_id )

# DELETE /chatbot/admin?thread_id=방번호   (대화기록 삭제)
@router.delete("/admin")
async def admin_remove( thread_id ) :
    return admin_delete( thread_id )

# GET /chatbot/admin?thread_id=방번호   (대화기록 전체 조회)
@router.get("/admin")
async def admin_list( thread_id ) :
    return admin_history( thread_id )
