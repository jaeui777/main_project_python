"""챗봇 서비스 (2026B_Python/day267AG copy 2/Service.py 코드 기반)

- 관리자(admin) : 랭그래프 에이전트 + 도구(tool) → CRUD 업무 자동화 / 페이지 이동  (대화기록 저장)
- 사용자(user)  : 체인(프롬프트 -> LLM -> 파싱) → 참고 문서 기반 답변만

★ 표시가 있는 곳이 직접 입력해야 하는 부분입니다.

설치: pip install onnxruntime numpy transformers langchain_text_splitters psycopg2-binary pgvector
      pip install langchain_google_genai langchain_core langgraph langgraph-checkpoint-postgres "psycopg[binary]"
실행 전: 도커에서 PGVECTOR 실행 + rag_chunks 테이블 생성 (day267AG copy 2/sample.sql 참고)
"""

# 0) 공통 모델
import onnxruntime as ort
import numpy as np
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 프로젝트 루트 (main_project_python)
# ★ 임베딩 모델 경로 : day267AG copy 2 폴더의 model.onnx, model.onnx.data 두 파일을 model 폴더에 복사해주세요.
session = ort.InferenceSession( os.path.join(BASE_DIR, "model", "model.onnx") )
from transformers import AutoTokenizer
from langchain_text_splitters import RecursiveCharacterTextSplitter
tokenizer =  AutoTokenizer.from_pretrained('jhgan/ko-sroberta-multitask')
splitter = RecursiveCharacterTextSplitter(chunk_size=150 , chunk_overlap=25, separators=['\n\n','\n','.',' ',''])

# 0-1) 토큰나이즈/임베딩/평균풀링
def get_embedding( chunks ) :
    encoded = tokenizer( chunks , padding=True , truncation=True , max_length=128, return_tensors='np' )
    onnx_inputs = {   'input_ids' : encoded['input_ids'].astype( np.int64 ), 'attention_mask': encoded['attention_mask'].astype( np.int64 ) }
    embedding = session.run( None , onnx_inputs )[0]
    mask_expanded = np.expand_dims( onnx_inputs['attention_mask'] , axis = -1 ).astype( np.float32 )
    sum_embeded = np.sum( embedding * mask_expanded,axis=1)
    sum_mask = np.clip( np.sum( mask_expanded, axis=1 )  , a_min=1e-9 , a_max=None )
    chunk_vectors = sum_embeded / sum_mask
    return chunk_vectors # 벡터값 반환한다.

# 0-2) 벡터 DB 연동 , pip install psycopg2-binary pgvector
import psycopg2
from pgvector.psycopg2 import register_vector
# ★ 벡터 DB(PostgreSQL + pgvector) 접속 정보를 입력하세요.
DB_CONFIG = { 'host':'127.0.0.1', 'port':5432, 'dbname':'mydb','user':'root','password':"1234" }

# 0-3) LLM 설정
from langchain_google_genai import ChatGoogleGenerativeAI
# ★ 제미나이 API 키 : 프로젝트 루트(main_project_python)에 .env 파일을 만들고
#   GEMINI_API_KEY=발급받은키  한 줄을 적어주세요. (.env 는 깃에 올라가지 않습니다. 코드에 직접 적지 마세요)
from dotenv import load_dotenv
load_dotenv( os.path.join(BASE_DIR, ".env") )
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
LLM = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite",   # ★ 사용할 제미나이 모델명
    google_api_key = GEMINI_API_KEY,
    temperature=0.0 # 창의성 억제 0으로 하여금 내부 자료만 참고
)


# =====================================================================
# 1) 공통 : 참고 자료(문서) 저장 / 유사도 조회
#    ★ 어떤 자료를 참고할지 정해지면 /chatbot/ingest 로 원문을 넣어주면 됩니다.
#      (예: 주차장 이용 안내, 요금 규정, FAQ 등)
# =====================================================================

# 1-1) 원문 -> 벡터 저장 서비스
def ingest_doc( content ) :
    chunks = splitter.split_text( content ) # 1. 청킹
    vectors = get_embedding( chunks ) # 2. 토큰나이즈/임베딩/평균풀링
    conn = psycopg2.connect( **DB_CONFIG )  # 3. 벡터 DB 연동
    register_vector( conn )
    with conn.cursor() as cur :  # 4. SQL 작성
        cur.executemany( "insert into rag_chunks(chunk_no,content,embedding)values( %s, %s, %s )",
                        [ (i+1, chunks[i] , vectors[i]) for i in range( len(chunks ))] )
    conn.commit() # SQL 실행 완료
    conn.close()  # 5. 벡터 DB 연결 종료
    return { "저장건수" : len(chunks) }

# 1-2) 유사도 조회
def search_chunks( contents ) :
    vector = get_embedding( [contents] )[0] # 질문은 하나라서 2차원리스트 전달하고 1개만 받는다.
    conn = psycopg2.connect( **DB_CONFIG )
    register_vector(conn)
    with conn.cursor() as cur :
        # 기존임베딩 <=> 비교임베딩 , 유사도 기호 ,  1:높음. 0:낮음.
        cur.execute(
            """ select chunk_no, content, 1 - ( embedding <=> %s )
             from rag_chunks order by embedding <=> %s limit 3
            """, ( vector , vector )  )
        rows = cur.fetchall()
    conn.close()
    return [ {  '청크번호':row[0], '원문':row[1],
            '유사도':row[2]  } for row in rows  ]


# =====================================================================
# 2) 사용자(user) 챗봇 : 답변만  (체인 : 프롬프트 -> LLM -> 파싱)
# =====================================================================
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ★ 사용자 챗봇의 역할/말투를 system 문장에 입력하세요. ({content_text} 는 지우지 마세요)
user_prompt = ChatPromptTemplate.from_messages([
    ("system","아래 [참고 문서] 만을 근거로 사용자의 [질문] 에 정확하게 답변한다.참고 문서에 없는 내용은 추측하지 말고 '제공된 문서에서 관련 정보를 찾을 수 없습니다'라고 답변한다.[참고 문서] {content_text}"),
    ("human","{contents}")
])
user_chain = user_prompt | LLM | StrOutputParser()

def user_chat( contents ):
    results = search_chunks( contents ) # 1. 질문에 따른 유사도한 청크 찾기
    content_text = "" # 2.여러개 청크 들을 한문장(하나의 프롬프트) 으로 만들기
    for r in results :
        content_text += f'-[청크 {r['청크번호']} 유사도:{r['유사도']} 원문:{r['원문']} ] \n'
    answer = user_chain.invoke( { 'content_text' : content_text , 'contents': contents } ) # 3. 체인 실행
    return {'질문' : contents , '답변':answer , '참고문서' : results }


# =====================================================================
# 3) 관리자(admin) 챗봇 : CRUD 업무 자동화  (랭그래프 에이전트 + 도구)
#    LLM 이 질문을 보고 docstring("""설명""") 을 근거로 어떤 도구를 쓸지 스스로 판단합니다.
#    주의 : (1) tool 메소드에서 타입 꼭 명시 , 변수명:타입명  (2) docstring 필수
# =====================================================================
from langchain_core.tools import tool

# 3-1) 도구 : 내부 문서 검색 (사용자 챗봇과 같은 자료 사용)
@tool
def search_rag( contents:str ) :
    # ★ 참고 자료가 정해지면 아래 설명을 그 자료에 맞게 바꿔주세요.
    """주차장 이용 안내, 요금 규정 등 내부 문서를 검색할 때 사용합니다."""
    results = search_chunks( contents )
    content_text = ""
    for r in results :
        if r['유사도'] >= 0.35 : # 유사도가 35% 이상이면 사용
            content_text += f'-[청크 {r['청크번호']} 유사도:{r['유사도']} 원문:{r['원문']} ] \n'
    if content_text == "" :
        return "제공된 문서에서 관련 정보를 찾을 수 없습니다"
    return content_text

# 3-2) 도구 : 페이지 이동  예) "회원관리 페이지로 이동해줘"
# ★ 관리자 페이지 이름 : 프론트 라우터 경로 를 입력하세요.
ADMIN_PAGES = {
    '회원관리' : '/admin/member',    # ★ 예시 경로 - 실제 프론트 경로로 바꿔주세요.
    # '주차현황' : '/admin/parking',
    # '정산관리' : '/admin/payment',
}

@tool
def move_page( page_name:str ) :
    """관리자가 특정 관리 페이지로 이동해달라고 요청할 때 사용합니다. page_name 은 페이지 이름입니다. 예) 회원관리"""
    if page_name in ADMIN_PAGES :
        return f'이동경로:{ADMIN_PAGES[page_name]}'
    return f'이동 가능한 페이지가 아닙니다. 가능한 페이지: {list(ADMIN_PAGES.keys())}'

# 3-3) 도구 : CRUD 업무  ★ 필요한 업무마다 아래 형식으로 도구를 추가하세요.
# @tool
# def 도구이름( 매개변수:타입 ) :
#     """LLM 이 이 도구를 사용해야 하는 상황 설명 (예: 회원 목록을 조회할 때 사용합니다.)"""
#     ★ 여기에 실제 처리 코드 (예: DB 조회/수정, 스프링 API 호출 등)
#     return "결과 문자열"

# ★ 위에서 만든 도구를 이 리스트에 모두 담아주세요.
tools = [ search_rag , move_page ]
LLM_WITH_TOOLS = LLM.bind_tools( tools ) # LLM 사용 가능 하도록 tools(리스트) 전달한다.

# 3-4) 랭그래프 구성
from langchain_core.messages import SystemMessage
def agent_node( state ) :
    # ★ 관리자 에이전트의 역할/도구 사용 지침을 입력하세요.
    sys_msg = SystemMessage( content = """주차장 관리자 업무를 돕는 AI에이전트 입니다.
    질문에 답하기 위해 필요한 도구(search_rag, move_page)를 적극 활용하고,
    페이지 이동 요청이면 move_page 결과의 '이동경로:...' 를 답변에 그대로 포함하세요.
    문서 검색 결과가 없으면 추측하지 말고 찾을 수 없다고 답변하세요.""")
    response = LLM_WITH_TOOLS.invoke( [sys_msg] + state['messages'] ) # 시스템 메시지와 누적된 대화내역 함께 전달
    return { "messages" : [response] }

from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode , tools_condition
workflow = StateGraph( MessagesState )
workflow.add_node( 'agent' , agent_node )
workflow.add_node( 'tools' , ToolNode( tools ) )
workflow.add_edge( START, 'agent')
workflow.add_conditional_edges('agent',  tools_condition ) # 'agent' 노드가 실행 이후 분기 판단
workflow.add_edge( 'tools' , 'agent' ) # 'tools 노드가 실행 이후 'agent' 순환 연결

# 3-5) 대화 상태 기억 (PostgreSQL 체크포인트)
from psycopg import Connection
from psycopg.rows import dict_row
pg_conn = Connection.connect( **DB_CONFIG , autocommit=True , row_factory = dict_row  )
from langgraph.checkpoint.postgres import PostgresSaver
memory = PostgresSaver( pg_conn )
memory.setup() # 최초 실행시 기록 저장을 위한 체크포인트 테이블 자동 생성
admin_agent_graph = workflow.compile( checkpointer = memory )

# 3-6) 관리자 대화
# thread_id : 대화 기록에 세션 구분식별자  ★ 관리자 회원pk 또는 채팅방번호를 넘겨주세요.
from langchain_core.messages import HumanMessage
def admin_chat( contents , thread_id:str ) :
    result = admin_agent_graph.invoke(
        {'messages' : [HumanMessage(content=contents )] } ,
        config={ 'configurable' : {'thread_id' : thread_id } ,
                'recursion_limit' : 10  } # 에이전트가 툴 사용하는 반복 수 제한
    )
    answer = result['messages'][-1].content
    if isinstance( answer , list ) :
        answer = answer[0]['text']
    return {  '세션ID' : thread_id , '질문' : contents , '답변' : answer }

# 3-7) 관리자 대화 기록 삭제
def admin_delete( thread_id:str ) :
    memory.delete_thread( thread_id )
    return { '상태' : '삭제완료' }

# 3-8) 관리자 대화 내역 전체 조회
def admin_history( thread_id: str) :
    config = { 'configurable' : {"thread_id" : thread_id}}
    state = admin_agent_graph.get_state( config )
    if not state.values or 'messages' not in state.values :
        return {'총메세지수' : 0 , '대화목록' : [ ]}
    history = [ ]
    for msg in state.values['messages'] :
        if msg.type == 'human' :
            history.append( { '역할' : 'user' , '내용' : msg.content })
        elif msg.type == 'ai' and not getattr( msg, 'tool_calls' , None) : # 중간에 도구(tool) 사용한 메시지 제외
            text = msg.content
            if isinstance(text, list) and text:
                text = text[0].get('text', '') if isinstance(text[0], dict) else str(text[0])
            history.append( { '역할' : 'assistant' , '내용' : text })
    return {'총메세지수' : len(history) , '대화목록' : history}
