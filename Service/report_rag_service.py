# 5-1. 경로 및 설정 준비 ======================================================================================
"""AI 주간 리포트: 운영 규정을 임베딩해 저장하고, 관련 규정을 검색한다.

규정을 고친 뒤에는 `python -m Service.report_rag_service`로 다시 저장한다.
"""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import psycopg2
from dotenv import load_dotenv
from pgvector.psycopg2 import register_vector

ROOT = Path(__file__).resolve().parents[1] # parents[1] -> 이 파일에서 두 칸 위 = 프로젝트 폴더
load_dotenv(ROOT / ".env")  # env의 값을 읽어 os.environ에서 꺼낼 수 있게 함

RULES_FILE = ROOT / "assets" / "report" / "operating_rules.md"
TOKENIZER_NAME = "jhgan/ko-sroberta-multitask"
MAX_TOKENS = 128  # 이 모델이 한 번에 읽는 최대 길이

# 5-2. 모델 불러오기, 임베딩 ======================================================================================

# 모델은 처음 쓸 때 한 번만 불러온다 (모델이 없는 팀원도 서버는 켤 수 있게)
@lru_cache(maxsize=1)
def load_model():
    import onnxruntime as ort
    from transformers import AutoTokenizer

    session = ort.InferenceSession(os.environ["EMBEDDING_MODEL_PATH"])
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    return session, tokenizer


# 글 목록 → 벡터 목록 (토큰화 → 임베딩 → 평균 풀링)
def get_embedding(texts):
    session, tokenizer = load_model()
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="np")
    inputs = {
        "input_ids": encoded["input_ids"].astype(np.int64),
        "attention_mask": encoded["attention_mask"].astype(np.int64),
    }
    output = session.run(None, inputs)[0]
    mask = np.expand_dims(inputs["attention_mask"], axis=-1).astype(np.float32)
    return (output * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)

# 5-3. 조항 나누기 ======================================================================================

# 규정 파일을 조항 단위로 나누기 ("## 제42조 ..." 하나가 청크 하나)
def split_rules(text):
    rules = []
    for part in text.split("\n## ")[1:]:
        title, content = part.split("\n", 1)
        rules.append((title.strip(), content.strip()))
    return rules

# 5-4. DB에 저장 ======================================================================================

def connect():
    return psycopg2.connect(os.environ["DATABASE_URL"])


# 규정 전체를 다시 저장 (기존 규정을 지우고 새로 넣어서 여러 번 실행해도 중복되지 않음)
def save_rules():
    rules = split_rules(RULES_FILE.read_text(encoding="utf-8"))
    vectors = get_embedding([f"{title}\n{content}" for title, content in rules])

    conn = connect()
    try:
        with conn, conn.cursor() as cur:  # 중간에 실패하면 전부 취소
            cur.execute("create extension if not exists vector")
            cur.execute("""
                create table if not exists report_rules(
                    rule_id   serial primary key,
                    title     text not null,
                    content   text not null,
                    embedding vector(768) not null
                )""")
            register_vector(conn)
            cur.execute("delete from report_rules")
            cur.executemany(
                "insert into report_rules(title, content, embedding) values (%s, %s, %s)",
                [(title, content, vector) for (title, content), vector in zip(rules, vectors)])
    finally:
        conn.close()
    return len(rules)

# 5-5. 검색 및 확인 ======================================================================================

# 검색어와 가장 비슷한 규정 찾기 (유사도 1에 가까울수록 비슷함)
def search_rules(question, limit=1):
    vector = get_embedding([question])[0]
    conn = connect()
    try:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("""
                select title, content, 1 - (embedding <=> %s)
                from report_rules
                order by embedding <=> %s
                limit %s""", (vector, vector, limit))
            rows = cur.fetchall()
    finally:
        conn.close()
    return [{"title": r[0], "content": r[1], "score": round(float(r[2]), 3)} for r in rows]


if __name__ == "__main__":
    print(f"규정 {save_rules()}개 저장")
    for question in ["요금을 내지 않고 나간 차량", "번호판 확인이 필요한 기록", "혼잡할 때 현장 조치"]:
        print(question, "→", search_rules(question))