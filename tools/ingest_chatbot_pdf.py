"""차곡 주차장 통합 운영지침 전용 등록기. 기본 실행은 미리보기, --apply만 저장."""
import argparse
import logging
import re
import unicodedata
from contextlib import closing
from pathlib import Path

import numpy as np
import pdfplumber
import psycopg2
from pgvector.psycopg2 import register_vector

from Service.chatbot_service import DB_CONFIG, get_embedding, tokenizer

DOC = "CG-OPS-2026-001"
PRIVATE = "[관리자 전용] "
# 본문에서 인용하는 '제63조에 따라'는 새 조항으로 인식하지 않는다.
TITLE = re.compile(r"^(제(\d+)조\s*\(|Q(\d+)\.|사례\s*(\d+)\.)")
LIMIT = 128


def clean(text):
    # 한글을 정규화하고, 셀 내부 줄바꿈과 연속된 공백을 정리한다.
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def blocks(path):
    """이 문서의 단일 열 본문과 표를 화면의 위에서 아래 순으로 읽는다."""
    with pdfplumber.open(path) as pdf:
        for page_no, page in enumerate(pdf.pages, 1):
            tables = page.find_tables()
            items = []
            footer = False
            for line in page.extract_text_lines(return_chars=False):
                y = (line["top"] + line["bottom"]) / 2
                text = clean(line["text"])
                # 모든 페이지의 문서 번호와 쪽수를 확인하고 바닥글은 버린다.
                if DOC in text and text.endswith(f"Page {page_no} of {len(pdf.pages)}"):
                    footer = True
                    continue
                # 표 안의 문장은 아래에서 열 이름과 함께 한 번만 읽는다.
                if not any(t.bbox[1] <= y <= t.bbox[3] for t in tables):
                    items.append((y, False, text))
            if not footer:
                raise ValueError(f"{page_no}쪽 문서 번호 또는 텍스트 추출을 확인하세요.")
            for table in tables:
                header, *rows = table.extract()
                for row in rows:
                    # 예: VIP 등급=골드 | 무료 주차 혜택=일 5시간 무료
                    cells = [f"{clean(k)}={clean(v)}" for k, v in zip(header, row, strict=True)]
                    items.append((table.bbox[1], True, " | ".join(cells)))
            for _, table_row, text in sorted(items, key=lambda item: item[0]):
                yield page_no, table_row, text


def sections(path):
    # 페이지가 바뀌어도 제목을 유지한다. 제34조 요금표와 Q2 답변이 대표적인 예다.
    title, start, body = "", 0, []
    for page, table_row, text in blocks(path):
        if not table_row and (TITLE.match(text) or re.match(r"^제\d+장\s|^부록:", text)):
            if title:
                yield start, title, body
            title = text if TITLE.match(text) else ""
            start, body = page, []
        elif title:
            body.append((page, table_row, text))
    if title:
        yield start, title, body


def length(text):
    # [CLS]와 [SEP]까지 포함한다. 임베딩 함수에서 잘리기 전에 검사한다.
    return len(tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"])


def chunks(path):
    seen = [[], [], []]
    for start, title, body in sections(path):
        article, faq, case = TITLE.match(title).groups()[1:]
        for index, number in enumerate((article, faq, case)):
            if number:
                seen[index].append(int(number))
        if not body:
            raise ValueError(f"본문 누락: {title}")
        # 장애 복구 매뉴얼과 직원용 규정은 일반 검색에서 제외한다.
        private = int(article or 0) in {96, 101, 102, 103, 104, 105}
        prefix = PRIVATE if private else ""
        buf, last = "", start
        for page, table_row, line in body:
            # 표 한 행은 독립된 청크, 일반 문단은 제목과 합쳐 128토큰 이내로 묶는다.
            if buf and (table_row or length(f"{title}\n{buf} {line}") > LIMIT):
                yield prefix, start, last, f"{title}\n{buf}"
                buf = ""
            if table_row:
                yield prefix, start, page, f"{title}\n{line}"
            else:
                buf = (buf + " " + line).strip()
            last = page
        if buf:
            yield prefix, start, last, f"{title}\n{buf}"
    # 다른 판본이나 누락된 페이지가 섞이면 기존 등록본을 유지한다.
    for numbers, count in zip(seen, (105, 55, 12)):
        if numbers != list(range(1, count + 1)):
            raise ValueError(f"조항, FAQ 또는 사례 번호 확인 필요: {numbers}")


def prepare(path):
    records = []
    for prefix, first, last, text in chunks(path):
        if length(text) > LIMIT:
            raise ValueError(f"긴 표 행 또는 문장을 검토하세요: {text[:50]}")
        pages = str(first) if first == last else f"{first}-{last}"
        # 출처는 답변에서 볼 수 있게 원문에만 붙인다. 유사도에는 본문만 사용한다.
        records.append((f"{prefix}[{DOC} {pages}쪽]\n{text}", text))
    return records


def embed(records):
    # 한 번에 모든 청크를 추론하지 않고 8개씩 처리해 메모리 사용량을 줄인다.
    texts = [text for _, text in records]
    vectors = np.vstack([get_embedding(texts[i:i+8]) for i in range(0, len(texts), 8)])
    if (vectors.shape != (len(records), 768) or not np.isfinite(vectors).all()
            or np.any(np.linalg.norm(vectors, axis=1) == 0)):
        raise ValueError("임베딩 차원 또는 값 오류")
    return vectors


def save(cur, records, vectors):
    # 번호를 계산하는 동안 다른 등록 작업이 끼어들지 않도록 쓰기만 직렬화한다.
    cur.execute("SET LOCAL lock_timeout = '5s'")
    cur.execute("LOCK TABLE rag_chunks IN SHARE ROW EXCLUSIVE MODE")
    source = "starts_with(content, %s) OR starts_with(content, %s)"
    tags = (f"[{DOC} ", f"{PRIVATE}[{DOC} ")
    cur.execute(f"SELECT content FROM rag_chunks WHERE {source} ORDER BY chunk_no", tags)
    expected = [content for content, _ in records]
    if [row[0] for row in cur.fetchall()] == expected:
        return 0
    # 갱신 시 같은 문서 번호의 이전 판본만 교체한다. 다른 문서는 보존한다.
    cur.execute(f"DELETE FROM rag_chunks WHERE {source}", tags)
    cur.execute("SELECT COALESCE(MAX(chunk_no), 0) FROM rag_chunks")
    base = cur.fetchone()[0]
    cur.executemany(
        "INSERT INTO rag_chunks(chunk_no, content, embedding) VALUES (%s, %s, %s)",
        [(base+i, content, v) for i, (content, v) in enumerate(zip(expected, vectors, strict=True), 1)],
    )
    cur.execute(f"""SELECT content FROM rag_chunks WHERE ({source})
                    AND vector_dims(embedding)=768 ORDER BY chunk_no""", tags)
    if [row[0] for row in cur.fetchall()] != expected:
        raise RuntimeError("저장 결과가 원문과 달라 등록을 취소합니다.")
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--apply", action="store_true", help="검증 후 DB에 반영")
    args = parser.parse_args()
    logging.getLogger("pdfminer").setLevel(logging.ERROR)
    records = prepare(args.pdf)
    print(f"{DOC} 검증 완료: {len(records)}개, 최대 {max(length(t) for _, t in records)}토큰")
    if not args.apply:
        print("미리보기만 실행했습니다.", records[0][0])
        return
    vectors = embed(records)
    # 성공할 때만 커밋하고, 예외 발생 시 롤백한 뒤 연결을 닫는다.
    with closing(psycopg2.connect(**DB_CONFIG)) as conn, conn, conn.cursor() as cur:
        register_vector(conn)
        count = save(cur, records, vectors)
    print(f"반영 {count}건 (0건이면 기존 등록본과 동일)")


if __name__ == "__main__":
    main()
