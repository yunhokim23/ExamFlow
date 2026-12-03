import io
import os
import re

import httpx
import psycopg
from pgvector.psycopg import register_vector


EMBED_URL = os.environ["EMBED_URL"].rstrip("/")
LLM_GW_URL = os.environ["LLM_GW_URL"].rstrip("/")
RERANK_URL = os.environ.get("RERANK_URL", "").rstrip("/")
STUDENT_ID = os.environ["STUDENT_ID"]


SYSTEM_PROMPT = (
    "주어진 근거를 읽고 SQL 연구 자료에 관한 질문에 한국어로 답하라. "
    "첫 문장에 질문의 대상과 그에 대한 답을 함께 쓰고, 물어본 항목만 설명하라. "
    "이유나 비교를 요구하면 필요한 조건과 차이를 빠짐없이 쓰되, 관련 없는 배경이나 예시는 덧붙이지 마라. "
    "근거에 나오는 SQL 구문, 식별자, 숫자, 단위와 비교 대상을 정확히 보존하라. "
    "요구한 답을 뒷받침할 근거가 부족하면 '문서에서 찾을 수 없습니다.' 한 문장으로 답하라."
)


def db():
    conn = psycopg.connect(
        host=os.environ["PGHOST"], port=os.environ["PGPORT"],
        dbname=os.environ["PGDATABASE"],
        user=os.environ["PGUSER"], password=os.environ["PGPASSWORD"])
    register_vector(conn)
    return conn


def embed(texts, is_query=False):
    r = httpx.post(f"{EMBED_URL}/embed",
                   json={"texts": texts, "is_query": is_query}, timeout=120)
    r.raise_for_status()
    return r.json()["vectors"]


def llm(messages, temperature=0.2, max_tokens=512, thinking=False):
    r = httpx.post(f"{LLM_GW_URL}/v1/chat/completions",
                   headers={"X-Student-Id": STUDENT_ID},
                   json={"messages": messages, "temperature": temperature,
                         "max_tokens": max_tokens,
                         "enable_thinking": thinking}, timeout=90)
    if r.status_code == 429:
        raise RuntimeError("호출 상한에 걸렸습니다. 검색만 먼저 다듬으세요.")
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def cross_score(question, texts):
    r = httpx.post(f"{RERANK_URL}/rerank",
                   json={"query": question, "texts": texts}, timeout=20)
    r.raise_for_status()
    return r.json()["scores"]


def parse(data: bytes, filename: str) -> dict:
    import io
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        pages = [p.extract_text() or "" for p in reader.pages]
        text, n_pages = "\n".join(pages), len(pages)
    else:
        text, n_pages = data.decode("utf-8", errors="replace"), 1


    lines = [ln.strip() for ln in text.splitlines()]
    seen = {}
    for ln in lines:
        if ln and len(ln) <= 12:
            seen[ln] = seen.get(ln, 0) + 1
    noise = {k for k, v in seen.items() if v >= 3}
    text = "\n".join(ln for ln in lines if ln and ln not in noise)
    return {"text": text, "pages": n_pages}


def chunk(text: str, meta: dict) -> list[dict]:
    size, overlap = 500, 50
    step = size - overlap
    out = []
    for i in range(0, len(text), step):
        piece = text[i:i + size].strip()
        if piece:

            out.append({"content": piece, "ord": len(out), "meta": dict(meta)})
    return out


def retrieve(question: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
    qv = embed([question], is_query=True)[0]


    scope = ("(NOT EXISTS (SELECT 1 FROM rag_selection) "
             " OR doc_id IN (SELECT doc_id FROM rag_selection))")
    with db() as conn, conn.cursor() as cur:
        if mode == "keyword_trgm":


            cur.execute(
                "SELECT chunk_id, content, similarity(content, %s) AS s "
                "  FROM rag_chunk WHERE content %% %s AND " + scope +
                " ORDER BY s DESC LIMIT %s", (question, question, k))
        else:


            cur.execute(
                "SELECT chunk_id, content, (embedding <=> %s::vector) AS s "
                "  FROM rag_chunk WHERE " + scope +
                " ORDER BY embedding <=> %s::vector LIMIT %s",
                (qv, qv, k))
        rows = cur.fetchall()

    return [{"chunk_id": r[0], "content": r[1], "score": float(r[2]),
             "rank": i + 1} for i, r in enumerate(rows)]


RERANK_ON = True
RERANK_CANDIDATES = 10


def rerank(question: str, candidates: list[dict], k: int = 5) -> list[dict]:
    if not candidates:
        return []
    try:
        scores = cross_score(question, [c["content"] for c in candidates])
    except Exception as e:

        print(f"[rerank] 리랭커를 쓰지 못해 검색 순위를 그대로 씁니다: {e}")
        return candidates[:k]

    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    out = []
    for new_rank, i in enumerate(order[:k], 1):
        c = dict(candidates[i])
        c["pre_rank"] = c.get("rank")
        c["score"] = float(scores[i])
        c["rank"] = new_rank
        out.append(c)
    return out


def answer(question: str, contexts: list[dict]) -> dict:
    if not contexts:
        return {"text": "문서에서 찾을 수 없습니다.", "citations": [], "abstained": True}


    evidence = "\n".join(f"[{c['chunk_id']}] {c['content']}" for c in contexts)
    text = llm([{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"근거:\n{evidence}\n\n질문: {question}"}])

    cited = [int(x) for x in re.findall(r"\[(\d+)\]", text)]
    if not cited:
        cited = [c["chunk_id"] for c in contexts[:2]]
    abstained = "찾을 수 없습니다" in text or "모르" in text
    if abstained:
        return {"text": "문서에서 찾을 수 없습니다.", "citations": [], "abstained": True}
    return {"text": text, "citations": cited, "abstained": False}
