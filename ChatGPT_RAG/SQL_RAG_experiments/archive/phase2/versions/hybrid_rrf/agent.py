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
    "너는 사내 규정 안내원이다. 아래 '근거' 안에 있는 내용만으로 답하라. "
    "근거에 없으면 '문서에서 찾을 수 없습니다' 라고 답하라."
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
    if mode == "hybrid":
        if k <= 0:
            return []
        # Rank fusion keeps pgvector distance and text-search rank on separate scales.
        depth = max(k, min(160, max(40, 4 * k)))
        tokens = list(dict.fromkeys(re.findall(r"[^\W_]+", question.casefold())))[:32]
        with db() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT chunk_id, content FROM rag_chunk WHERE " + scope +
                " ORDER BY embedding <=> %s::vector, chunk_id LIMIT %s", (qv, depth))
            dense = cur.fetchall()
            lexical = []
            if tokens:
                cur.execute(
                    "WITH q AS (SELECT websearch_to_tsquery('simple', %s) AS terms) "
                    "SELECT chunk_id, content FROM rag_chunk CROSS JOIN q "
                    "WHERE to_tsvector('simple', content) @@ q.terms AND " + scope +
                    " ORDER BY ts_rank_cd(to_tsvector('simple', content), q.terms) DESC, "
                    "chunk_id LIMIT %s", (" OR ".join(tokens), depth))
                lexical = cur.fetchall()
        fused = {}
        for ranked in (dense, lexical):
            for rank, (chunk_id, content) in enumerate(ranked, start=1):
                item = fused.setdefault(chunk_id, {"chunk_id": chunk_id, "content": content, "score": 0.0})
                item["score"] += 1.0 / (60 + rank)
        ordered = sorted(fused.values(), key=lambda item: (-item["score"], item["chunk_id"]))
        print(f"[RRF] dense={len(dense)} lexical={len(lexical)} returned={min(k, len(ordered))}")
        return [dict(item, rank=rank) for rank, item in enumerate(ordered[:k], start=1)]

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
