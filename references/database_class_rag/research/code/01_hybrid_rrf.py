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


# [변경 1] 검색 결과 순위를 합치는 RRF(Reciprocal Rank Fusion).
# 임베딩 유사도와 키워드 유사도는 점수 단위가 다르므로, 점수 자체를 더하지 않습니다.
def _rrf_fuse(ranked_lists, weights, k=5, constant=60):
    fused_scores = {}
    best_items = {}
    for ranked, weight in zip(ranked_lists, weights):
        for position, item in enumerate(ranked, start=1):
            chunk_id = item["chunk_id"]
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + weight / (constant + position)
            if chunk_id not in best_items:
                best_items[chunk_id] = item

    ordered_ids = sorted(fused_scores, key=lambda cid: (-fused_scores[cid], cid))[:k]
    return [
        {"chunk_id": cid,
         "content": best_items[cid]["content"],
         "score": float(fused_scores[cid]),
         "rank": position}
        for position, cid in enumerate(ordered_ids, start=1)
    ]


# [변경 2] 벡터+키워드 하이브리드 검색.
# 바뀐 것은 이 retrieve 함수와 위 _rrf_fuse 도우미뿐입니다.
# parse/chunk/rerank/answer, 임베딩 모델, LLM, DB 테이블은 그대로 유지합니다.
def retrieve(question: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
    if k <= 0:
        return []

    # ★ 반드시 유지: 화면에서 선택한 문서만 검색하게 합니다.
    scope = ("(NOT EXISTS (SELECT 1 FROM rag_selection) "
             " OR doc_id IN (SELECT doc_id FROM rag_selection))")

    def to_items(rows):
        return [
            {"chunk_id": row[0], "content": row[1],
             "score": float(row[2]) if row[2] is not None else 0.0,
             "rank": i}
            for i, row in enumerate(rows, start=1)
        ]

    # 리랭커가 k개의 최종 근거를 고르기 전에 조금 더 넓게 후보를 찾습니다.
    # 너무 크게 잡으면 DB 연산이 느려질 수 있습니다.
    candidate_n = max(20, k * 2)
    with db() as conn, conn.cursor() as cur:
        def vector_search(limit):
            qv = embed([question], is_query=True)[0]
            cur.execute(
                "SELECT chunk_id, content, 1 - (embedding <=> %s::vector) AS s "
                "FROM rag_chunk WHERE " + scope +
                " ORDER BY embedding <=> %s::vector LIMIT %s",
                (qv, qv, limit),
            )
            return to_items(cur.fetchall())

        def trgm_search(limit):
            # word_similarity는 '질문'과 '긴 조각의 일부'를 비교할 수 있습니다.
            # 0.15는 시작값입니다. 충분히 시험한 뒤 조정하세요.
            cur.execute(
                "SELECT chunk_id, content, word_similarity(%s, content) AS s "
                "FROM rag_chunk "
                "WHERE word_similarity(%s, content) >= %s AND " + scope +
                " ORDER BY s DESC LIMIT %s",
                (question, question, 0.15, limit),
            )
            return to_items(cur.fetchall())

        if mode == "vector":
            return vector_search(k)
        if mode == "keyword_trgm":
            return trgm_search(k)

        if mode == "keyword_ts":
            # PostgreSQL simple 전문검색. 한글의 어미·조사에는 한계가 있으므로
            # 기본 hybrid에는 넣지 않고 검색 비교 실험용으로만 둡니다.
            terms = [w for w in re.findall(r"[가-힣A-Za-z0-9]+", question)
                     if len(w) >= 2]
            if not terms:
                return []
            tsquery = " | ".join(w + ":*" for w in terms[:12])
            cur.execute(
                "SELECT chunk_id, content, "
                "ts_rank(to_tsvector('simple', content), "
                "to_tsquery('simple', %s)) AS s "
                "FROM rag_chunk "
                "WHERE to_tsvector('simple', content) @@ to_tsquery('simple', %s) "
                "AND " + scope + " ORDER BY s DESC LIMIT %s",
                (tsquery, tsquery, k),
            )
            return to_items(cur.fetchall())

        # 기본 hybrid: 독립적으로 검색하고, 검색 순위만 활용하여 합칩니다.
        vector_items = vector_search(candidate_n)
        keyword_items = trgm_search(candidate_n)
        if not keyword_items:
            print("[retrieve] 키워드 검색 결과가 없어 벡터 결과로 대체합니다")
            return vector_items[:k]

        results = _rrf_fuse([vector_items, keyword_items], [1.0, 1.0], k=k)
        print(f"[retrieve] hybrid: vector={len(vector_items)}, "
              f"keyword={len(keyword_items)}, fused={len(results)}, k={k}")
        return results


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
    return {"text": text, "citations": cited, "abstained": abstained}