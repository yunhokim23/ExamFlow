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
    # 문서의 번호 매긴 절과 Markdown 제목을 기준으로 묶는다.
    heading = re.compile(
        r"(?:#{1,6}[ \t]+|(?:[1-9]\d?[.)]|[1-9]\d?(?:\.\d{1,2})+\.?)[ \t]+)\S.{0,72}"
    )
    sections = []
    title = ""
    body = []
    for line in text.splitlines():
        if heading.fullmatch(line.strip()):
            if title or body:
                sections.append((title, "\n".join(body)))
            title, body = line.strip(), []
        else:
            body.append(line)
    if title or body:
        sections.append((title, "\n".join(body)))

    result = []
    for title, body in sections:
        prefix = title + "\n" if title and body else ""
        if not body:
            body = title
        limit = 500 - len(prefix)
        start = 0
        while start < len(body):
            end = min(start + limit, len(body))
            if end < len(body):
                # 한 줄을 보존할 수 있으면 표 행·SQL 행의 중간에서 자르지 않는다.
                boundary = body.rfind("\n", start + limit // 2, end + 1)
                if boundary < 0:
                    boundary = body.rfind(" ", start + limit // 2, end + 1)
                if boundary > start:
                    end = boundary
            content = (prefix + body[start:end].strip()).strip()
            if content:
                result.append({"content": content, "ord": len(result), "meta": dict(meta)})
            if end == len(body):
                break
            # 완전한 직전 줄이 60자 이내면 다음 조각에도 포함한다.
            line_break = body.find("\n", max(start + 1, end - 60), end)
            start = line_break + 1 if line_break >= 0 else end
            while start < len(body) and body[start].isspace():
                start += 1
    return result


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


def _sql_tokens(sql: str) -> list[str]:
    # 따옴표와 대괄호 안의 철자·공백은 보존한다.
    tokens = re.findall(
        r"""'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[(?:\]\]|[^\]])*\]|\w+|<>|!=|<=|>=|::|\|\||[^\s]""",
        sql,
    )
    return [t.lower() if t.isascii() and t.isidentifier() else t for t in tokens]


def _unsupported_sql_copy(question: str, text: str, contexts: list[dict]) -> bool:
    if not re.search(r"원문|그대로|정확|verbatim|\bexact(?:ly)?\b", question, re.I):
        return False

    sql_start = r"(?:SELECT|WITH|CREATE|ALTER|DROP|INSERT|UPDATE|DELETE|MERGE|WHERE|ON|HAVING|JOIN|ORDER\s+BY|GROUP\s+BY)\b"
    fence = r"`{3}[^\n`]*\n(.*?)`{3}"
    excerpts = re.findall(fence, text, re.S)
    prose = re.sub(fence, "", text, flags=re.S)
    excerpts.extend(re.findall(r"`([^`\n]+)`", prose))
    excerpts.extend(re.findall(r"(?im)^[ \t]*(" + sql_start + r"[^;\n]*;)", prose))
    fragments = [_sql_tokens(s.strip().rstrip(";")) for s in excerpts
                 if re.match(sql_start, s.strip(), re.I)]
    fragments = [f for f in fragments if len(f) >= 3]
    if not fragments:
        asks_sql = re.search(sql_start + r"|\bSQL\b|쿼리|구문|정의문|명령문", question, re.I)
        missing = re.search(r"(?:제공|명시|제시|기재|수록|언급).{0,19}(?:않|없)", text)
        return bool(asks_sql and missing)

    passages = [_sql_tokens(c["content"]) for c in contexts]
    for tokens in fragments:
        # 짧은 식은 전체를 대조한다. 긴 구문은 청크 경계를 고려해 연속 구간마다 확인한다.
        width = min(12, len(tokens))
        observed = {tuple(p[i:i + width]) for p in passages
                    for i in range(len(p) - width + 1)}
        if any(tuple(tokens[i:i + width]) not in observed
               for i in range(len(tokens) - width + 1)):
            return True
    return False


def answer(question: str, contexts: list[dict]) -> dict:
    refusal = {"text": "문서에서 찾을 수 없습니다.", "citations": [], "abstained": True}
    if not contexts:
        return refusal

    evidence = "\n".join(f"[{c['chunk_id']}] {c['content']}" for c in contexts)
    instruction = (
        "질문에 직접 답하는 근거 문장 또는 표의 행을 골라 답하라. "
        "SQL 구문, 열 이름, 연산자, 숫자와 단위는 그 근거에 쓰인 표현을 그대로 옮겨라. "
        "비교나 이유를 묻는 경우에만 필요한 설명을 덧붙여라. "
        "답변 뒤 마지막 줄은 '근거 ID: '로 시작하고, 실제로 사용한 발췌의 번호만 대괄호에 각각 적어라. "
        "직접 근거가 부족하면 '문서에서 찾을 수 없습니다.'만 답하라."
    )
    raw = llm([{"role": "system", "content": SYSTEM_PROMPT},
               {"role": "user", "content": f"{instruction}\n\n근거:\n{evidence}\n\n질문: {question}"}]).strip()
    # 발췌 번호를 답변 끝에서만 읽어 SQL 안의 대괄호 식별자와 구별한다.
    footer = re.search(r"(?:^|\n)[ \t*]*근거[ \t]*ID[ \t*]*[:：][ \t*]*([^\n]*)\Z",
                       raw, flags=re.IGNORECASE)
    text = raw[:footer.start()].rstrip() if footer else raw
    if (not text or "찾을 수 없습니다" in text or "모르" in text
            or _unsupported_sql_copy(question, text, contexts)):
        return refusal

    citations = []
    if footer:
        available = {str(c["chunk_id"]): c["chunk_id"] for c in contexts}
        for value in re.findall(r"\[(\d+)\]", footer.group(1)):
            if value in available and available[value] not in citations:
                citations.append(available[value])
    return {"text": text, "citations": citations, "abstained": False}
