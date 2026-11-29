import io ## 파일 데이터 처리, PDF 파일 읽기
import os ## 운영체제·환경변수 접근, 서버 주소, DB 접속 정보 가져오기
import re ## 특정 문자 패턴 찾기, 답변에서 인용 번호 추출

import httpx ## HTTP 통신, 임베딩·LLM·리랭커 서버에 요청
import psycopg ## PostgreSQL 연결, DB에 저장된 청크 검색
from pgvector.psycopg import register_vector ## pgvector 벡터 데이터 처리, 임베딩 벡터를 PostgreSQL에서 사용


EMBED_URL = os.environ["EMBED_URL"].rstrip("/") ## 임베딩 모델 서버 주소, /은 주소 뒤에 // 중복방지용 
LLM_GW_URL = os.environ["LLM_GW_URL"].rstrip("/") ## 답변을 생성하는 LLM 게이트웨이 주소
RERANK_URL = os.environ.get("RERANK_URL", "").rstrip("/") ## 검색 결과를 재정렬하는 리랭커 서버 주소
STUDENT_ID = os.environ["STUDENT_ID"] ## 학생을 구분하는 식별 정보


SYSTEM_PROMPT = (
    "너는 사내 규정 안내원이다. 아래 '근거' 안에 있는 내용만으로 답하라. "
    "근거에 없으면 '문서에서 찾을 수 없습니다' 라고 답하라."
) ## 시스템 프롬프트, answer+ 프롬프트+ rerank 결과 --> llm 답변생성 


def db():
    conn = psycopg.connect(
        host=os.environ["PGHOST"], port=os.environ["PGPORT"], ## 데이터베이스 서버 주소
        dbname=os.environ["PGDATABASE"], ## 데이터베이스 이름
        user=os.environ["PGUSER"] , password=os.environ["PGPASSWORD"]) ## 접속 계정, 접속 비밀번호
    register_vector(conn) ## PostgreSQL에서 사용하는 벡터 자료형을 Python의 데이터와 변환할 수 있도록 연결에 등록하는 부분이야
    return conn ## DB 연결 정보를 반환하는 거야. SQL 검색 이걸로 실행 


def embed(texts, is_query=False): ## 두 가지 정보를 입력받음 , 1: TEXTS: 벡터로 변환할 텍스트 목록, 2: is_query: 변환하려는 텍스트가 질문인지 문서인지 구분-> 사용자 질문, PDF 안에 내용 구분 False 기본 매개변수로 사용(PDF 내용 False, 92번째 줄 질문 True로 사용)
    r = httpx.post(f"{EMBED_URL}/embed", ## 임베딩 서버 주소, /embed 임베딩 기능을 요청하는 경로
                   json={"texts": texts, "is_query": is_query}, timeout=120) ## 서버에 전달할 데이터, timeout 요청에 대한 대기제한 설정(초)
    r.raise_for_status() ##서버가 오류를 반환했는지 확인, http 오류가 있다면 예외 발생 
    return r.json()["vectors"] ## 서버 응답에서 벡터 부분만 가져와 변환 


def llm(messages, temperature=0.2, max_tokens=512, thinking=False): ## llm 전달 4가지 변수, LLM에 전달할 지시·근거·질문, 답변 생성의 무작위성 조절, 생성할 답변의 최대 토큰 수, 모델의 추가 추론 기능 사용 요청
    r = httpx.post(f"{LLM_GW_URL}/v1/chat/completions",
                   headers={"X-Student-Id": STUDENT_ID}, ## 학생 식별 정보 (그냥 어떤 학생이 llm을 사용했는지 구분용)
                   json={"messages": messages, "temperature": temperature,
                         "max_tokens": max_tokens,
                         "enable_thinking": thinking}, timeout=90)
    if r.status_code == 429:
        raise RuntimeError("호출 상한에 걸렸습니다. 검색만 먼저 다듬으세요.") ## 교수님 서버의 호출 한도 소진시 답변 생성 제한 
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] ## llm 답변만 가져옴 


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
    return {"text": text, "citations": cited, "abstained": abstained}
