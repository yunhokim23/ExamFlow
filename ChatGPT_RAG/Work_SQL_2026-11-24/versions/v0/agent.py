# 라이브러리 호출 및 기본 셋팅 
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
# ---------------------------------------------------------------------------------
# 🟣 시스템 프롬프트 
SYSTEM_PROMPT = (
    "너는 사내 규정 안내원이다. 아래 '근거' 안에 있는 내용만으로 답하라. "
    "근거에 없으면 '문서에서 찾을 수 없습니다' 라고 답하라."
) ## 시스템 프롬프트, answer+ 프롬프트+ rerank 결과 --> llm 답변생성 

# ----------------------------------------------------------------------------------
# 데이터 베이스 연결 
def db():
    conn = psycopg.connect(
        host=os.environ["PGHOST"], port=os.environ["PGPORT"], ## 데이터베이스 서버 주소
        dbname=os.environ["PGDATABASE"], ## 데이터베이스 이름
        user=os.environ["PGUSER"] , password=os.environ["PGPASSWORD"]) ## 접속 계정, 접속 비밀번호
    register_vector(conn) ## PostgreSQL에서 사용하는 벡터 자료형을 Python의 데이터와 변환할 수 있도록 연결에 등록하는 부분이야
    return conn ## DB 연결 정보를 반환하는 거야. SQL 검색 이걸로 실행 

# ------------------------------------------------------------------------------------------------------------
# 임베팅 테이블 연결
def embed(texts, is_query=False): ## 두 가지 정보를 입력받음 , 1: TEXTS: 벡터로 변환할 텍스트 목록, 2: is_query: 변환하려는 텍스트가 질문인지 문서인지 구분-> 사용자 질문, PDF 안에 내용 구분 False 기본 매개변수로 사용(PDF 내용 False, 92번째 줄 질문 True로 사용)
    r = httpx.post(f"{EMBED_URL}/embed", ## 임베딩 서버 주소, /embed 임베딩 기능을 요청하는 경로
                   json={"texts": texts, "is_query": is_query}, timeout=120) ## 서버에 전달할 데이터, timeout 요청에 대한 대기제한 설정(초)
    r.raise_for_status() ##서버가 오류를 반환했는지 확인, http 오류가 있다면 예외 발생 
    return r.json()["vectors"] ## 서버 응답에서 벡터 부분만 가져와 변환 
# ---------------------------------------------------------------------------------
# 🔵 llm 전달 4가지 변수 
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

# --------------------------------------------------------------------------------------------
# 리랭커 모델 연결(질문, 원본텍스트)
def cross_score(question, texts): ## 리랭커 서버 호출, 사용자가 입력한 질문, retrieve()에서 검색한 청크들의 텍스트
    r = httpx.post(f"{RERANK_URL}/rerank",
                   json={"query": question, "texts": texts}, timeout=20) ## 리랭커에 전달하는 question은 골든셋에서 받은 질문, 즉 나중에 answer()에서 답변할 질문과 동일해, 텍스트도 원본 파싱&청크한 텍스트들을 블록으로 또 원본+벡터로 2개로 저장(원본을 리랭커로씀)
    r.raise_for_status()
    return r.json()["scores"] ## 결과반환 
# --------------------------------------------------------------------------------------------------
# 🟠 parse(파싱) 부분 중요!!!! 기본 교수님 구조 한계(pages: 텍스트만 읽을 수 있는 기본 라이브러리 사용중(표, 그림, 사진 못읽음), text, n_pages: 하나의 텍스트로 합치고 전체 페이지 수만 표현, 개별 문장의 페이지 출처는 별도 보관 x)
# 🟠 --> pages 라이브러리 추가로 해서 표, 그림, 사진 등 텍스트로 읽을 수 있도록, text, n_pages 부분 하나로 합치기 보다는 개별로 페이지수+설명내용 추가해서 보관
def parse(data: bytes, filename: str) -> dict: ## date 형태, file이름 문자, 딕셔너리 형태로 결과 반환한다는 표
    import io ## 파일 데이터처리 라이브러리 
    ext = os.path.splitext(filename)[1].lower() ## 파일 이름 뒤에 확장자만 가져옴(.pdf) <--[1]로 .pdf 부분 지정, lower() PDF->pdf 
    if ext == ".pdf": ## pdf 형태면 실행 
        from pypdf import PdfReader ## PdfReader() : PDF 내부의 페이지와 내용을 읽을 수 있도록 준비함, 
        reader = PdfReader(io.BytesIO(data)) ## io.BytesIO(data) : 파일 데이터를 Python에서 파일처럼 읽을 수 있도록 만들어 줌, 표, 그림의 의미를 이해하는 기능은 아님
        pages = [p.extract_text() or "" for p in reader.pages] ## 페이지별 문자 데이터를 추출(본문 텍스트 줄바꿈에 따라 /n을 붙여줌), 표의 행과 열, 수식, 그래프 구조가 손실될 수 있음(텍스트만 잘 읽음), OCR 기능은 없음(사진 해석 불가능)
        text, n_pages = "\n".join(pages), len(pages) ## 모든 페이지 텍스트를 하나의 문자열로 합침(/n을 지정해줘서 합칠 때 줄 바꿈) , 전체 페이지 수는 별도 메타데이터로 저장, 개별 문장의 페이지 출처는 별도로 보존하지 않음 
    else:
        text, n_pages = data.decode("utf-8", errors="replace"), 1 ## 텍스트로 주면 decode("utf-8")를 통해 파일 데이터를 일반 문자열로 변환, 만약 해석을 못해도 error가 안뜨게 방지하고 진행, 페이지 수는 1
# -----------------------------------------------------------------------------------------------------
    # 🔴 파싱한 텍스트 전체 전처리 중요!!!(12이상 문자열 바닥글 등 제거 힘듬, 본문 표등 중요한 반복내용 지울 수 있음(제일 중요 3번 반복이면 지움)
    # 🔴 --> 문자열 12문자 고민, 노이즈 제거부분 3개 고민(본문 내용도 지워버릴 수 있음)
    lines = [ln.strip() for ln in text.splitlines()] ## 줄바꿈 기준으로 한줄씩 문자열 분리, strip을 사용해 양쪽 공백 제거(공백 유무에 따라서 파이썬은 다르게 인식함) 
    seen = {} ## 빈 딕셔너리 사용 
    for ln in lines: ## 앞에서 만든 한줄씩 가져오는 명령어 
        if ln and len(ln) <= 12: ## 빈문자열(X)+문자열길이12이하(보통 논문 1문장은 12이상인 경우가 많음)
            seen[ln] = seen.get(ln, 0) + 1 ## 현재 문자열이 등장한 횟수 1씩 추가 (중복일 수록 횟수 계속 증가, 완전 똑같아야 함)
    noise = {k for k, v in seen.items() if v >= 3} ## 노이즈 지정 반복이 3회이상이면 문자열 제거(아마 반복적으로 나오는 머리글, 바닥글 제거용)
    text = "\n".join(ln for ln in lines if ln and ln not in noise) ## 위에서 지정한 노이즈 뺴고, 빈 문자열 빼고 텍스트들을 가져옴 
    return {"text": text, "pages": n_pages} ## 위에서 전처리 한 TEXT, 전체 페이지(변환없음) 반환 

# ----------------------------------------------------------------------------------------
def chunk(text: str, meta: dict) -> list[dict]:
    size, overlap = 500, 50
    step = size - overlap
    out = []
    for i in range(0, len(text), step):
        piece = text[i:i + size].strip()
        if piece:

            out.append({"content": piece, "ord": len(out), "meta": dict(meta)})
    return out

# --------------------------------------------------------------------------------------------------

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
