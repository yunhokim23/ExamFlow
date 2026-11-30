# =============================================================================
# RAG 기말고사 학습판 | 2026-11-30 | 원본 v0 실행 로직·학생 필기 보존
# 🔴 [개선] 내가 수정할 영역  🔵 [교수님 모델] 중앙 AI 연산
# 🟣 [DB] PostgreSQL 연산·저장  ⚪ [유지] 서버 계약·접속 정보·안전장치
# [보충] 기존 필기의 오해를 바로잡는 설명. 기존 문구는 삭제하지 않음.
# 아래 개선안은 아직 구현하지 않은 실험 후보. 실제 튜닝은 별도 버전에서.
# =============================================================================
# [함수 사전 — def로 정의된 함수]
# db()          : 환경변수로 DB 연결, pgvector 등록 후 연결 객체 반환.
# embed()       : 문자열 리스트를 중앙 임베딩 서버로 보내 벡터 리스트 반환.
# llm()         : 메시지와 생성 설정을 중앙 LLM으로 보내 답변 문자열 반환.
# cross_score() : 질문과 후보 청크 원문을 중앙 리랭커로 보내 청크별 관련성 점수 반환.
# parse()       : 업로드 파일 바이트를 문서 전체 텍스트와 페이지 수로 변환.
# chunk()       : 문서 전체 텍스트를 청크 딕셔너리 리스트로 나눔.
# retrieve()    : 질문에 맞는 PDF 청크 후보를 DB에서 검색, 딕셔너리 리스트 반환.
# rerank()      : 후보 청크를 재평가하고 최종 상위 k개에 새 점수와 순위 부여.
# answer()      : 최종 근거와 질문으로 답변 생성, 출처·거부 여부 후처리 및 반환.
#
# [변수 사전 — 공통·모델 호출]
# io / os / re : 파일 바이트 처리 / 환경변수·파일명 / 정규표현식.
# httpx / psycopg / register_vector : HTTP 요청 / DB 접속 / 벡터 자료형 등록.
# EMBED_URL / LLM_GW_URL / RERANK_URL : 임베딩 / LLM / 리랭커 서버 주소.
# STUDENT_ID : 학생 식별 및 LLM 호출량 집계. 인증·주소는 환경변수 유지.
# SYSTEM_PROMPT : LLM에게 전달할 답변 규칙 문자열(직접 수정 가능).
# conn / cur : DB 연결 객체 / SQL 실행 및 결과 조회 커서.
# texts : embed에서는 임베딩 대상 문자열 리스트, cross_score에서는 후보 청크 원문 리스트.
# is_query : True=질문, False=문서. 서비스가 입력 역할을 구분.
# r : 모델 호출에서는 HTTP 응답 객체, retrieve 마지막에서는 SQL 결과 행(튜플).
# messages : system/user 역할과 content를 담은 메시지 딕셔너리 리스트.
# role / content(메시지) : 메시지 역할 / 실제 규칙·질문·근거 문자열.
# temperature : 생성 무작위성 조절(0.2); max_tokens : 최대 생성 토큰 수(512).
# thinking : 지원 모델의 추가 추론 요청(False); timeout : HTTP 요청 대기 제한.
#
# [변수 사전 — parse / chunk]
# data / filename : 업로드 파일 바이트 / 파일명.
# ext / reader / p : 파일 확장자 / PDF 리더 / 개별 PDF 페이지.
# pages / n_pages : parse의 페이지별 텍스트 리스트 / 전체 페이지 수.
# text : parse·chunk에서는 전체 문서 문자열; answer에서는 LLM 최종 답변 문자열.
# lines / ln : 정제된 줄 리스트 / 개별 줄 문자열.
# seen / noise : 짧은 줄 반복 횟수 딕셔너리 / 제거할 반복 줄 집합.
# k, v(parse) : seen의 키(줄 문자열), 값(횟수). 검색 개수 k와 다른 지역변수.
# meta : 서버가 준 문서 부가정보 딕셔너리. 실제 DB 저장 형태는 미확인.
# size / overlap / step : 청크 길이 500자 / 겹침 50자 / 시작 위치 간격 450자.
# piece : 현재 잘라낸 PDF 청크 문자열.
# out : chunk에서는 문서 청크 목록; rerank에서는 최종 후보 청크 목록.
# ord : 원본 문서에서 청크가 나오는 순서(0부터). 검색 순위가 아님.
#
# [변수 사전 — DB / retrieve]
# rag_chunk : 교수님 설명상 chunk_id, doc_id, strategy, ord, content, char_len, embedding 열.
# rag_selection : 선택한 문서 ID 목록. 비어 있으면 전체 문서 검색.
# chunk_id : DB 청크 고유 번호(출처 식별용). 페이지 번호나 리스트 인덱스가 아님.
# doc_id : 청크가 속한 등록 문서 ID; strategy : 청킹 방식; char_len : 청크 글자 수.
# content : PDF 청크 원문 문자열; embedding : 저장된 PDF 청크 벡터(384차원).
# question : 현재 호출의 사용자 원본 질문 문자열(골든셋 전체가 아님).
# qv : 사용자 질문 전체를 임베딩한 벡터 1개.
# k : retrieve에서는 최대 초기 검색 개수, rerank에서는 최대 최종 반환 개수.
# mode : 검색 방식. 현재 hybrid 기본값도 else의 벡터 검색으로 실행.
# scope : 선택 문서에 검색을 제한하는 SQL 조건 문자열.
# s / score : 초기 검색 점수. trgm은 유사도(높을수록), vector는 거리(낮을수록 좋음).
# rows : SQL 조회 결과 튜플 리스트(chunk_id, content, s).
# i : chunk에서는 문자열 시작 위치; retrieve/rerank에서는 리스트 인덱스(0부터).
# rank : 질문별 검색 순위(1부터). 업로드 시 고정 저장하는 번호가 아님.
# candidates : retrieve 반환값을 서버가 rerank에 전달한 후보 청크 딕셔너리 리스트.
#              각 요소는 chunk_id/content/score/rank. 인덱스는 리스트 위치(키로 저장 안 함).
#
# [변수 사전 — rerank / answer]
# RERANK_ON / RERANK_CANDIDATES : 리랭커 사용 설정 / 초기 검색 후보 N 설정(10).
# scores : 리랭커가 반환한 청크별 관련성 점수 리스트(입력 후보 순서와 동일).
# order : 리랭커 점수 내림차순으로 정렬한 기존 candidates의 리스트 인덱스 목록.
# new_rank : enumerate가 1부터 생성한 새로운 순위; i는 order에서 꺼낸 기존 위치.
# c : rerank에서는 청크 딕셔너리 복사본; answer에서는 contexts의 개별 청크.
# pre_rank : 재정렬 전 검색 순위. score/rank는 리랭커 점수/새 순위로 교체.
# e : 리랭커 호출 중 발생한 예외 객체.
# contexts : answer에 전달되는 최종 근거 청크 리스트(리랭커 미사용 시 검색 결과).
# evidence : 최종 청크 ID와 원문을 줄바꿈으로 합친 하나의 근거 문자열.
# cited / x : 답변의 [숫자]에서 추출한 정수 ID 리스트 / 추출된 숫자 문자열.
# citations : 최종 반환 딕셔너리의 출처 ID 목록 키.
# abstained : 답변 거부 판정 여부(bool).
# 번호 구분: chunk_id=고유 ID / doc_id=문서 ID / ord=원본 순서 / i=리스트 위치 /
#            rank=질문별 순위 / pre_rank=기존 순위 / new_rank=리랭킹 순위.
# =============================================================================

# 라이브러리 호출 및 기본 셋팅 
import io ## 파일 데이터 처리, PDF 파일 읽기
import os ## 운영체제·환경변수 접근, 서버 주소, DB 접속 정보 가져오기
import re ## 특정 문자 패턴 찾기, 답변에서 인용 번호 추출

import httpx ## HTTP 통신, 임베딩·LLM·리랭커 서버에 요청
import psycopg ## PostgreSQL 연결, DB에 저장된 청크 검색
from pgvector.psycopg import register_vector ## pgvector 벡터 데이터 처리, 임베딩 벡터를 PostgreSQL에서 사용


# ⚪ [유지] 서버 주소·인증은 환경변수 사용. 임의 변경 금지.
EMBED_URL = os.environ["EMBED_URL"].rstrip("/") ## 임베딩 모델 서버 주소, /은 주소 뒤에 // 중복방지용 
LLM_GW_URL = os.environ["LLM_GW_URL"].rstrip("/") ## 답변을 생성하는 LLM 게이트웨이 주소
RERANK_URL = os.environ.get("RERANK_URL", "").rstrip("/") ## 검색 결과를 재정렬하는 리랭커 서버 주소
STUDENT_ID = os.environ["STUDENT_ID"] ## 학생을 구분하는 식별 정보
# ---------------------------------------------------------------------------------
# 🟣 시스템 프롬프트 
# 🔴 [개선] 답변 규칙: 원문 근거, 모든 질문 항목, 수치·조건·예외, 인용·거부 형식.
SYSTEM_PROMPT = (
    "너는 사내 규정 안내원이다. 아래 '근거' 안에 있는 내용만으로 답하라. "
    "근거에 없으면 '문서에서 찾을 수 없습니다' 라고 답하라."
) ## 시스템 프롬프트, answer+ 프롬프트+ rerank 결과 --> llm 답변생성 

# ----------------------------------------------------------------------------------
# 데이터 베이스 연결 
# 🟣 [DB] 접속 도우미. 업로드 INSERT는 교수님 서버 담당; 접속 계약 유지.
def db():
    conn = psycopg.connect(
        host=os.environ["PGHOST"], port=os.environ["PGPORT"], ## 데이터베이스 서버 주소
        dbname=os.environ["PGDATABASE"], ## 데이터베이스 이름
        user=os.environ["PGUSER"] , password=os.environ["PGPASSWORD"]) ## 접속 계정, 접속 비밀번호
    register_vector(conn) ## PostgreSQL에서 사용하는 벡터 자료형을 Python의 데이터와 변환할 수 있도록 연결에 등록하는 부분이야
    return conn ## DB 연결 정보를 반환하는 거야. SQL 검색 이걸로 실행 

# ------------------------------------------------------------------------------------------------------------
# 임베팅 테이블 연결
# 🔵 [교수님 모델] 교수님 설명 기준 multilingual-e5-small, 384차원. 입력 문자열·역할을 우리가 조절.
def embed(texts, is_query=False): ## 두 가지 정보를 입력받음 , 1: TEXTS: 벡터로 변환할 텍스트 목록, 2: is_query: 변환하려는 텍스트가 질문인지 문서인지 구분-> 사용자 질문, PDF 안에 내용 구분 False 기본 매개변수로 사용(PDF 내용 False, 92번째 줄 질문 True로 사용)
    r = httpx.post(f"{EMBED_URL}/embed", ## 임베딩 서버 주소, /embed 임베딩 기능을 요청하는 경로
                   json={"texts": texts, "is_query": is_query}, timeout=120) ## 서버에 전달할 데이터, timeout 요청에 대한 대기제한 설정(초)
    r.raise_for_status() ##서버가 오류를 반환했는지 확인, http 오류가 있다면 예외 발생 
    return r.json()["vectors"] ## 서버 응답에서 벡터 부분만 가져와 변환 
# ---------------------------------------------------------------------------------
# 🔵 llm 전달 4가지 변수 
# 🔴 [개선] temperature/max_tokens/thinking 조절. 🔵 답변 생성 자체는 중앙 LLM(모델명 화면 확인).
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
# 🔵 [교수님 모델] Cross-Encoder가 질문+각 청크 쌍의 관련성 스칼라 반환(벡터 아님).
def cross_score(question, texts): ## 리랭커 서버 호출, 사용자가 입력한 질문, retrieve()에서 검색한 청크들의 텍스트
    r = httpx.post(f"{RERANK_URL}/rerank",
                   json={"query": question, "texts": texts}, timeout=20) ## 리랭커에 전달하는 question은 골든셋에서 받은 질문, 즉 나중에 answer()에서 답변할 질문과 동일해, 텍스트도 원본 파싱&청크한 텍스트들을 블록으로 또 원본+벡터로 2개로 저장(원본을 리랭커로씀)
    r.raise_for_status()
    return r.json()["scores"] ## 결과반환 
# --------------------------------------------------------------------------------------------------
# 🟠 parse(파싱) 부분 중요!!!! 기본 교수님 구조 한계(pages: 텍스트만 읽을 수 있는 기본 라이브러리 사용중(표, 그림, 사진 못읽음), text, n_pages: 하나의 텍스트로 합치고 전체 페이지 수만 표현, 개별 문장의 페이지 출처는 별도 보관 x)
# 🟠 --> pages 라이브러리 추가로 해서 표, 그림, 사진 등 텍스트로 읽을 수 있도록, text, n_pages 부분 하나로 합치기 보다는 개별로 페이지수+설명내용 추가해서 보관
# 🔴 [개선] PDF 페이지·제목·표·SQL·수식·수치 보존. OCR 등은 허용 라이브러리/시간 확인 필요.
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
    # 🔴 [개선] 12자 이하/3회 반복 제거 조건: 표 셀과 중요 숫자·코드도 지워질 수 있음.
    lines = [ln.strip() for ln in text.splitlines()] ## 줄바꿈 기준으로 한줄씩 문자열 분리, strip을 사용해 양쪽 공백 제거(공백 유무에 따라서 파이썬은 다르게 인식함) 
    seen = {} ## 빈 딕셔너리 사용 
    for ln in lines: ## 앞에서 만든 한줄씩 가져오는 명령어 
        if ln and len(ln) <= 12: ## 빈문자열(X)+문자열길이12이하(보통 논문 1문장은 12이상인 경우가 많음)
            seen[ln] = seen.get(ln, 0) + 1 ## 현재 문자열이 등장한 횟수 1씩 추가 (중복일 수록 횟수 계속 증가, 완전 똑같아야 함)
    noise = {k for k, v in seen.items() if v >= 3} ## 노이즈 지정 반복이 3회이상이면 문자열 제거(아마 반복적으로 나오는 머리글, 바닥글 제거용)
    text = "\n".join(ln for ln in lines if ln and ln not in noise) ## 위에서 지정한 노이즈 뺴고, 빈 문자열 빼고 텍스트들을 가져옴 
    return {"text": text, "pages": n_pages} ## 위에서 전처리 한 TEXT, 전체 페이지(변환없음) 반환 

# ----------------------------------------------------------------------------------------
# 청크 사이즈 조절(ai모델 맞게, 토큰 가능하게) 중첩, 다음스텝도 고려, embed는 그냥 교수님이 정하신 임베딩 모델에 벡터화만 맡김 
# 🔴 [개선] 의미 단위 경계·동적 크기·중첩·제목·표/SQL 유지. 수정 후 PDF 재업로드.
def chunk(text: str, meta: dict) -> list[dict]: ## text: parse()에서 추출한 전체 문자열, meta: 파일명 등 문서의 부가 정보, 딕셔너리 여러 개가 담긴 리스트를 반환-> 즉 위에서 텍스트 전체를 합친 걸 여러개의 청크로 나누기 위한 사전 작업 
    # [보충] 500자/50자 중첩 → step=450자. 기존 필기의 다음스텝 50은 overlap과 혼동.
    size, overlap = 500, 50 ## 청크 크기 500자, 중첩 50,
    step = size - overlap ## 다음스텝 50 
    out = [] ## 청크 저장 빈 리스트 
    for i in range(0, len(text), step): ## 시작, 끝, 증가량 
        piece = text[i:i + size].strip() ## 실제 실행 0:500, 450:950 이렇게 실제 구현 
        if piece: ## 각 청크들 저장 순서 0부터, pdf 메타 데이터 저장 

            out.append({"content": piece, "ord": len(out), "meta": dict(meta)}) ## 청크의 실제 문자열, 문서 안에서 청크의 순서, 문서의 부가 정보 복사본
    return out ## 결과 반환 

# --------------------------------------------------------------------------------------------------
# 검색 부분(여러개 질문을 하나로 합침-> 분리해서 하는 방법 고민, 임베딩 모델이 알아서 청크 하나로 함(앞에서 질문을 1개로 해서), 키워드&벡터만 구현-> 하이브리드 구현 X, k: int=5 로 고정 고민 )
# --> embed는 그냥 교수님이 정하신 임베딩 모델에 벡터화만 함(앞에 청크부분은 내가 정하는거임)
# 🔴 [개선] 질문 정제·조건부 복합 질문 분해·용어 확장. 원본 유지 후 결과 결합·중복 제거.
def retrieve(question: str, k: int = 5, mode: str = "hybrid") -> list[dict]: ## 사용자가 입력한 질문, 가져올 청크갯수(k) 근거, 모드 방식 
    # [보충] [question]은 현재 질문 문자열 하나, [0]은 그 전체 벡터 선택. 골든셋 전체 질문을 합치는 코드가 아님.
    qv = embed([question], is_query=True)[0] ## 사용자 질문 임베딩 question으로 사용자 질문을 받고 벡터화해서 []로 감싸고=True로 질문이라고 설정-> [0]을 해서 맨 앞에 질문만 처리하는데(우리는 지금까지는 모든 질문을 하나로 합침)

# 검색 pdf 범위 제한 
    # ⚪ [유지] 문서 범위 제한. SELECT 1은 행 존재 확인용; 빈 테이블이면 NOT EXISTS가 True.
    scope = ("(NOT EXISTS (SELECT 1 FROM rag_selection) " ## 테이블이 비워있으면 1 (존재하지않는다)-> 존재하지 않아도 실행 
             " OR doc_id IN (SELECT doc_id FROM rag_selection))") ## rag selection에만 있는 청크들을 정확히 찾기(각 pdf 청크하면 doc_id사용), 임베딩 테이블은 우리가 저장한 모든 청크들이 다 있음 그중에 관련된 청크만 꺼내오는 역할 
  
    with db() as conn, conn.cursor() as cur: ## PostgreSQL 연결 
      
        # 🔴 [개선] 키워드 검색: similarity/word_similarity, 임계값, 빈 결과 fallback.
        if mode == "keyword_trgm": ## 검색 모드가 keyword_trgm이면 다음 SQL문을 실행해.


            cur.execute(
                "SELECT chunk_id, content, similarity(content, %s) AS s " ## 청크 id, 청크 원본, 유사도 검증 (%일정 유사도 이상인지 검사하는 pg_trgm 연산자), %s(질문)
                "  FROM rag_chunk WHERE content %% %s AND " + scope + ## %s(질문), rag_chunk(chunk_id(chunk구분), doc_id(pdf구분), content(청크원본), embedding(벡터)), content(청크원본)%%(유사도검색, SQL에서는 % 연산자로 전달)%s(질문), AND(조건 1: PDF 청크가 사용자 질문과 일정 수준 이상 유사한가?, 조건 2: PDF 청크가 사용자가 선택한 PDF에 속하는가?), + 문자열 옆에 붙임
               # --> pg_trgm의 기본 임계값은 0.3 %% SQL에 비교 연산자 %를 넘김 기본 임계값은 0.3>이상일때만 K로 지정 나중에 임계값 고민 
                " ORDER BY s DESC LIMIT %s", (question, question, k)) ##%s(k갯수) 위에서 정함 
        # 🔴 [개선] keyword_trgm 외 모드는 벡터 검색. 실제 Hybrid/RRF 미구현. 거리 임계값 검토.
        else:

# 벡터 계산 
            cur.execute(
                # [보충] <=>는 코사인 거리(1-유사도), ASC로 낮은 값 우선. 거리 임계값 없음.
                "SELECT chunk_id, content, (embedding <=> %s::vector) AS s " ##  PostgreSQL pgvector <=> 코사인유사도 공식 
                "  FROM rag_chunk WHERE " + scope +
                " ORDER BY embedding <=> %s::vector LIMIT %s", ## 유사도가 높은 순으로 정렬 
                (qv, qv, k))
        # 🔴 [개선] doc_id/ord/strategy 조회 추가 및 같은 문서·방식의 인접 청크 선택적 확장. scope 유지.
        rows = cur.fetchall()

    # [보충] 서버가 이 반환값을 candidates로 전달. i는 리스트 위치이고 rank만 1부터.
    return [{"chunk_id": r[0], "content": r[1], "score": float(r[2]),
             "rank": i + 1} for i, r in enumerate(rows)]    # <--- 이부분 중요 candidates 요소(chunk_id, content(청크문자), 유사도, rank,)->이 요소들이 인덱스 번호에 다 저장(0(candidates(0번요소)), 1(candidates(1번요소)))

# -----------------------------------------------------------------------
# 리랭커 상위 10개만 받음 교수님 모델 미정 
# 🔴 [개선] 후보 N=10, 최종 k=5 기본값은 독립 설정. 실제 전달값은 서버·화면 설정에 따름.
RERANK_ON = True 
RERANK_CANDIDATES = 10 ## 리랭커에 전달할 초기 검색 후보 PDF 청크 개수는 10개로 설정.


# 🔴 [개선] 후보 부족 시 retrieve에서 재검색 검토. 리랭커 실패 시 기존 검색 반환 안전장치 유지.
def rerank(question: str, candidates: list[dict], k: int = 5) -> list[dict]: ## 질문 원본, candidates: retrieve()에서 반환한 PDF 청크 후보, 리랭커 결과 5개 반환, 리스트에 저장 
    if not candidates: ## retrieve() 반환 없으면 빈 리스트 
        return [] 
    try:
        scores = cross_score(question, [c["content"] for c in candidates]) ## 질문원본, content, 즉 PDF 청크 원본 문자열만 꺼냄, candidates(pdf 여러 정보들 저장), cross_score (리랭커 모델을 호출하는 함수)<-위에서 정의함(54p)
    except Exception as e: ##오류가 발생하면 오류 정보를 e에 저장, 일단 오류 전까지 진행

        print(f"[rerank] 리랭커를 쓰지 못해 검색 순위를 그대로 씁니다: {e}")
        return candidates[:k] ## 기존 검색 순위에서 앞의 k개 반환

    # 🔴 [개선] 리랭커 점수 범위 확인 후 임계값·검색 순위 결합·MMR/중복 제거·최종 k 실험.
    order = sorted(range(len(candidates)), key=lambda i: -scores[i]) ## 새로운 점수 따라서 재정렬, len=청크갯수, range(청크갯수)-> 청크갯수에 인덱스 생성(0부터시작), lambda이름 없는 함수 만들기-> 이후 내림차순 정렬, 초기 갯수 10개<-candidates 10개 못채우면 못채운 갯수만큼만
    out = [] ##결과 저장 
    for new_rank, i in enumerate(order[:k], 1): ## enumerate(반복수,인덱스번호시작) 1,반복 2,반복 이렇게 인덱스 번호를 같이 저장하는 함수(여기서는 1순위,2순위 랭크의미),order[:k]->k만큼만 반복한다는 뜻(위에서 정한 상위 k몇개까지만) 
        c = dict(candidates[i]) ## candidates 모든 정보 c 저장, i는 인덱스 번호 order에서 정렬한 i 사용, 원본 candidates를 변경하지 않기 위함
        c["pre_rank"] = c.get("rank") ## 기존 순위
        # [보충] 기존 점수가 아니라 새 리랭커 점수로 덮어씀. 필요시 pre_score 별도 보존 검토.
        c["score"] = float(scores[i]) ## 기존 점수
        c["rank"] = new_rank ## enumerate로 새로운 순위 저장 
        out.append(c) # <- k만큼 정한 상위랭크에서 1순위 부터 매겨서 k순위만큼 저장 
    return out

# -----------------------------------------------------------------
# LLM에 던져주는 역할 
# 🔴 [개선] Context Engineering: 실제 근거를 충분히 전달하고 근거 없을 때만 거부.
def answer(question: str, contexts: list[dict]) -> dict: ## 사용자 질문 원본 문자열, 최종적으로 선별된 PDF 청크(문자) 리스트, 딕셔너리로 구성된 리스트, 최종 결과를 딕셔너리로 반환 
    # [보충] contexts는 빈 리스트. 검색은 이미 완료, LLM 호출을 생략.
    if not contexts:
        return {"text": "문서에서 찾을 수 없습니다.", "citations": [], "abstained": True} ## 근거 PDF 청크(CONTEXTS) 가 빈 문자열이면 검색 X

# 우리가 llm에 주는 정보!!! (시스템프롬프트, PDF청크 문자열, 사용자 원본질문)
    # 🔴 [개선] 근거 구성: ID+원문에 제목/페이지/ord/인접 문맥/세부 질문 등 추가 검토.
    evidence = "\n".join(f"[{c['chunk_id']}] {c['content']}" for c in contexts) ## for c in contexts-> 최종 선별된 PDF 청크 다 불러옴, 그 중 id, content(청크내용) 만 evidence저장 이후 1개하면 줄바꿈/n
    # 🔵 [교수님 모델] 답변 문자열 생성. 🔴 system/user 입력 내용과 생성 옵션은 우리가 설계.
    text = llm([{"role": "system", "content": SYSTEM_PROMPT}, ## 문서에 있는 시스템 프롬프트를 참고해서 말하라는 뜻 
                {"role": "user", "content": f"근거:\n{evidence}\n\n질문: {question}"}]) ## PDF 근거 + 사용자 원본 질문

    # 🔴 [개선] 출처 ID를 contexts와 대조, 중복 제거. 정규식은 [숫자]만 찾으며 근거의 진위는 검증하지 않음.
    cited = [int(x) for x in re.findall(r"\[(\d+)\]", text)] ## re.findall(찾을_패턴, 검색할_문자열)(파이썬함수)<-- 현재는 TEXT(LLM답변)에서 출처를 찾음(대괄호()안에 있는 d+한자리 이상의 숫자를 찾는다는 뜻)
    # <-- 각 TEXT에 저장된 고유 번호등을 찾는다 
    # 🔴 [개선] 상위 2개 강제 인용의 문제 및 거부 시 빈 인용 처리 검토.
    if not cited: 
        cited = [c["chunk_id"] for c in contexts[:2]]
    # 🔴 [개선] '모르' 오검출 방지. 명확한 거부 문구·정상/부분 답변 구별, 프롬프트와 일치.
    abstained = "찾을 수 없습니다" in text or "모르" in text
    # ⚪ [유지] 반환 계약 text/citations/abstained. 이번에는 실행 로직 변경 없음.
    return {"text": text, "citations": cited, "abstained": abstained}

# =============================================================================
# 전체 RAG 흐름 — 현재 v0 기준 (향후 개선 후보와 구별)
# =============================================================================
# [A] 문서 업로드
#  PDF/TXT(data, filename)
#     ↓
#  🔴 parse() → {"text": 전체 문서 문자열, "pages": 전체 페이지 수}
#     │ 개선: 페이지·표·제목·SQL·수식·숫자·정확한 잡음 제거
#     ↓
#  🔴 chunk(text, meta) → [{"content": 원문, "ord": 0부터, "meta": ...}, ...]
#     │ 개선: 의미 경계·동적 길이·중첩·구조 정보
#     ↓
#  🔵 교수님 서버의 임베딩 모델 → 각 PDF 청크의 384차원 벡터
#     ↓
#  🟣 교수님 서버가 rag_chunk에 저장 (INSERT는 이 agent.py에 없음)
#  ┌─────────────────────────────────────────────────────────────────┐
#  │ 교수님 주석 해설판에 나온 주요 열 7개 (실제 서버 DDL은 미조회)    │
#  │ chunk_id  : DB 청크 고유 번호       doc_id   : 등록 문서 번호    │
#  │ strategy  : 청킹 방식               ord      : 원본 순서(0부터) │
#  │ content   : PDF 청크 원문           char_len : 청크 글자 수     │
#  │ embedding : PDF 청크 벡터(384차원)                              │
#  └─────────────────────────────────────────────────────────────────┘
#  ※ 원문과 벡터만 저장하는 게 아니다. rank는 이 단계에서 생성되지 않음.
#  ※ chunk()의 meta는 반환되지만 실제 DB 저장 여부/형태는 미확인.
#     페이지·제목 열 존재 및 chunk_id 생성 방식도 서버에서 확인할 사항.
#
# [B] 질문 및 초기 검색
#  question(현재 사용자 원본 질문) + rag_selection(선택 문서 ID)
#     ↓
#  🔴 [향후] 질문 정제·분해·확장 (현재 미구현)
#     ↓
#  🔵 embed([question], is_query=True)[0] → qv(질문 전체 벡터 하나)
#     ↓
#  🔴 retrieve(question, k, mode) + 🟣 rag_chunk
#     ├─ keyword_trgm : 질문 문자열 ↔ 청크 원문, pg_trgm 유사도 DESC
#     │                  % 임계값 AND scope, LIMIT k
#     └─ else          : 질문 벡터 qv ↔ 청크 벡터 embedding, 코사인 거리 ASC
#                        scope, LIMIT k (거리 임계값 없음)
#  ※ 기본 hybrid는 실제 벡터 검색만 함. Hybrid/RRF는 구현 후보.
#  ※ 지금은 키워드 모드에서도 qv를 생성하므로 불필요한 호출 제거 가능.
#     ↓
#  rows → [{"chunk_id": ..., "content": ..., "score": ..., "rank": ...}, ...]
#     ↓
#  candidates (서버가 반환값 전달; 후보 N=10 설정 예)
#  ※ rank는 질문마다 정해지는 검색 순위(1부터); i는 리스트 위치(0부터).
#  🔴 [향후] doc_id/ord/strategy 조회 → 동일 문서·방식의 ord±1 인접 청크 확보.
#             현재 retrieve 반환에는 이 3가지 정보가 없음.
#
# [C] 리랭킹
#  candidates + 원본 question
#     ↓
#  🔵 cross_score(question, 후보 원문 리스트)
#     중앙 Cross-Encoder → scores(후보별 관련성 스칼라 점수)
#     ↓
#  🔴 rerank() : 후보 인덱스 점수 내림차순 정렬 → order
#     ↓
#  order[:k] → enumerate(..., 1) → 복사본 c에 pre_rank/새 score/새 rank 기록
#     ↓
#  out → 서버 → contexts(최종 최대 k=5 기본값)
#  ※ 후보 부족 시 더 적게 반환. 리랭커 실패 시 기존 순위 상위 k 반환.
#     리랭커 미사용 시 검색 결과를 contexts로 전달할 수 있음.
#  ※ 점수 계산은 교수님 모델, 정렬·선별·임계값·중복 제거는 우리 코드.
#
# [D] 답변 생성
#  question(원본 질문)          contexts(최종 PDF 청크 목록)
#               \                 /
#                ↓               ↓
#  🔴 evidence = 청크 ID와 원문을 줄바꿈으로 결합
#                ↓
#  🔴 LLM 입력 구성: 현재 3가지 정보
#     1. SYSTEM_PROMPT : system 역할, 답변 규칙
#     2. evidence      : user 역할, 청크 ID + PDF 원문
#     3. question      : user 역할, 원본 질문
#     messages는 2개 딕셔너리; 별도 생성 옵션은 temperature=0.2,
#     max_tokens=512, thinking=False.
#     현재 전달하지 않음: 질문/청크 벡터, score, rank 번호, ord, doc_id, 제목/페이지.
#     단, 청크의 정렬된 순서 자체는 유지된다.
#  🔴 [향후] 문서 구조(제목·페이지·ord), 인접 문맥, 세부 질문,
#     질문 유형·답변 형식, 필요시 rank/score 추가 가능.
#     ord/doc_id는 SQL 조회 추가 필요; 페이지/제목은 보존·저장 방식 확인.
#     입력을 늘리면 토큰·잡음·편향도 늘 수 있으므로 하나씩 성능 비교.
#                ↓
#  🔵 교수님 LLM → text(최종 답변 문자열)
#                ↓
#  🔴 cited(출처 추출·검증) + abstained(거부 판단)
#                ↓
#  ⚪ return {"text": text, "citations": cited, "abstained": abstained}
#  ※ contexts가 빈 리스트면 LLM 호출 없이 즉시 거부.
#
# [제약] 접속 정보, 함수 시그니처, 필수 반환 형태, scope 유지.
# parse/chunk 수정 시 재업로드; retrieve/rerank/answer 수정 시 저장 후 다음 질문 반영.
# 모델 가중치 수정은 이 파일의 역할이 아님. 현재 모델 버전, 서버 DDL, 사용 가능한
# 라이브러리와 시간/호출 제한은 실제 서버에서 확인.
# =============================================================================
# 성능 개선 체크리스트 — 현재 파일 줄 번호 기준 (미구현 실험 후보)
# =============================================================================
# 01. 시스템 프롬프트 | L101~104 | 근거 한정·첫 문장 직답·모든 세부 질문·수치/예외·인용·거부 형식. 규칙 과다 주의.
# 02. LLM 생성 옵션 | L128~137 | temperature 0~0.2, max_tokens 512 기준, thinking 지원 여부 비교; 정확도와 시간·호출량 측정.
# 03. PDF 파싱 | L151~160 | Markdown을 렌더링한 PDF는 원래 Markdown 문법이 자동 복구되지 않음. 페이지/제목/표/SQL/수식 구조 보존. OCR은 허용 확인 후.
# 04. 잡음 제거 | L165~172 | 12자/3회 삭제 개선, 표의 C02·숫자·코드 등 중요한 반복 줄 유지. 파싱 전후 비교.
# 05. 청킹 | L177~187 | 500/50 기준으로 구조·의미 경계, 표/SQL 블록 유지, 동적 크기/최소·최대/겹침 실험. 재업로드.
# 06. 질문 전처리 | L193~195 | 원본 유지 + 규칙 기반 정제·복합 질문 분해·영한 전문용어 확장; 각 벡터로 검색·결합. [0]만 제거해서는 불가능.
# 07. 문서 범위 | L199~200 | scope 유지, 중복 등록 버전의 검색 오염 방지. 실제 선택 문서 확인.
# 08. 키워드 검색 | L205~212 | pg_trgm 기본 0.3(서버값 미확인), word_similarity, 0.05~0.30 후보 비교, 빈 결과 fallback, 인덱스·속도 검사.
# 09. 벡터·Hybrid | L219~222 | 코사인 거리 ASC, 필요시 거리 임계값; 실제 키워드+벡터 RRF, 가중치·후보 수 비교. 이전 RRF도 향상 보장 안 됨.
# 10. 메타데이터·인접 청크 | L224~228 | doc_id/ord/strategy 조회 후 같은 문서·방식의 ord±1 선택적 확장, 중복 제거. 페이지/제목 저장 가능 여부 확인.
# 11. 후보 N·최종 k | L233~238 | 10/5 기본값 독립 튜닝, 고정 vs 질문별 동적 k; 정답 누락·불필요 문맥·시간 비교.
# 12. 리랭킹 | L241~249 | 점수 범위를 실제 출력한 뒤 임계값, 검색 순위/점수 혼합, MMR 검토. 리랭커 오류 fallback 유지.
# 13. 리랭킹 결과 | L251~257 | pre_rank 유지, 필요시 pre_score 추가. 상위 k 선택에 중복 제거·다양성 실험.
# 14. 근거·LLM 입력 | L270~273 | 현재 규칙+ID/원문+원본 질문. 제목/페이지/ord/인접 문맥/세부 질문/답변 유형·형식 추가 가능. 점수/순위 전달은 편향 주의.
# 15. 인용 검증 | L276~280 | contexts ID 대조 및 중복 제거, 상위 2개 강제 인용 검토. 실제 주장-근거 일치 여부도 검사.
# 16. 거부 판단 | L282~284 | 정상 답변의 '모르' 오검출 방지, 거부 문구 통일, 거부 시 인용 제거, 부분답변 처리.
# 17. 추가 검색 전략 | 06~10 참조 | 원본+세부 질문 결합, parent-child/다중 크기 청킹, 중복 후보 억제; 복잡도 검증.
# 18. 평가 절차 | 전체 | 검색 비교 탭(LLM 호출 없이)에서 후보 품질 점검 → RAGAS → 수동 정확성·거부·인용 확인.
# 19. 일반화 | 전체 | 동일 PDF·골든셋·설정으로 한 변수씩 반복 평가하고 새로운 PDF/골든셋으로 보류 검증.
# 20. 우선순위 가설 | 전체 | 파싱 손실→청킹→검색→리랭킹→답변/후처리. 개선 보장 없음.
# 21. 버전 관리 | 전체 | v0 원본 실행 로직은 변경하지 않음. 주석 추가로 파일 해시는 변경되므로 기존 실험 해시와 구분.
# =============================================================================
