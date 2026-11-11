# -*- coding: utf-8 -*-
# =============================================================================
# agent.py — 주석 해설판 (학생용)
# -----------------------------------------------------------------------------
# 이 파일은 웹 편집기의 기본 agent.py에 "설명 주석"만 붙인 것입니다.
# 실제 동작 코드는 기본 agent.py와 한 글자도 다르지 않습니다(주석만 추가).
# 그대로 붙여 넣어 저장해도 기본 코드와 똑같이 돕니다.
#
# [다섯 함수가 언제 불리나]
#   ① 업로드(처리 방식 = "내 agent.py")
#        파일 바이트 → parse() → chunk() → (서버)임베딩 → rag_chunk 테이블 저장
#   ③ 질문 · ④ 평가(RAGAS) · ⑤ 리더보드
#        질문 → retrieve() → rerank()(리랭커 켰을 때만) → answer()
#
#   함수        필수?   불리는 때       바꾸면 영향 받는 지표
#   parse()    선택    업로드 때       전부 (글자가 깨지면 끝)
#   chunk()    필수    업로드 때       문맥 재현율·정밀도
#   retrieve() 필수    질문마다        문맥 재현율·정밀도
#   rerank()   선택    질문(리랭커 켬)  문맥 정밀도, 적절한 거부
#   answer()   필수    질문마다        충실성·관련성·정확성·거부
#
# [꼭 지킬 규칙 4가지]
#   1. parse()/chunk()를 고쳤으면 문서를 "다시 올려야" 반영됩니다.
#      retrieve()/rerank()/answer()는 저장만 하면 다음 질문부터 반영됩니다.
#   2. [편집] → 수정 → [저장하고 반영](Ctrl+S). 테스트는 항상 "저장된" 코드로 돕니다.
#   3. print() 결과는 [실행 로그]에서 보입니다. 중간값을 찍어 보는 게 가장 빠른 디버깅입니다.
#   4. 주소·비밀번호를 코드에 직접 적지 마세요. 전부 환경변수로 들어옵니다.
#
# [돌려줘야 하는 모양 — 어기면 화면에 오류]
#   parse()    → {"text": "전체 글자", "pages": 쪽수}
#   chunk()    → [{"content": "조각", "ord": 0, "meta": {...}}, ...]
#   retrieve() → [{"chunk_id": 12, "content": "...", "score": 0.83, "rank": 1}, ...]  (반드시 리스트)
#   rerank()   → retrieve()와 같은 모양 + "pre_rank"(검색 때 순위), score/rank는 새로 매김
#   answer()   → {"text": "답", "citations": [12, 15], "abstained": False}  (최소 "text"는 필수)
#
# [권장 실험 순서]
#   1) ④ 탭에서 골든셋부터 만든다:  질문 | 참조 정답(문장) | 근거 문구
#      답이 없는 질문도 2~3개  "질문 | -"  로 넣는다.
#   2) 기본 코드로 ④ 평가를 한 번 돌려 "기준 점수"를 기록한다.
#   3) 한 번에 "하나만" 바꾸고 다시 평가한다. (심판 점수는 ±5%p 흔들림)
#   4) 고치는 순서: parse → chunk → retrieve → rerank → answer
#      검색이 근거를 못 가져오면 프롬프트를 아무리 다듬어도 소용없다.
#   5) LLM 호출은 하루 상한이 있으니 검색 쪽은 ② 검색 비교 탭(LLM 안 씀)에서 먼저 다듬는다.
#
# [평가 결과 → 어디를 고칠까]
#   재현율↓ 정밀도↓     필요한 조각을 못 찾음     → parse(), chunk() 크기·경계, retrieve() 방식
#   재현율OK 정밀도↓    찾는데 순위가 나쁨        → RRF 가중치, rerank(), k 줄이기
#   재현율↓ 정밀도OK    가져온 게 모자람          → k·후보N 늘리기, overlap 늘리기
#   재현율OK 충실성↓    모델이 딴 지식으로 답함   → SYSTEM_PROMPT, temperature 낮추기
#   충실성OK 정확성↓    참조 정답과 초점이 다름   → 참조 정답 재검토, 답변 범위 지침
#   관련성↓            장황하거나 딴소리          → "첫 문장에 직답" 지침, 길이 제한
#   거부↓              없는 근거로 지어냄         → rerank() 문턱값, 거부 지침, abstained 판정
# =============================================================================
"""
agent.py ― 여기가 여러분이 채울 파일입니다.

RAG 파이프라인의 다섯 단계를 한 파일에서 튜닝합니다.
    ① parse()    파일(바이트) → 글자          [문서 전처리]
    ② chunk()    글자 → 조각 목록             [청킹]
    ③ retrieve() 질문 → 후보 조각 목록        [검색]
    ④ rerank()   후보 → 진짜 쓸 k개 재정렬    [리랭커]
    ⑤ answer()   조각만 근거로 답             [생성]

필수는 chunk / retrieve / answer 셋입니다. parse 와 rerank 는 없어도 돌아가며,
없으면 ① 은 서버 기본 파서(pypdf+잡음 제거)를, ④ 는 검색 순위 그대로를 씁니다.

접속 정보와 임베딩·LLM·리랭커 주소는 환경변수로 들어옵니다. 직접 적지 마세요.
"""
import io        # 바이트를 파일처럼 다룸 (PDF 읽기에 사용)
import os        # 환경변수 읽기, 파일 확장자 분리
import re        # 정규식 — 청킹 경계 찾기, 답변에서 [번호] 인용 뽑기

import httpx                                   # 임베딩·LLM·리랭커 서비스에 HTTP 요청
import psycopg                                 # PostgreSQL 접속 (내 스키마의 rag_chunk 검색)
from pgvector.psycopg import register_vector   # 파이썬 list ↔ PostgreSQL vector 타입 자동 변환

# ── 서비스 주소 (★ 고치지 마세요) ─────────────────────────────
# .rstrip("/") 은 끝의 "/" 를 지워 주소를 이어 붙일 때 "//" 가 생기지 않게 합니다.
EMBED_URL = os.environ["EMBED_URL"].rstrip("/")             # 중앙 임베딩 서비스
LLM_GW_URL = os.environ["LLM_GW_URL"].rstrip("/")           # LLM 게이트웨이 (OpenAI 호환)
RERANK_URL = os.environ.get("RERANK_URL", "").rstrip("/")   # 리랭커. get() 이라 없어도 오류 안 남
STUDENT_ID = os.environ["STUDENT_ID"]                       # 내 학번. LLM 호출 횟수 집계용

# ── 시스템 프롬프트 (★ 튜닝 1순위) ────────────────────────────
# LLM에게 주는 역할·규칙. answer() 에서 씁니다.
#  - 올린 문서 성격에 맞게 역할을 바꾸세요. (예: "너는 데이터베이스 강의 자료 조교다")
#  - ③ 탭 "시스템 프롬프트" 입력란은 그 질문에서만 이 값을 덮어씁니다.
#    ④ 평가·⑤ 리더보드는 화면 입력이 없으므로 "이 파일의 값"이 기준입니다.
#    좋은 프롬프트를 찾으면 반드시 여기에 옮겨 적으세요.
#  - "찾을 수 없습니다" 문구는 answer() 의 abstained 판정과 글자가 일치해야 합니다.
#
#  지표별로 넣어 볼 문장:
#   충실성↓   "근거에 적힌 내용만 사용하라. 상식이나 추측을 덧붙이지 마라."
#   관련성↓   "첫 문장에서 질문에 바로 답하라. 필요하면 1~2문장만 덧붙여라."
#   거부↓     "근거에 답이 없으면 다른 말 없이 '문서에서 찾을 수 없습니다.' 라고만 답하라."
#   정확성↓   "숫자·기간·조건은 근거의 표현 그대로 옮겨라. 예외 조건도 함께 적어라."
#   인용      "문장 끝에 근거 번호를 [번호] 형식으로 붙여라."
#
#  예시:
#   SYSTEM_PROMPT = (
#       "너는 업로드된 문서의 내용을 안내하는 도우미다.\n"
#       "규칙:\n"
#       "1. 아래 '근거'에 적힌 내용만 사용하라. 상식이나 추측을 덧붙이지 마라.\n"
#       "2. 첫 문장에서 질문에 바로 답하고, 필요하면 1~2문장만 덧붙여라.\n"
#       "3. 숫자·기간·조건은 근거의 표현 그대로 쓰고, 문장 끝에 근거 번호를 [번호] 로 달아라.\n"
#       "4. 근거에 답이 없으면 다른 말 없이 '문서에서 찾을 수 없습니다.' 라고만 답하라."
#   )
#  작은 모델은 규칙이 너무 많으면 오히려 못 따르기도 합니다. 하나씩 넣고 빼며 비교하세요.
SYSTEM_PROMPT = (
    "너는 사내 규정 안내원이다. 아래 '근거' 안에 있는 내용만으로 답하라. "
    "근거에 없으면 '문서에서 찾을 수 없습니다' 라고 답하라."
)


# ── 도우미 (바꾸지 않아도 됩니다) ───────────────────────────
def db():
    # 환경변수의 접속 정보로 "내 DB 계정"에 접속합니다.
    # 검색 대상 테이블 rag_chunk, rag_selection 은 내 스키마에 있습니다.
    # rag_chunk 주요 열: chunk_id, doc_id, strategy, ord, content, char_len, embedding vector(384)
    # (psql 에서  \d rag_chunk  로 직접 확인해 보세요)
    conn = psycopg.connect(
        host=os.environ["PGHOST"], port=os.environ["PGPORT"],
        dbname=os.environ["PGDATABASE"],
        user=os.environ["PGUSER"], password=os.environ["PGPASSWORD"])
    register_vector(conn)   # 이 접속에서 vector 타입을 쓸 수 있게 등록
    return conn             # with db() as conn: 으로 쓰면 블록이 끝날 때 자동으로 닫힘


def embed(texts, is_query=False):
    """글 → 숫자 384개. 문서와 질문의 접두어는 서비스가 알아서 붙입니다."""
    # 모델: intfloat/multilingual-e5-small. 여러 문장을 한 번에 보냅니다.
    # is_query: 질문은 True, 문서 조각은 False.
    #   e5 는 질문에 "query: ", 문서에 "passage: " 를 붙여야 같은 공간에 놓입니다(서비스가 대신 붙임).
    #   질문을 False 로 임베딩하면 검색 품질이 떨어집니다.
    # 주의: 약 512토큰(한글 대략 700~800자)을 넘는 조각은 뒷부분이 잘려서 임베딩됩니다.
    r = httpx.post(f"{EMBED_URL}/embed",
                   json={"texts": texts, "is_query": is_query}, timeout=120)
    r.raise_for_status()            # 4xx/5xx 응답이면 예외 → 실행 로그에 표시
    return r.json()["vectors"]      # {"vectors": [[384개], ...]} 에서 벡터 목록만 꺼냄


def llm(messages, temperature=0.2, max_tokens=512, thinking=False):
    """
    Qwen3-14B 호출. 하루 호출 수에 상한이 있습니다.

    thinking=True 로 켜면 모델이 생각 과정을 먼저 쓰고 답합니다.
    답이 좋아지는 대신 토큰을 10배 가까이 쓰고 느려집니다.
    켜고 끈 결과를 비교해 보는 것도 좋은 실험입니다.
    """
    # messages    [{"role":"system",...},{"role":"user",...}] 형식 (OpenAI 호환)
    # temperature 낮을수록 같은 질문에 같은 답. 근거 기반 답변은 0~0.2 권장
    # max_tokens  답 최대 길이. 답이 중간에 끊기면 올리고, 장황하면 프롬프트로 길이를 제한
    # thinking    지원하는 모델에서만 동작. 실제 모델은 교수자가 바꿀 수 있으니(⑥ 모델 관리)
    #             화면 상단 상태로 현재 모델을 확인하세요.
    r = httpx.post(f"{LLM_GW_URL}/v1/chat/completions",
                   headers={"X-Student-Id": STUDENT_ID},          # 1인 호출 수 집계 (고치지 말 것)
                   json={"messages": messages, "temperature": temperature,
                         "max_tokens": max_tokens,
                         "enable_thinking": thinking}, timeout=90)
    if r.status_code == 429:        # 429 = 하루 호출 상한 초과
        raise RuntimeError("호출 상한에 걸렸습니다. 검색만 먼저 다듬으세요.")
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]          # 답변 문자열만 꺼냄


def cross_score(question, texts):
    """
    중앙 리랭커(크로스 인코더 bge-reranker) 점수. 값이 클수록 질문과 관련이 깊습니다.
    임베딩(바이 인코더)은 질문과 조각을 따로 숫자로 바꿔 거리만 재지만,
    크로스 인코더는 '질문+조각' 을 한 번에 읽고 관련도를 직접 매깁니다. 느린 대신 정확합니다.
    """
    # 반환값: texts 와 "같은 순서"의 점수 리스트. 클수록 관련이 깊음.
    # CPU 라서 500자 조각 10개에 3~5초. 타임아웃 20초.
    # 점수 범위(0~1인지, 음수도 나오는지)는 먼저 print 로 찍어 확인한 뒤 문턱값을 정하세요.
    r = httpx.post(f"{RERANK_URL}/rerank",
                   json={"query": question, "texts": texts}, timeout=20)
    r.raise_for_status()
    return r.json()["scores"]


# ── ① 파싱(문서 전처리) ──────────────────────────────────────
# 증상별 처방 ([저장 후 파싱·청킹 테스트] 결과를 보고 판단)
#   한 문장이 여러 줄로 쪼개짐  → 문장 중간 줄바꿈을 공백으로 잇기 (아래 예시 _tidy)
#   표가 숫자만 나열됨          → pdfplumber 의 page.extract_tables() 로 "항목: 값 | 항목: 값" 문장화
#   글자 순서가 뒤죽박죽        → import fitz(PyMuPDF), page.get_text("text") 로 교체해 비교
#   머리글이 안 지워짐          → 아래 12(길이)·3(반복 횟수) 조정. 단 "제1조" 같은 짧은 진짜 제목이 지워지지 않는지 확인
#   목차·표지가 검색에 걸림     → 목차 쪽(예: pages[1:3])을 건너뛰기
#   답에 쪽 번호를 달고 싶음    → 쪽마다 "[p.3]" 표시를 넣고 chunk() 에서 meta 로 옮기기
#
# 예시 — 쪽 표시 + 줄 잇기 (parse() 안의 pages=..., text, n_pages=... 두 줄을 이렇게 바꿈)
#   def _tidy(text):
#       text = re.sub(r"[ \t]{2,}", " ", text)                                    # 두 칸 이상 공백 → 한 칸
#       text = re.sub(r"(?<=[가-힣A-Za-z0-9,])\n(?=[가-힣A-Za-z0-9])", " ", text)   # 문장 중간 줄바꿈 잇기
#       return text
#
#   pages = [f"[p.{i}]\n" + _tidy(p.extract_text() or "")
#            for i, p in enumerate(reader.pages, 1)]
#   text, n_pages = "\n".join(pages), len(pages)
#
#   주의: 줄 잇기가 "제3조" 같은 제목 줄까지 앞 문장에 붙일 수 있습니다.
#         뒤쪽 조건에 (?!제\s*\d+\s*조) 를 추가하는 것도 방법입니다. 반드시 테스트로 확인하세요.
def parse(data: bytes, filename: str) -> dict:
    """
    올린 파일의 바이트를 받아 글자로 바꿉니다. 돌려주는 값: {"text": 전체 글자, "pages": 쪽 수}

    검색 품질의 절반은 여기서 정해집니다. 글자가 깨지거나 표가 흩어지면 뒤 단계가 아무리 좋아도 못 찾습니다.

    TODO 지금은 pypdf 로 쪽마다 글자를 뽑고, 모든 쪽에 반복되는 짧은 줄(쪽번호·머리글)을 지웁니다. 다음을 시도해 보세요.
         - 쪽 경계 표시 넣기: "\n[p.3]\n" 처럼 남기면 chunk() 에서 쪽 정보를 meta 로 넘길 수 있습니다
         - 줄 끝에서 끊긴 단어 잇기, 두 칸 이상 공백·불필요한 줄바꿈 정리
         - 표 추출: import pdfplumber → page.extract_tables() 로 행을 "항목: 값 | 항목: 값" 꼴 문장으로 펴기
         - 글자 순서가 뒤섞이는 PDF 는 import fitz(PyMuPDF) → page.get_text("text") 가 나을 때가 많습니다
         - 목차·표지·부록처럼 검색에 해가 되는 부분 통째로 버리기
    """
    import io                                # (붙여 넣어도 혼자 돌도록 함수 안에서 불러옵니다)
    ext = os.path.splitext(filename)[1].lower()          # 확장자(.pdf/.txt/.md)를 소문자로
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))             # 메모리의 바이트를 파일처럼 열기
        pages = [p.extract_text() or "" for p in reader.pages]   # 쪽마다 글자. 이미지뿐인 쪽은 None → ""
        text, n_pages = "\n".join(pages), len(pages)     # 쪽을 줄바꿈으로 이어 붙임 → 쪽 경계 정보가 사라짐
    else:                                    # .txt / .md
        text, n_pages = data.decode("utf-8", errors="replace"), 1   # UTF-8 로 해석. 깨진 바이트는 � 로

    # 쪽번호처럼 모든 쪽에 반복되는 짧은 줄과 빈 줄을 정리한다
    lines = [ln.strip() for ln in text.splitlines()]     # 줄 단위로 나누고 앞뒤 공백 제거
    seen = {}
    for ln in lines:
        if ln and len(ln) <= 12:                         # 12자 이하 짧은 줄의 등장 횟수 세기
            seen[ln] = seen.get(ln, 0) + 1
    noise = {k for k, v in seen.items() if v >= 3}       # 3번 이상 반복 = 쪽번호·머리글로 간주
    text = "\n".join(ln for ln in lines if ln and ln not in noise)   # 빈 줄·잡음 줄 제거
    return {"text": text, "pages": n_pages}              # 반드시 이 모양으로


# ── ② 청킹 ──────────────────────────────────────────────────
# 손댈 값과 효과
#   size    올리면: 문맥이 많아 재현율↑, 잡음도 늘어 정밀도↓, 임베딩이 흐려짐
#           내리면: 딱 맞는 조각 찾기 쉬워 정밀도↑, 답이 여러 조각에 흩어져 재현율↓
#   overlap 올리면: 경계에서 잘린 문장이 한쪽에는 온전히 남음
#           내리면: 같은 내용이 상위 k개를 중복으로 차지하는 일이 줄어듦
#   참고: 서버 "구조 기반" = 최대 250 / 최소 40 / 제N조·제목 경계,  "고정 길이" = 300 / 겹침 60
#         같은 문서를 세 방식으로 올려 ② 검색 비교 탭에서 비교해 보세요.
#
# 기본 코드의 문제: 글자 수로만 자르므로 "제3조 2항"이 두 조각으로 갈라지고,
#                  조각이 문장 중간에서 시작하며, 마지막 조각은 짧은 자투리가 될 수 있습니다.
#
# 개선 방향
#   1) 의미 단위 경계: 제N조, # 제목, 번호 목록(1., 가.) 앞에서 자르기 → (?=제\s*\d+\s*조)
#   2) 긴 조각만 문장 단위(., 다.)로 다시 자르기
#   3) 최소 길이 미만 조각은 앞 조각에 합치기 (너무 짧으면 벡터가 의미를 못 담아 검색 안 됨)
#   4) 잘린 뒤쪽 조각에도 "[제3조(환불)]" 같은 제목을 붙이기
#   5) parse() 에서 넣은 [p.N] 을 meta["page"] 로 옮기고 본문에서는 제거
#
# 예시 — 위 1)~5)를 모두 넣은 chunk() (아래 함수를 통째로 바꿀 때)
#   CHUNK_MAX = 350      # 이보다 길면 문장 단위로 다시 자름
#   CHUNK_MIN = 80       # 이보다 짧으면 앞 조각에 붙임
#   OVERLAP_SENT = 1     # 다시 자를 때 앞 조각의 마지막 문장 몇 개를 겹칠지
#
#   def chunk(text: str, meta: dict) -> list[dict]:
#       page = None
#       parts = re.split(r"(?=제\s*\d+\s*조)|(?=\n#{1,3}\s)|(?=\[p\.\d+\])", text)
#       blocks = []
#       for part in parts:
#           m = re.match(r"\[p\.(\d+)\]", part.strip())
#           if m:                                   # 쪽 표시는 meta 로 옮기고 본문에서 뺀다
#               page = int(m.group(1))
#               part = part.strip()[m.end():]
#           part = part.strip()
#           if part:
#               blocks.append((part, page))
#       pieces = []
#       for part, pg in blocks:
#           m = re.match(r"(제\s*\d+\s*조(?:\([^)]*\))?|#{1,3}\s[^\n]+)", part)
#           title = m.group(1).strip() if m else ""
#           if len(part) <= CHUNK_MAX:
#               pieces.append((part, pg, title))
#               continue
#           sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|(?<=다\.)\s*", part) if s.strip()]
#           buf = []
#           for s in sents:
#               if buf and len(" ".join(buf)) + len(s) > CHUNK_MAX:
#                   pieces.append((" ".join(buf), pg, title))
#                   buf = buf[-OVERLAP_SENT:] if OVERLAP_SENT else []
#               buf.append(s)
#           if buf:
#               pieces.append((" ".join(buf), pg, title))
#       out = []
#       for content, pg, title in pieces:
#           if out and len(content) < CHUNK_MIN:
#               out[-1]["content"] += " " + content
#               continue
#           if title and not content.startswith(title):
#               content = f"[{title}] {content}"
#           m = dict(meta)
#           m.update({"page": pg, "title": title})
#           out.append({"content": content, "ord": len(out), "meta": m})
#       return out
#
#   확인: [저장 후 파싱·청킹 테스트] → 조각 수·평균/최소/최대 길이를 봅니다.
#         최소 40자 미만이거나 최대 800자 이상이면 다시 조정하세요.
#         "제N조" 형식이 아닌 문서(강의 자료·논문)는 경계 정규식을 문서에 맞게 바꾸세요.
def chunk(text: str, meta: dict) -> list[dict]:
    """
    문서 전체 글자를 받아 조각 목록을 돌려줍니다.

    TODO 지금은 고정 길이로만 자릅니다. 다음을 시도해 보세요.
         - 조문(제N조)이나 제목(##)을 경계로 자르기
         - 너무 긴 조각만 다시 자르기
         - 너무 짧은 조각은 앞뒤와 합치기  (94자짜리 조각은 검색되지 않습니다)
    """
    size, overlap = 500, 50          # 조각 길이 500자, 앞 조각과 50자 겹침
    step = size - overlap            # 다음 조각 시작 간격 (450자)
    out = []
    for i in range(0, len(text), step):          # 0, 450, 900 … 위치에서 자름
        piece = text[i:i + size].strip()         # 500자를 잘라 앞뒤 공백 제거
        if piece:
            # ord = 문서 안 순서(0부터), meta = 서버가 준 정보(파일명 등)의 "복사본"
            out.append({"content": piece, "ord": len(out), "meta": dict(meta)})
    return out


# ── ③ 검색 ──────────────────────────────────────────────────
# ★ 기본 코드의 한계 — 꼭 알아 둘 것
#   1) hybrid 와 keyword_ts 가 구현돼 있지 않습니다.
#      화면에서 hybrid(기본값)나 keyword_ts 를 골라도 else 로 빠져 "벡터 검색과 똑같이" 돕니다.
#   2) keyword_trgm 이 긴 조각에서 거의 0건입니다.
#      similarity() 는 "조각 전체 vs 질문" 비교라 500자 조각에서는 값이 매우 작고 % 연산자의 문턱(0.3)을 못 넘습니다.
#      → word_similarity(질문, content) (질문이 조각의 "일부"와 얼마나 닮았나) 를 쓰세요.
#   3) score 방향이 방식마다 반대입니다. vector 는 "거리"(작을수록 좋음), trgm 은 "유사도"(클수록 좋음).
#      문턱값을 걸거나 섞을 때 방향을 맞추세요 (예: vector 는 1 - 거리).
#
# 예시 — 네 방식 모두 구현 + hybrid = RRF(순위 융합)  (아래 retrieve() 를 통째로 바꿀 때)
#   JOSA = r"(으로|에서|까지|부터|에게|은|는|이|가|을|를|에|의|도|로|와|과|만)$"
#
#   def _ts_query(question):
#       """'환불은 며칠 걸리나요?' → '환불:* | 며칠:* | 걸리나요:*' (조사 떼고, 접두어 일치, OR)"""
#       terms = []
#       for w in re.findall(r"[가-힣A-Za-z0-9]+", question):
#           w = re.sub(JOSA, "", w) if len(w) > 2 else w
#           if len(w) >= 2:
#               terms.append(w + ":*")
#       return " | ".join(terms)
#
#   def _rrf(*ranked_lists, k0=60, weights=None):
#       """여러 순위 목록을 1/(k0+순위) 합으로 합친다. 점수 체계가 달라도 '순위'만 쓰므로 공정하다."""
#       weights = weights or [1.0] * len(ranked_lists)
#       score, keep = {}, {}
#       for w, lst in zip(weights, ranked_lists):
#           for r, c in enumerate(lst, 1):
#               score[c["chunk_id"]] = score.get(c["chunk_id"], 0.0) + w / (k0 + r)
#               keep.setdefault(c["chunk_id"], c)
#       order = sorted(score, key=lambda cid: -score[cid])
#       return [{"chunk_id": cid, "content": keep[cid]["content"], "score": score[cid], "rank": i + 1}
#               for i, cid in enumerate(order)]
#
#   def retrieve(question: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
#       scope = ("(NOT EXISTS (SELECT 1 FROM rag_selection) "
#                " OR doc_id IN (SELECT doc_id FROM rag_selection))")
#       n = max(k, 30)                      # hybrid 에서 각 방식이 가져올 후보 수
#
#       def rows_to_list(rows):
#           return [{"chunk_id": r[0], "content": r[1], "score": float(r[2] or 0), "rank": i + 1}
#                   for i, r in enumerate(rows)]
#
#       with db() as conn, conn.cursor() as cur:
#           def vector(limit):
#               qv = embed([question], is_query=True)[0]
#               cur.execute("SELECT chunk_id, content, 1 - (embedding <=> %s::vector) AS s "
#                           "  FROM rag_chunk WHERE " + scope +
#                           " ORDER BY embedding <=> %s::vector LIMIT %s", (qv, qv, limit))
#               return rows_to_list(cur.fetchall())
#
#           def trgm(limit):
#               cur.execute("SELECT chunk_id, content, word_similarity(%s, content) AS s "
#                           "  FROM rag_chunk WHERE word_similarity(%s, content) > 0.25 AND " + scope +
#                           " ORDER BY s DESC LIMIT %s", (question, question, limit))
#               return rows_to_list(cur.fetchall())
#
#           def ts(limit):
#               tq = _ts_query(question)
#               if not tq:
#                   return []
#               cur.execute("SELECT chunk_id, content, "
#                           "       ts_rank(to_tsvector('simple', content), to_tsquery('simple', %s)) AS s "
#                           "  FROM rag_chunk WHERE to_tsvector('simple', content) @@ to_tsquery('simple', %s) "
#                           "   AND " + scope + " ORDER BY s DESC LIMIT %s", (tq, tq, limit))
#               return rows_to_list(cur.fetchall())
#
#           if mode == "vector":
#               return vector(k)
#           if mode == "keyword_trgm":
#               return trgm(k)
#           if mode == "keyword_ts":
#               return ts(k)
#           fused = _rrf(vector(n), trgm(n), weights=[1.0, 1.0])   # 가중치도 실험해 보세요
#           print(f"[retrieve] hybrid 후보 {len(fused)}개 → 상위 {k}개 반환")
#           return fused[:k]
#
# 그 밖의 아이디어
#   - RRF 가중치 [1.0, 0.5] 등 조정 / k0(60)를 줄이면 상위 순위에 더 큰 가중
#   - ts 까지 셋을 합치기: _rrf(vector(n), trgm(n), ts(n))
#   - 질의 확장: llm() 으로 질문을 2~3개로 바꿔 쓰고 각각 검색 후 RRF (질문당 LLM 호출 +1)
#   - 질문 꼬리("~나요?", "알려줘") 제거 → 트라이그램·전문검색 잡음 감소
#   - 이웃 조각 붙이기: 찾은 조각의 ord±1 조각을 이어 붙여 반환 (재현율↑, 정밀도↓ 가능)
#   확인: ② 검색 비교 탭(LLM 안 씀)에서 먼저 보고, ③ 탭의 [실행 로그]로 print 결과를 확인
def retrieve(question: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
    """
    질문에 맞는 조각 k개를 돌려줍니다.

    rerank() 가 있으면 k 는 '후보 수'(기본 20)로 들어오고, rerank() 가 그중 진짜 k개를 고릅니다.
    그러니 여기서는 조금 넉넉하게, 놓치지 않는 쪽(재현율)에 집중하세요.

    웹 화면에서 체크한 문서(rag_selection)만 대상으로 합니다 ― 아래 scope 조건.

    TODO - mode 별로 다르게 동작하게 만들어 보세요 (vector / keyword_trgm / hybrid)
         - 메타데이터로 먼저 좁히면 빨라집니다
         - 질문을 LLM 으로 다시 써서 검색해 보는 것도 방법입니다
    """
    qv = embed([question], is_query=True)[0]     # 질문을 벡터로 (질문이므로 is_query=True)
    # 웹 화면 ②③④ 에서 체크한 'RAG 대상 문서'만 검색한다. rag_selection 이 비어 있으면 전체 문서.
    # (이 조건을 지우면 선택과 상관없이 내 모든 문서를 검색하게 됩니다)
    # ★ 지우지 마세요 — 예전에 올린 다른 버전까지 섞여 평가가 엉망이 됩니다.
    scope = ("(NOT EXISTS (SELECT 1 FROM rag_selection) "
             " OR doc_id IN (SELECT doc_id FROM rag_selection))")
    with db() as conn, conn.cursor() as cur:     # 접속·커서를 열고 블록이 끝나면 자동으로 닫음
        if mode == "keyword_trgm":
            # 트라이그램(글자 3개 묶음) 겹침 정도. %% 는 파이썬 파라미터 문법 때문에 % 를 두 번 쓴 것
            # (= pg_trgm 의 "비슷함" 연산자). 긴 조각에서는 거의 안 걸림 → 위 설명 2) 참고
            cur.execute(
                "SELECT chunk_id, content, similarity(content, %s) AS s "
                "  FROM rag_chunk WHERE content %% %s AND " + scope +
                " ORDER BY s DESC LIMIT %s", (question, question, k))
        else:   # vector 가 기본
            # embedding <=> 질문벡터 = 코사인 거리 (0이면 같은 방향, 작을수록 비슷) → 오름차순
            # ★ hybrid·keyword_ts 도 여기로 빠집니다 (위 설명 1) 참고)
            cur.execute(
                "SELECT chunk_id, content, (embedding <=> %s::vector) AS s "
                "  FROM rag_chunk WHERE " + scope +
                " ORDER BY embedding <=> %s::vector LIMIT %s",
                (qv, qv, k))
        rows = cur.fetchall()                    # (chunk_id, content, s) 튜플 목록
    # rank 는 1부터. score 의 의미는 방식마다 다름 (위 설명 3) 참고)
    return [{"chunk_id": r[0], "content": r[1], "score": float(r[2]),
             "rank": i + 1} for i, r in enumerate(rows)]


# ── ④ 리랭커 ────────────────────────────────────────────────
# 내 계정의 리랭커 기본 설정. ③ 화면에서 체크박스로 그때그때 바꿀 수 있지만,
# ④⑤ 평가처럼 화면 옵션이 없는 호출은 이 값을 따릅니다. 리랭커 모델은 중앙 서비스에 있고
# 여기서는 '쓸지, 후보를 몇 개 볼지, 점수를 어떻게 섞을지' 만 정합니다.
#   RERANK_ON          켬/끔 각각 평가해 비교해 보세요.
#   RERANK_CANDIDATES  k 보다 커야 고를 여지가 있음. 크면 재현율↑·느려짐.
#                      (rerank() 설명에는 "보통 20개"라고 되어 있지만 실제 기본값은 이 변수의 10입니다.
#                       ③ 탭에서는 화면의 "후보 N" 이 쓰입니다.)
RERANK_ON = True            # False 면 rerank() 를 건너뛰고 검색 순위 그대로 씁니다
RERANK_CANDIDATES = 10      # retrieve() 가 가져올 후보 수 (k 보다 커야 리랭커가 고를 여지가 있습니다)
#                             중앙 리랭커는 CPU 라 500자 조각 10개에 약 3~5초, 20개면 두 배 걸립니다. 늘릴수록 느려집니다.


# 증상별 처방
#   리랭커가 오히려 순위를 망침         → 점수 섞기: 리랭커 점수(정규화) + 검색 순위(1/rank) 가중 합산
#   비슷한 조각이 상위를 다 차지        → 중복 제거(MMR): 고른 조각과 글자가 많이 겹치면 뒤로
#   문서에 없는 질문에도 답함 (거부↓)   → 문턱값: 최고 점수가 기준 미만이면 [] 반환 → answer() 가 거부
#   짧은 자투리 조각이 위로 올라옴      → 50자 미만 감점
#
# 예시 — 점수 섞기 + 짧은 조각 감점 + 문턱값  (아래 rerank() 를 통째로 바꿀 때)
#   ALPHA = 0.7          # 리랭커 점수 비중 (1.0 이면 리랭커만, 0.0 이면 검색 순위만)
#   MIN_SCORE = None     # 실행 로그에서 점수 범위를 확인한 뒤 숫자로 바꾸세요 (예: 0.1)
#
#   def rerank(question: str, candidates: list[dict], k: int = 5) -> list[dict]:
#       if not candidates:
#           return []
#       try:
#           cs = cross_score(question, [c["content"] for c in candidates])
#       except Exception as e:
#           print(f"[rerank] 리랭커 실패, 검색 순위 사용: {e}")
#           return candidates[:k]
#       print("[rerank] cross scores:", [round(float(s), 3) for s in cs])   # 점수 범위 확인용
#       if MIN_SCORE is not None and max(cs) < MIN_SCORE:                  # 관련 조각이 없다고 판단
#           print(f"[rerank] 최고 점수 {max(cs):.3f} < {MIN_SCORE} → 근거 없음")
#           return []
#       lo, hi = min(cs), max(cs)
#       span = (hi - lo) or 1.0
#       mixed = []
#       for i, c in enumerate(candidates):
#           ce = (cs[i] - lo) / span                     # 0~1 로 정규화한 리랭커 점수
#           rr = 1.0 / c.get("rank", i + 1)              # 검색 순위 점수 (1위 1.0, 2위 0.5 …)
#           pen = 0.2 if len(c["content"]) < 50 else 0.0 # 짧은 조각 감점
#           mixed.append(ALPHA * ce + (1 - ALPHA) * rr - pen)
#       order = sorted(range(len(candidates)), key=lambda i: -mixed[i])
#       out = []
#       for new_rank, i in enumerate(order[:k], 1):
#           c = dict(candidates[i])
#           c["pre_rank"] = c.get("rank")
#           c["score"] = float(mixed[i])
#           c["rank"] = new_rank
#           out.append(c)
#       return out
#
#   문턱값 정하는 법: 골든셋의 "답 있는 질문"과 "답 없는 질문"을 몇 개씩 돌려 실행 로그의
#   최고 점수를 비교하고, 두 무리 사이 값을 고르세요. 너무 높이면 답할 수 있는 질문까지 거부합니다.
def rerank(question: str, candidates: list[dict], k: int = 5) -> list[dict]:
    """
    retrieve() 가 넘긴 후보(보통 20개)를 다시 매겨 진짜 쓸 k개를 돌려줍니다.

    돌려주는 조각마다 "score" 와 "rank"(1부터) 를 새로 적으세요. 화면이 순위 변화(▲▼)를 보여 줍니다.
    지금은 중앙 크로스 인코더(bge-reranker) 점수로 정렬합니다. 리랭커 서비스에 못 붙으면 검색 순위 그대로 둡니다.

    TODO 다음을 시도해 보세요.
         - 점수 섞기: 크로스 인코더 점수와 검색 순위(1/rank)를 가중 합산 (어느 쪽을 믿을지 실험)
         - 중복 제거(MMR): 이미 고른 조각과 내용이 거의 같은 조각은 뒤로 미루기 → 근거가 다양해집니다
         - LLM 심판: llm() 에 "질문에 답하는 데 이 조각이 필요한가? 0~10" 을 물어 점수화 (호출 수 ×후보 수 ― 비쌉니다)
         - 짧은 조각(50자 미만) 감점, 질문의 핵심어가 없는 조각 감점
         - 문턱값: 최고 점수가 너무 낮으면 빈 목록을 돌려줘 answer() 가 '찾을 수 없음' 으로 가게 하기
    """
    if not candidates:                       # 후보가 없으면 빈 목록 → answer() 가 "찾을 수 없음" 처리
        return []
    try:
        scores = cross_score(question, [c["content"] for c in candidates])   # 후보 내용을 한 번에 보내 점수 받기
    except Exception as e:                   # 리랭커 서비스 장애 → 검색 순위 유지
        # (안전장치 — 지우지 마세요)
        print(f"[rerank] 리랭커를 쓰지 못해 검색 순위를 그대로 씁니다: {e}")
        return candidates[:k]
    # 점수 내림차순으로 후보 번호 정렬 (-를 붙여 큰 값이 앞으로)
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    out = []
    for new_rank, i in enumerate(order[:k], 1):  # 상위 k개만, 새 순위는 1부터
        c = dict(candidates[i])              # 원본을 건드리지 않도록 복사
        c["pre_rank"] = c.get("rank")        # 검색 때 순위(화면에서 ▲▼ 표시에 씁니다)
        c["score"] = float(scores[i])        # score·rank 는 반드시 새로 매겨야 화면·평가가 맞게 표시됨
        c["rank"] = new_rank
        out.append(c)
    return out


# ── ⑤ 생성 ──────────────────────────────────────────────────
# ★ 기본 코드의 약점
#   1) "모르" in text 는 오판정이 잦습니다. "모르는 경우 고객센터에…" 같은 정상 답도 거부로 처리됩니다.
#   2) 인용 번호를 검증하지 않습니다. LLM 이 [2024] 처럼 근거에 없는 번호를 쓰면 그대로 들어갑니다.
#   3) 거부했는데도 인용이 2개 붙습니다 (cited 대체 로직이 abstained 와 상관없이 돎).
#   4) 프롬프트가 인용·형식을 요구하지 않아 [번호]를 거의 안 쓰고, 답이 장황해지기 쉽습니다.
#
# 예시 — 인용 검증 + 정확한 거부 판정  (아래 answer() 를 통째로 바꿀 때)
#   NOT_FOUND = "문서에서 찾을 수 없습니다"
#
#   def answer(question: str, contexts: list[dict]) -> dict:
#       if not contexts:
#           return {"text": NOT_FOUND + ".", "citations": [], "abstained": True}
#       evidence = "\n".join(f"[{c['chunk_id']}] {c['content']}" for c in contexts)
#       text = llm([{"role": "system", "content": SYSTEM_PROMPT},
#                   {"role": "user", "content": f"근거:\n{evidence}\n\n질문: {question}"}],
#                  temperature=0.1)
#       valid = {c["chunk_id"] for c in contexts}
#       cited = []
#       for x in re.findall(r"\[(\d+)\]", text):          # 근거에 실제로 있는 번호만, 중복 없이
#           if int(x) in valid and int(x) not in cited:
#               cited.append(int(x))
#       # 거부 문구로 시작하거나, 짧은 답에 거부 문구가 있을 때만 거부로 본다
#       abstained = text.strip().startswith(NOT_FOUND) or (NOT_FOUND in text and len(text) < 60)
#       if not cited and not abstained:
#           cited = [c["chunk_id"] for c in contexts[:2]]
#       return {"text": text, "citations": cited, "abstained": abstained}
#
# 그 밖의 아이디어
#   - 근거 순서: 작은 모델은 맨 앞·맨 끝 근거를 더 잘 봅니다. 가장 관련 높은 조각을 맨 앞에(이미 rank 순).
#   - 근거 줄이기: k 를 줄이거나 조각을 짧게 하면 덜 헷갈립니다 (정밀도↑, 재현율↓).
#   - thinking=True: 복잡한 조건 질문에서 정확도↑ 가능, 느리고 비쌈. 지원 안 하는 모델에선 효과 없음.
#   - 두 단계 답변: ① "근거에 답이 있나? 예/아니오" 먼저 묻고 ② 예일 때만 답 생성 (거부 정확도↑, 호출 2배)
def answer(question: str, contexts: list[dict]) -> dict:
    """
    찾아온 조각만 근거로 답합니다.

    abstained 를 정확히 돌려주는 것이 중요합니다.
    모르면서 아는 척한 답은 근거율 점수를 깎습니다.
    """
    if not contexts:     # 근거가 하나도 없으면 LLM 을 부르지 않고 바로 거부 (호출 절약 + 환각 방지)
        return {"text": "문서에서 찾을 수 없습니다.", "citations": [], "abstained": True}

    # 근거를 "[조각번호] 내용" 형식으로 나열 → LLM 이 [12] 처럼 인용할 수 있게
    evidence = "\n".join(f"[{c['chunk_id']}] {c['content']}" for c in contexts)
    text = llm([{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"근거:\n{evidence}\n\n질문: {question}"}])

    cited = [int(x) for x in re.findall(r"\[(\d+)\]", text)]   # 답에서 [숫자] 인용 추출 (검증 없음 → 약점 2)
    if not cited:                                              # 인용이 없으면 상위 2개 조각을 인용으로 간주 (→ 약점 3)
        cited = [c["chunk_id"] for c in contexts[:2]]
    abstained = "찾을 수 없습니다" in text or "모르" in text     # 거부 여부 판정 (→ 약점 1)
    return {"text": text, "citations": cited, "abstained": abstained}


# =============================================================================
# 자주 나는 오류
#   저장이 안 됨                        문법 오류(들여쓰기·괄호). 들여쓰기는 공백 4칸, 탭과 섞지 말 것
#   KeyError: 'EMBED_URL' 등            환경변수 이름 오타 → 맨 위 주소 부분을 원래대로
#   retrieve() 는 리스트를… 오류        모든 분기에서 리스트를 return 해야 함
#   answer() 는 {'text':...} 오류       반환 dict 에 "text" 키가 없음
#   검색 결과 0건                       문서 미선택 / trgm 문턱이 너무 높음 / 재적재 안 함
#   not enough arguments (SQL)          %s 개수와 파라미터 개수 불일치. SQL 안의 % 연산자는 %% 로
#   호출 상한(429)                      ② 검색 비교·파싱 테스트로 LLM 없이 먼저 다듬기
#   리랭커가 느림/타임아웃              RERANK_CANDIDATES 줄이기 (타임아웃 20초)
#   고쳤는데 점수가 그대로              parse/chunk 만 고치고 재적재 안 함 / 다른 버전 문서를 체크함
#
# 제출 전 체크리스트
#   [ ] ⑤ 리더보드용 시험 문서를 "원본 그대로" 내 agent.py 방식으로 적재했다
#   [ ] 화면에서 찾은 최적 시스템 프롬프트를 파일의 SYSTEM_PROMPT 에 옮겨 적었다
#   [ ] RERANK_ON·RERANK_CANDIDATES 를 평가에서 가장 좋았던 값으로 두었다
#   [ ] 디버그용 print 가 지나치게 많지 않다
#   [ ] scope 조건(문서 선택)을 지우지 않았다
#   [ ] 답 없는 질문에 "문서에서 찾을 수 없습니다." 가 나오는지 확인했다
# =============================================================================
