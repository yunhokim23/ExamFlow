# 교수 RAG 실습 Python 코드 변경 내역 — 실제 파일 기준

> 이 기록은 **실제 확보된 v0~v4 Python 파일과 diff**를 비교한 것이며, 각각의 파일이 모든 평가 실행 시 실제 서버에 저장됐음을 증명하는 기록은 아니다. 원본 파일을 유지했고 GitHub 연구 폴더에 복사본으로 보관했다.

## 버전 순서와 역할

| 코드 | 변경 위치·기술 | 해결하려던 문제 | 정확히 확인되는 내용 |
|---|---|---|---|
| [v0 교수 기본](code/00_professor_baseline.py) | `parse/chunk/retrieve/rerank/answer` | 기준점 | `hybrid`가 기본 코드에서는 벡터 검색 분기로 처리됨, 고정 500자·50자 겹침, 리랭커 후보 10 |
| [v1 Hybrid+RRF](code/01_hybrid_rrf.py) | `retrieve()`, `_rrf_fuse()` | 벡터만 찾으면 놓칠 수 있는 전문용어·중요 단어 | 실제 `hybrid` 분기에서 벡터+PostgreSQL `word_similarity` 후보를 결합 |
| [v2 프롬프트·답변](code/02_prompt_and_answer.py) | `SYSTEM_PROMPT`, `answer()` | 범용 PDF의 숫자·정확한 인용·근거 없는 추측 | 숫자·조건·표 비교, 1~3문장 답변, 허용된 청크 번호만 인용, 없는 답 거부 |
| [v2.1 거부 판정](code/02_1_abstention_fix.py) | `_is_explicit_abstention()`, `answer()`, 일부 프롬프트 | 다양한 거부 문구를 오판하는 문제 | 문서에 정보가 없다는 짧은 표현만 표준 거부로 정규화; 실제 정답이 포함된 문장 오탐 방지 규칙 |
| [v3 후보 확대](code/03_candidates20.py) | `RERANK_CANDIDATES`, 진단 로그 | 정답이 리랭커 후보 밖에서 누락 | 리랭커 후보 **10→20**, 후보 수·최종 전달 수 로그 출력 |
| [v4 벡터 후보 보존](code/04_vector_candidate_preservation.py) | `retrieve()`, `_preserve_vector_candidates()` | 키워드 결합으로 중요한 벡터 근거가 밀림 | 벡터 상위 후보 약 **60% 보존** + 나머지는 RRF 결과로 채움. v4 코드 후보수는 다시 **10** |

## 어떤 알고리즘을 실제로 바꿨나?

### A. v0→v1: Hybrid + RRF를 실제 Python에 구현

기존 `retrieve()`의 기본 `hybrid` 표시만으로는 벡터 검색만 실행될 수 있었다. v1은 **별도의 검색 두 개**를 실행한 뒤 RRF로 통합한다.

```python
candidate_n = max(20, k * 2)
vector_items = vector_search(candidate_n)
keyword_items = trgm_search(candidate_n)
results = _rrf_fuse([vector_items, keyword_items], [1.0, 1.0], k=k)
```

- 벡터는 `embedding <=> query_vector` 코사인 거리를 사용.
- 키워드는 PostgreSQL `word_similarity(question, content)`와 시작 임계치 **0.15**를 사용.
- RRF는 각 검색 순위 `position`에 대해 `weight / (60 + position)` 점수를 합산.
- `rag_selection` 필터를 유지해 사이트에서 체크한 문서 범위를 벗어나지 않도록 구현.
- `parse()`, `chunk()`, 기본 임베딩 모델, 중앙 리랭커, DB 구조는 v1에서 바꾸지 않은 것으로 코드에서 확인.

### B. v1→v2: 문서 종류를 한정하지 않는 프롬프트 + 인용 검증

[실제 diff](diffs/01_to_02.diff)

- 사내 규정 안내용 기본 프롬프트를 **업로드된 논문·문서의 근거 기반 답변 규칙**으로 변경.
- 숫자·단위·조건, 충돌하는 표·본문의 수치, 근거 범위 밖 추측 금지를 명시.
- 근거로 제공하지 않은 `[청크번호]` 인용은 제거하고, 인용이 없을 때 임의로 첫 두 청크를 붙이던 로직을 제거.
- `llm(messages, temperature=0.2)` 호출을 사용한 버전이 확인됨. 기본 프롬프트 설정을 바꾼 실험이며 정확도 상승 원인이 프롬프트뿐이라고는 단정 불가.

### C. v2→v2.1: 거부 처리 안정화

[실제 diff](diffs/02_to_02_1.diff)

문서에 GPU 제조사·모델명이 없을 때 `'문서에서 찾을 수 없습니다.'`가 아닌 유사한 올바른 거부 문장도 **`abstained=True`**로 인식하도록 `_is_explicit_abstention()`을 작성. 단순히 `'모르'`가 들어갔다는 이유로 정상 답변을 거부하는 위험도 줄이려 함.

### D. v2.1→v3: 리랭커 후보 10개 → 20개

[실제 diff](diffs/02_1_to_03.diff)

```python
RERANK_ON = True
RERANK_CANDIDATES = 20
print(f"[rerank] candidates_in={len(candidates)}, final_k={k}")
```

**주의:** `RERANK_CANDIDATES=20`은 검색 후보 수 설정이고, UI의 최종 `k=20`과 동일한 개념이 아니다. 최종 근거 수는 리랭킹 인터페이스의 `k`와 서버 제한에 따라 다를 수 있다.

### E. v2→v4: 벡터 검색 후보 보호

[실제 diff](diffs/02_to_04.diff)

`_preserve_vector_candidates(vector_items, fused_items, k)`를 도입. `k=10`일 때 벡터 상위 6개, `k=5`일 때 상위 3개를 보호하고 나머지는 RRF 상위 결과로 채운다. **리랭커로 넘기기 전에 정답을 잃는 문제**를 줄이려는 실험용 구현이다.

> v4는 v3 뒤에 무조건 이어 적용한 완성 버전이 아니라 **v2를 기준으로 만든 별도 분기**다. 이 버전의 `RERANK_CANDIDATES`는 10이므로 v3의 후보 20 확대를 모두 포함하지 않는다.

## 평가 점수와 버전 연결에서 확인할 점

과거 대화의 설명으로는 #5 (77%)가 초기 기준이고, #6~#8 (84~85%)이 v1 검색 개선 실험이다. #14~#17 (80~87~79%)은 수업 사이트 화면과 저장된 수정본에 관한 대화 기록이 있으나 **각 평가를 실행할 당시의 실제 `agent.py` 내용을 저장한 서버 스냅샷이 없다.** 이 점수를 v2/v3/v4의 성능이라고 단정하면 안 된다.

**좋은 포트폴리오 기록 = 코드 파일 + diff + 골든셋 버전 + 환경 설정 + 원본 점수 이미지 + 반복 평가 결과**를 한 묶음으로 남기는 것.
