# ExamFlow

**강의자료와 녹취록, 시험 범위를 한 과목에 모아 근거를 확인할 수 있는 예상문제를 만드는 프로젝트입니다.**

김윤호 · 개인 프로젝트 · 개발 중  
[업로드 API](app/backend/routers/examflow.py) · [SQL RAG 실험 20회](ChatGPT_RAG/README.md) · [개발일지](docs/DEVLOG.md) · [검증 방법](#업로드-정책-검증)

시험 기간에 강의 PDF와 녹취록을 AI에 넣어 문제를 만들면서, 중요한 내용이 빠져도 어느 자료에서 누락됐는지 찾기 어려웠습니다. 그래서 **파일이 저장됐는지, 본문을 읽었는지, 답을 뒷받침하는 구절을 찾았는지**를 단계별로 확인하는 데서 시작했습니다.

| 범위 | 현재 확인할 수 있는 내용 |
| --- | --- |
| 웹앱 · 이 저장소 | 프로젝트 생성, 자료 분류, 다중 파일 업로드·조회·삭제·순서 변경·재시도 |
| 로컬 프로토타입 · [개발일지 18~21](docs/DEVLOG.md) | PDF·TXT 본문 추출, 음성·영상 전사, 청킹, SQLite 저장, 하이브리드 검색 실험 |
| 수업 실험 · [평가 기록](ChatGPT_RAG/Work_SQL_2차_11-20회/README.md) | SQL 문서로 검색과 답변 품질을 비교한 별도 실험 |
| 다음 단계 | 웹앱과 검색 연결, 원문 위치를 표시하는 전체·핵심 요약과 예상문제·풀이 생성 |

**담당한 일** · 서비스 기획과 자료 분류 기준을 정하고, 실제 강의 파일로 결과를 확인하며 오류와 실험 결과를 기록했습니다. 코드 작성과 테스트에는 Atoms, Codex, ChatGPT Work 등 AI 도구를 활용했습니다.

## 파일 한 개가 저장되는 과정

```mermaid
sequenceDiagram
    participant UI as React
    participant API as FastAPI
    participant Store as Atoms Storage
    participant DB as PostgreSQL
    UI->>API: 업로드 주소 요청
    API->>DB: 프로젝트 소유자 확인
    API->>Store: 업로드 주소 발급 요청
    API-->>UI: 주소와 파일 키 반환
    UI->>Store: 원본 파일 직접 전송
    UI->>API: 파일 키로 등록 요청
    API->>Store: 크기와 실제 파일 확인
    API->>DB: 프로젝트 잠금 후 중복과 페이지 합계 확인
    API->>DB: 파일 키, 이름, 크기, 페이지 수와 순서 저장
    API-->>UI: 등록한 파일 정보 반환
```

원본은 비공개 저장소에 두고, DB에는 원본을 다시 찾을 키와 파일 정보를 남깁니다. 전송 후 서버가 원본을 다시 읽어 검사하므로 파일이 클수록 추가 전송 시간이 듭니다.

| 설계 질문 | 코드에서 확인할 수 있는 처리 |
| --- | --- |
| 브라우저에서 PDF를 열지 못하면? | [React 클라이언트](app/frontend/src/lib/examflow.ts)는 미리보기가 실패하거나 7초를 넘기면 페이지 수를 미확인으로 두고, [서버](app/backend/services/examflow_policy.py)가 원본을 검사합니다. |
| 등록 응답을 받기 전에 연결이 끊기면? | [파일 등록 API](app/backend/routers/examflow.py)는 같은 사용자·프로젝트·파일 키로 재요청하면 기존 레코드를 확인합니다. 새 키로 올린 동일 내용의 파일까지 비교하지는 않습니다. |
| 동시에 여러 PDF를 올리면? | 프로젝트 잠금을 얻은 뒤 중복과 누적 페이지 수를 다시 확인합니다. 학습자료와 시험정보에 각각 100쪽 한도를 적용합니다. |

파일당 최대 50 MiB입니다. 학습자료와 시험정보는 PDF·TXT, 강의내용은 TXT·MP3·WAV·M4A·MP4·WebM을 받습니다. [저장소 어댑터](app/backend/services/examflow_storage.py) · [업로드 오류 재현 가이드](docs/UPLOAD_FIX_GUIDE.md)

## 실제 강의 PDF에서 발견한 문제

로컬 화면에는 ‘완료 1 · 오류 0’이 표시됐지만 **57쪽 전체에서 추출한 본문과 청크가 모두 0개**였습니다. 원본을 확인하니 페이지가 이미지로 구성돼 있었습니다. 같은 화면에서 TXT를 올렸을 때는 30개 블록에서 28개 청크가 만들어졌습니다.

이 사례를 바탕으로 웹앱 연동 시에는 파일 저장과 본문 추출 상태를 구분하고, 추출할 텍스트가 없는 PDF에는 OCR 필요 여부를 표시할 계획입니다. [원본 확인 과정과 TXT 비교 기록](docs/DEVLOG.md)

## SQL RAG 실험에서 배운 점

**문서 조각을 줄이면 필요한 근거도 잘 찾을 수 있을까?** 데이터베이스이해와활용 수업에서 동일한 SQL 논문과 15개 질문으로 두 버전을 각각 두 번 평가했습니다. 하이브리드 검색, 리랭커 사용, 상위 5개 검색 조건을 유지하고 v1의 500자 단위 분할(50자 중첩)을 v2에서 제목·SQL·표 경계를 고려하는 [분할 방식으로 변경했습니다](ChatGPT_RAG/Work_SQL_2차_11-20회/코드/v1_to_v2.diff).

| 측정 항목 | v1 · 11회 / 12회 | v2 · 15회 / 18회 |
| --- | ---: | ---: |
| 청크 수 | 164 | 133 |
| 문맥 재현율 | 89% / 89% | 70% / 72% |
| 자동 평가 답변 정확성 | 73% / 73% | 72% / 68% |
| 원문 대조 완전 정답 · 답이 있는 12문항 | 5 / 5 | 6 / 5 |

청크는 **31개(18.9%)** 줄었지만, 정답에 필요한 근거를 얼마나 찾았는지 나타내는 문맥 재현율도 **17~19%p** 낮아졌습니다. v2가 한 문항 더 맞힌 회차도 있었습니다. 이 실험에서는 두 차례 결과가 일정했던 v1을 기준으로 남겼습니다. 두 번의 반복만으로 다른 과목까지 우열을 판단하기는 어렵습니다.

위 수치는 수업용 SQL 질의응답 결과입니다. ExamFlow의 문제 생성 품질·응답 시간·비용은 아직 측정하지 않았습니다.

[전체 20회 CSV](ChatGPT_RAG/Work_SQL_2차_11-20회/기록/SQL_RAG_1_20회_전체평가표.csv) · [실험 조건과 채점표](ChatGPT_RAG/Work_SQL_2차_11-20회/기록/평가표.csv) · [별도 문서 15문항 대조](ChatGPT_RAG/Work_SQL_2차_11-20회/기록/보류_문항대조.csv) · [최종 보고서](ChatGPT_RAG/Work_SQL_2차_11-20회/최종보고서_11-20회.md)

## 업로드 정책 검증

Python 가상환경에서 저장소 루트를 기준으로 아래 명령을 실행합니다. DB나 Atoms 계정 없이 파일 형식과 페이지 한도를 확인할 수 있습니다.

```bash
cd app/backend
python -m pip install fastapi PyMuPDF tzdata
python - <<'PY'
from fastapi import HTTPException
from services.examflow_policy import enforce_pages, inspect_file

assert inspect_file("notes.txt", "transcript", b"lecture") == 0
enforce_pages(99, 1, "material")
enforce_pages(0, 100, "exam")

def expect_400(fn, *args):
    try:
        fn(*args)
    except HTTPException as exc:
        assert exc.status_code == 400
        return
    raise AssertionError(args)

expect_400(enforce_pages, 99, 2, "material")
expect_400(inspect_file, "empty.txt", "material", b"")
expect_400(inspect_file, "bad.pdf", "exam", b"broken")
print("6 checks passed")
PY
```

예상 출력은 `6 checks passed`입니다. 이 검사는 정책 함수만 다룹니다. 실제 계정 간 접근 차단, 동시 업로드, 배포 환경의 저장·다운로드는 별도 검증이 필요합니다.

<details>
<summary>웹앱 실행 환경과 의존성</summary>

- 프론트엔드 · React, TypeScript, Vite. [package.json](app/frontend/package.json)을 참고해 `app/frontend`에서 `npm install` 후 `npm run dev`를 실행합니다.
- 백엔드 · Python, FastAPI, PostgreSQL. [의존성](app/backend/requirements.txt)과 [서버 진입점](app/backend/main.py)을 확인합니다.
- 전체 실행에는 PostgreSQL 연결과 마이그레이션, Atoms Auth와 비공개 Storage 설정이 필요합니다. 저장소를 복제하는 것만으로 외부 연동이 구성되지는 않습니다.
- 환경변수 파일, 인증 토큰, 실제 사용자 자료와 로그는 커밋하지 않습니다.

</details>

## 다음 검증 목표

- [ ] 사용자·개발자·관리자 화면에서 다른 계정의 자료에 접근할 수 없는지 API까지 확인
- [ ] 강의자료에서 정답 근거 페이지를 미리 지정하고 같은 질문으로 검색 방식별 상위 5개 근거 포함률 비교
- [ ] 같은 파일과 문제 수를 기준으로 생성 시간, 문제당 비용, 원문으로 정답을 확인할 수 있는 문항 비율 기록
