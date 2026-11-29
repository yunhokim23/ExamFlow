# ExamFlow

대학생과 자격증 수험생을 위한 AI 시험 대비 학습 서비스 (개발 진행 중).

## 현재 구현 단계

- React + TypeScript + Vite 프론트엔드
- Python FastAPI 백엔드, PostgreSQL 프로젝트/파일 메타데이터
- Atoms Auth 및 비공개 Storage 연동
- 학습자료(PDF/TXT), 강의내용(TXT/음성/영상), 시험정보(PDF/TXT) 업로드
- 학습자료 PDF 100페이지 및 시험정보 PDF 100페이지 개별 제한
- 다중 파일 저장·삭제·순서 변경·재시도

**AI 전체요약·핵심요약·예상문제, PDF OCR/STT/RAG는 아직 구현되지 않았습니다.**

## 문서

- [`ChatGPT_RAG/`](ChatGPT_RAG/README.md): 데이터베이스이해와활용 SQL RAG 1~20회 실험, 최종 코드 v1·v2, 평가표 및 결과 보고서
- [`docs/DEVLOG.md`](docs/DEVLOG.md): 날짜별 개발 기록, 장애 재현 및 검증 증거
- [`docs/UPLOAD_FIX_GUIDE.md`](docs/UPLOAD_FIX_GUIDE.md): 1.5단계 업로드 안정화 패치와 적용/재검증 방법

## 구조

- `app/frontend/src`: React UI 및 ExamFlow 클라이언트 API
- `app/backend/routers/examflow.py`: 프로젝트/업로드/파일 관리 전용 API
- `app/backend/services/examflow_policy.py`: 업로드 형식·PDF 페이지 제한
- `app/backend/services/examflow_storage.py`: Atoms 저장소 어댑터
- `app/backend/alembic`: 데이터베이스 마이그레이션

## 실행 관련 안내

원본은 Atoms 실행환경을 이용하도록 구성돼 있습니다. 별도 서버에서 실행하려면 실제 DB 연결, 인증 및 파일 스토리지 설정이 필요합니다. **이 저장소만 복제하면 Atoms 계정 없이 바로 실행된다고 보장할 수 없습니다.** 프론트/백엔드 의존성은 각각 `app/frontend/package.json`, `app/backend/requirements.txt`에 있습니다.

## 개인정보 및 보안

`.env`, API 키, 실제 로그, 인증 토큰, 다운로드한 사용자 파일을 커밋하지 않습니다. 실사용 API/Storage 권한을 별도로 검증해야 합니다.
