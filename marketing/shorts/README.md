# ExamFlow Shorts Starter (별도 마케팅 도구)
개발 중인 ExamFlow 웹서비스와 분리해서 실행하는 **AI 숏폼 영상 제작 → 유튜브 비공개 업로드** 실험 도구입니다. 학생 자료·DB·Atoms 서버에 접근하지 않습니다.

## 실행
Windows PowerShell (Python 3.10+, FFmpeg 필요):

```powershell
winget install Gyan.FFmpeg
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r marketing/shorts/requirements.txt
.\.venv\Scripts\python.exe marketing/shorts/pipeline.py --script marketing/shorts/sample.json --silent
```

실제 한국어 음성은 `--silent`를 빼면 온라인 Edge TTS로 생성됩니다. AI 자동 대본은 이 폴더에 개인 `.env`를 만들고 `GEMINI_API_KEY=발급한_키`를 입력한 후:

```powershell
.\.venv\Scripts\python.exe marketing/shorts/pipeline.py --topic "AI로 시험 공부하는 방법"
```

YouTube 업로드는 Google Cloud에서 YouTube Data API v3 및 데스크톱 OAuth를 설정하고, `client_secret.json`을 **marketing/shorts/** 폴더에 넣고 아래처럼 실행합니다. 브라우저 동의를 받은 뒤 **비공개** 상태로 업로드되며, 공개 전 YouTube Studio에서 직접 확인해야 합니다.

```powershell
.\.venv\Scripts\python.exe marketing/shorts/pipeline.py --script marketing/shorts/sample.json --upload
```

- 원본 ExamFlow 서비스 코드와 독립된 시험용 파이프라인. 개발 중인 실서비스의 학습 데이터는 절대 가져오지 마세요.
- 프롬프트만으로 AI 동영상 장면 자체를 생성하는 고사양 모델이 아니라, 대본·TTS·세로 자막 카드 화면을 렌더링합니다.
- `.env`, `client_secret.json`, `token.json`, `output/`는 업로드하면 안 됩니다. 이 브랜치를 main에 병합할 때도 비밀정보를 추가하지 마세요.
- AI 스크립트의 정확성·저작권·오리지널 콘텐츠 여부를 반드시 검수하세요. 대량 반복 제작은 유튜브 수익화를 보장하지 않습니다.
- 실제 API 인증 및 업로드는 아직 검증하지 않았습니다. 단독 로컬 무음 렌더 경로만 검증했습니다.
