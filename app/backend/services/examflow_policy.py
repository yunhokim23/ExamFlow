from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
import fitz
from fastapi import HTTPException

MAX_SIZE = 50 * 1024 * 1024
ALLOWED = {
    'material': {'.pdf', '.txt'},
    'transcript': {'.txt', '.mp3', '.wav', '.m4a', '.mp4', '.webm'},
    'exam': {'.pdf', '.txt'},
}


def month_start(now=None):
    now = now or datetime.now(timezone.utc)
    local = now.astimezone(ZoneInfo('Asia/Seoul'))
    return local.replace(day=1, hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)


def inspect_file(name, category, content):
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED.get(category, set()):
        raise HTTPException(400, '지원하지 않는 파일 형식입니다.')
    if not content or len(content) > MAX_SIZE:
        raise HTTPException(400, '파일은 0바이트 초과, 50MB 이하여야 합니다.')
    pages = 0
    if ext == '.pdf':
        try:
            with fitz.open(stream=content, filetype='pdf') as document:
                if document.is_encrypted or document.page_count < 1:
                    raise ValueError('invalid')
                pages = document.page_count
        except Exception:
            raise HTTPException(400, '손상되었거나 암호화된 PDF는 업로드할 수 없습니다.')
    elif ext == '.txt':
        try:
            content.decode('utf-8-sig')
        except UnicodeDecodeError:
            raise HTTPException(400, 'TXT 파일을 UTF-8 인코딩으로 저장해 주세요.')
    return pages


PDF_LIMITS = {'material': 100, 'exam': 100}
CATEGORY_LABELS = {'material': '학습자료', 'exam': '시험정보', 'transcript': '강의내용'}


def enforce_pages(existing, added, category='material'):
    limit = PDF_LIMITS.get(category)
    if limit is not None and existing + added > limit:
        over = existing + added - limit
        raise HTTPException(400, f'{CATEGORY_LABELS[category]} PDF 한도인 {limit}페이지를 {over}페이지 초과했습니다. 저장 {existing}페이지 + 추가 {added}페이지, 잔여 {max(0, limit - existing)}페이지입니다. 일부 파일을 제외하거나 삭제한 뒤 다시 업로드해 주세요. 기존 파일은 유지됩니다.')
