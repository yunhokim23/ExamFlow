"""ExamFlow 1.5단계 서버 통합 검증.

실제 Atoms Postgres와 실제 비공개 버킷(examflow-private)을 사용한다.
인증은 UserResponse 주입 방식이며, 실제 OIDC 로그인과 브라우저 UI는 이 스크립트가 검증하지 않는다.
생성한 프로젝트·파일·순서 행과 업로드 객체는 마지막에 정리한다.
"""
import asyncio
from datetime import datetime, timezone
from uuid import uuid4
from zoneinfo import ZoneInfo

import fitz
import httpx
from fastapi import FastAPI, HTTPException
from sqlalchemy import delete

from core.database import db_manager
from schemas.auth import UserResponse
from routers.examflow import (
    router,
    create_project,
    ProjectInput,
    detail,
    list_projects,
    upload_url,
    UploadInput,
    attach_file,
    AttachInput,
    reorder_files,
    OrderInput,
    remove_file,
    download,
)
from routers import examflow_projects, examflow_files, examflow_file_orders, storage as storage_router
from services.examflow_policy import month_start, inspect_file, enforce_pages
from services.examflow_storage import build_storage
from models.examflow_projects import Examflow_projects as Project
from models.examflow_files import Examflow_files as File
from models.examflow_file_orders import Examflow_file_orders as FileOrder

PASSED, FAILED = [], []
USERS, KEYS = [], []


def new_user(label):
    user = UserResponse(id=f'examflow-{label}-{uuid4().hex[:10]}', email=f'{label}@example.invalid')
    USERS.append(user)
    return user


async def new_project(user, title='1.5단계 검증 프로젝트'):
    async with db_manager.session() as db:
        return await create_project(
            ProjectInput(title=title, question_types=['ox', 'multiple'], learner_level='nonmajor', emphasis='1.5단계 검증'),
            user,
            db,
        )


def pdf_bytes(pages):
    with fitz.open() as doc:
        for _ in range(pages):
            doc.new_page()
        return doc.tobytes()


async def upload(user, project_id, category, name, content):
    async with db_manager.session() as db:
        ticket = await upload_url(project_id, UploadInput(file_name=name, category=category), user, db)
    KEYS.append(ticket['object_key'])
    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.put(ticket['upload_url'], content=content)
        response.raise_for_status()
    return ticket['object_key']


async def attach(user, project_id, category, name, key):
    async with db_manager.session() as db:
        return await attach_file(project_id, AttachInput(file_name=name, category=category, object_key=key), user, db)


async def add_pdf(user, project_id, category, pages):
    name = f'{category}-{pages}p-{uuid4().hex[:6]}.pdf'
    key = await upload(user, project_id, category, name, pdf_bytes(pages))
    return await attach(user, project_id, category, name, key)


async def add_txt(user, project_id, category, text='검증용 학습자료 텍스트'):
    name = f'{category}-{uuid4().hex[:6]}.txt'
    key = await upload(user, project_id, category, name, text.encode('utf-8-sig'))
    return await attach(user, project_id, category, name, key)


async def files_of(user, project_id):
    async with db_manager.session() as db:
        return await detail(project_id, user, db)


def pages_of(result, category):
    return sum(item['pdf_pages'] for item in result['files'] if item['category'] == category)


async def expect(coro, status, needle=''):
    try:
        await coro
    except HTTPException as exc:
        assert exc.status_code == status, f'기대 {status}, 실제 {exc.status_code}: {exc.detail}'
        if needle:
            assert needle in str(exc.detail), exc.detail
        return str(exc.detail)
    raise AssertionError(f'{status} 응답이 필요합니다: {needle or coro}')


async def run_case(name, fn):
    try:
        await fn()
    except Exception as exc:  # 검증 실패도 기록하고 다음 항목을 계속 확인한다.
        FAILED.append((name, repr(exc)))
        print('FAIL:', name, '->', repr(exc))
    else:
        PASSED.append(name)
        print('PASS:', name)


# ---------------------------------------------------------------- 단위 정책 검증

async def case_month_boundary():
    start = month_start(datetime(2026, 10, 31, 16, tzinfo=timezone.utc))
    kst = start.astimezone(ZoneInfo('Asia/Seoul'))
    assert (kst.year, kst.month, kst.day, kst.hour) == (2026, 11, 1, 0), kst
    mid = month_start(datetime(2026, 10, 5, 3, tzinfo=timezone.utc)).astimezone(ZoneInfo('Asia/Seoul'))
    assert (mid.month, mid.day, mid.hour) == (10, 1, 0), mid


async def case_page_policy_unit():
    enforce_pages(0, 100, 'material')
    enforce_pages(100, 0, 'material')
    enforce_pages(0, 100, 'exam')
    enforce_pages(100, 0, 'exam')
    enforce_pages(0, 5000, 'transcript')  # 강의내용은 페이지 제한 없음
    detail_msg = expect_coro(lambda: enforce_pages(100, 1, 'material'), '학습자료')
    assert '한도인 100페이지를 1페이지 초과' in detail_msg and '저장 100페이지' in detail_msg
    assert '기존 파일은 유지됩니다' in detail_msg
    exam_msg = expect_coro(lambda: enforce_pages(100, 1, 'exam'), '시험정보')
    assert '한도인 100페이지를 1페이지 초과' in exam_msg
    # 영역별 독립: 학습자료 100 + 시험정보 100은 서로 영향을 주지 않는다.
    enforce_pages(100, 0, 'exam')


def expect_coro(fn, label):
    try:
        fn()
    except HTTPException as exc:
        assert exc.status_code == 400, exc.status_code
        assert label in str(exc.detail), exc.detail
        return str(exc.detail)
    raise AssertionError(f'{label} 한도 초과가 거절되지 않았습니다')


async def case_inspect_unit():
    assert inspect_file('ok.pdf', 'material', pdf_bytes(3)) == 3
    assert inspect_file('ok.txt', 'material', b'\xef\xbb\xbfhello') == 0
    for name, category, content in [
        ('bad.pdf', 'material', b'not a pdf'),
        ('bad.exe', 'material', b'x'),
        ('empty.txt', 'material', b''),
        ('bad.txt', 'material', b'\xff\xfe'),
        ('audio.pdf', 'transcript', pdf_bytes(1)),
        ('movie.pdf', 'exam', b'x'),
    ]:
        try:
            inspect_file(name, category, content)
        except HTTPException as exc:
            assert exc.status_code == 400, (name, exc.status_code)
        else:
            raise AssertionError(f'{name} 검사가 통과되었습니다')


# ---------------------------------------------------------------- 통합 검증

async def case_pdf_cumulative():
    user = new_user('pdf')
    project = await new_project(user)
    for pages in (1, 2, 3):
        record = await add_pdf(user, project['id'], 'material', pages)
        assert record['pdf_pages'] == pages
    result = await files_of(user, project['id'])
    assert len(result['files']) == 3, result['files']
    assert pages_of(result, 'material') == 6


async def case_txt_cumulative():
    user = new_user('txt')
    project = await new_project(user)
    for text in ('첫 번째 자료', '두 번째 자료', '세 번째 자료'):
        await add_txt(user, project['id'], 'material', text)
    result = await files_of(user, project['id'])
    assert len(result['files']) == 3
    assert pages_of(result, 'material') == 0


async def case_keep_existing_on_add():
    user = new_user('keep')
    project = await new_project(user)
    first = await add_pdf(user, project['id'], 'material', 4)
    await add_txt(user, project['id'], 'material')
    await add_pdf(user, project['id'], 'material', 6)
    result = await files_of(user, project['id'])
    assert len(result['files']) == 3
    assert any(item['id'] == first['id'] and item['pdf_pages'] == 4 for item in result['files'])


async def case_delete_single_file():
    user = new_user('delete')
    project = await new_project(user)
    records = [await add_pdf(user, project['id'], 'material', pages) for pages in (2, 3, 4)]
    target = records[1]
    async with db_manager.session() as db:
        response = await remove_file(project['id'], target['id'], user, db)
    assert response['deleted_id'] == target['id']
    result = await files_of(user, project['id'])
    assert [item['id'] for item in result['files']] == [records[0]['id'], records[2]['id']]
    async with db_manager.session() as db:
        await expect(download(target['id'], user, db), 404)


async def case_remaining_after_delete():
    user = new_user('remain')
    project = await new_project(user)
    await add_pdf(user, project['id'], 'material', 70)
    removable = await add_pdf(user, project['id'], 'material', 20)
    async with db_manager.session() as db:
        await remove_file(project['id'], removable['id'], user, db)
    assert pages_of(await files_of(user, project['id']), 'material') == 70
    await add_pdf(user, project['id'], 'material', 30)  # 70 + 30 = 100 허용
    assert pages_of(await files_of(user, project['id']), 'material') == 100
    name = f'material-1p-{uuid4().hex[:6]}.pdf'
    key = await upload(user, project['id'], 'material', name, pdf_bytes(1))
    async with db_manager.session() as db:
        message = await expect(attach_file(project['id'], AttachInput(file_name=name, category='material', object_key=key), user, db), 400, '잔여 0페이지')
    assert '기존 파일은 유지됩니다' in message
    assert pages_of(await files_of(user, project['id']), 'material') == 100


async def case_persist_new_session():
    user = new_user('persist')
    project = await new_project(user, '새로고침 유지 검증')
    await add_pdf(user, project['id'], 'material', 5)
    await add_txt(user, project['id'], 'material')
    first = await files_of(user, project['id'])
    second = await files_of(user, project['id'])  # 새 세션 = 새로고침과 동일한 서버 조회
    assert [item['id'] for item in first['files']] == [item['id'] for item in second['files']]
    async with db_manager.session() as db:
        listing = await list_projects(0, user, db)
    assert listing['monthly_used'] == 1 and listing['monthly_limit'] == 2
    assert any(item['id'] == project['id'] for item in listing['items'])


async def case_material_100_allowed():
    user = new_user('m100')
    project = await new_project(user)
    record = await add_pdf(user, project['id'], 'material', 100)
    assert record['pdf_pages'] == 100
    assert pages_of(await files_of(user, project['id']), 'material') == 100


async def case_material_101_rejected():
    user = new_user('m101')
    project = await new_project(user)
    await add_pdf(user, project['id'], 'material', 100)
    name = f'material-1p-{uuid4().hex[:6]}.pdf'
    key = await upload(user, project['id'], 'material', name, pdf_bytes(1))
    async with db_manager.session() as db:
        message = await expect(attach_file(project['id'], AttachInput(file_name=name, category='material', object_key=key), user, db), 400, '한도인 100페이지를 1페이지 초과')
    assert '학습자료' in message
    result = await files_of(user, project['id'])
    assert len(result['files']) == 1 and pages_of(result, 'material') == 100


async def case_exam_100_allowed():
    user = new_user('e100')
    project = await new_project(user)
    assert (await add_pdf(user, project['id'], 'exam', 100))['pdf_pages'] == 100
    assert pages_of(await files_of(user, project['id']), 'exam') == 100


async def case_exam_101_rejected():
    user = new_user('e101')
    project = await new_project(user)
    await add_pdf(user, project['id'], 'exam', 100)
    name = f'exam-1p-{uuid4().hex[:6]}.pdf'
    key = await upload(user, project['id'], 'exam', name, pdf_bytes(1))
    async with db_manager.session() as db:
        message = await expect(attach_file(project['id'], AttachInput(file_name=name, category='exam', object_key=key), user, db), 400, '시험정보')
    assert '한도인 100페이지' in message
    assert pages_of(await files_of(user, project['id']), 'exam') == 100


async def case_material_and_exam_independent():
    user = new_user('both')
    project = await new_project(user)
    await add_pdf(user, project['id'], 'material', 100)
    await add_pdf(user, project['id'], 'exam', 100)
    result = await files_of(user, project['id'])
    assert pages_of(result, 'material') == 100 and pages_of(result, 'exam') == 100
    assert len(result['files']) == 2


async def case_failure_keeps_existing():
    user = new_user('failkeep')
    project = await new_project(user)
    await add_pdf(user, project['id'], 'material', 5)
    name = f'corrupt-{uuid4().hex[:6]}.pdf'
    key = await upload(user, project['id'], 'material', name, b'broken pdf payload')
    async with db_manager.session() as db:
        await expect(attach_file(project['id'], AttachInput(file_name=name, category='material', object_key=key), user, db), 400, '손상되었거나 암호화된 PDF')
    result = await files_of(user, project['id'])
    assert len(result['files']) == 1 and result['files'][0]['pdf_pages'] == 5
    async with db_manager.session() as db:
        assert (await detail(project['id'], user, db))['project']['title'] == '1.5단계 검증 프로젝트'


async def case_retry_same_object_key():
    user = new_user('retry')
    project = await new_project(user)
    blocking = await add_pdf(user, project['id'], 'material', 100)
    name = f'material-10p-{uuid4().hex[:6]}.pdf'
    key = await upload(user, project['id'], 'material', name, pdf_bytes(10))
    async with db_manager.session() as db:
        await expect(attach_file(project['id'], AttachInput(file_name=name, category='material', object_key=key), user, db), 400, '한도인 100페이지')
    async with db_manager.session() as db:
        await remove_file(project['id'], blocking['id'], user, db)
    async with db_manager.session() as db:
        retried = await attach_file(project['id'], AttachInput(file_name=name, category='material', object_key=key), user, db)
    assert retried['pdf_pages'] == 10
    async with db_manager.session() as db:
        again = await attach_file(project['id'], AttachInput(file_name=name, category='material', object_key=key), user, db)
    assert again['id'] == retried['id']
    result = await files_of(user, project['id'])
    assert len(result['files']) == 1 and pages_of(result, 'material') == 10


async def case_reorder_and_conflict():
    user = new_user('order')
    project = await new_project(user)
    records = [await add_pdf(user, project['id'], 'material', pages) for pages in (1, 2, 3)]
    ids = [item['id'] for item in records]
    reversed_ids = list(reversed(ids))
    async with db_manager.session() as db:
        assert (await reorder_files(project['id'], OrderInput(category='material', file_ids=reversed_ids), user, db))['file_ids'] == reversed_ids
    assert [item['id'] for item in (await files_of(user, project['id']))['files']] == reversed_ids
    async with db_manager.session() as db:
        await expect(reorder_files(project['id'], OrderInput(category='material', file_ids=ids[:2]), user, db), 409)
    async with db_manager.session() as db:
        await expect(reorder_files(project['id'], OrderInput(category='material', file_ids=[ids[0], ids[0], ids[1]]), user, db), 409)


async def case_concurrent_upload_limit():
    user = new_user('concurrent')
    project = await new_project(user)
    keys = []
    for _ in range(2):
        name = f'material-60p-{uuid4().hex[:6]}.pdf'
        keys.append((name, await upload(user, project['id'], 'material', name, pdf_bytes(60))))

    async def send(name, key):
        async with db_manager.session() as db:
            return await attach_file(project['id'], AttachInput(file_name=name, category='material', object_key=key), user, db)

    results = await asyncio.gather(*[send(name, key) for name, key in keys], return_exceptions=True)
    successes = [item for item in results if isinstance(item, dict)]
    failures = [item for item in results if isinstance(item, HTTPException)]
    assert len(successes) == 1, results
    assert len(failures) == 1 and failures[0].status_code == 400, results
    assert pages_of(await files_of(user, project['id']), 'material') == 60


async def case_other_user_blocked():
    owner = new_user('owner')
    stranger = new_user('stranger')
    project = await new_project(owner)
    record = await add_pdf(owner, project['id'], 'material', 2)
    async with db_manager.session() as db:
        await expect(detail(project['id'], stranger, db), 404)
    async with db_manager.session() as db:
        await expect(download(record['id'], stranger, db), 404)
    name = f'material-2p-{uuid4().hex[:6]}.pdf'
    key = await upload(owner, project['id'], 'material', name, pdf_bytes(2))
    async with db_manager.session() as db:
        record_row = await attach_file(project['id'], AttachInput(file_name=name, category='material', object_key=key), owner, db)
    assert record_row['id']
    async with db_manager.session() as db:
        await expect(remove_file(project['id'], record['id'], stranger, db), 404)


async def case_project_creation_and_monthly_limit():
    user = new_user('monthly')
    first = await new_project(user, '월 한도 검증 1')
    async with db_manager.session() as db:
        listing = await list_projects(0, user, db)
    assert listing['monthly_used'] == 1
    assert listing['items'][0]['id'] == first['id']
    await new_project(user, '월 한도 검증 2')
    async with db_manager.session() as db:
        await expect(create_project(ProjectInput(title='세 번째', question_types=['ox'], learner_level='major'), user, db), 403, '무료 프로젝트 2개')


async def case_generic_api_blocked():
    user = USERS[0] if USERS else new_user('generic')
    app = FastAPI()
    for item in [router, examflow_projects.router, examflow_files.router, examflow_file_orders.router, storage_router.router]:
        app.include_router(item)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        response = await client.get('/api/v1/examflow/projects')
        assert response.status_code in (401, 403), response.status_code
    from dependencies.auth import get_current_user

    app.dependency_overrides[get_current_user] = lambda: user
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        for path, method in [
            ('/api/v1/storage/download-url', 'POST'),
            ('/api/v1/entities/examflow_projects', 'POST'),
            ('/api/v1/entities/examflow_projects/all', 'GET'),
            ('/api/v1/entities/examflow_files/all', 'GET'),
            ('/api/v1/entities/examflow_file_orders/all', 'GET'),
        ]:
            response = await client.request(method, path, json={})
            assert response.status_code == 403, (path, response.status_code, response.text)


CASES = [
    ('월 경계(Asia/Seoul)', case_month_boundary),
    ('PDF 한도 정책 100/101·영역 독립', case_page_policy_unit),
    ('파일 검사(손상 PDF·형식·빈 파일·인코딩)', case_inspect_unit),
    ('① PDF 2~3개 누적 업로드', case_pdf_cumulative),
    ('② TXT 여러 개 누적 업로드', case_txt_cumulative),
    ('③ 기존 파일 유지하며 새 파일 추가', case_keep_existing_on_add),
    ('④ 개별 파일 삭제', case_delete_single_file),
    ('⑤ 새 세션(새로고침) 후 파일 유지', case_persist_new_session),
    ('⑥ 학습자료 100페이지 허용', case_material_100_allowed),
    ('⑦ 학습자료 101페이지 거절·기존 유지', case_material_101_rejected),
    ('⑧ 시험정보 100페이지 허용', case_exam_100_allowed),
    ('⑨ 시험정보 101페이지 거절', case_exam_101_rejected),
    ('⑩ 학습자료 100 + 시험정보 100 동시 저장', case_material_and_exam_independent),
    ('⑪ 업로드 실패 시 기존 파일·프로젝트 유지', case_failure_keeps_existing),
    ('⑫ 삭제 후 잔여 페이지 갱신', case_remaining_after_delete),
    ('⑬ 다른 사용자 파일·프로젝트 접근 차단', case_other_user_blocked),
    ('⑭ 프로젝트 생성·목록·월 2개 한도 유지', case_project_creation_and_monthly_limit),
    ('순서 변경 저장·잘못된 목록 409', case_reorder_and_conflict),
    ('실패 후 동일 object_key 재시도 성공', case_retry_same_object_key),
    ('동시 업로드로 100페이지 초과 방지', case_concurrent_upload_limit),
    ('범용 CRUD·저장소 우회 차단', case_generic_api_blocked),
]


async def cleanup():
    storage = build_storage()
    for key in KEYS:
        try:
            await storage.delete(key)
        except Exception:
            pass
    uids = [str(user.id) for user in USERS]
    async with db_manager.session() as db:
        await db.execute(delete(FileOrder).where(FileOrder.user_id.in_(uids)))
        await db.execute(delete(File).where(File.user_id.in_(uids)))
        await db.execute(delete(Project).where(Project.user_id.in_(uids)))
        await db.commit()


async def main():
    try:
        for name, fn in CASES:
            await run_case(name, fn)
    finally:
        try:
            await cleanup()
        finally:
            await db_manager.close_db()
    print()
    print(f'통과 {len(PASSED)}개 / 실패 {len(FAILED)}개')
    for name, error in FAILED:
        print('  실패:', name, '->', error)
    print('참고: 실제 OIDC 로그인과 브라우저 UI 조작은 이 스크립트가 검증하지 않았습니다. 테스트가 만든 DB 행과 저장소 객체는 정리했습니다.')


if __name__ == '__main__':
    asyncio.run(main())
