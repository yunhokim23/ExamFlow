import json
from pathlib import Path
from uuid import uuid4
from fastapi import APIRouter, Depends, HTTPException
from fastapi.dependencies.utils import get_parameterless_sub_dependant
from pydantic import BaseModel, Field
from sqlalchemy import select, func, text
from sqlalchemy.ext.asyncio import AsyncSession
from core.database import get_db
from dependencies.auth import get_current_user
from schemas.auth import UserResponse
from services.examflow_storage import build_storage
from services.examflow_policy import month_start, inspect_file, enforce_pages, ALLOWED, MAX_SIZE
from models.examflow_projects import Examflow_projects as Project
from models.examflow_files import Examflow_files as File
from models.examflow_file_orders import Examflow_file_orders as FileOrder
import httpx
from core.telemetry import observe_external_http
from starlette.concurrency import run_in_threadpool

router = APIRouter(prefix='/api/v1/examflow', tags=['examflow'])

class ProjectInput(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    question_types: list[str] = Field(min_length=1)
    learner_level: str
    emphasis: str = Field(default='', max_length=10000)

class UploadInput(BaseModel):
    file_name: str = Field(min_length=1, max_length=180)
    category: str

class AttachInput(UploadInput):
    object_key: str

class OrderInput(BaseModel):
    category: str
    file_ids: list[int]

async def ordered_files(db, project_id, uid):
    files = (await db.execute(select(File).where(File.project_id == project_id, File.user_id == uid).order_by(File.id))).scalars().all()
    orders = (await db.execute(select(FileOrder).where(FileOrder.project_id == project_id, FileOrder.user_id == uid).order_by(FileOrder.id))).scalars().all()
    result = []
    for category in ALLOWED:
        group = [f for f in files if f.category == category]
        order = next((o for o in orders if o.category == category), None)
        ids = json.loads(order.file_ids) if order else []
        rank = {value: index for index, value in enumerate(ids)}
        result.extend(sorted(group, key=lambda f: (rank.get(f.id, len(ids)), f.id)))
    return result

async def write_order(db, project_id, uid, category, ids):
    row = (await db.execute(select(FileOrder).where(FileOrder.project_id == project_id, FileOrder.user_id == uid, FileOrder.category == category).order_by(FileOrder.id))).scalars().first()
    if row:
        row.file_ids = json.dumps(ids)
    else:
        db.add(FileOrder(user_id=uid, project_id=project_id, category=category, file_ids=json.dumps(ids)))

async def owned(db, project_id, uid, lock=False):
    query = select(Project).where(Project.id == project_id, Project.user_id == uid)
    if lock:
        query = query.with_for_update()
    project = (await db.execute(query)).scalar_one_or_none()
    if not project:
        raise HTTPException(404, '프로젝트를 찾을 수 없습니다.')
    return project

def project_data(p):
    return dict(id=p.id, title=p.title, question_types=json.loads(p.question_types), learner_level=p.learner_level, emphasis=p.emphasis, status=p.status, created_at=p.created_at)

def file_data(f):
    return dict(id=f.id, project_id=f.project_id, category=f.category, file_name=f.file_name, size=f.size, pdf_pages=f.pdf_pages)

@router.get('/projects')
async def list_projects(skip: int = 0, user: UserResponse = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    uid = str(user.id)
    count = (await db.execute(select(func.count()).select_from(Project).where(Project.user_id == uid, Project.created_at >= month_start()))).scalar_one()
    rows = (await db.execute(select(Project).where(Project.user_id == uid).order_by(Project.created_at.desc()).offset(max(0, skip)).limit(20))).scalars().all()
    return {'items': [project_data(p) for p in rows], 'monthly_used': count, 'monthly_limit': 2}

@router.post('/projects')
async def create_project(data: ProjectInput, user: UserResponse = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    uid = str(user.id)
    if not data.title.strip() or data.learner_level not in ['nonmajor', 'major'] or any(t not in ['ox', 'multiple', 'essay'] for t in data.question_types):
        raise HTTPException(400, '프로젝트 이름과 시험정보를 확인해 주세요.')
    await db.execute(text('SELECT pg_advisory_xact_lock(hashtext(:key))'), {'key': 'examflow:' + uid})
    count = (await db.execute(select(func.count()).select_from(Project).where(Project.user_id == uid, Project.created_at >= month_start()))).scalar_one()
    if count >= 2:
        raise HTTPException(403, '이번 달 무료 프로젝트 2개를 모두 사용했습니다. 다음 달에 다시 생성할 수 있습니다.')
    project = Project(user_id=uid, title=data.title.strip(), question_types=json.dumps(data.question_types), learner_level=data.learner_level, emphasis=data.emphasis, status='awaiting_ai')
    db.add(project)
    await db.commit()
    return project_data(project)

@router.get('/projects/{project_id}')
async def detail(project_id: int, user: UserResponse = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    p = await owned(db, project_id, str(user.id))
    files = await ordered_files(db, p.id, str(user.id))
    return {'project': project_data(p), 'files': [file_data(f) for f in files]}

@router.post('/projects/{project_id}/upload-url')
async def upload_url(project_id: int, data: UploadInput, user: UserResponse = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    await owned(db, project_id, str(user.id))
    if Path(data.file_name).suffix.lower() not in ALLOWED.get(data.category, set()):
        raise HTTPException(400, '지원하지 않는 파일 형식입니다.')
    key = f'{user.id}/{project_id}/{uuid4().hex}{Path(data.file_name).suffix.lower()}'
    await db.commit()
    result = await build_storage().upload_url(key)
    return {'object_key': key, 'upload_url': result}

@router.post('/projects/{project_id}/files')
async def attach_file(project_id: int, data: AttachInput, user: UserResponse = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    uid = str(user.id)
    await owned(db, project_id, uid)
    if not data.object_key.startswith(f'{uid}/{project_id}/') or '..' in data.object_key:
        raise HTTPException(403, '파일 접근 권한이 없습니다.')
    duplicate = (await db.execute(select(File).where(File.project_id == project_id, File.user_id == uid, File.object_key == data.object_key))).scalars().first()
    if duplicate:
        if duplicate.category != data.category or duplicate.file_name != data.file_name:
            raise HTTPException(400, '이미 저장된 파일의 정보가 일치하지 않습니다.')
        return file_data(duplicate)
    if Path(data.file_name).suffix.lower() != Path(data.object_key).suffix.lower():
        raise HTTPException(400, '파일 형식이 업로드 경로와 일치하지 않습니다.')
    await db.commit()
    storage = build_storage()
    size = await storage.size(data.object_key)
    if size > MAX_SIZE or size < 1:
        raise HTTPException(400, '파일은 0바이트 초과, 50MB 이하여야 합니다.')
    url = await storage.download_url(data.object_key)
    content = bytearray()
    async with httpx.AsyncClient(timeout=120) as client:
        async with client.stream('GET', url) as response:
            response.raise_for_status()
            async for chunk in response.aiter_bytes():
                content.extend(chunk)
                if len(content) > MAX_SIZE:
                    raise HTTPException(400, '파일은 50MB 이하여야 합니다.')
    pages = await run_in_threadpool(inspect_file, data.file_name, data.category, bytes(content))
    await owned(db, project_id, uid, lock=True)
    existing = (await db.execute(select(File).where(File.project_id == project_id, File.user_id == uid))).scalars().all()
    duplicate = next((f for f in existing if f.object_key == data.object_key), None)
    if duplicate:
        return file_data(duplicate)
    enforce_pages(sum(f.pdf_pages for f in existing if f.category == data.category), pages, data.category)
    record = File(user_id=uid, project_id=project_id, category=data.category, file_name=data.file_name, object_key=data.object_key, size=len(content), pdf_pages=pages)
    db.add(record)
    await db.flush()
    previous = await ordered_files(db, project_id, uid)
    await write_order(db, project_id, uid, data.category, [f.id for f in previous if f.category == data.category])
    await db.commit()
    return file_data(record)

@router.put('/projects/{project_id}/file-order')
async def reorder_files(project_id: int, data: OrderInput, user: UserResponse = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    uid = str(user.id)
    await owned(db, project_id, uid, lock=True)
    if data.category not in ALLOWED:
        raise HTTPException(400, '올바른 업로드 영역을 선택해 주세요.')
    files = await ordered_files(db, project_id, uid)
    expected = {f.id for f in files if f.category == data.category}
    if len(data.file_ids) != len(set(data.file_ids)) or set(data.file_ids) != expected:
        raise HTTPException(409, '파일 목록이 변경되었습니다. 다시 불러온 뒤 순서를 변경해 주세요.')
    await write_order(db, project_id, uid, data.category, data.file_ids)
    await db.commit()
    return {'file_ids': data.file_ids}

@router.delete('/projects/{project_id}/files/{file_id}')
async def remove_file(project_id: int, file_id: int, user: UserResponse = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    uid = str(user.id)
    await owned(db, project_id, uid, lock=True)
    files = await ordered_files(db, project_id, uid)
    record = next((f for f in files if f.id == file_id), None)
    if not record:
        raise HTTPException(404, '파일을 찾을 수 없습니다.')
    key, category = record.object_key, record.category
    await write_order(db, project_id, uid, category, [f.id for f in files if f.category == category and f.id != file_id])
    await db.delete(record)
    await db.commit()
    # 사용자가 삭제한 첨부만 제거하며, 다른 파일과 프로젝트는 유지한다.
    try:
        await build_storage().delete(key)
    except Exception:
        import logging
        logging.getLogger(__name__).warning('첨부 삭제 완료, 비공개 객체 정리 재시도 필요: %s', file_id)
    return {'deleted_id': file_id}


@router.get('/files/{file_id}/download')
async def download(file_id: int, user: UserResponse = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    f = (await db.execute(select(File).where(File.id == file_id, File.user_id == str(user.id)))).scalar_one_or_none()
    if not f:
        raise HTTPException(404, '파일을 찾을 수 없습니다.')
    await owned(db, f.project_id, str(user.id))
    key = f.object_key
    await db.commit()
    result = await build_storage().download_url(key)
    return {'download_url': result}

# 전용 검증 경로만 허용하여 범용 API를 통한 정책·소유권 우회를 차단한다.
from routers import examflow_projects, examflow_files, examflow_file_orders, storage as storage_router

async def dedicated_api_only():
    raise HTTPException(403, 'ExamFlow 전용 프로젝트·파일 API를 사용해 주세요.')

for protected_router in [examflow_projects.router, examflow_files.router, examflow_file_orders.router, storage_router.router]:
    for route in protected_router.routes:
        if hasattr(route, 'dependant'):
            route.dependencies.insert(0, Depends(dedicated_api_only))
            route.dependant.dependencies.insert(0, get_parameterless_sub_dependant(depends=Depends(dedicated_api_only), path=route.path_format))
