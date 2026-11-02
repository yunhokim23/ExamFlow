"""파일 저장소 어댑터.

라우터는 파일 ID·메타데이터(object_key)만 다루고, 실제 저장 위치는 이 계층이 담당한다.
EXAMFLOW_STORAGE_BACKEND=atoms 가 기본이며, S3/MinIO 구현을 추가할 때 라우터는 바뀌지 않는다.
"""
from typing import Protocol

from schemas.storage import FileUpDownRequest, ObjectRequest
from services.examflow_settings import storage_backend, storage_bucket
from services.storage import StorageService


class FileStorage(Protocol):
    async def upload_url(self, object_key: str) -> str: ...
    async def download_url(self, object_key: str) -> str: ...
    async def size(self, object_key: str) -> int: ...
    async def delete(self, object_key: str) -> None: ...


class AtomsObjectStorage:
    """Atoms Cloud ObjectStorage(비공개 버킷) 구현."""

    def __init__(self, bucket: str | None = None):
        self.bucket = bucket or storage_bucket()
        self.service = StorageService()

    def _request(self, object_key: str) -> FileUpDownRequest:
        return FileUpDownRequest(bucket_name=self.bucket, object_key=object_key)

    async def upload_url(self, object_key: str) -> str:
        result = await self.service.create_upload_url(self._request(object_key))
        return result.upload_url

    async def download_url(self, object_key: str) -> str:
        result = await self.service.create_download_url(self._request(object_key))
        return result.download_url

    async def size(self, object_key: str) -> int:
        info = await self.service.get_object_info(ObjectRequest(bucket_name=self.bucket, object_key=object_key))
        return int(info.size)

    async def delete(self, object_key: str) -> None:
        await self.service.delete_object(ObjectRequest(bucket_name=self.bucket, object_key=object_key))


def build_storage() -> FileStorage:
    backend = storage_backend()
    if backend != 'atoms':
        raise RuntimeError(f'지원하지 않는 파일 저장소 백엔드입니다: {backend}')
    return AtomsObjectStorage()
