"""ExamFlow 실행 환경 설정.

값은 환경변수에서 읽으며 코드에 하드코딩하지 않는다.
Atoms Cloud 기본값을 유지하므로 기존 동작은 그대로이고,
사설 서버·S3·MinIO·자체 모델로 옮길 때 배포 설정만 바꾸면 된다.
"""
import os


def _env(name: str, default: str = '') -> str:
    return (os.environ.get(name) or default).strip()


def storage_backend() -> str:
    return _env('EXAMFLOW_STORAGE_BACKEND', 'atoms').lower()


def storage_bucket() -> str:
    return _env('EXAMFLOW_BUCKET', 'examflow-private')


def ai_model(role: str) -> str:
    """AI 역할별 모델 식별자. 이번 단계에서는 실제 호출에 사용하지 않는다."""
    return _env(f'EXAMFLOW_AI_MODEL_{role.upper()}')


AI_ROLES = ('embedding', 'rerank', 'summary', 'question')
