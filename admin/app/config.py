import os
from dataclasses import dataclass


def _env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if value is None:
        raise RuntimeError(f"Environment variable {name} is required")
    return value


@dataclass(frozen=True)
class Settings:
    database_url: str = _env("DATABASE_URL")
    redis_url: str = _env("REDIS_URL")
    minio_endpoint: str = _env("MINIO_ENDPOINT")
    minio_access_key: str = _env("MINIO_ACCESS_KEY")
    minio_secret_key: str = _env("MINIO_SECRET_KEY")
    minio_bucket: str = _env("MINIO_BUCKET", "rag-documents")
    default_tenant_id: str = _env("DEFAULT_TENANT_ID", "00000000-0000-0000-0000-000000000001")
    admin_user: str = _env("ADMIN_USER", "admin")
    # required by the console (checked at its startup); the worker doesn't need them
    admin_password: str = _env("ADMIN_PASSWORD", "")
    session_secret: str = _env("ADMIN_SESSION_SECRET", "")
    max_upload_mb: int = int(_env("MAX_UPLOAD_MB", "100"))


settings = Settings()
