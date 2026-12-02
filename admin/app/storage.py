"""MinIO / S3 object storage for original files and parser output.

Object key layout:  {tenant_id}/{knowledge_base_id}/{document_id}/v{version}/{filename}
"""
import io
import logging
import re
import time

from minio import Minio
from minio.error import S3Error

from .config import settings

log = logging.getLogger(__name__)
BUCKET = settings.minio_bucket
client = Minio(settings.minio_endpoint, access_key=settings.minio_access_key,
               secret_key=settings.minio_secret_key, secure=False)

TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml", ".xml", ".html",
                   ".htm", ".py", ".js", ".ts", ".java", ".go", ".rs", ".cs", ".sql", ".sh", ".log", ".rst"}


def ensure_bucket(retries: int = 30) -> bool:
    for attempt in range(retries):
        try:
            if not client.bucket_exists(BUCKET):
                client.make_bucket(BUCKET)
                log.info("created bucket %s", BUCKET)
            return True
        except Exception as exc:  # MinIO may still be starting
            log.warning("MinIO not ready (%s), attempt %s", exc, attempt + 1)
            time.sleep(1)
    return False


def safe_filename(name: str) -> str:
    name = name.replace("\\", "/").split("/")[-1]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "file"


def object_key(tenant_id, kb_id, doc_id, version: int, filename: str) -> str:
    return f"{tenant_id}/{kb_id}/{doc_id}/v{version}/{safe_filename(filename)}"


def uri_for(key: str) -> str:
    return f"s3://{BUCKET}/{key}"


def key_from_uri(uri: str) -> str:
    prefix = f"s3://{BUCKET}/"
    if not uri.startswith(prefix):
        raise ValueError(f"Not an object in bucket {BUCKET}: {uri}")
    return uri[len(prefix):]


def put(key: str, data: bytes, content_type: str) -> None:
    client.put_object(BUCKET, key, io.BytesIO(data), len(data), content_type=content_type)


def get(key: str, max_bytes: int | None = None) -> bytes:
    resp = client.get_object(BUCKET, key, length=max_bytes) if max_bytes else client.get_object(BUCKET, key)
    try:
        return resp.read()
    finally:
        resp.close()
        resp.release_conn()


def remove(key: str) -> None:
    client.remove_object(BUCKET, key)


def exists(key: str) -> bool:
    try:
        client.stat_object(BUCKET, key)
        return True
    except S3Error:
        return False


def usage(prefix: str, cap: int = 10000) -> dict:
    count = size = 0
    for obj in client.list_objects(BUCKET, prefix=prefix, recursive=True):
        count += 1
        size += obj.size or 0
        if count >= cap:
            break
    return {"objects": count, "bytes": size, "capped": count >= cap}


def is_text(filename: str, mime: str | None) -> bool:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return (mime or "").startswith("text/") or ext in TEXT_EXTENSIONS


def health() -> bool:
    try:
        return client.bucket_exists(BUCKET)
    except Exception:
        return False
