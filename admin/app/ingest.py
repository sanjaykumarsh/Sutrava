"""Add documents: single files, many files with folder paths, .zip archives, and folder sources.

Shared by the console, the query API's /v1/documents endpoints and the worker's folder sync, so
every path stores files the same way:

* The document's external_id is its (sanitised) path inside the source, e.g. "minutes/2025/MOM_may.docx".
  Uploading the same path again creates a new version; identical content is skipped.
* The original goes to MinIO, a document_versions row records it, and a 'parse' job is queued.
"""
from __future__ import annotations

import hashlib
import io
import mimetypes
import posixpath
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from psycopg.types.json import Jsonb

from . import storage
from .config import settings

CLASSIFICATIONS = ["public", "internal", "confidential", "restricted"]
MAX_FILE_BYTES = settings.max_upload_mb * 1024 * 1024
MAX_ZIP_ENTRIES = 2000
MAX_ZIP_TOTAL_BYTES = 2 * 1024 * 1024 * 1024     # uncompressed
MAX_COMPRESSION_RATIO = 200                       # above this an entry looks like a zip bomb
MAX_PATH_DEPTH = 20

_SEGMENT = re.compile(r"[^A-Za-z0-9._ -]+")
_KEY = re.compile(r"(user|group|service):[\w.@-]{1,80}")


def acl_problem(conn, tenant_id: str, keys: list[str]) -> str | None:
    """Why these permission keys can't be saved, or None (change 0028). A key that differs only in upper/lower case
    from 'public' or from an existing principal is almost certainly a typo that would let nobody read the documents,
    so it is refused with the right spelling. Keys that match nobody yet are allowed (callers warn about them)."""
    keys = [k for k in keys if k]
    lowered = [k.lower() for k in keys]
    known = {r["key"].lower(): r["key"] for r in conn.execute(
        "SELECT key FROM rag.principals WHERE tenant_id = %s AND lower(key) = ANY(%s)", (tenant_id, lowered)).fetchall()}
    known["public"] = "public"
    for k in keys:
        right = known.get(k.lower())
        if right and right != k:
            return f"'{k}' isn't a permission key here. Did you mean '{right}'?"
    for k in keys:
        if k != "public" and not _KEY.fullmatch(k):
            return f"'{k}' isn't a permission key. Use public, group:<name>, user:<name> or service:<name>."
    return None


class IngestError(Exception):
    pass


@dataclass
class Result:
    path: str
    status: str                 # stored | unchanged | duplicate | skipped | failed
    message: str = ""
    document_id: str | None = None
    version: int | None = None

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class Options:
    acl: list[str] = field(default_factory=list)          # empty: keep existing / source default
    tags: list[str] = field(default_factory=list)
    classification: str | None = None                    # None: keep existing / 'internal'
    folder: str = ""                                      # prefix added to every path
    metadata: dict = field(default_factory=dict)


def is_ignored(path: str) -> str | None:
    """Reason to skip a file, or None. Hidden files, Office lock files, OS clutter."""
    parts = PurePosixPath(path).parts
    name = parts[-1] if parts else ""
    if any(p.startswith(".") for p in parts) or "__MACOSX" in parts:
        return "hidden or system file"
    if name.startswith("~$") or name.lower() in {"thumbs.db", "desktop.ini"} or name.endswith((".tmp", ".crdownload")):
        return "temporary or system file"
    return None


def safe_path(path: str) -> str:
    """'..\\minutes//2025/MOM may?.docx' -> 'minutes/2025/MOM may_.docx'. Never escapes the source."""
    parts = []
    for seg in path.replace("\\", "/").split("/"):
        seg = _SEGMENT.sub("_", seg.strip()).strip(" .")
        if seg and seg not in (".", ".."):
            parts.append(seg[:120])
    if not parts:
        raise IngestError("The file has no usable name.")
    if len(parts) > MAX_PATH_DEPTH:
        raise IngestError(f"The folder is nested more than {MAX_PATH_DEPTH} levels deep.")
    return "/".join(parts)


def iter_zip(data: bytes, prefix: str = ""):
    """Yield (path, bytes) for each file in a .zip, with limits against oversized or malicious archives."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise IngestError(f"Not a valid .zip file ({exc}).")
    entries = [i for i in archive.infolist() if not i.is_dir()]
    if len(entries) > MAX_ZIP_ENTRIES:
        raise IngestError(f"The .zip has {len(entries)} files; the limit is {MAX_ZIP_ENTRIES}.")
    total = sum(i.file_size for i in entries)
    if total > MAX_ZIP_TOTAL_BYTES:
        raise IngestError(f"The .zip expands to {total // 1024 // 1024} MB; the limit is "
                          f"{MAX_ZIP_TOTAL_BYTES // 1024 // 1024} MB.")
    for info in entries:
        name = info.filename
        if info.flag_bits & 0x1:
            yield name, None, "password-protected entry"
            continue
        if info.file_size > MAX_FILE_BYTES:
            yield name, None, f"larger than {settings.max_upload_mb} MB"
            continue
        if info.compress_size and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO:
            yield name, None, "suspicious compression ratio"
            continue
        yield posixpath.join(prefix, name) if prefix else name, archive.read(info), None


def find_upload_source(conn, kb_id) -> dict | None:
    return conn.execute("""SELECT id::text, default_acl, knowledge_base_id::text AS kb_id FROM rag.sources
                           WHERE knowledge_base_id = %s AND kind = 'upload' ORDER BY created_at LIMIT 1""",
                        (kb_id,)).fetchone()


def store_file(conn, tenant_id: str, kb_id: str, source: dict, path: str, data: bytes,
               content_type: str | None = None, opts: Options | None = None,
               known_hash: str | None = None) -> Result:
    """Store one file as a new document or a new version. Caller commits; queues a parse job."""
    opts = opts or Options()
    raw = posixpath.join(opts.folder, path) if opts.folder else path
    if (reason := is_ignored(raw.replace("\\", "/"))):   # check before sanitising: '~$x.docx' -> '~_x.docx'
        return Result(raw, "skipped", reason)
    path = safe_path(raw)
    if not data:
        return Result(path, "skipped", "empty file")
    if len(data) > MAX_FILE_BYTES:
        return Result(path, "skipped", f"larger than {settings.max_upload_mb} MB")
    if opts.classification and opts.classification not in CLASSIFICATIONS:
        raise IngestError(f"Unknown classification '{opts.classification}'.")

    sha = known_hash or hashlib.sha256(data).hexdigest()
    filename = PurePosixPath(path).name
    mime = (content_type if content_type and content_type != "application/octet-stream" else None) \
        or mimetypes.guess_type(filename)[0] or "application/octet-stream"
    folder = str(PurePosixPath(path).parent) if "/" in path else ""
    metadata = {**opts.metadata, "folder": folder} if folder else dict(opts.metadata)

    doc = conn.execute("SELECT id::text, content_hash, status FROM rag.documents "
                       "WHERE source_id = %s AND external_id = %s FOR UPDATE", (source["id"], path)).fetchone()
    if doc and doc["content_hash"] == sha and doc["status"] != "deleted":
        if metadata:
            conn.execute("UPDATE rag.documents SET metadata = metadata || %s WHERE id = %s",
                         (Jsonb(metadata), doc["id"]))
        return Result(path, "unchanged", "same content as the current version", doc["id"])
    if not doc or doc["status"] == "deleted":
        if (dup := _duplicate_of(conn, kb_id, sha, path, opts)):
            return dup
    if doc:
        doc_id = doc["id"]
        conn.execute("""UPDATE rag.documents
                        SET status = 'pending', deleted_at = NULL, mime_type = %(mime)s,
                            acl = CASE WHEN %(set_acl)s THEN %(acl)s ELSE acl END,
                            classification = coalesce(%(cls)s, classification),
                            tags = CASE WHEN %(set_tags)s THEN %(tags)s ELSE tags END,
                            metadata = metadata || %(meta)s
                        WHERE id = %(id)s""",
                     {"mime": mime, "set_acl": bool(opts.acl), "acl": opts.acl, "cls": opts.classification,
                      "set_tags": bool(opts.tags), "tags": opts.tags, "meta": Jsonb(metadata), "id": doc_id})
    else:
        doc_id = conn.execute("""
            INSERT INTO rag.documents (tenant_id, knowledge_base_id, source_id, external_id, title, mime_type,
                                       acl, tags, classification, metadata, status)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending') RETURNING id::text""",
                              (tenant_id, kb_id, source["id"], path, PurePosixPath(filename).stem, mime,
                               opts.acl or source["default_acl"] or ["public"], opts.tags,
                               opts.classification or "internal", Jsonb(metadata))).fetchone()["id"]
    version = conn.execute("SELECT coalesce(max(version_no), 0) + 1 AS v FROM rag.document_versions "
                           "WHERE document_id = %s", (doc_id,)).fetchone()["v"]
    key = storage.object_key(tenant_id, kb_id, doc_id, version, filename)
    storage.put(key, data, mime)
    version_id = conn.execute("""
        INSERT INTO rag.document_versions (tenant_id, document_id, version_no, content_hash, storage_uri, byte_size)
        VALUES (%s, %s, %s, %s, %s, %s) RETURNING id::text""",
                              (tenant_id, doc_id, version, sha, storage.uri_for(key), len(data))).fetchone()["id"]
    conn.execute("UPDATE rag.documents SET current_version_id = %s, content_hash = %s WHERE id = %s",
                 (version_id, sha, doc_id))
    conn.execute("""INSERT INTO rag.ingestion_jobs (tenant_id, document_id, job_type, priority, payload)
                    VALUES (%s, %s, 'parse', 5, %s)""",
                 (tenant_id, doc_id, Jsonb({"version_id": version_id, "storage_uri": storage.uri_for(key)})))
    return Result(path, "stored", f"version {version}, parse queued", doc_id, version)


def _duplicate_of(conn, kb_id: str, sha: str, path: str, opts: Options) -> Result | None:
    """Each file is stored once per knowledge base. The same bytes under another name or folder (an upload
    and a synced folder, say) are not added again; the extra path is recorded on the existing document.
    If the new copy asks for a stricter classification, the existing document gets it, and its vectors
    from cloud models are removed so the content stays local from now on."""
    dup = conn.execute("""SELECT id::text, external_id, classification, metadata FROM rag.documents
                          WHERE knowledge_base_id = %s AND content_hash = %s AND status <> 'deleted'
                          ORDER BY created_at LIMIT 1 FOR UPDATE""", (kb_id, sha)).fetchone()
    if not dup:
        return None
    also = sorted(set((dup["metadata"] or {}).get("also_at", [])) | {path})
    conn.execute("UPDATE rag.documents SET metadata = metadata || %s WHERE id = %s",
                 (Jsonb({"also_at": also}), dup["id"]))
    note = f"same content as {dup['external_id']}; not added again"
    rank = {c: i for i, c in enumerate(CLASSIFICATIONS)}
    if opts.classification and rank.get(opts.classification, 0) > rank.get(dup["classification"], 0):
        # counted before the update: becoming confidential/restricted makes the database trigger delete them
        # (and purge the document from the graph and dependent wiki pages); remove_cloud_vectors covers
        # stricter labels the trigger doesn't act on
        removed = count_cloud_vectors(conn, dup["id"])
        conn.execute("UPDATE rag.documents SET classification = %s WHERE id = %s", (opts.classification, dup["id"]))
        remove_cloud_vectors(conn, dup["id"])
        from . import cache
        cache.bump_config_version(kb_id)        # answers cached under the old label expire
        note += f"; classification raised to {opts.classification}" + (f", {removed} cloud vectors removed" if removed else "")
    return Result(path, "duplicate", note, dup["id"])


def _cloud_model_ids(conn) -> list:
    from . import embeddings
    return [m["id"] for m in conn.execute("SELECT * FROM rag.embedding_models").fetchall() if not embeddings.is_local(m)]


def count_cloud_vectors(conn, doc_id: str) -> int:
    cloud = _cloud_model_ids(conn)
    if not cloud:
        return 0
    return conn.execute("""SELECT count(*) AS n FROM rag.chunk_embeddings WHERE model_id = ANY(%s)
                           AND chunk_id IN (SELECT id FROM rag.chunks WHERE document_id = %s)""",
                        (cloud, doc_id)).fetchone()["n"]


def remove_cloud_vectors(conn, doc_id: str) -> int:
    from . import embeddings
    cloud = [m["id"] for m in conn.execute("SELECT * FROM rag.embedding_models").fetchall()
             if not embeddings.is_local(m)]
    if not cloud:
        return 0
    return conn.execute("""DELETE FROM rag.chunk_embeddings WHERE model_id = ANY(%s)
                           AND chunk_id IN (SELECT id FROM rag.chunks WHERE document_id = %s)""",
                        (cloud, doc_id)).rowcount


def expand(items: list[tuple[str, bytes, str | None]], unzip: bool = True):
    """Turn uploads into files: .zip archives become their entries (keeping the zip's folder layout).

    Yields (path, data, content_type, problem) where problem is None or (status, message).
    """
    for path, data, ctype in items:
        if unzip and path.lower().endswith(".zip"):
            folder = path[:-4]
            try:
                for entry, content, reason in iter_zip(data, prefix=folder):
                    yield entry, content, None, ("skipped", reason) if reason else None
            except IngestError as exc:
                yield path, None, None, ("failed", str(exc))
        else:
            yield path, data, ctype, None


def ingest_many(tx_factory, tenant_id: str, kb_id: str, source: dict,
                items: list[tuple[str, bytes, str | None]], opts: Options, unzip: bool = True) -> list[Result]:
    """Store each file in its own transaction, so one bad file doesn't undo the others."""
    results: list[Result] = []
    for path, data, ctype, problem in expand(items, unzip):
        if problem:
            results.append(Result(path, problem[0], problem[1]))
            continue
        try:
            with tx_factory() as conn:
                results.append(store_file(conn, tenant_id, kb_id, source, path, data, ctype, opts))
        except IngestError as exc:
            results.append(Result(path, "failed", str(exc)))
        except Exception as exc:   # keep going with the other files
            results.append(Result(path, "failed", f"{type(exc).__name__}: {exc}"[:300]))
    return results


def summary(results: list[Result]) -> dict:
    counts: dict = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    return counts
