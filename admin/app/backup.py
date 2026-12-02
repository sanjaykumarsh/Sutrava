"""Backups of the database and the original files, plus restore.

    python -m app.backup              run the scheduler (the 'backup' service)
    python -m app.backup now          make one backup immediately
    python -m app.backup list         list backups
    python -m app.backup verify NAME  restore NAME into a scratch database + bucket and compare (nothing live changes)
    python -m app.backup restore NAME --yes    replace the live database and re-upload files (disaster recovery)

Layout of BACKUP_ROOT (a folder on the host, BACKUP_DIR in .env):
    2026-11-09_0200/rag.dump         pg_dump custom format (compressed), the whole 'rag' database
    2026-11-09_0200/files.json       every MinIO object key, size and hash at backup time
    2026-11-09_0200/backup.json      status, sizes, counts, duration, check results
    files/<object key>               original files, copied incrementally (shared by all backups)
    latest.json                      a copy of the newest backup.json (the console shows it)

Not backed up on purpose: Redis (cache only) and Ollama models (downloaded again). Keep a copy of .env
somewhere safe as well: it holds the passwords a restored system needs.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

from . import cache, storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag.backup")

ROOT = Path(os.environ.get("BACKUP_ROOT", "/backups"))
DB_URL = os.environ.get("BACKUP_DATABASE_URL", "")          # superuser: dumps and restores everything
KEEP = int(os.environ.get("BACKUP_KEEP", "14"))
AT = os.environ.get("BACKUP_TIME", "02:00")                 # local time (TZ), daily
REQUEST_KEY = "rag:backup:requested"


def _pg_env() -> tuple[dict, dict]:
    u = urlparse(DB_URL)
    if not u.hostname:
        raise RuntimeError("BACKUP_DATABASE_URL is not set")
    env = {**os.environ, "PGHOST": u.hostname, "PGPORT": str(u.port or 5432), "PGUSER": u.username or "",
           "PGPASSWORD": u.password or ""}
    return env, {"database": (u.path or "/rag").lstrip("/")}


def _run(cmd: list[str], env: dict, timeout: int = 3600) -> str:
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {proc.stderr.strip()[:1000]}")
    return proc.stdout


def _sql(env: dict, database: str, query: str) -> str:
    return _run(["psql", "-X", "-q", "-At", "-v", "ON_ERROR_STOP=1", "-d", database, "-c", query], env).strip()


COUNT_TABLES = ["tenants", "knowledge_bases", "sources", "documents", "document_versions", "chunks",
                "chunk_embeddings", "conversations", "messages", "api_keys", "prompt_templates", "audit_log",
                "users", "entities", "relations", "wiki_pages", "wiki_page_sources",
                "eval_datasets", "eval_cases", "eval_runs", "eval_results", "schema_migrations"]


def table_counts(env: dict, database: str) -> dict:
    query = " UNION ALL ".join(f"SELECT '{t}', count(*) FROM rag.{t}" for t in COUNT_TABLES)
    out = _sql(env, database, query)
    return {line.split("|")[0]: int(line.split("|")[1]) for line in out.splitlines() if "|" in line}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- backup

def run_backup(reason: str = "scheduled") -> dict:
    started = time.monotonic()
    name = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    folder = ROOT / name
    folder.mkdir(parents=True, exist_ok=False)
    status = {"name": name, "reason": reason, "started_at": datetime.now().isoformat(timespec="seconds"),
              "ok": False}
    try:
        env, info = _pg_env()
        # 1. database: a consistent snapshot (pg_dump runs in one transaction)
        dump = folder / "rag.dump"
        _run(["pg_dump", "-Fc", "-Z", "6", "-d", info["database"], "-f", str(dump)], env)
        listing = _run(["pg_restore", "--list", str(dump)], env)        # proves the file is readable
        status["database"] = {"bytes": dump.stat().st_size, "objects": listing.count("\n"),
                              "counts": table_counts(env, info["database"])}

        # 2. original files: copy objects not already in the shared files/ folder
        files_root = ROOT / "files"
        manifest, copied, copied_bytes, total_bytes = [], 0, 0, 0
        for obj in storage.client.list_objects(storage.BUCKET, recursive=True):
            target = files_root / obj.object_name
            total_bytes += obj.size or 0
            if not (target.exists() and target.stat().st_size == obj.size):
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(target.suffix + ".part")
                tmp.write_bytes(storage.get(obj.object_name))
                tmp.replace(target)
                copied += 1
                copied_bytes += obj.size or 0
            manifest.append({"key": obj.object_name, "bytes": obj.size, "sha256": _sha256(target)})
        (folder / "files.json").write_text(json.dumps(manifest, indent=1))
        status["files"] = {"objects": len(manifest), "bytes": total_bytes, "copied_now": copied,
                           "copied_bytes": copied_bytes}
        status["ok"] = True
    except Exception as exc:
        log.exception("backup failed")
        status["error"] = str(exc)[:2000]
    status["seconds"] = round(time.monotonic() - started, 1)
    status["finished_at"] = datetime.now().isoformat(timespec="seconds")
    (folder / "backup.json").write_text(json.dumps(status, indent=2))
    (ROOT / "latest.json").write_text(json.dumps(status, indent=2))
    if status["ok"]:
        prune()
    log.info("backup %s %s in %ss", name, "OK" if status["ok"] else "FAILED", status["seconds"])
    return status


def backups() -> list[dict]:
    out = []
    for p in sorted(ROOT.glob("*/backup.json"), reverse=True):
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return out


def prune(keep: int = KEEP) -> list[str]:
    """Keep the newest `keep` successful backups (failed ones older than those go too).
    Files no longer listed by any remaining backup are removed from files/."""
    good = [b["name"] for b in backups() if b.get("ok")]          # newest first
    if len(good) <= keep:
        return []
    oldest_kept = good[keep - 1]
    keep_names = set(good[:keep])
    removed = []
    for b in backups():
        if b["name"] < oldest_kept:                                   # older than everything we keep
            shutil.rmtree(ROOT / b["name"], ignore_errors=True)
            removed.append(b["name"])
    referenced = set()
    for name in keep_names:
        try:
            referenced |= {f["key"] for f in json.loads((ROOT / name / "files.json").read_text())}
        except (OSError, json.JSONDecodeError):
            return removed          # can't tell what's needed: leave files alone
    files_root = ROOT / "files"
    if files_root.exists():
        for f in files_root.rglob("*"):
            if f.is_file() and f.relative_to(files_root).as_posix() not in referenced:
                f.unlink()
    return removed


# --------------------------------------------------------------------------- restore

def _resolve(name: str) -> Path:
    if name == "latest":
        good = [b["name"] for b in backups() if b.get("ok")]
        if not good:
            raise SystemExit("No successful backup found.")
        name = good[0]
    folder = ROOT / name
    if not (folder / "rag.dump").exists():
        raise SystemExit(f"Backup '{name}' not found in {ROOT}.")
    return folder


def restore_database(folder: Path, target_db: str) -> dict:
    env, info = _pg_env()
    if target_db == info["database"]:
        # replacing the live database: disconnect everyone, drop it, recreate it from the dump
        _sql(env, "postgres", f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                              f"WHERE datname = '{target_db}' AND pid <> pg_backend_pid()")
        _sql(env, "postgres", f'DROP DATABASE IF EXISTS "{target_db}"')
        _run(["pg_restore", "--create", "--exit-on-error", "-d", "postgres", str(folder / "rag.dump")], env)
    else:
        _sql(env, "postgres", f'DROP DATABASE IF EXISTS "{target_db}"')
        _sql(env, "postgres", f'CREATE DATABASE "{target_db}"')
        _run(["pg_restore", "--exit-on-error", "-d", target_db, str(folder / "rag.dump")], env)
    return table_counts(env, target_db)


def restore_files(folder: Path, bucket: str) -> int:
    manifest = json.loads((folder / "files.json").read_text())
    if not storage.client.bucket_exists(bucket):
        storage.client.make_bucket(bucket)
    for f in manifest:
        data = (ROOT / "files" / f["key"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != f["sha256"]:
            raise RuntimeError(f"File {f['key']} in the backup is damaged (checksum mismatch).")
        storage.client.put_object(bucket, f["key"], __import__("io").BytesIO(data), len(data))
    return len(manifest)


def verify(name: str = "latest") -> dict:
    """Restore into a scratch database and scratch bucket, compare with the backup, then delete them."""
    folder = _resolve(name)
    status = json.loads((folder / "backup.json").read_text())
    env, _ = _pg_env()
    scratch_db, scratch_bucket = "rag_restore_check", "rag-restore-check"
    try:
        counts = restore_database(folder, scratch_db)
        files = restore_files(folder, scratch_bucket)
        expected = status["database"]["counts"]
        result = {"backup": folder.name, "database_matches": counts == expected, "counts": counts,
                  "expected": expected, "files_restored": files, "files_expected": status["files"]["objects"]}
        result["ok"] = result["database_matches"] and files == status["files"]["objects"]
        return result
    finally:
        _sql(env, "postgres", f'DROP DATABASE IF EXISTS "{scratch_db}"')
        if storage.client.bucket_exists(scratch_bucket):
            for obj in storage.client.list_objects(scratch_bucket, recursive=True):
                storage.client.remove_object(scratch_bucket, obj.object_name)
            storage.client.remove_bucket(scratch_bucket)


# --------------------------------------------------------------------------- scheduler

def _next_run(now: datetime) -> datetime:
    hh, mm = (int(x) for x in AT.split(":"))
    nxt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return nxt if nxt > now else nxt + timedelta(days=1)


def scheduler() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    storage.ensure_bucket()
    nxt = _next_run(datetime.now())
    log.info("backups to %s daily at %s (next %s), keeping %s", ROOT, AT, nxt, KEEP)
    while True:
        requested = False
        try:
            requested = bool(cache.r.getdel(REQUEST_KEY))
        except Exception:
            pass
        if requested or datetime.now() >= nxt:
            run_backup("requested in console" if requested else "scheduled")
            nxt = _next_run(datetime.now())
        time.sleep(15)


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "schedule"
    if cmd == "schedule":
        scheduler()
    elif cmd == "now":
        print(json.dumps(run_backup("manual"), indent=2))
    elif cmd == "list":
        for b in backups():
            size = (b.get("database", {}).get("bytes", 0) + b.get("files", {}).get("bytes", 0)) / 1048576
            print(f"{b['name']}  {'OK    ' if b.get('ok') else 'FAILED'}  {size:8.1f} MB  {b.get('reason', '')}")
    elif cmd == "verify":
        result = verify(argv[1] if len(argv) > 1 else "latest")
        print(json.dumps(result, indent=2))
        sys.exit(0 if result["ok"] else 1)
    elif cmd == "restore":
        if len(argv) < 2 or "--yes" not in argv:
            raise SystemExit("Usage: python -m app.backup restore <name|latest> --yes\n"
                             "This REPLACES the live database and re-uploads the original files.")
        folder = _resolve(argv[1])
        _, info = _pg_env()
        print("database:", restore_database(folder, info["database"]))
        print("files:", restore_files(folder, storage.BUCKET))
        print(f"Restored {folder.name}. Restart the other services: docker compose restart admin api worker")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
