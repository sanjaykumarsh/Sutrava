"""Apply new db/init/*.sql files to an existing database, once each, in order.

PostgreSQL's image runs db/init only when its data volume is empty. Later files used to be applied by
hand ("Apply to an existing database once with ..."), and one failed halfway without anyone noticing.
This runner closes that gap:

* rag.schema_migrations records every applied file with its checksum.
* First run: if the schema already exists (a fresh volume ran every file through initdb, or an older
  database was migrated by hand), every file present is recorded as applied ("baseline"). From then
  on only new files run.
* Each new file runs in one transaction; on any error it is rolled back, nothing is recorded, and the
  runner exits non-zero, so the services that depend on it don't start on a half-migrated database.
* psql meta-commands (\\getenv, \\set ...) only work through psql, so files using them are refused.
* An advisory lock keeps two runners from migrating at once. A changed checksum of an applied file is
  reported as a warning (the file was edited after it ran).

Runs as the `migrate` service before admin / api / worker / backup:  python -m app.migrate
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import sys
from pathlib import Path

import psycopg

log = logging.getLogger("migrate")

LOCK_ID = 7_412_013          # pg_advisory_lock key for this runner
META_COMMAND = re.compile(r"^\s*\\[a-zA-Z]", re.M)


class MigrationError(Exception):
    pass


def files_in(directory: Path) -> list[Path]:
    return sorted(p for p in directory.glob("*.sql") if p.is_file())


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run(database_url: str, directory: Path, table: str = "rag.schema_migrations",
        schema_marker: str = "rag.tenants") -> dict:
    """Apply pending files. Returns {"baseline": [...], "applied": [...], "changed": [...]}."""
    files = files_in(directory)
    result: dict = {"baseline": [], "applied": [], "changed": []}
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (LOCK_ID,))
        try:
            schema = table.split(".")[0] if "." in table else "public"
            conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
            existed = conn.execute("SELECT to_regclass(%s) IS NOT NULL", (table,)).fetchone()[0]
            conn.execute(f"""CREATE TABLE IF NOT EXISTS {table} (
                               filename   text PRIMARY KEY,
                               checksum   text NOT NULL,
                               applied_at timestamptz NOT NULL DEFAULT now(),
                               baseline   boolean NOT NULL DEFAULT false)""")
            if not existed and conn.execute("SELECT to_regclass(%s) IS NOT NULL", (schema_marker,)).fetchone()[0]:
                with conn.transaction():
                    for f in files:
                        conn.execute(f"INSERT INTO {table} (filename, checksum, baseline) VALUES (%s, %s, true)",
                                     (f.name, checksum(f)))
                result["baseline"] = [f.name for f in files]
                log.info("baseline: recorded %d existing file(s) as applied", len(files))
            applied = dict(conn.execute(f"SELECT filename, checksum FROM {table}").fetchall())
            for f in files:
                if f.name in applied:
                    if applied[f.name] != checksum(f):
                        result["changed"].append(f.name)
                        log.warning("%s changed after it was applied; it is not re-run", f.name)
                    continue
                sql = f.read_text(encoding="utf-8")
                if META_COMMAND.search(sql):
                    raise MigrationError(f"{f.name} uses psql meta-commands (lines starting with a backslash), "
                                         "which only psql understands; write it as plain SQL.")
                log.info("applying %s", f.name)
                try:
                    with conn.transaction():
                        conn.execute(sql)
                        conn.execute(f"INSERT INTO {table} (filename, checksum) VALUES (%s, %s)", (f.name, checksum(f)))
                except psycopg.Error as exc:
                    raise MigrationError(f"{f.name} failed and was rolled back: {exc}".strip()) from exc
                result["applied"].append(f.name)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_ID,))
    return result


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    url = os.environ.get("MIGRATE_DATABASE_URL") or os.environ["DATABASE_URL"]
    directory = Path(os.environ.get("MIGRATIONS_DIR", "/migrations"))
    try:
        result = run(url, directory)
    except MigrationError as exc:
        log.error("%s", exc)
        return 1
    log.info("done: %d applied, %d baseline, %d changed after applying",
             len(result["applied"]), len(result["baseline"]), len(result["changed"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
