"""Migration runner. Needs database superuser access, so it runs in the backup container:
    docker compose exec backup python -m pytest -q tests/test_migrate.py
Uses its own throwaway schema and migrations table; the real rag.schema_migrations is not touched."""
import os
import uuid

import psycopg
import pytest

from app import migrate

URL = os.environ.get("BACKUP_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="needs BACKUP_DATABASE_URL (run in the backup container)")


@pytest.fixture
def env(tmp_path):
    schema = f"migtest_{uuid.uuid4().hex[:8]}"
    yield {"dir": tmp_path, "schema": schema, "table": f"{schema}.applied"}
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def write(env, name, sql):
    (env["dir"] / name).write_text(sql, encoding="utf-8")


def run(env, marker="pg_catalog.pg_class_does_not_exist"):
    return migrate.run(URL, env["dir"], table=env["table"], schema_marker=marker)


def test_applies_new_files_once_in_order(env):
    s = env["schema"]
    write(env, "01-a.sql", f"CREATE TABLE {s}.a (x int); INSERT INTO {s}.a VALUES (1);")
    write(env, "02-b.sql", f"CREATE TABLE {s}.b AS SELECT x * 10 AS y FROM {s}.a;")
    assert run(env)["applied"] == ["01-a.sql", "02-b.sql"]
    assert run(env)["applied"] == []                                 # nothing new: nothing runs
    with psycopg.connect(URL) as conn:
        assert conn.execute(f"SELECT y FROM {s}.b").fetchone()[0] == 10


def test_a_failing_file_is_rolled_back_and_not_recorded(env):
    s = env["schema"]
    write(env, "01-a.sql", f"CREATE TABLE {s}.a (x int);")
    run(env)
    write(env, "02-bad.sql", f"CREATE TABLE {s}.half (x int); SELECT * FROM {s}.no_such_table;")
    with pytest.raises(migrate.MigrationError, match="02-bad.sql failed"):
        run(env)
    with psycopg.connect(URL) as conn:
        assert conn.execute("SELECT to_regclass(%s)", (f"{s}.half",)).fetchone()[0] is None   # rolled back
        names = [r[0] for r in conn.execute(f"SELECT filename FROM {env['table']}").fetchall()]
    assert names == ["01-a.sql"]
    write(env, "02-bad.sql", f"CREATE TABLE {s}.half (x int);")           # fixed: it runs next time
    assert run(env)["applied"] == ["02-bad.sql"]


def test_first_run_on_an_existing_schema_records_a_baseline(env):
    s = env["schema"]
    write(env, "00-roles.sql", "\\getenv pw SOME_PASSWORD\nSELECT 1;")       # psql-only, never executed
    write(env, "01-a.sql", "SELECT 1;")
    result = run(env, marker="pg_catalog.pg_class")                        # "schema already exists"
    assert result["baseline"] == ["00-roles.sql", "01-a.sql"] and result["applied"] == []
    write(env, "02-new.sql", f"CREATE TABLE {s}.n (x int);")
    assert run(env, marker="pg_catalog.pg_class")["applied"] == ["02-new.sql"]


def test_psql_meta_commands_are_refused_and_edits_are_reported(env):
    write(env, "01-a.sql", "SELECT 1;")
    run(env)
    write(env, "01-a.sql", "SELECT 2;")                                    # edited after it ran
    write(env, "02-meta.sql", "\\set x 1\nSELECT :x;")
    with pytest.raises(migrate.MigrationError, match="meta-commands"):
        run(env)
    write(env, "02-meta.sql", "SELECT 1;")
    assert run(env)["changed"] == ["01-a.sql"]
