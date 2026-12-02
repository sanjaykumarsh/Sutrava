"""Backup, incremental file copy, prune, and a real restore check.

Needs database superuser access, so it runs in the backup container:
    docker compose exec backup python -m pytest -q tests/test_backup.py
Writes to a temporary folder (never the real backup folder) and restores only into a scratch
database and bucket, which are deleted afterwards.
"""
import json
import os

import pytest

from app import backup

pytestmark = pytest.mark.skipif(not os.environ.get("BACKUP_DATABASE_URL"),
                                reason="run in the backup container (needs BACKUP_DATABASE_URL)")


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(backup, "ROOT", tmp_path)
    return tmp_path


def test_backup_is_complete_and_readable(root):
    status = backup.run_backup("test")
    assert status["ok"], status.get("error")
    folder = root / status["name"]
    assert (folder / "rag.dump").stat().st_size > 1000
    assert status["database"]["objects"] > 100              # pg_restore --list read it back
    assert status["database"]["counts"]["documents"] >= 0
    bucket_objects = sum(1 for _ in backup.storage.client.list_objects(backup.storage.BUCKET, recursive=True))
    assert status["files"]["objects"] == bucket_objects
    manifest = json.loads((folder / "files.json").read_text())
    assert all((root / "files" / f["key"]).stat().st_size == f["bytes"] for f in manifest)
    assert json.loads((root / "latest.json").read_text())["name"] == status["name"]


def test_second_backup_copies_only_new_files(root):
    first = backup.run_backup("test")
    second = backup.run_backup("test")
    assert first["ok"] and second["ok"]
    assert second["files"]["copied_now"] == 0 and second["files"]["objects"] == first["files"]["objects"]


def test_verify_restores_into_scratch_and_matches(root):
    backup.run_backup("test")
    result = backup.verify("latest")
    assert result["ok"], result
    assert result["database_matches"] and result["files_restored"] == result["files_expected"]


def test_damaged_file_is_detected(root):
    status = backup.run_backup("test")
    manifest = json.loads((root / status["name"] / "files.json").read_text())
    if not manifest:
        pytest.skip("no files in the bucket")
    (root / "files" / manifest[0]["key"]).write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="damaged"):
        backup.restore_files(root / status["name"], "rag-restore-check")
    for obj in backup.storage.client.list_objects("rag-restore-check", recursive=True):
        backup.storage.client.remove_object("rag-restore-check", obj.object_name)
    backup.storage.client.remove_bucket("rag-restore-check")


def test_prune_keeps_the_newest(root):
    names = []
    for _ in range(3):
        names.append(backup.run_backup("test")["name"])
    removed = backup.prune(keep=2)
    assert removed == [names[0]]
    assert sorted(p.name for p in root.iterdir() if p.is_dir() and p.name != "files") == names[1:]
    assert any((root / "files").rglob("*")) or not json.loads((root / names[-1] / "files.json").read_text())
