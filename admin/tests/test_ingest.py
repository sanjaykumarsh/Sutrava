"""Path safety, ignored files and .zip limits (no services needed)."""
import io
import zipfile

import pytest

from app import ingest


@pytest.mark.parametrize("raw,expected", [
    ("minutes/2025/MOM_may.docx", "minutes/2025/MOM_may.docx"),
    ("..\\..\\etc/passwd", "etc/passwd"),                  # can't climb out of the source
    ("/abs/./path//file.pdf", "abs/path/file.pdf"),
    ("Centre Docs/Bank letter?.pdf", "Centre Docs/Bank letter_.pdf"),
])
def test_safe_path(raw, expected):
    assert ingest.safe_path(raw) == expected


def test_safe_path_rejects_empty_and_too_deep():
    with pytest.raises(ingest.IngestError):
        ingest.safe_path("../..")
    with pytest.raises(ingest.IngestError):
        ingest.safe_path("/".join(["d"] * 30) + "/f.txt")


@pytest.mark.parametrize("path,ignored", [
    ("docs/report.pdf", False), ("docs/~$report.docx", True), (".git/config", True),
    ("__MACOSX/docs/._report.pdf", True), ("docs/Thumbs.db", True), ("docs/.hidden.txt", True),
])
def test_is_ignored(path, ignored):
    assert bool(ingest.is_ignored(path)) is ignored


def make_zip(files: dict, compress=zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compress) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_zip_keeps_folders_under_the_zip_name():
    data = make_zip({"minutes/may.txt": "May notes", "readme.md": "# Hi", "empty/": ""})
    entries = {path: content for path, content, problem in ingest.iter_zip(data, prefix="Centre")}
    assert entries == {"Centre/minutes/may.txt": b"May notes", "Centre/readme.md": b"# Hi"}


def test_expand_unzips_only_when_asked():
    z = make_zip({"a.txt": "A"})
    assert [p for p, *_ in ingest.expand([("docs.zip", z, None)])] == ["docs/a.txt"]
    assert [p for p, *_ in ingest.expand([("docs.zip", z, None)], unzip=False)] == ["docs.zip"]


def test_zip_bomb_entry_is_skipped():
    data = make_zip({"bomb.txt": "0" * 5_000_000, "ok.txt": "fine"})
    results = {path: problem for path, content, problem in ingest.iter_zip(data)}
    assert results["bomb.txt"] == "suspicious compression ratio" and results["ok.txt"] is None


def test_too_many_entries(monkeypatch):
    monkeypatch.setattr(ingest, "MAX_ZIP_ENTRIES", 3)
    with pytest.raises(ingest.IngestError, match="limit is 3"):
        list(ingest.iter_zip(make_zip({f"{i}.txt": "x" for i in range(5)})))


def test_not_a_zip():
    out = list(ingest.expand([("broken.zip", b"not a zip", None)]))
    assert out[0][3][0] == "failed" and "Not a valid .zip" in out[0][3][1]
