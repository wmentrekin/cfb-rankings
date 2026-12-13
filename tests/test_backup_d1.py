"""scripts/backup_d1.py with a fake Cloudflare HTTP session and a fake S3 (R2) client.

The export response shapes here follow Cloudflare's API reference for the D1 export endpoint;
they are unverified against a real export until the first workflow run.
"""
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import backup_d1  # noqa: E402
from database.d1_client import DatabaseError  # noqa: E402

NOW = datetime(2026, 12, 6, 9, 30, tzinfo=timezone.utc)
SQL = b"PRAGMA defer_foreign_keys=TRUE;\nCREATE TABLE games (id INTEGER);\nINSERT INTO games VALUES(1);\n"
SIGNED = "https://example-bucket.invalid/export.sql?X-Amz-Signature=abc"


class Resp:
    def __init__(self, status, payload=None, content=b""):
        self.status_code = status
        self._payload = payload
        self.content = content

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def _active(bookmark):
    return Resp(200, {"success": True, "errors": [], "messages": [],
                      "result": {"at_bookmark": bookmark, "status": "active", "success": True,
                                 "type": "export", "messages": [f"Generating {bookmark}"]}})


def _complete():
    return Resp(200, {"success": True, "errors": [], "messages": [],
                      "result": {"at_bookmark": "b2", "status": "complete", "success": True, "type": "export",
                                 "result": {"filename": "cfb-rankings-b2.sql", "signed_url": SIGNED}}})


class FakeSession:
    def __init__(self, posts, download=None):
        self.posts = list(posts)
        self.download = download or Resp(200, content=SQL)
        self.post_calls, self.get_calls = [], []

    def post(self, url, json=None, headers=None, timeout=None):
        self.post_calls.append({"url": url, "json": json, "headers": headers})
        return self.posts.pop(0)

    def get(self, url, timeout=None, **kwargs):
        self.get_calls.append({"url": url, "kwargs": kwargs})
        return self.download


class FakeS3:
    def __init__(self, keys=()):
        self.objects = {k: b"old" for k in keys}
        self.deleted = []

    def put_object(self, Bucket, Key, Body, ContentType):
        assert Bucket == "bucket" and ContentType == "application/sql"
        self.objects[Key] = Body

    def head_object(self, Bucket, Key):
        return {"ContentLength": len(self.objects[Key])}

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        s3 = self

        class P:
            def paginate(self, Bucket, Prefix):
                keys = sorted(k for k in s3.objects if k.startswith(Prefix))
                for i in range(0, len(keys), 10):  # several pages
                    yield {"Contents": [{"Key": k} for k in keys[i:i + 10]]}

        return P()

    def delete_object(self, Bucket, Key):
        self.deleted.append(Key)
        del self.objects[Key]


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)  # never read a real .env
    for k, v in {"CF_ACCOUNT_ID": "acct", "CF_D1_DATABASE_ID": "dbid", "CF_D1_API_TOKEN": "tok",
                 "R2_BUCKET_NAME": "bucket"}.items():
        monkeypatch.setenv(k, v)


def _run(session, s3, capsys, argv=(), **kwargs):
    code = backup_d1.main(list(argv), session=session, s3=s3, now=NOW, sleep=lambda s: None, **kwargs)
    return code, capsys.readouterr().out


def test_polls_downloads_uploads_and_prunes(capsys):
    old = [f"backups/d1/2026-{m:02d}-{d:02d}.sql" for m in (6, 7, 8, 9, 10, 11) for d in (1, 8, 15, 22, 29)]
    other = ["backups/d1/README.txt", "backups/other/2020-01-01.sql", "rankings/latest.json"]
    s3 = FakeS3(old + other)
    session = FakeSession([_active("b0"), _active("b1"), _complete()])
    code, out = _run(session, s3, capsys)
    assert code == 0, out

    url = "https://api.cloudflare.com/client/v4/accounts/acct/d1/database/dbid/export"
    assert [c["url"] for c in session.post_calls] == [url] * 3
    assert [c["json"] for c in session.post_calls] == [
        {"output_format": "polling"},
        {"output_format": "polling", "current_bookmark": "b0"},
        {"output_format": "polling", "current_bookmark": "b1"},
    ]
    assert all(c["headers"]["Authorization"] == "Bearer tok" for c in session.post_calls)
    assert session.get_calls == [{"url": SIGNED, "kwargs": {}}]  # no token sent to the signed URL

    key = "backups/d1/2026-12-06.sql"
    assert s3.objects[key] == SQL
    dated = sorted(k for k in s3.objects if re.match(r"^backups/d1/\d{4}-\d\d-\d\d\.sql$", k))
    assert len(dated) == 26 and dated[-1] == key
    assert s3.deleted == sorted(old)[:5]  # 30 old + today = 31; the oldest 5 go
    assert all(k in s3.objects for k in other)
    assert f"BACKUP_OK key={key} size={len(SQL)} bytes" in out
    assert "blocks other D1 queries" in out and "Generating b0" in out
    assert "tok" not in out


def test_export_error_is_a_db_failure(capsys):
    failed = Resp(200, {"success": True, "errors": [], "messages": [],
                        "result": {"status": "error", "success": False, "error": "export failed: busy"}})
    s3 = FakeS3()
    with pytest.raises(DatabaseError):
        _run(FakeSession([failed]), s3, capsys)
    out = capsys.readouterr().out
    assert "DB_FAILURE" in out and "export failed: busy" in out
    assert s3.objects == {}


def test_http_error_and_bad_shape_fail_loudly(capsys):
    unauthorized = Resp(403, {"success": False, "errors": [{"code": 10000, "message": "Authentication error"}]})
    with pytest.raises(DatabaseError, match="Authentication error"):
        _run(FakeSession([unauthorized]), FakeS3(), capsys)
    with pytest.raises(DatabaseError, match="unexpected D1 export response"):
        _run(FakeSession([Resp(200, {"success": True, "result": ["?"]})]), FakeS3(), capsys)


def test_transient_errors_are_retried(capsys):
    busy = Resp(503, {"success": False, "errors": [{"message": "busy"}]})
    s3 = FakeS3()
    code, out = _run(FakeSession([busy, busy, _complete()]), s3, capsys)
    assert code == 0 and "backups/d1/2026-12-06.sql" in s3.objects


def test_polling_times_out(capsys):
    ticks = iter(range(0, 10_000, 100))
    with pytest.raises(DatabaseError, match="did not finish within 250s"):
        _run(FakeSession([_active(f"b{i}") for i in range(10)]), FakeS3(), capsys,
             argv=["--timeout", "250"], clock=lambda: next(ticks))


def test_empty_download_fails(capsys):
    with pytest.raises(DatabaseError, match="empty"):
        _run(FakeSession([_complete()], download=Resp(200, content=b"")), FakeS3(), capsys)


def test_missing_r2_or_cf_config_does_not_export(capsys, monkeypatch):
    session = FakeSession([])
    monkeypatch.delenv("R2_BUCKET_NAME")
    code, out = _run(session, FakeS3(), capsys)
    assert code == 1 and "R2 is not configured" in out and session.post_calls == []
    monkeypatch.setenv("R2_BUCKET_NAME", "bucket")
    monkeypatch.delenv("CF_D1_API_TOKEN")
    code, out = _run(session, FakeS3(), capsys)
    assert code == 1 and "CF_D1_API_TOKEN" in out and session.post_calls == []


def test_upload_size_mismatch_fails():
    class Short(FakeS3):
        def head_object(self, Bucket, Key):
            return {"ContentLength": 3}

    with pytest.raises(RuntimeError, match="R2 reports 3 bytes"):
        backup_d1.upload_backup(Short(), "bucket", "backups/d1/2026-12-06.sql", SQL)


def test_key_uses_the_utc_date():
    from datetime import timedelta
    late = datetime(2026, 12, 6, 22, 0, tzinfo=timezone(timedelta(hours=-5)))
    assert backup_d1.backup_key(late) == "backups/d1/2026-12-07.sql"


WORKFLOW = REPO / ".github" / "workflows" / "d1-backup.yml"


def test_workflow_wiring():
    src = WORKFLOW.read_text()
    assert "workflow_dispatch:" in src
    # One fallback cron, Wednesday 18:23 UTC (the Worker starts it at 11:23). The export shares
    # the pipeline's group and never cancels, so it queues behind a pipeline run.
    assert re.findall(r"- cron: '([^']+)'", src) == ["23 18 * * 3"]
    assert "group: weekly-rankings" in src and "cancel-in-progress: false" in src
    assert "cancel-in-progress: true" not in src
    assert "group: d1-backup" not in src
    for secret in ("CF_ACCOUNT_ID", "CF_D1_DATABASE_ID", "CF_D1_API_TOKEN",
                   "R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET_NAME"):
        assert f"{secret}: ${{{{ secrets.{secret} }}}}" in src
    assert "DB_HOST" not in src
    assert 'grep -q "DB_FAILURE"' in src
    assert "scripts/backup_d1.py" in src and "|| true" not in src
