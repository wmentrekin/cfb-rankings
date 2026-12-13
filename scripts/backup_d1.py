"""
Back up the Cloudflare D1 database to R2 (plan R12): a full SQL export, stored privately under
`backups/d1/<YYYY-MM-DD>.sql` (UTC date) in the R2 bucket the artifacts use, keeping the newest
26 and deleting older ones.

Run by the `Weekly - D1 Backup` workflow (.github/workflows/d1-backup.yml): Wednesdays on a
schedule, or dispatched by hand.

HOW
  1. POST https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/d1/database/
     {CF_D1_DATABASE_ID}/export with {"output_format": "polling"} (Bearer CF_D1_API_TOKEN).
     While the export runs the response carries `result.at_bookmark`; the same request is sent
     again with {"current_bookmark": <that bookmark>} until the response carries
     `result.result.signed_url` (status "complete"). Polling gives up after --timeout seconds.
  2. GET the signed URL (no Authorization header) to download the .sql dump.
  3. put_object to R2 at backups/d1/<date>.sql (a re-run the same day overwrites it), using the
     boto3 client artifacts/r2.py builds (R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY,
     bucket R2_BUCKET_NAME), and check the stored size with head_object.
  4. Delete objects named backups/d1/<YYYY-MM-DD>.sql beyond the newest 26 (--keep). Other keys
     under the prefix are never touched.
  It prints the key and size. Any failure exits non-zero; an export failure also prints
  DB_FAILURE.

CAVEATS
  * A D1 export BLOCKS every other query to the database while it runs (Cloudflare's docs: the
    database is unavailable to other requests for the export's duration). Never run it while a
    weekly or manual pipeline run is in progress. The workflow (d1-backup.yml) enforces that:
    its backup job shares the pipeline's `weekly-rankings` concurrency group with
    cancel-in-progress false, so an export queues behind a pipeline run (and a pipeline run
    behind an export) instead of overlapping it, and neither is ever cut short. Run by hand
    outside that workflow, it has no such protection.
  * The export reads every row, which counts toward D1's daily rows-read limit.
  * The export response shape (`result.at_bookmark`, `result.status`,
    `result.result.signed_url`, `result.error`, `result.messages`) was confirmed by the first
    real run on 2026-12-01 (backups/d1/2026-12-01.sql, 16.5 MB). Parsing stays defensive and
    fails loudly, printing the response, if Cloudflare ever changes it.

RESTORE (outline): download the .sql from R2 and apply it to an empty D1 database, e.g.
  wrangler d1 execute <database> --remote --file=<date>.sql

USAGE
  python scripts/backup_d1.py
  python scripts/backup_d1.py --keep 26 --timeout 900
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

# Running this file directly only puts scripts/ on sys.path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database import db  # noqa: E402
from database.d1_client import API_BASE, RETRYABLE_STATUS, DatabaseError  # noqa: E402
from database.db_failures import run_with_db_failure_check  # noqa: E402

PREFIX = "backups/d1/"
KEEP = 26
_KEY_RE = re.compile(r"^backups/d1/(\d{4}-\d{2}-\d{2})\.sql$")
MAX_TRANSIENT = 5


class BackupError(DatabaseError):
    """The D1 export failed or returned something unexpected."""


def backup_key(now: datetime) -> str:
    return f"{PREFIX}{now.astimezone(timezone.utc).strftime('%Y-%m-%d')}.sql"


def _json(resp) -> Any:
    try:
        return resp.json()
    except ValueError:
        return None


def _errors(payload: Any) -> str:
    if isinstance(payload, dict):
        errs = payload.get("errors") or []
        text = "; ".join(str(e.get("message", e)) if isinstance(e, dict) else str(e) for e in errs)
        result = payload.get("result")
        if isinstance(result, dict) and result.get("error"):
            text = (text + "; " if text else "") + str(result["error"])
        return text
    return ""


def export_database(session, account_id: str, database_id: str, token: str, *,
                    sleep: Callable[[float], None] = time.sleep,
                    clock: Callable[[], float] = time.monotonic,
                    poll_interval: float = 2.0, timeout: float = 900.0) -> tuple[bytes, Optional[str]]:
    """Run a polling export and download it. Returns (sql bytes, filename Cloudflare gave)."""
    url = f"{API_BASE}/accounts/{account_id}/d1/database/{database_id}/export"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    body: dict = {"output_format": "polling"}
    deadline = clock() + timeout
    transient = 0
    polls = 0
    while True:
        polls += 1
        resp = session.post(url, json=body, headers=headers, timeout=(10, 60))
        payload = _json(resp)
        status = getattr(resp, "status_code", 0)
        if status in RETRYABLE_STATUS:
            transient += 1
            if transient > MAX_TRANSIENT:
                raise BackupError(f"D1 export: HTTP {status} {transient} times in a row: {_errors(payload)}")
            sleep(min(poll_interval * (2 ** transient), 60))
            continue
        transient = 0
        if not (200 <= status < 300) or not isinstance(payload, dict) or payload.get("success") is False:
            raise BackupError(f"D1 export failed (HTTP {status}): {_errors(payload) or str(payload)[:500]}")
        result = payload.get("result")
        if not isinstance(result, dict):
            raise BackupError(f"unexpected D1 export response: {str(payload)[:500]}")
        if result.get("status") == "error" or result.get("success") is False or result.get("error"):
            raise BackupError(f"D1 export reported an error: {_errors(payload) or str(result)[:500]}")
        inner = result.get("result") if isinstance(result.get("result"), dict) else {}
        signed_url = inner.get("signed_url") or result.get("signed_url")
        filename = inner.get("filename") or result.get("filename")
        for message in result.get("messages") or []:
            print(f"  export: {message}")
        if signed_url:
            print(f"Export complete after {polls} request(s): {filename or '(no filename given)'}")
            break
        bookmark = result.get("at_bookmark")
        if bookmark:
            body = {"output_format": "polling", "current_bookmark": bookmark}
        if clock() >= deadline:
            raise BackupError(f"D1 export did not finish within {timeout:.0f}s (last status {result.get('status')!r})")
        sleep(poll_interval)

    download = session.get(signed_url, timeout=(10, 600))
    if getattr(download, "status_code", 0) != 200:
        raise BackupError(f"downloading the export failed: HTTP {getattr(download, 'status_code', '?')}")
    data = download.content
    if not data:
        raise BackupError("the downloaded export is empty")
    return data, filename


def upload_backup(s3, bucket: str, key: str, data: bytes) -> int:
    s3.put_object(Bucket=bucket, Key=key, Body=data, ContentType="application/sql")
    stored = int(s3.head_object(Bucket=bucket, Key=key).get("ContentLength", -1))
    if stored != len(data):
        raise RuntimeError(f"R2 reports {stored} bytes at {key}, but {len(data)} were uploaded")
    return stored


def prune_backups(s3, bucket: str, keep: int = KEEP) -> list[str]:
    """Delete dated backups beyond the newest `keep`. Returns the keys deleted, oldest first."""
    keys = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=PREFIX):
        for obj in page.get("Contents", []) or []:
            if _KEY_RE.match(obj["Key"]):
                keys.append(obj["Key"])
    keys.sort(reverse=True)  # the date in the name sorts as text: newest first
    doomed = sorted(keys[keep:])
    for key in doomed:
        s3.delete_object(Bucket=bucket, Key=key)
    return doomed


def _human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    return str(n)  # pragma: no cover


def _main(argv=None, *, session=None, s3=None, now: Optional[datetime] = None,
          sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> int:
    p = argparse.ArgumentParser(description="Export the D1 database to R2 backups/d1/<date>.sql.")
    p.add_argument("--keep", type=int, default=KEEP, help=f"Dated backups to keep (default {KEEP}).")
    p.add_argument("--timeout", type=float, default=900.0, help="Seconds to wait for the export.")
    args = p.parse_args(argv)
    if args.keep < 1:
        print("--keep must be at least 1")
        return 2

    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
    env = {k: os.getenv(k) for k in ("CF_ACCOUNT_ID", "CF_D1_DATABASE_ID", "CF_D1_API_TOKEN")}
    missing = [k for k, v in env.items() if not v]
    if missing:
        print(f"Missing environment variables: {', '.join(missing)}")
        return 1
    bucket = os.getenv("R2_BUCKET_NAME")
    if s3 is None:
        from artifacts.r2 import get_r2_client

        s3 = get_r2_client()
    if s3 is None or not bucket:
        print("R2 is not configured (R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET_NAME); "
              "not starting an export that would have nowhere to go.")
        return 1
    if session is None:
        import requests  # type: ignore

        session = requests.Session()

    key = backup_key(now or datetime.now(timezone.utc))
    print(f"Exporting D1 database (blocks other D1 queries while it runs) for {key} ...", flush=True)
    try:
        data, filename = export_database(session, env["CF_ACCOUNT_ID"], env["CF_D1_DATABASE_ID"],
                                         env["CF_D1_API_TOKEN"], sleep=sleep, clock=clock, timeout=args.timeout)
    except DatabaseError as exc:
        db.record_failure(exc)
        raise
    size = upload_backup(s3, bucket, key, data)
    print(f"BACKUP_OK key={key} size={size} bytes ({_human(size)})")
    deleted = prune_backups(s3, bucket, args.keep)
    if deleted:
        print(f"Deleted {len(deleted)} backup(s) beyond the newest {args.keep}: {', '.join(deleted)}")
    else:
        print(f"No backups beyond the newest {args.keep} to delete.")
    return 0


def main(argv=None, **kwargs) -> int:
    return run_with_db_failure_check(lambda: _main(argv, **kwargs))


if __name__ == "__main__":
    sys.exit(main())
