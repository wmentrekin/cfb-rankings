"""Minimal Cloudflare D1 client over the REST ``/raw`` endpoint, plus the database error classes.

Why ``/raw`` and not ``/query``: ``/raw`` returns each result as ``{"columns": [...], "rows":
[[...], ...]}``, so an empty result still carries its column names (``/query`` returns a list of
row objects, which loses them). database/db.py relies on that to give callers an empty DataFrame
with the right columns.

Request shapes sent (POST, JSON, ``Authorization: Bearer <token>``)::

    {"sql": "SELECT ... WHERE season = ?1", "params": [2025]}
    {"batch": [{"sql": "...", "params": [...]}, ...]}

Response shape parsed::

    {"success": true, "errors": [], "messages": [],
     "result": [{"success": true,
                 "results": {"columns": ["a", "b"], "rows": [[1, "x"]]},
                 "meta": {"rows_read": 1, "rows_written": 0, "changes": 0, ...}}]}

One ``result`` entry per statement. On failure ``success`` is false and ``errors`` holds
``[{"code": ..., "message": "..."}]``; the HTTP status may be 4xx or 5xx.

UNVERIFIED (no Cloudflare access from where this was written): the ``batch`` body on ``/raw``,
that params may be JSON numbers and null rather than only strings, the exact error-message texts
in ``QUOTA_ERROR_PATTERNS``, whether a REST batch is all-or-nothing, and the meta key names
beyond ``rows_read``/``rows_written``/``changes``. Every parse is defensive so a shape surprise
fails loudly rather than silently. Seen on real D1 since: JSON number params are accepted but
every one binds as a REAL (so an int sent to a TEXT column is stored as '42.0'; database/db.py
sends those as text).

Limits enforced before sending (``validate_statement``), from D1's documented limits:
at most 100 bound parameters per statement, statement text under 100,000 bytes, and every bound
integer of magnitude below 2**53 (D1 runs JavaScript, so larger integers lose precision).

Retries: 429, 5xx, timeouts and connection errors are retried with exponential backoff ONLY when
the caller passes ``idempotent=True`` -- re-sending a non-idempotent write whose first attempt
may have committed would apply it twice. Quota errors are never retried (they last until the
daily reset at 00:00 UTC).
"""

from __future__ import annotations

import json
import random
import time
from typing import Any, Callable, Iterable, Optional, Sequence

API_BASE = "https://api.cloudflare.com/client/v4"

MAX_PARAMS_PER_STATEMENT = 100
MAX_STATEMENT_BYTES = 100_000
MAX_SAFE_INTEGER = 2 ** 53

# Substrings (matched case-insensitively) that mark a missing table or column. These are
# SQLite's own messages, which D1 passes through, e.g. "no such table: games: SQLITE_ERROR".
SCHEMA_ERROR_PATTERNS = (
    "no such table",
    "no such column",
    "has no column named",
    "no such view",
)

# Substrings that mark an exhausted plan limit (daily rows read/written on the Free plan, or
# database size). UNVERIFIED against real D1 responses: these are plausible wordings collected
# from Cloudflare's docs and community reports. Kept in one list so the first real quota error
# seen in a workflow log can be added here.
QUOTA_ERROR_PATTERNS = (
    "daily limit",
    "daily read limit",
    "daily write limit",
    "exceeded the daily",
    "free plan limit",
    "rows read limit",
    "rows written limit",
    "rows_read limit",
    "rows_written limit",
    "quota",
    "exceeded maximum db size",
    "database size limit",
    "d1_error: exceeded",
)

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504, 520, 521, 522, 523, 524})


class DatabaseError(Exception):
    """Base class for every error the database seam raises."""


class DatabaseSchemaError(DatabaseError):
    """A table or column the code expects does not exist (an unapplied migration)."""


class DatabaseQuotaError(DatabaseError):
    """A plan limit is exhausted (D1 Free daily rows read/written, or storage). Not retried."""


class DatabaseTransientError(DatabaseError):
    """Rate limit, server error, timeout or connection failure: not retried, or retries ran out."""


def classify_error_message(message: str) -> type[DatabaseError] | None:
    """Return the error class a D1/SQLite error message maps to, or None if it matches neither."""
    lowered = (message or "").lower()
    if any(p in lowered for p in QUOTA_ERROR_PATTERNS):
        return DatabaseQuotaError
    if any(p in lowered for p in SCHEMA_ERROR_PATTERNS):
        return DatabaseSchemaError
    return None


def validate_statement(sql: str, params: Sequence[Any] | None) -> None:
    """Raise ValueError if a statement breaks a D1 limit. Runs before anything is sent."""
    size = len(sql.encode("utf-8"))
    if size >= MAX_STATEMENT_BYTES:
        raise ValueError(f"SQL statement is {size} bytes; D1 allows under {MAX_STATEMENT_BYTES}")
    params = params or []
    if len(params) > MAX_PARAMS_PER_STATEMENT:
        raise ValueError(
            f"statement binds {len(params)} parameters; D1 allows at most {MAX_PARAMS_PER_STATEMENT}"
        )
    for value in params:
        # bool is an int subclass but serializes as true/false; callers convert it to 0/1 first.
        if isinstance(value, int) and not isinstance(value, bool) and abs(value) >= MAX_SAFE_INTEGER:
            raise ValueError(f"integer parameter {value} is outside D1's safe range (|n| < 2**53)")
        if value is not None and not isinstance(value, (int, float, str)):
            raise ValueError(
                f"parameter {value!r} of type {type(value).__name__} is not JSON-scalar; "
                "convert it with database.db.to_db_value first"
            )


def _new_usage() -> dict:
    return {"requests": 0, "retries": 0, "rows_read": 0, "rows_written": 0}


def parse_raw_response(payload: Any) -> list[dict]:
    """Turn a successful ``/raw`` response body into ``[{"columns", "rows", "meta"}, ...]``.

    Raises DatabaseError if the body does not have the documented shape.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("result"), list):
        raise DatabaseError(f"unexpected D1 response shape: {str(payload)[:500]}")
    out = []
    for entry in payload["result"]:
        if not isinstance(entry, dict):
            raise DatabaseError(f"unexpected D1 result entry: {str(entry)[:500]}")
        if entry.get("success") is False:
            raise DatabaseError(f"D1 statement failed: {str(entry)[:500]}")
        results = entry.get("results") or {}
        columns = results.get("columns") or []
        rows = results.get("rows") or []
        if not isinstance(columns, list) or not isinstance(rows, list):
            raise DatabaseError(f"unexpected D1 results shape: {str(results)[:500]}")
        out.append({"columns": list(columns), "rows": rows, "meta": entry.get("meta") or {}})
    return out


def _error_text(payload: Any, fallback: str) -> str:
    if isinstance(payload, dict):
        errors = payload.get("errors") or []
        messages = [
            str(e.get("message", e)) if isinstance(e, dict) else str(e) for e in errors
        ]
        if messages:
            return "; ".join(messages)
    return fallback


class D1Client:
    """Talks to one D1 database. Counts requests and rows (``usage``) across its lifetime."""

    def __init__(
        self,
        account_id: str,
        database_id: str,
        api_token: str,
        session: Any = None,
        *,
        max_attempts: int = 5,
        backoff_base: float = 1.0,
        backoff_max: float = 30.0,
        timeout: float | tuple = (10, 60),
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not (account_id and database_id and api_token):
            raise ValueError("D1Client needs account_id, database_id and api_token")
        if session is None:
            import requests  # pipeline extra; imported lazily so the module imports without it

            session = requests.Session()
        self.url = f"{API_BASE}/accounts/{account_id}/d1/database/{database_id}/raw"
        self._token = api_token
        self.session = session
        self.max_attempts = max(1, int(max_attempts))
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.timeout = timeout
        self._sleep = sleep
        self.usage = _new_usage()

    def __repr__(self) -> str:  # never show the token
        return f"D1Client(url={self.url!r})"

    # -- public API ---------------------------------------------------------------------------

    def query(self, sql: str, params: Sequence[Any] | None = None, *, idempotent: bool = False) -> dict:
        """Run one statement. Returns ``{"columns": [...], "rows": [[...]], "meta": {...}}``."""
        params = list(params or [])
        validate_statement(sql, params)
        results = self._post({"sql": sql, "params": params}, idempotent=idempotent)
        if not results:
            return {"columns": [], "rows": [], "meta": {}}
        return results[-1]

    def batch(self, statements: Iterable[dict], *, idempotent: bool = False) -> list[dict]:
        """Run ``[{"sql": ..., "params": [...]}, ...]`` in one request; one result per statement."""
        body = []
        for st in statements:
            sql = st["sql"]
            params = list(st.get("params") or [])
            validate_statement(sql, params)
            body.append({"sql": sql, "params": params})
        if not body:
            return []
        return self._post({"batch": body}, idempotent=idempotent)

    # -- internals ----------------------------------------------------------------------------

    def _backoff(self, attempt: int, retry_after: Optional[str]) -> float:
        if retry_after:
            try:
                return min(float(retry_after), self.backoff_max)
            except ValueError:
                pass
        delay = min(self.backoff_base * (2 ** (attempt - 1)), self.backoff_max)
        return delay * (0.5 + random.random() / 2)

    def _post(self, body: dict, *, idempotent: bool) -> list[dict]:
        import requests

        headers = {"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"}
        data = json.dumps(body, allow_nan=False)
        attempts = self.max_attempts if idempotent else 1
        last_error: Optional[DatabaseError] = None
        for attempt in range(1, attempts + 1):
            if attempt > 1:
                self.usage["retries"] += 1
            self.usage["requests"] += 1
            retry_after = None
            try:
                resp = self.session.post(self.url, data=data, headers=headers, timeout=self.timeout)
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = DatabaseTransientError(f"D1 request failed: {type(exc).__name__}: {exc}")
            else:
                try:
                    payload = resp.json()
                except ValueError:
                    payload = None
                ok = 200 <= resp.status_code < 300 and isinstance(payload, dict) and payload.get("success", False)
                if ok:
                    results = parse_raw_response(payload)
                    for r in results:
                        meta = r["meta"]
                        self.usage["rows_read"] += int(meta.get("rows_read") or 0)
                        self.usage["rows_written"] += int(meta.get("rows_written") or 0)
                    return results
                text = _error_text(payload, f"HTTP {resp.status_code}: {(getattr(resp, 'text', '') or '')[:500]}")
                mapped = classify_error_message(text)
                if mapped is not None:
                    raise mapped(f"D1 error (HTTP {resp.status_code}): {text}")
                if resp.status_code in RETRYABLE_STATUS:
                    last_error = DatabaseTransientError(f"D1 error (HTTP {resp.status_code}): {text}")
                    retry_after = (getattr(resp, "headers", None) or {}).get("Retry-After")
                else:
                    raise DatabaseError(f"D1 error (HTTP {resp.status_code}): {text}")
            if attempt < attempts:
                self._sleep(self._backoff(attempt, retry_after))
        assert last_error is not None
        if not idempotent:
            raise DatabaseTransientError(f"{last_error} (not retried: call not marked idempotent)")
        raise DatabaseTransientError(f"{last_error} (gave up after {attempts} attempts)")
