"""The database seam: every read and write of the pipeline's database goes through here.

Which database is used is decided in one place, ``get_backend()``, from the ``DB_BACKEND``
environment variable:

* ``postgres`` (the default): Supabase Postgres, reached exactly as before this module existed
  (``postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}?sslmode=require``
  after ``load_dotenv()``, ``pd.read_sql_query`` for reads, SQLAlchemy ``postgresql.insert(...)
  .on_conflict_do_update`` for upserts). No value conversion: callers see what they always saw.
* ``d1``: Cloudflare D1 over its REST ``/raw`` endpoint (database/d1_client.py), configured by
  ``CF_ACCOUNT_ID``, ``CF_D1_DATABASE_ID`` and ``CF_D1_API_TOKEN``.

``LocalSQLiteBackend`` is a third backend for tests: an in-process sqlite3 database loaded with
database/schema/d1.sql. It sends every parameter and result through ``json.dumps``/``json.loads``
in the same ``/raw`` response shape the D1 backend parses (and serializes whole-number floats
the way D1's JavaScript runtime does, as ``3`` not ``3.0``), so tests exercise the real
conversion code. Tests install one with ``set_backend(LocalSQLiteBackend())``.

Public API (methods on every backend; the module-level functions of the same name call
``get_backend()``)::

    read_df(sql, params=None) -> pandas.DataFrame
    execute(sql, params=None, idempotent=False) -> int            # rows changed
    upsert(table, rows, conflict_cols, idempotent=True) -> int    # rows sent
    replace_rows(table, where_sql, where_params, rows, idempotent=True) -> int  # rows inserted
    check_columns(table, columns) -> None                         # raises DatabaseSchemaError
    usage() -> dict                                               # requests, retries, rows_read, rows_written

Parameters: write ``:name`` placeholders with a dict, or ``?`` placeholders with a list/tuple.
Both work on every backend (D1 only accepts positional binding, so ``:name`` is rewritten to
``?N`` there, and ``?`` is rewritten to ``:pN`` for SQLAlchemy). Placeholders inside quoted
strings and comments are left alone. Write SQL that runs on both SQLite and Postgres; the
backend does not translate dialects.

``rows`` for upsert/replace_rows is a DataFrame or a list of dicts with identical keys.

Value conversion (D1 and local only):

* Reads coerce by OUTPUT COLUMN NAME (``READ_COERCIONS``): ``start_date`` -> naive-UTC
  datetime64; ``neutral_site``, ``conference_game``, ``grass``, ``dome`` -> bool (NULL stays
  None, giving an object column, as Postgres does); ``logos``, ``alternatenames`` -> list (NULL
  stays None, ``'[]'`` stays ``[]``); ``rating``, ``alpha``, ``latitude``, ``longitude``,
  ``elevation`` -> float. So alias a computed column to one of these names only if it has that
  type. An empty result keeps its columns and is left uncoerced (object columns, as
  ``pd.read_sql_query`` gives for an empty Postgres result).
* Writes (``to_db_value``): numpy/pandas scalars -> plain Python; NaN/NaT/pd.NA/None -> NULL;
  bool -> 0/1; list/tuple/ndarray -> JSON text; datetimes -> 'YYYY-MM-DD HH:MM:SS' in naive UTC
  (tz-aware values converted to UTC first). Any value written to a ``start_date`` column must end
  up in exactly that format (strings are parsed), or ValueError is raised before sending.

Retries: reads are always retried on transient errors (a SELECT is safe to repeat). Writes are
retried only when the caller says the call is idempotent (``idempotent=True``, the default for
upsert and replace_rows). replace_rows is retried as a whole unit -- the DELETE and every insert
again -- never one request in the middle of it.

Errors: every backend raises ``DatabaseSchemaError`` for a missing table or column (on Postgres
that is any SQLAlchemy CompileError, ProgrammingError or NoSuchTableError, which is what main.py
treated as a schema mismatch before, and an upsert column the table does not have),
``DatabaseQuotaError`` for an exhausted D1 plan limit, and ``DatabaseTransientError``/
``DatabaseError`` otherwise (on Postgres: SQLAlchemy OperationalError -> DatabaseTransientError,
any other DBAPIError -> DatabaseError; Postgres is never retried). Errors raised before the
database is reached -- ValueError for bad parameters or values, ImportError for a missing driver
-- are not mapped. Every exception that escapes a backend
method is also appended to a module-level failure log (``record_failure``/``failures``), so an
entry point can print a DB_FAILURE marker at the end of a run even if a caller swallowed the
exception.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np  # type: ignore
import pandas as pd  # type: ignore

from database.d1_client import (
    MAX_PARAMS_PER_STATEMENT,
    D1Client,
    DatabaseError,
    DatabaseQuotaError,
    DatabaseSchemaError,
    DatabaseTransientError,
    classify_error_message,
    parse_raw_response,
    validate_statement,
)

__all__ = [
    "Backend", "PostgresBackend", "D1Backend", "LocalSQLiteBackend", "LocalSQLiteClient",
    "DatabaseError", "DatabaseSchemaError", "DatabaseQuotaError", "DatabaseTransientError",
    "get_backend", "set_backend", "reset_backend",
    "read_df", "execute", "upsert", "replace_rows", "check_columns", "usage",
    "record_failure", "failures", "clear_failures",
    "to_db_value", "frame_from_raw", "READ_COERCIONS", "SCHEMA_PATH", "DB_FAILURE_MARKER",
]

SCHEMA_PATH = Path(__file__).resolve().parent / "schema" / "d1.sql"
DB_FAILURE_MARKER = "DB_FAILURE"

# Statements per D1 batch request. D1 documents no batch-size limit for REST; this keeps each
# request body to a few hundred KB at most (each statement is under 100 KB, most far less).
MAX_BATCH_STATEMENTS = 50

START_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_START_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


# --------------------------------------------------------------------------------------------
# Failure log (R1)
# --------------------------------------------------------------------------------------------

_FAILURES: list[BaseException] = []


def record_failure(exc: BaseException) -> None:
    """Remember a database failure for the end-of-run DB_FAILURE check. Same object only once."""
    if not any(existing is exc for existing in _FAILURES):
        _FAILURES.append(exc)


def failures() -> list[BaseException]:
    """Every failure recorded in this process so far, oldest first."""
    return list(_FAILURES)


def clear_failures() -> None:
    _FAILURES.clear()


def _recorded(method: Callable) -> Callable:
    def wrapper(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except Exception as exc:
            record_failure(exc)
            raise

    wrapper.__name__ = method.__name__
    wrapper.__doc__ = method.__doc__
    wrapper.__wrapped__ = method  # type: ignore[attr-defined]
    return wrapper


# --------------------------------------------------------------------------------------------
# Placeholders
# --------------------------------------------------------------------------------------------

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _rewrite_sql(
    sql: str,
    on_named: Callable[[str], str],
    on_qmark: Callable[[], str],
    on_literal: Optional[Callable[[str], str]] = None,
) -> str:
    """Walk ``sql`` and replace ``:name`` and ``?`` placeholders outside literals and comments."""
    out: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        c = sql[i]
        if c in ("'", '"'):
            j = i + 1
            while j < n:
                if sql[j] == c:
                    if j + 1 < n and sql[j + 1] == c:
                        j += 2
                        continue
                    break
                j += 1
            lit = sql[i:j + 1]
            out.append(on_literal(lit) if (on_literal and c == "'") else lit)
            i = j + 1
            continue
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            j = n if j < 0 else j
            out.append(sql[i:j])
            i = j
            continue
        if sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(sql[i:j])
            i = j
            continue
        if c == ":":
            if i + 1 < n and sql[i + 1] == ":":
                out.append("::")
                i += 2
                continue
            prev = sql[i - 1] if i else ""
            m = _NAME_RE.match(sql, i + 1)
            if m and not (prev.isalnum() or prev in "_\\"):
                out.append(on_named(m.group(0)))
                i = m.end()
                continue
        if c == "?":
            if i + 1 < n and sql[i + 1].isdigit():
                raise ValueError("numbered ?N placeholders are not supported; use ? or :name")
            out.append(on_qmark())
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _positional(sql: str, params: Any) -> tuple[str, list]:
    """For SQLite/D1: return SQL with ``?``/``?N`` placeholders and a positional value list."""
    if params is None:
        params = []
    if isinstance(params, Mapping):
        order: dict[str, int] = {}

        def named(name: str) -> str:
            if name not in order:
                order[name] = len(order) + 1
            return f"?{order[name]}"

        def qmark() -> str:
            raise ValueError("cannot mix ? placeholders with a dict of named parameters")

        out_sql = _rewrite_sql(sql, named, qmark)
        missing = [k for k in order if k not in params]
        if missing:
            raise ValueError(f"missing SQL parameters: {missing}")
        values = [params[k] for k in order]
    else:
        values = list(params)
        count = 0

        def named(name: str) -> str:
            raise ValueError(f"named placeholder :{name} needs a dict of parameters")

        def qmark() -> str:
            nonlocal count
            count += 1
            return "?"

        out_sql = _rewrite_sql(sql, named, qmark) if values else sql
        if values and count != len(values):
            raise ValueError(f"SQL has {count} ? placeholders but {len(values)} parameters were given")
    return out_sql, [to_db_value(v) for v in values]


def _sqlalchemy_named(sql: str, params: Any) -> tuple[str, dict]:
    """For Postgres: SQL for sqlalchemy.text() with ``:name`` placeholders and a dict."""
    escape = lambda lit: lit.replace(":", "\\:")  # noqa: E731 - literal colons are not binds
    if params is None or isinstance(params, Mapping):
        params = dict(params or {})
        return _rewrite_sql(sql, lambda name: f":{name}", lambda: "?", escape), params
    values = list(params)
    count = 0

    def qmark() -> str:
        nonlocal count
        count += 1
        return f":p{count}"

    def named(name: str) -> str:
        raise ValueError(f"named placeholder :{name} needs a dict of parameters")

    out_sql = _rewrite_sql(sql, named, qmark, escape)
    if count != len(values):
        raise ValueError(f"SQL has {count} ? placeholders but {len(values)} parameters were given")
    return out_sql, {f"p{k + 1}": v for k, v in enumerate(values)}


def _ident(name: str) -> str:
    if not isinstance(name, str) or not _IDENT_RE.match(name):
        raise ValueError(f"not a plain SQL identifier: {name!r}")
    return f'"{name}"'


# --------------------------------------------------------------------------------------------
# Value conversion (R8)
# --------------------------------------------------------------------------------------------

READ_COERCIONS: dict[str, str] = {
    "start_date": "datetime",
    "neutral_site": "bool",
    "conference_game": "bool",
    "grass": "bool",
    "dome": "bool",
    "logos": "json_list",
    "alternatenames": "json_list",
    "rating": "float",
    "alpha": "float",
    "latitude": "float",
    "longitude": "float",
    "elevation": "float",
}


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)) and math.isnan(value):
        return True
    if isinstance(value, np.datetime64) and np.isnat(value):
        return True
    return False


def _format_datetime(value: Any) -> str:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    text = ts.strftime(START_DATE_FORMAT)
    if not _START_DATE_RE.match(text):
        raise ValueError(f"datetime {value!r} did not format as YYYY-MM-DD HH:MM:SS: {text!r}")
    return text


def _json_native(value: Any) -> Any:
    if _is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_native(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _json_native(v) for k, v in value.items()}
    if isinstance(value, (_dt.datetime, pd.Timestamp, np.datetime64)):
        return _format_datetime(value)
    return value


def to_db_value(value: Any, column: Optional[str] = None) -> Any:
    """Convert one Python/numpy/pandas value into what D1 stores (int, float, str or None)."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return json.dumps(_json_native(value), allow_nan=False)
    if isinstance(value, Mapping):
        return json.dumps(_json_native(value), allow_nan=False)
    if _is_missing(value):
        return None
    if column == "start_date":
        text = _format_datetime(value) if isinstance(value, str) else to_db_value(value)
        if not isinstance(text, str) or not _START_DATE_RE.match(text):
            raise ValueError(f"start_date must be stored as 'YYYY-MM-DD HH:MM:SS', got {value!r}")
        return text
    if isinstance(value, (bool, np.bool_)):
        return 1 if value else 0
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isinf(f):
            raise ValueError(f"cannot store an infinite float: {value!r}")
        return f
    if isinstance(value, str):
        return value
    if isinstance(value, (_dt.datetime, pd.Timestamp, np.datetime64)):
        return _format_datetime(value)
    if isinstance(value, _dt.date):
        return value.isoformat()
    raise TypeError(f"cannot store a value of type {type(value).__name__}: {value!r}")


def _coerce_bool(series: pd.Series) -> pd.Series:
    values = [None if _is_missing(v) else bool(v) for v in series]
    return pd.Series(values, index=series.index, name=series.name)


def _coerce_json_list(series: pd.Series) -> pd.Series:
    values = []
    for v in series:
        if _is_missing(v):
            values.append(None)
        elif isinstance(v, str):
            values.append(json.loads(v))
        else:
            values.append(v)
    return pd.Series(values, index=series.index, name=series.name, dtype=object)


def _coerce_datetime(series: pd.Series) -> pd.Series:
    values = [None if _is_missing(v) else v for v in series]
    return pd.Series(
        pd.to_datetime(pd.Series(values, dtype=object), format=START_DATE_FORMAT),
        index=series.index,
        name=series.name,
    ).astype("datetime64[ns]")


def frame_from_raw(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> pd.DataFrame:
    """Build the DataFrame a caller gets from a ``/raw`` result, coercing by column name."""
    columns = list(columns)
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame.from_records([list(r) for r in rows], columns=columns, coerce_float=True)
    for position, name in enumerate(columns):
        kind = READ_COERCIONS.get(name)
        if kind is None:
            continue
        series = df.iloc[:, position]
        if kind == "datetime":
            new = _coerce_datetime(series)
        elif kind == "bool":
            new = _coerce_bool(series)
        elif kind == "json_list":
            new = _coerce_json_list(series)
        else:
            new = pd.to_numeric(series).astype(float)
        df.isetitem(position, new)
    return df


def _normalize_rows(rows: Any) -> tuple[list[str], list[list[Any]]]:
    """DataFrame or list of dicts -> (columns, raw value lists)."""
    if isinstance(rows, pd.DataFrame):
        columns = [str(c) for c in rows.columns]
        return columns, [list(t) for t in rows.itertuples(index=False, name=None)]
    rows = list(rows or [])
    if not rows:
        return [], []
    columns = list(rows[0].keys())
    key_set = set(columns)
    for r in rows:
        if set(r.keys()) != key_set:
            raise ValueError("every row passed to upsert/replace_rows must have the same keys")
    return columns, [[r[c] for c in columns] for r in rows]


# --------------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------------


class Backend:
    """Interface shared by every backend. See the module docstring for semantics."""

    name = "abstract"

    def read_df(self, sql: str, params: Any = None) -> pd.DataFrame:
        raise NotImplementedError

    def execute(self, sql: str, params: Any = None, idempotent: bool = False) -> int:
        raise NotImplementedError

    def upsert(self, table: str, rows: Any, conflict_cols: Sequence[str], idempotent: bool = True) -> int:
        raise NotImplementedError

    def replace_rows(self, table: str, where_sql: str, where_params: Any, rows: Any,
                     idempotent: bool = True) -> int:
        raise NotImplementedError

    def check_columns(self, table: str, columns: Iterable[str]) -> None:
        raise NotImplementedError

    def usage(self) -> dict:
        raise NotImplementedError

    def close(self) -> None:
        pass


def _missing_columns_error(table: str, present: Iterable[str], wanted: Iterable[str]) -> None:
    present = list(present)
    if not present:
        raise DatabaseSchemaError(f"no such table: {table}")
    missing = [c for c in wanted if c not in set(present)]
    if missing:
        raise DatabaseSchemaError(f"table {table} has no column named {', '.join(missing)}")


class _SQLiteFamilyBackend(Backend):
    """Shared logic for D1 and local SQLite: both talk to a client with D1Client's interface."""

    def __init__(self, client: Any, *, sleep: Callable[[float], None] = time.sleep,
                 unit_attempts: int = 3, unit_backoff: float = 2.0):
        self.client = client
        self._sleep = sleep
        self.unit_attempts = unit_attempts
        self.unit_backoff = unit_backoff

    @_recorded
    def read_df(self, sql: str, params: Any = None) -> pd.DataFrame:
        sql2, values = _positional(sql, params)
        result = self.client.query(sql2, values, idempotent=True)
        return frame_from_raw(result["columns"], result["rows"])

    @_recorded
    def execute(self, sql: str, params: Any = None, idempotent: bool = False) -> int:
        sql2, values = _positional(sql, params)
        result = self.client.query(sql2, values, idempotent=idempotent)
        return int(result["meta"].get("changes") or 0)

    def _insert_statements(self, table: str, columns: list[str], values: list[list[Any]],
                           conflict_cols: Optional[Sequence[str]]) -> list[dict]:
        if not columns:
            return []
        if len(columns) > MAX_PARAMS_PER_STATEMENT:
            raise ValueError(f"{len(columns)} columns exceed {MAX_PARAMS_PER_STATEMENT} parameters")
        col_sql = ", ".join(_ident(c) for c in columns)
        tail = ""
        if conflict_cols is not None:
            conflict_cols = list(conflict_cols)
            unknown = [c for c in conflict_cols if c not in columns]
            if not conflict_cols or unknown:
                raise ValueError(f"conflict columns {conflict_cols} must be among the row columns")
            updates = [c for c in columns if c not in conflict_cols]
            target = ", ".join(_ident(c) for c in conflict_cols)
            if updates:
                sets = ", ".join(f"{_ident(c)} = excluded.{_ident(c)}" for c in updates)
                tail = f" ON CONFLICT ({target}) DO UPDATE SET {sets}"
            else:
                tail = f" ON CONFLICT ({target}) DO NOTHING"
        per_statement = MAX_PARAMS_PER_STATEMENT // len(columns)
        placeholder = "(" + ", ".join("?" for _ in columns) + ")"
        statements = []
        for start in range(0, len(values), per_statement):
            chunk = values[start:start + per_statement]
            params: list[Any] = []
            for row in chunk:
                params.extend(to_db_value(v, c) for c, v in zip(columns, row))
            sql = (f"INSERT INTO {_ident(table)} ({col_sql}) VALUES "
                   + ", ".join(placeholder for _ in chunk) + tail)
            statements.append({"sql": sql, "params": params})
        return statements

    def _send(self, statements: list[dict], idempotent: bool) -> None:
        for start in range(0, len(statements), MAX_BATCH_STATEMENTS):
            self.client.batch(statements[start:start + MAX_BATCH_STATEMENTS], idempotent=idempotent)

    @_recorded
    def upsert(self, table: str, rows: Any, conflict_cols: Sequence[str], idempotent: bool = True) -> int:
        columns, values = _normalize_rows(rows)
        if not values:
            return 0
        self._send(self._insert_statements(table, columns, values, conflict_cols), idempotent)
        return len(values)

    @_recorded
    def replace_rows(self, table: str, where_sql: str, where_params: Any, rows: Any,
                     idempotent: bool = True) -> int:
        columns, values = _normalize_rows(rows)
        where2, where_values = _positional(where_sql, where_params)
        statements = [{"sql": f"DELETE FROM {_ident(table)} WHERE {where2}", "params": where_values}]
        statements += self._insert_statements(table, columns, values, None)
        attempts = self.unit_attempts if idempotent else 1
        for attempt in range(1, attempts + 1):
            try:
                # Each request is sent un-retried: a retry repeats the whole unit from the DELETE.
                self._send(statements, idempotent=False)
                return len(values)
            except DatabaseTransientError:
                if attempt == attempts:
                    raise
                self._sleep(self.unit_backoff * (2 ** (attempt - 1)))
        return len(values)  # pragma: no cover

    @_recorded
    def check_columns(self, table: str, columns: Iterable[str]) -> None:
        result = self.client.query(f"PRAGMA table_info({_ident(table)})", [], idempotent=True)
        name_idx = result["columns"].index("name") if "name" in result["columns"] else 1
        _missing_columns_error(table, [r[name_idx] for r in result["rows"]], list(columns))

    def usage(self) -> dict:
        return {"backend": self.name, **self.client.usage}


class D1Backend(_SQLiteFamilyBackend):
    name = "d1"

    def __init__(self, client: Optional[D1Client] = None, **kwargs):
        if client is None:
            env = {k: os.getenv(k) for k in ("CF_ACCOUNT_ID", "CF_D1_DATABASE_ID", "CF_D1_API_TOKEN")}
            missing = [k for k, v in env.items() if not v]
            if missing:
                raise DatabaseError(f"DB_BACKEND=d1 needs environment variables: {', '.join(missing)}")
            client = D1Client(env["CF_ACCOUNT_ID"], env["CF_D1_DATABASE_ID"], env["CF_D1_API_TOKEN"])
        super().__init__(client, **kwargs)


def _js_number(value: Any) -> Any:
    """Serialize like D1's JavaScript runtime: a whole-number float comes back as an integer."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 2 ** 53:
        return int(value)
    return value


_NUMBERED_RE = re.compile(r"\?\d")


def _sqlite_bindings(sql: str, params: list) -> Any:
    """Python's sqlite3 wants ?N placeholders bound by mapping ({"1": v}); D1 takes a list."""
    if params and _NUMBERED_RE.search(sql):
        return {str(i + 1): v for i, v in enumerate(params)}
    return params


class LocalSQLiteClient:
    """A D1Client stand-in backed by sqlite3, speaking the same ``/raw`` JSON shapes.

    A batch runs in one transaction (all-or-nothing); D1's REST batch atomicity is unverified.
    meta.rows_read is the number of rows returned and meta.rows_written the rows changed --
    approximations of D1's counters, which also count scanned rows and index writes.
    """

    def __init__(self, path: str = ":memory:", schema_sql: Optional[str] = None):
        self.conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        if schema_sql:
            self.conn.executescript(schema_sql)
        self.usage = {"requests": 0, "retries": 0, "rows_read": 0, "rows_written": 0}

    def query(self, sql: str, params: Sequence[Any] | None = None, *, idempotent: bool = False) -> dict:
        results = self._post({"sql": sql, "params": list(params or [])})
        return results[-1]

    def batch(self, statements: Iterable[dict], *, idempotent: bool = False) -> list[dict]:
        body = [{"sql": s["sql"], "params": list(s.get("params") or [])} for s in statements]
        if not body:
            return []
        return self._post({"batch": body})

    def _post(self, body: dict) -> list[dict]:
        body = json.loads(json.dumps(body, allow_nan=False))  # what goes over the wire
        statements = body["batch"] if "batch" in body else [body]
        for st in statements:
            validate_statement(st["sql"], st["params"])
        self.usage["requests"] += 1
        out = []
        try:
            self.conn.execute("BEGIN")
            for st in statements:
                cur = self.conn.execute(st["sql"], _sqlite_bindings(st["sql"], st["params"]))
                columns = [d[0] for d in cur.description] if cur.description else []
                rows = [[_js_number(v) for v in r] for r in cur.fetchall()] if cur.description else []
                changes = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
                out.append({
                    "success": True,
                    "results": {"columns": columns, "rows": rows},
                    "meta": {"rows_read": len(rows), "rows_written": changes, "changes": changes},
                })
            self.conn.execute("COMMIT")
        except sqlite3.Error as exc:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            mapped = classify_error_message(str(exc)) or DatabaseError
            raise mapped(f"SQLite error: {exc}") from exc
        payload = json.loads(json.dumps({"success": True, "errors": [], "messages": [], "result": out}))
        results = parse_raw_response(payload)
        for r in results:
            self.usage["rows_read"] += int(r["meta"].get("rows_read") or 0)
            self.usage["rows_written"] += int(r["meta"].get("rows_written") or 0)
        return results


class LocalSQLiteBackend(_SQLiteFamilyBackend):
    """In-process SQLite with database/schema/d1.sql loaded. For tests and local experiments."""

    name = "local"

    def __init__(self, path: str = ":memory:", *, load_schema: bool = True,
                 schema_path: Path | str = SCHEMA_PATH, **kwargs):
        schema = Path(schema_path).read_text() if load_schema else None
        client = LocalSQLiteClient(path, schema)
        self._conn = client.conn
        super().__init__(client, **kwargs)

    @property
    def connection(self) -> sqlite3.Connection:
        """The raw sqlite3 connection, for test setup and assertions only."""
        return self._conn

    def close(self) -> None:
        self._conn.close()


def postgres_url() -> str:
    """Today's connection string, built after load_dotenv() exactly as every call site did."""
    return (
        f"postgresql+psycopg2://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}"
        f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
        "?sslmode=require"
    )


def _schema_errors() -> tuple:
    from sqlalchemy.exc import CompileError, NoSuchTableError, ProgrammingError  # type: ignore
    return (CompileError, ProgrammingError, NoSuchTableError)


def _pg_mapped(method: Callable) -> Callable:
    """Turn the SQLAlchemy errors main.py treated as a schema mismatch into DatabaseSchemaError,
    OperationalError (connection lost, timeout) into DatabaseTransientError and any other DBAPI
    error into DatabaseError."""
    def wrapper(*args, **kwargs):
        from sqlalchemy.exc import DBAPIError, OperationalError  # type: ignore
        try:
            return method(*args, **kwargs)
        except DatabaseError:
            raise
        except _schema_errors() as exc:  # before DBAPIError: ProgrammingError is one
            raise DatabaseSchemaError(f"{type(exc).__name__}: {exc}") from exc
        except OperationalError as exc:
            raise DatabaseTransientError(f"{type(exc).__name__}: {exc}") from exc
        except DBAPIError as exc:
            raise DatabaseError(f"{type(exc).__name__}: {exc}") from exc

    wrapper.__name__ = method.__name__
    wrapper.__doc__ = method.__doc__
    return wrapper


class PostgresBackend(Backend):
    """Supabase Postgres through SQLAlchemy + psycopg2, behaving exactly as the old call sites."""

    name = "postgres"

    def __init__(self, url: Optional[str] = None, engine: Any = None):
        self._url = url
        self._engine = engine
        self._usage = {"requests": 0, "retries": 0, "rows_read": 0, "rows_written": 0}

    @property
    def engine(self):
        if self._engine is None:
            from sqlalchemy import create_engine  # type: ignore
            from sqlalchemy.pool import NullPool  # type: ignore
            if self._url is None:
                from dotenv import load_dotenv  # type: ignore
                load_dotenv()
                self._url = postgres_url()
            # NullPool: every call opens and closes its own connection, as every call site did
            # before (create_engine + dispose per call). A pooled connection held across a long
            # model solve could be dropped by Supabase's pooler and fail the next query.
            self._engine = create_engine(self._url, poolclass=NullPool)
        return self._engine

    @_recorded
    @_pg_mapped
    def read_df(self, sql: str, params: Any = None) -> pd.DataFrame:
        self._usage["requests"] += 1
        if params is None:
            df = pd.read_sql_query(sql, self.engine)
        else:
            from sqlalchemy import text  # type: ignore
            sql2, bind = _sqlalchemy_named(sql, params)
            df = pd.read_sql_query(text(sql2), self.engine, params=bind)
        self._usage["rows_read"] += len(df)
        return df

    @_recorded
    @_pg_mapped
    def execute(self, sql: str, params: Any = None, idempotent: bool = False) -> int:
        from sqlalchemy import text  # type: ignore
        sql2, bind = _sqlalchemy_named(sql, params)
        self._usage["requests"] += 1
        with self.engine.begin() as conn:
            result = conn.execute(text(sql2), bind)
            count = max(int(result.rowcount or 0), 0)
        self._usage["rows_written"] += count
        return count

    def _table(self, table: str):
        from sqlalchemy import MetaData, Table  # type: ignore
        _ident(table)
        return Table(table, MetaData(), autoload_with=self.engine)

    @_recorded
    @_pg_mapped
    def upsert(self, table: str, rows: Any, conflict_cols: Sequence[str], idempotent: bool = True) -> int:
        from sqlalchemy.dialects.postgresql import insert  # type: ignore
        conflict_cols = list(conflict_cols)
        if isinstance(rows, pd.DataFrame):
            frame = rows.where(pd.notnull(rows), None)
            columns = list(frame.columns)
            records = [row.to_dict() for _, row in frame.iterrows()]
        else:
            columns, values = _normalize_rows(rows)
            records = [dict(zip(columns, v)) for v in values]
        if not records:
            return 0
        tbl = self._table(table)
        _missing_columns_error(table, [c.name for c in tbl.columns], columns)
        self._usage["requests"] += 1
        with self.engine.begin() as conn:
            for record in records:
                stmt = insert(tbl).values(**record)
                update = {c: getattr(stmt.excluded, c) for c in columns if c not in conflict_cols}
                if update:
                    stmt = stmt.on_conflict_do_update(index_elements=conflict_cols, set_=update)
                else:
                    stmt = stmt.on_conflict_do_nothing(index_elements=conflict_cols)
                conn.execute(stmt)
        self._usage["rows_written"] += len(records)
        return len(records)

    @_recorded
    @_pg_mapped
    def replace_rows(self, table: str, where_sql: str, where_params: Any, rows: Any,
                     idempotent: bool = True) -> int:
        from sqlalchemy import text  # type: ignore
        if isinstance(rows, pd.DataFrame):
            frame = rows.astype(object).where(pd.notnull(rows), None)
            records = frame.to_dict("records")
        else:
            columns, values = _normalize_rows(rows)
            records = [dict(zip(columns, v)) for v in values]
        tbl = self._table(table)
        where2, bind = _sqlalchemy_named(where_sql, where_params)
        self._usage["requests"] += 1
        with self.engine.begin() as conn:
            deleted = conn.execute(text(f"DELETE FROM {_ident(table)} WHERE {where2}"), bind)
            if records:
                conn.execute(tbl.insert(), records)
        self._usage["rows_written"] += max(int(deleted.rowcount or 0), 0) + len(records)
        return len(records)

    @_recorded
    @_pg_mapped
    def check_columns(self, table: str, columns: Iterable[str]) -> None:
        df = self.read_df.__wrapped__(  # type: ignore[attr-defined]
            self,
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = :t",
            {"t": table},
        )
        _missing_columns_error(table, df["column_name"].tolist() if len(df) else [], list(columns))

    def usage(self) -> dict:
        return {"backend": self.name, **self._usage}

    def close(self) -> None:
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None


# --------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------

_BACKEND: Optional[Backend] = None


def sort_rows(df: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Rows sorted by `by` in plain code-point order, the same on every backend.

    SQL ORDER BY on a text column is not portable: Supabase Postgres sorts with the
    en_US.UTF-8 collation (case- and punctuation-insensitive, e.g. "BYU" after "Buffalo")
    while SQLite/D1 sorts by binary order ("BYU" before "Ball State"). Measured on 2026
    teams: 23 of 138 schools land in different positions. Reads whose row order reaches
    the model or a published payload call this after read_df so both backends feed the
    same order. Stable sort, index reset."""
    if df.empty:
        return df.reset_index(drop=True)
    return df.sort_values(list(by), kind="mergesort").reset_index(drop=True)


def get_backend() -> Backend:
    """The process-wide backend, built on first use from DB_BACKEND (postgres|d1)."""
    global _BACKEND
    if _BACKEND is None:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv()
        choice = (os.getenv("DB_BACKEND") or "postgres").strip().lower()
        if choice == "postgres":
            _BACKEND = PostgresBackend()
        elif choice == "d1":
            _BACKEND = D1Backend()
        else:
            raise DatabaseError(f"DB_BACKEND must be 'postgres' or 'd1', got {choice!r}")
    return _BACKEND


def set_backend(backend: Optional[Backend]) -> None:
    """Install a backend (tests: ``set_backend(LocalSQLiteBackend())``); None resets."""
    global _BACKEND
    _BACKEND = backend


def reset_backend() -> None:
    """Close and forget the current backend so the next get_backend() re-reads DB_BACKEND."""
    global _BACKEND
    if _BACKEND is not None:
        _BACKEND.close()
    _BACKEND = None


def read_df(sql: str, params: Any = None) -> pd.DataFrame:
    return get_backend().read_df(sql, params)


def execute(sql: str, params: Any = None, idempotent: bool = False) -> int:
    return get_backend().execute(sql, params, idempotent=idempotent)


def upsert(table: str, rows: Any, conflict_cols: Sequence[str], idempotent: bool = True) -> int:
    return get_backend().upsert(table, rows, conflict_cols, idempotent=idempotent)


def replace_rows(table: str, where_sql: str, where_params: Any, rows: Any, idempotent: bool = True) -> int:
    return get_backend().replace_rows(table, where_sql, where_params, rows, idempotent=idempotent)


def check_columns(table: str, columns: Iterable[str]) -> None:
    return get_backend().check_columns(table, columns)


def usage() -> dict:
    return get_backend().usage()
