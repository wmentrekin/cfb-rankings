"""The database seam: every read and write of the pipeline's database goes through here.

The database is Cloudflare D1, reached over its REST ``/raw`` endpoint (database/d1_client.py)
and configured by ``CF_ACCOUNT_ID``, ``CF_D1_DATABASE_ID`` and ``CF_D1_API_TOKEN`` (read after
``load_dotenv()``). ``get_backend()`` builds that backend on first use. The schema lives in
database/schema/d1.sql.

``LocalSQLiteBackend`` is a second backend for tests: an in-process sqlite3 database loaded with
database/schema/d1.sql. It sends every parameter and result through ``json.dumps``/``json.loads``
in the same ``/raw`` response shape the D1 backend parses (and serializes whole-number floats
the way D1's JavaScript runtime does, as ``3`` not ``3.0``), so tests exercise the real
conversion code. ``bind_numbers_as_real=True`` also binds every number parameter as a float,
as D1 does. Tests install one with ``set_backend(LocalSQLiteBackend())``.

Public API (methods on every backend; the module-level functions of the same name call
``get_backend()``)::

    read_df(sql, params=None) -> pandas.DataFrame
    execute(sql, params=None, idempotent=False) -> int            # rows changed
    upsert(table, rows, conflict_cols, idempotent=True) -> int    # rows sent
    replace_rows(table, where_sql, where_params, rows, idempotent=True) -> int  # rows inserted
    check_columns(table, columns) -> None                         # raises DatabaseSchemaError
    usage() -> dict                                               # requests, retries, rows_read, rows_written

Parameters: write ``:name`` placeholders with a dict, or ``?`` placeholders with a list/tuple.
D1 only accepts positional binding, so ``:name`` is rewritten to ``?N``. Placeholders inside
quoted strings and comments are left alone. The SQL is SQLite's dialect.

``rows`` for upsert/replace_rows is a DataFrame or a list of dicts with identical keys.

Value conversion:

* Reads coerce by OUTPUT COLUMN NAME (``READ_COERCIONS``): ``start_date`` -> naive-UTC
  datetime64; ``neutral_site``, ``conference_game``, ``grass``, ``dome`` -> bool (NULL stays
  None, giving an object column); ``logos``, ``alternatenames`` -> list (NULL stays None,
  ``'[]'`` stays ``[]``); ``rating``, ``alpha``, ``latitude``, ``longitude``, ``elevation`` ->
  float. So alias a computed column to one of these names only if it has that type. An empty
  result keeps its columns and is left uncoerced (object columns).
* Writes (``to_db_value``): numpy/pandas scalars -> plain Python; NaN/NaT/pd.NA/None -> NULL;
  bool -> 0/1; list/tuple/ndarray -> JSON text; datetimes -> 'YYYY-MM-DD HH:MM:SS' in naive UTC
  (tz-aware values converted to UTC first). Any value written to a ``start_date`` column must end
  up in exactly that format (strings are parsed), or ValueError is raised before sending.
* Numbers bound to TEXT columns are sent as text. D1 binds every JSON number parameter as a
  REAL, so an int written into a TEXT-affinity column (``teams.zip``,
  ``games.playoff_bracket_slot``) would be stored as ``'30332.0'``. upsert and replace_rows
  convert a number in a TEXT-affinity column to its text form first (``30332`` and ``30332.0``
  both become ``'30332'``, ``1.5`` becomes ``'1.5'``). execute does the same for parameters it
  can tie to a column of the statement's table: an UPDATE/INSERT/DELETE whose parameters appear
  as ``col = ?`` / ``col = :name`` (any comparison operator) or in an ``INSERT INTO t (cols)
  VALUES (...)`` list. Column types come from database/schema/d1.sql (parsed once per process)
  for the tables it declares, and from ``PRAGMA table_info`` -- once per table per backend
  instance, only when a number is about to be bound -- for any other table. INTEGER and REAL
  columns are never touched.

Retries: reads are always retried on transient errors (a SELECT is safe to repeat). Writes are
retried only when the caller says the call is idempotent (``idempotent=True``, the default for
upsert and replace_rows). replace_rows is retried as a whole unit -- the DELETE and every insert
again -- never one request in the middle of it.

Errors: every backend raises ``DatabaseSchemaError`` for a missing table or column,
``DatabaseQuotaError`` for an exhausted D1 plan limit, and ``DatabaseTransientError``/
``DatabaseError`` otherwise. Errors raised before the database is reached -- ValueError for bad
parameters or values -- are not mapped. Every exception that escapes a backend method is also
appended to a module-level failure log (``record_failure``/``failures``), so an entry point can
print a DB_FAILURE marker at the end of a run even if a caller swallowed the exception.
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
    "Backend", "D1Backend", "LocalSQLiteBackend", "LocalSQLiteClient",
    "DatabaseError", "DatabaseSchemaError", "DatabaseQuotaError", "DatabaseTransientError",
    "get_backend", "set_backend", "reset_backend",
    "read_df", "execute", "upsert", "replace_rows", "check_columns", "usage",
    "record_failure", "failures", "clear_failures",
    "to_db_value", "number_as_text", "column_affinity", "schema_text_columns", "frame_from_raw", "READ_COERCIONS", "SCHEMA_PATH", "DB_FAILURE_MARKER",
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


def _ident(name: str) -> str:
    if not isinstance(name, str) or not _IDENT_RE.match(name):
        raise ValueError(f"not a plain SQL identifier: {name!r}")
    return f'"{name}"'


# --------------------------------------------------------------------------------------------
# Numbers bound to TEXT columns
# --------------------------------------------------------------------------------------------


def column_affinity(declared_type: Optional[str]) -> str:
    """SQLite's type affinity for a declared column type (sqlite.org/datatype3.html, 3.1)."""
    d = (declared_type or "").upper()
    if "INT" in d:
        return "INTEGER"
    if "CHAR" in d or "CLOB" in d or "TEXT" in d:
        return "TEXT"
    if "BLOB" in d or not d:
        return "BLOB"
    if "REAL" in d or "FLOA" in d or "DOUB" in d:
        return "REAL"
    return "NUMERIC"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def number_as_text(value: Any) -> Any:
    """A number's text form for a TEXT column: 30332 and 30332.0 -> '30332', 1.5 -> '1.5'.

    Anything that is not an int or float (already converted by to_db_value) is returned as is.
    """
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if _is_number(value):
        return str(value)
    return value


_SCHEMA_TEXT_COLUMNS: Optional[dict[str, frozenset[str]]] = None


def schema_text_columns() -> dict[str, frozenset[str]]:
    """{table: its TEXT-affinity columns} for every table in database/schema/d1.sql.

    Read once per process by loading the file into a scratch in-memory SQLite database and
    asking it (PRAGMA table_info), so SQLite itself applies the affinity rules."""
    global _SCHEMA_TEXT_COLUMNS
    if _SCHEMA_TEXT_COLUMNS is None:
        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(SCHEMA_PATH.read_text())
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            _SCHEMA_TEXT_COLUMNS = {
                t: frozenset(r[1] for r in conn.execute(f"PRAGMA table_info({_ident(t)})")
                             if column_affinity(r[2]) == "TEXT")
                for t in tables
            }
        finally:
            conn.close()
    return _SCHEMA_TEXT_COLUMNS


_TAG = "\x00"
_TAGGED_RE = re.compile(r"\x00([NQ])([^\x00]*)\x00")
_WRITE_TABLE_RE = re.compile(
    r"^\s*(?:UPDATE(?:\s+OR\s+\w+)?|(?:INSERT(?:\s+OR\s+\w+)?|REPLACE)\s+INTO|DELETE\s+FROM)"
    r"\s+\"?([A-Za-z_][A-Za-z0-9_]*)\"?",
    re.I,
)
_COMPARISON_RE = re.compile(
    r"\"?([A-Za-z_][A-Za-z0-9_]*)\"?\s*(?:==|=|!=|<>|<=|>=|<|>|\bIS\s+NOT\b|\bIS\b)\s*"
    r"\x00([NQ])([^\x00]*)\x00",
    re.I,
)
_INSERT_COLUMNS_RE = re.compile(
    r"\bINTO\s+\"?[A-Za-z_][A-Za-z0-9_]*\"?\s*\(([^()]*)\)\s*VALUES\b", re.I)
_TUPLE_RE = re.compile(r"\(([^()]*)\)")


def _param_columns(sql: str, params: Any, table: Optional[str] = None
                   ) -> tuple[Optional[str], dict[Any, str]]:
    """Which column each parameter of ``sql`` is bound against, where that is plain to see.

    Returns ``(table, {key: column})`` -- key is the dict key for ``:name`` parameters or the
    list index for ``?`` -- for an UPDATE, INSERT, REPLACE or DELETE statement (or, with
    ``table`` given, any SQL fragment such as a WHERE clause). A parameter counts when it is
    compared with a column (``col = ?``, ``col <> :x`` ...) or sits in an
    ``INSERT INTO t (cols) VALUES (...)`` tuple. Anything else is left out, never guessed: in
    particular ``? = col``, ``col IN (?, ...)``, ``LIKE ?`` and a column wrapped in a function
    (``substr(zip, 1, 3) = ?``) are not mapped, so a number there is still bound as REAL.
    """
    count = 0

    def qmark() -> str:
        nonlocal count
        count += 1
        return f"{_TAG}Q{count - 1}{_TAG}"

    try:
        tagged = _rewrite_sql(sql, lambda name: f"{_TAG}N{name}{_TAG}", qmark)
    except ValueError:
        return None, {}  # _positional raises the same error with the full message
    if table is None:
        m = _WRITE_TABLE_RE.match(tagged)
        if not m:
            return None, {}
        table = m.group(1)

    def key(kind: str, raw: str) -> Any:
        return raw if kind == "N" else int(raw)

    mapping: dict[Any, str] = {}
    for m in _COMPARISON_RE.finditer(tagged):
        mapping.setdefault(key(m.group(2), m.group(3)), m.group(1))
    m = _INSERT_COLUMNS_RE.search(tagged)
    if m:
        columns = [c.strip().strip('"') for c in m.group(1).split(",")]
        for tup in _TUPLE_RE.finditer(tagged, m.end()):
            items = [i.strip() for i in tup.group(1).split(",")]
            if len(items) != len(columns):
                continue
            for column, item in zip(columns, items):
                t = _TAGGED_RE.fullmatch(item)
                if t:
                    mapping.setdefault(key(t.group(1), t.group(2)), column)
    return table, mapping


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
        # Tables not in d1.sql -> their TEXT-affinity columns, from PRAGMA (see _text_columns).
        self._text_cols: dict[str, frozenset[str]] = {}

    # -- numbers bound to TEXT columns ---------------------------------------------------------

    def _text_columns(self, table: str) -> frozenset[str]:
        """The TEXT-affinity columns of ``table``.

        Tables declared in database/schema/d1.sql (every table the pipeline writes) come from
        that file, parsed once per process, so no request is spent on them. Any other table is
        looked up with PRAGMA table_info, once per backend instance."""
        known = schema_text_columns()
        if table in known:
            return known[table]
        if table not in self._text_cols:
            result = self.client.query(f"PRAGMA table_info({_ident(table)})", [], idempotent=True)
            cols = result["columns"]
            name_idx = cols.index("name") if "name" in cols else 1
            type_idx = cols.index("type") if "type" in cols else 2
            if not result["rows"]:
                return frozenset()  # no such table (yet): not cached, the write itself will say
            self._text_cols[table] = frozenset(
                r[name_idx] for r in result["rows"] if column_affinity(r[type_idx]) == "TEXT")
        return self._text_cols[table]

    def _text_safe_params(self, sql: str, params: Any, table: Optional[str] = None) -> Any:
        """``params`` with every number that ``sql`` binds to a TEXT column turned into text.

        D1 binds each JSON number as a REAL, so 30332 sent to a TEXT column is stored as
        '30332.0'. Only parameters _param_columns can tie to a column are changed; the schema
        is only read when one of them is a number."""
        if params is None or isinstance(params, (str, bytes)) or len(params) == 0:
            return params
        table, mapping = _param_columns(sql, params, table)
        if not table or not mapping:
            return params
        named = isinstance(params, Mapping)
        out: Any = dict(params) if named else list(params)

        def converted(k: Any) -> Any:
            if named and k not in out or not named and not (isinstance(k, int) and k < len(out)):
                return None
            try:
                return to_db_value(out[k])
            except (TypeError, ValueError):
                return None  # _positional raises it properly

        numeric = {k: col for k, col in mapping.items() if _is_number(converted(k))}
        if not numeric:
            return params
        text_cols = self._text_columns(table)
        for k, col in numeric.items():
            if col in text_cols:
                out[k] = number_as_text(converted(k))
        return out

    @_recorded
    def read_df(self, sql: str, params: Any = None) -> pd.DataFrame:
        sql2, values = _positional(sql, params)
        result = self.client.query(sql2, values, idempotent=True)
        return frame_from_raw(result["columns"], result["rows"])

    @_recorded
    def execute(self, sql: str, params: Any = None, idempotent: bool = False) -> int:
        sql2, values = _positional(sql, self._text_safe_params(sql, params))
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
        converted = [[to_db_value(v, c) for c, v in zip(columns, row)] for row in values]
        if any(_is_number(v) for row in converted for v in row):
            text_idx = [i for i, c in enumerate(columns) if c in self._text_columns(table)]
            for row in converted:
                for i in text_idx:
                    row[i] = number_as_text(row[i])
        statements = []
        for start in range(0, len(converted), per_statement):
            chunk = converted[start:start + per_statement]
            params: list[Any] = []
            for row in chunk:
                params.extend(row)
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
        where2, where_values = _positional(where_sql, self._text_safe_params(where_sql, where_params, table))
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
                raise DatabaseError(f"the D1 backend needs environment variables: {', '.join(missing)}")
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

    ``bind_numbers_as_real=True`` binds every number parameter as a float, which is what D1
    does with a JSON number (so 30332 bound into a TEXT column is stored as '30332.0').
    """

    def __init__(self, path: str = ":memory:", schema_sql: Optional[str] = None, *,
                 bind_numbers_as_real: bool = False):
        self.bind_numbers_as_real = bind_numbers_as_real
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
            if self.bind_numbers_as_real:
                st["params"] = [float(v) if _is_number(v) else v for v in st["params"]]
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
                 schema_path: Path | str = SCHEMA_PATH, bind_numbers_as_real: bool = False,
                 **kwargs):
        schema = Path(schema_path).read_text() if load_schema else None
        client = LocalSQLiteClient(path, schema, bind_numbers_as_real=bind_numbers_as_real)
        self._conn = client.conn
        super().__init__(client, **kwargs)

    @property
    def connection(self) -> sqlite3.Connection:
        """The raw sqlite3 connection, for test setup and assertions only."""
        return self._conn

    def close(self) -> None:
        self._conn.close()


# --------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------

_BACKEND: Optional[Backend] = None


def sort_rows(df: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Rows sorted by `by` in plain code-point order (e.g. "BYU" before "Ball State").

    Reads whose row order reaches the model or a published payload call this after read_df,
    so that order is fixed in code rather than left to the SQL's ORDER BY collation (the
    pre-D1 database sorted text case-insensitively, which put 23 of 138 schools in different
    positions). Stable sort, index reset."""
    if df.empty:
        return df.reset_index(drop=True)
    return df.sort_values(list(by), kind="mergesort").reset_index(drop=True)


def get_backend() -> Backend:
    """The process-wide backend: Cloudflare D1, built on first use from the CF_* variables."""
    global _BACKEND
    if _BACKEND is None:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv()
        _BACKEND = D1Backend()
    return _BACKEND


def set_backend(backend: Optional[Backend]) -> None:
    """Install a backend (tests: ``set_backend(LocalSQLiteBackend())``); None resets."""
    global _BACKEND
    _BACKEND = backend


def reset_backend() -> None:
    """Close and forget the current backend so the next get_backend() builds a fresh one."""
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
