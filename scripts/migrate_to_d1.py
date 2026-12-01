"""
Copy the pipeline's tables between Supabase Postgres and Cloudflare D1, and prove the copy.

Run it from the `Manual - Migrate to D1` workflow (.github/workflows/migrate-to-d1.yml), which
holds the credentials. Both backends are built explicitly (PostgresBackend() and D1Backend());
DB_BACKEND is not read.

MODES
-----
  --probe         D1 only. In a scratch table `_migration_probe` (created, then dropped; no real
                  table is touched) measure what database/d1_client.py could not verify without
                  Cloudflare access: whether numbers and null bind as numbers and null, the
                  /raw response shape, the datetime('now') format, whether a 50-statement batch
                  and a ~89 KB statement are accepted, whether a batch is all-or-nothing (insert
                  a row, then a statement that fails at run time on a UNIQUE constraint, then
                  look for the row), and whether D1 parses float literals exactly. Prints a
                  `PROBE RESULT` block.
  (default)       Dry run: per table and season, the source row count, the rows already in the
                  target, and the projected D1 rows written. Writes nothing.
  --apply         The dry run, then (postgres-to-d1) apply database/schema/d1.sql statement by
                  statement and copy; then --verify. Refused when the projection exceeds
                  60,000 rows written unless --allow-over-budget.
  --verify        Compare row counts and a content hash per table and season on both sides.
                  Any difference prints MIGRATION_MISMATCH and exits non-zero.

  --direction postgres-to-d1 (default) or d1-to-postgres (the rollback, plan R4: copies D1's
  rows back into Postgres through PostgresBackend.replace_rows; requires --seasons).
  --seasons 2025,2026 restricts every mode to those seasons (default: every season present).

TABLES: games, teams, non_fbs_teams, ratings. Never ratings_test.

HOW A SEASON IS COPIED (plan R7: a re-copy replaces, never merges)
  For each (table, season) the target's rows for that season are deleted and the source's
  inserted. On D1 that is one DELETE plus LITERAL multi-row INSERT statements (values written
  into the SQL, no bound parameters, so D1's 100-parameter limit does not apply), each under
  90,000 bytes, sent through D1Client.batch in batches of at most 50 statements and at most
  MAX_BATCH_BYTES (~1 MB) of SQL, so one request stays well inside D1's 30 s limit. If a request
  fails transiently the whole (table, season) unit is resent from its DELETE, so a unit is
  idempotent. A batch may or may not be all-or-nothing on D1 (that is what --probe measures);
  the verify step that always follows an apply is what proves the result either way.

  Float values are written as an exact expression, (CAST(n AS REAL) / 2^k), not as repr(): the
  float is exactly n / 2^k, both operands are exactly representable, and IEEE division of exact
  operands with a representable quotient is exact. SQLite's decimal parser is not correctly
  rounded (measured on SQLite 3.45: about 1 in 10,000 random doubles read back one ulp off from
  their repr), which would make a copied rating differ from the source in the last bit.

WRITE BUDGET (plan R5)
  Projected D1 rows written for a (table, season) = rows x (1 + number of indexes on the table,
  counting the primary key). The index count is read from database/schema/d1.sql loaded into an
  in-memory SQLite (PRAGMA index_list), counting an INTEGER PRIMARY KEY as one even though
  SQLite stores it as the rowid -- a deliberately conservative estimate. Rows already in the
  target for that season are deleted first, and deletes are charged the same way. D1 Free
  allows 100,000 rows written per UTC day; --apply refuses above 60,000 per run. The script
  cannot see what was already written today: never run the initial copy and the cutover re-copy
  on the same UTC day.

VERIFY (content hash)
  Both sides are read with the same SELECT (the schema's columns, ORDER BY the primary key),
  then database.db.sort_rows on the primary-key columns (Postgres and SQLite sort text
  differently), and every value is normalised with database.db.to_db_value, then by the
  column's declared type (INTEGER -> int, REAL -> float, floats compared through repr). The
  normalised rows are hashed with SHA-256.

At the end the D1 usage counters (requests, rows_read, rows_written) are printed. Any database
error ends the run with DB_FAILURE and a non-zero exit.

USAGE
  python scripts/migrate_to_d1.py --probe
  python scripts/migrate_to_d1.py                                  # dry run, every season
  python scripts/migrate_to_d1.py --seasons 2014,2015 --apply
  python scripts/migrate_to_d1.py --seasons 2026 --verify
  python scripts/migrate_to_d1.py --direction d1-to-postgres --seasons 2026          # dry run
  python scripts/migrate_to_d1.py --direction d1-to-postgres --seasons 2026 --apply  # rollback

CREDENTIALS: DB_HOST/DB_NAME/DB_USER/DB_PASSWORD/DB_PORT (Postgres) and CF_ACCOUNT_ID,
CF_D1_DATABASE_ID, CF_D1_API_TOKEN (D1), from the environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

# Running this file directly only puts scripts/ on sys.path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database import db  # noqa: E402
from database.d1_client import DatabaseError, DatabaseTransientError  # noqa: E402
from database.db_failures import run_with_db_failure_check  # noqa: E402

TABLES = ("games", "teams", "non_fbs_teams", "ratings")
DIRECTIONS = ("postgres-to-d1", "d1-to-postgres")

WRITE_BUDGET = 60_000
MAX_STATEMENT_BYTES = 90_000
MAX_BATCH_STATEMENTS = 50
# Total SQL (UTF-8 bytes) in one batch request. 50 statements of up to 90 KB would be ~4.5 MB;
# ~1 MB keeps each request well inside D1's 30 s per-request limit. A single statement larger
# than this (cannot happen while MAX_STATEMENT_BYTES is smaller) is sent on its own.
MAX_BATCH_BYTES = 1_000_000
UNIT_ATTEMPTS = 3
UNIT_BACKOFF_SECONDS = 5.0

MISMATCH_MARKER = "MIGRATION_MISMATCH"
PROBE_TABLE = "_migration_probe"

MAX_SAFE_INTEGER = 2 ** 53
_POW2_62 = 2 ** 62


# --------------------------------------------------------------------------------------------
# Schema facts, read from database/schema/d1.sql
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TableInfo:
    name: str
    columns: tuple            # in schema order
    types: dict               # column -> declared type, upper case ("INTEGER", "REAL", "TEXT")
    pk: tuple                 # primary-key columns, in key order
    index_count: int          # indexes incl. the primary key (an INTEGER PRIMARY KEY counts as 1)

    @property
    def write_factor(self) -> int:
        """D1 rows written per row inserted or deleted: the row plus one entry per index."""
        return 1 + self.index_count


def schema_tables(schema_path: Path | str = db.SCHEMA_PATH) -> dict[str, TableInfo]:
    """TableInfo for every copied table, from the schema file loaded into in-memory SQLite."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(Path(schema_path).read_text())
        out = {}
        for table in TABLES:
            info = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            if not info:
                raise ValueError(f"table {table} is not in {schema_path}")
            columns = tuple(r[1] for r in info)
            types = {r[1]: (r[2] or "").upper() for r in info}
            pk = tuple(r[1] for r in sorted((r for r in info if r[5]), key=lambda r: r[5]))
            indexes = conn.execute(f'PRAGMA index_list("{table}")').fetchall()
            has_pk_index = any(r[3] == "pk" for r in indexes)
            count = len(indexes) + (1 if pk and not has_pk_index else 0)
            out[table] = TableInfo(table, columns, types, pk, count)
        return out
    finally:
        conn.close()


def split_sql_statements(text: str) -> list[str]:
    """Split a SQL script into statements: `--` comments dropped, `;` outside quotes ends one."""
    statements, current = [], []
    i, n = 0, len(text)
    quote = None
    while i < n:
        c = text[i]
        if quote:
            current.append(c)
            if c == quote:
                if i + 1 < n and text[i + 1] == quote:
                    current.append(text[i + 1])
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if c in ("'", '"'):
            quote = c
            current.append(c)
        elif text.startswith("--", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        elif c == ";":
            statement = "".join(current).strip()
            if statement:
                statements.append(statement)
            current = []
        else:
            current.append(c)
        i += 1
    tail = "".join(current).strip()
    if tail:
        statements.append(tail)
    return statements


# --------------------------------------------------------------------------------------------
# SQL literals
# --------------------------------------------------------------------------------------------

def float_literal(value: float) -> str:
    """An SQLite expression that evaluates to exactly `value` (see the module docstring)."""
    f = float(value)
    if math.isnan(f) or math.isinf(f):
        raise ValueError(f"cannot write a non-finite float: {value!r}")
    if f == 0.0:
        return "-0.0" if math.copysign(1.0, f) < 0 else "0.0"
    numerator, denominator = f.as_integer_ratio()
    if denominator == 1 and abs(numerator) >= 2 ** 63:
        # A whole number too big for an SQLite integer: odd mantissa times a power of two.
        shift = (abs(numerator) & -abs(numerator)).bit_length() - 1
        expr = f"CAST({numerator >> shift} AS REAL)"
        while shift > 0:
            step = min(shift, 62)
            expr += f" * {2 ** step}"
            shift -= step
        return f"({expr})"
    expr = f"CAST({numerator} AS REAL)"
    while denominator > 1:
        step = min(denominator, _POW2_62)
        expr += f" / {step}"
        denominator //= step
    return f"({expr})" if " / " in expr else expr


def sql_literal(value: Any, column: Optional[str] = None, decl_type: str = "") -> str:
    """One value as an SQLite literal. Normalised with database.db.to_db_value first, so NaN/NaT/
    pd.NA -> NULL, bool -> 0/1, list -> JSON text, datetime -> 'YYYY-MM-DD HH:MM:SS' and a
    start_date column must be in exactly that format. A whole-number float bound for an INTEGER
    column is written as an integer."""
    v = db.to_db_value(value, column)
    if v is None:
        return "NULL"
    if isinstance(v, bool):  # to_db_value already maps bools to 0/1; kept for direct callers
        return "1" if v else "0"
    if isinstance(v, int):
        if abs(v) >= MAX_SAFE_INTEGER:
            raise ValueError(f"integer {v} in column {column!r} is outside D1's safe range (|n| < 2**53)")
        return str(v)
    if isinstance(v, float):
        if "INT" in decl_type.upper() and v.is_integer():
            return sql_literal(int(v), column, decl_type)
        return float_literal(v)
    if isinstance(v, str):
        if "\x00" in v:
            raise ValueError(f"string in column {column!r} contains a NUL character")
        return "'" + v.replace("'", "''") + "'"
    raise TypeError(f"cannot write {type(v).__name__} as an SQL literal: {v!r}")


def insert_statements(info: TableInfo, rows: Iterable[Sequence[Any]],
                      max_bytes: Optional[int] = None) -> list[str]:
    """Literal multi-row INSERTs for `rows` (value lists in info.columns order), each statement
    under `max_bytes` (default MAX_STATEMENT_BYTES) bytes of UTF-8."""
    max_bytes = MAX_STATEMENT_BYTES if max_bytes is None else max_bytes
    prefix = (f'INSERT INTO "{info.name}" ('
              + ", ".join(f'"{c}"' for c in info.columns) + ") VALUES ")
    prefix_bytes = len(prefix.encode("utf-8"))
    statements: list[str] = []
    tuples: list[str] = []
    size = prefix_bytes
    for row in rows:
        literal = "(" + ", ".join(
            sql_literal(v, c, info.types.get(c, "")) for c, v in zip(info.columns, row)
        ) + ")"
        lit_bytes = len(literal.encode("utf-8"))
        if prefix_bytes + lit_bytes >= max_bytes:
            raise ValueError(f"one {info.name} row is {lit_bytes} bytes as SQL; the limit is {max_bytes}")
        if tuples and size + 2 + lit_bytes >= max_bytes:
            statements.append(prefix + ", ".join(tuples))
            tuples, size = [], prefix_bytes
        size += (2 if tuples else 0) + lit_bytes
        tuples.append(literal)
    if tuples:
        statements.append(prefix + ", ".join(tuples))
    return statements


# --------------------------------------------------------------------------------------------
# Reading and hashing
# --------------------------------------------------------------------------------------------

def _is_postgres(backend) -> bool:
    return isinstance(backend, db.PostgresBackend)


def table_exists(backend, table: str) -> bool:
    if _is_postgres(backend):
        df = backend.read_df(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = current_schema() AND table_name = :t", {"t": table})
    else:
        df = backend.read_df("SELECT name FROM sqlite_master WHERE type = 'table' AND name = :t", {"t": table})
    return len(df) > 0


def season_counts(backend, table: str) -> dict:
    """{season: row count} for `table` (a NULL season shows up under the key None)."""
    df = backend.read_df(f'SELECT season, COUNT(*) AS n FROM "{table}" GROUP BY season ORDER BY season')
    out = {}
    for season, n in zip(df["season"], df["n"]):
        key = None if season is None or (isinstance(season, float) and math.isnan(season)) else int(season)
        out[key] = int(n)
    return out


def read_season(backend, info: TableInfo, season: int):
    cols = ", ".join(f'"{c}"' for c in info.columns)
    order = ", ".join(f'"{c}"' for c in info.pk)
    df = backend.read_df(
        f'SELECT {cols} FROM "{info.name}" WHERE season = :season ORDER BY {order}',
        {"season": int(season)},
    )
    return db.sort_rows(df, list(info.pk))


def normalise_value(value: Any, column: str, decl_type: str) -> Any:
    """The value both sides are hashed by: db.to_db_value, then the declared type."""
    v = db.to_db_value(value, column)
    decl = decl_type.upper()
    if v is None or isinstance(v, str):
        return v
    if "INT" in decl and isinstance(v, float) and v.is_integer():
        return int(v)
    if any(t in decl for t in ("REAL", "FLOA", "DOUB")) and isinstance(v, (int, float)):
        return float(v)
    return v


def content_hash(info: TableInfo, df) -> str:
    h = hashlib.sha256()
    for row in df[list(info.columns)].itertuples(index=False, name=None):
        values = [normalise_value(v, c, info.types.get(c, "")) for c, v in zip(info.columns, row)]
        # json.dumps writes floats with repr, so a one-ulp difference changes the hash.
        h.update(json.dumps(values, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


# --------------------------------------------------------------------------------------------
# Copying
# --------------------------------------------------------------------------------------------

def _batches(statements: list[str], size: Optional[int] = None, max_bytes: Optional[int] = None):
    """Batches of at most `size` statements and at most `max_bytes` of SQL (a larger single
    statement goes alone), in order."""
    size = MAX_BATCH_STATEMENTS if size is None else size
    max_bytes = MAX_BATCH_BYTES if max_bytes is None else max_bytes
    batch, total = [], 0
    for sql in statements:
        n = len(sql.encode("utf-8"))
        if batch and (len(batch) >= size or total + n > max_bytes):
            yield batch
            batch, total = [], 0
        batch.append({"sql": sql, "params": []})
        total += n
    if batch:
        yield batch


def replace_season_on_d1(d1_backend, info: TableInfo, season: int, df, *,
                         sleep: Callable[[float], None] = time.sleep) -> int:
    """Delete `season` from the D1 table and insert `df`'s rows, as one retryable unit."""
    statements = [f'DELETE FROM "{info.name}" WHERE season = {int(season)}']
    statements += insert_statements(info, df[list(info.columns)].itertuples(index=False, name=None))
    client = d1_backend.client
    for attempt in range(1, UNIT_ATTEMPTS + 1):
        try:
            for batch in _batches(statements):
                # Each request un-retried: a retry resends the whole unit from its DELETE.
                client.batch(batch, idempotent=False)
            return len(df)
        except DatabaseTransientError as exc:
            if attempt == UNIT_ATTEMPTS:
                db.record_failure(exc)
                raise
            print(f"  transient D1 error on {info.name} {season} (attempt {attempt}); resending the unit: {exc}")
            sleep(UNIT_BACKOFF_SECONDS * (2 ** (attempt - 1)))
        except Exception as exc:
            db.record_failure(exc)
            raise
    return len(df)  # pragma: no cover


def _postgres_records(info: TableInfo, df) -> list[dict]:
    """Rows from a D1 read as plain Python values for PostgresBackend.replace_rows: NULLs as None,
    numpy scalars unwrapped, whole floats in INTEGER columns as int. Lists, bools and datetimes
    stay as they are (psycopg2 adapts them to text[], boolean and timestamp)."""
    import numpy as np  # type: ignore
    import pandas as pd  # type: ignore

    records = []
    for row in df[list(info.columns)].itertuples(index=False, name=None):
        record = {}
        for column, value in zip(info.columns, row):
            if isinstance(value, (list, tuple, np.ndarray)):
                record[column] = list(value)
                continue
            if value is None or value is pd.NA or value is pd.NaT or (
                    isinstance(value, (float, np.floating)) and math.isnan(value)):
                record[column] = None
                continue
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, pd.Timestamp):
                value = value.to_pydatetime()
            if isinstance(value, float) and "INT" in info.types.get(column, "") and value.is_integer():
                value = int(value)
            record[column] = value
        records.append(record)
    return records


def apply_schema(d1_backend, schema_path: Path | str = db.SCHEMA_PATH) -> int:
    statements = split_sql_statements(Path(schema_path).read_text())
    for statement in statements:
        d1_backend.execute(statement, idempotent=True)  # the schema is safe to re-run
    return len(statements)


# --------------------------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------------------------

def _seasons_for(counts_by_table: dict, wanted: Optional[set]) -> dict:
    out = {}
    for table, counts in counts_by_table.items():
        seasons = sorted(s for s in counts if s is not None)
        if wanted is not None:
            seasons = [s for s in seasons if s in wanted]
        out[table] = seasons
    return out


def plan_copy(source, target, tables: dict, wanted: Optional[set], target_is_d1: bool):
    """Print the dry-run table. Returns (plan rows, projected D1 rows written)."""
    rows = []
    total = 0
    print(f"{'table':<15}{'season':>7}{'source rows':>13}{'target rows':>13}{'x':>3}{'projected D1 rows written':>27}")
    for name, info in tables.items():
        src = season_counts(source, name)
        if src.get(None):
            print(f"WARNING: {src[None]} {name} row(s) have a NULL season and are never copied.")
        tgt = season_counts(target, name) if table_exists(target, name) else {}
        seasons = sorted(s for s in src if s is not None)
        if wanted is not None:
            seasons = [s for s in seasons if s in wanted]
            missing = sorted(wanted - set(seasons))
            if missing:
                print(f"note: {name} has no source rows for season(s) {missing}; "
                      "the target's rows for them would be left as they are.")
        table_total = 0
        for season in seasons:
            n_src, n_tgt = src.get(season, 0), tgt.get(season, 0)
            projected = (n_src + n_tgt) * info.write_factor if target_is_d1 else 0
            table_total += projected
            rows.append((name, season, n_src, n_tgt))
            print(f"{name:<15}{season:>7}{n_src:>13}{n_tgt:>13}{info.write_factor:>3}{projected:>27}")
        total += table_total
        print(f"{name:<15}{'all':>7}{sum(src.get(s, 0) for s in seasons):>13}"
              f"{sum(tgt.get(s, 0) for s in seasons):>13}{'':>3}{table_total:>27}")
    if target_is_d1:
        print(f"Projected D1 rows written: {total} (inserts plus deletes of the rows already there, "
              f"each x (1 + indexes incl. primary key)); budget per run {WRITE_BUDGET}.")
    else:
        print("Target is Postgres: no D1 rows are written (D1 rows read only).")
    return rows, total


def run_copy(source, target, tables: dict, plan_rows, direction: str, *, sleep=time.sleep) -> None:
    infos = tables
    for name, season, n_src, n_tgt in plan_rows:
        info = infos[name]
        df = read_season(source, info, season)
        if direction == "postgres-to-d1":
            replace_season_on_d1(target, info, season, df, sleep=sleep)
        else:
            target.replace_rows(name, "season = :season", {"season": int(season)}, _postgres_records(info, df))
        print(f"copied {name} {season}: {len(df)} row(s) (replaced {n_tgt})")


def verify(source, target, tables: dict, wanted: Optional[set], labels=("source", "target")) -> bool:
    """Counts and content hashes per table and season. True if everything matches."""
    mismatches = []
    print(f"{'table':<15}{'season':>7}{labels[0] + ' rows':>14}{labels[1] + ' rows':>14}"
          f"  {labels[0] + ' hash':<14}{labels[1] + ' hash':<14}result")
    for name, info in tables.items():
        src = season_counts(source, name)
        tgt = season_counts(target, name) if table_exists(target, name) else {}
        seasons = sorted({s for s in list(src) + list(tgt) if s is not None})
        if wanted is not None:
            seasons = [s for s in seasons if s in wanted]
        for season in seasons:
            a = read_season(source, info, season)
            b = read_season(target, info, season) if season in tgt else None
            ha = content_hash(info, a)
            hb = content_hash(info, b) if b is not None else "-"
            nb = len(b) if b is not None else 0
            ok = len(a) == nb and ha == hb
            if not ok:
                mismatches.append(f"{name} {season} (rows {len(a)} vs {nb})")
            print(f"{name:<15}{season:>7}{len(a):>14}{nb:>14}  {ha[:12]:<14}{hb[:12]:<14}"
                  f"{'OK' if ok else 'MISMATCH'}")
    if mismatches:
        print(f"{MISMATCH_MARKER}: {len(mismatches)} table/season pair(s) differ: " + ", ".join(mismatches))
        return False
    print("MIGRATION_VERIFIED: every table and season matches (row counts and content hashes).")
    return True


# --------------------------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------------------------

class _RecordingSession:
    """Wraps the D1 client's HTTP session to keep the last response body, for the shape report."""

    def __init__(self, inner):
        self.inner = inner
        self.last = None

    def post(self, *args, **kwargs):
        resp = self.inner.post(*args, **kwargs)
        try:
            self.last = resp.json()
        except Exception:  # noqa: BLE001 - only for the report
            self.last = None
        return resp

    def __getattr__(self, name):
        return getattr(self.inner, name)


def describe_shape(obj: Any, depth: int = 0) -> str:
    """A compact description of a JSON value's shape (keys and types, first list element)."""
    if depth > 5:
        return "..."
    if isinstance(obj, dict):
        return "{" + ", ".join(f"{k}: {describe_shape(v, depth + 1)}" for k, v in obj.items()) + "}"
    if isinstance(obj, list):
        if not obj:
            return "[]"
        return f"[{describe_shape(obj[0], depth + 1)}] x{len(obj)}"
    if obj is None:
        return "null"
    return type(obj).__name__


PROBE_FLOATS_SEED = 20261201


def _probe_floats(count: int = 200) -> list[float]:
    import random

    rng = random.Random(PROBE_FLOATS_SEED)
    values = [0.1, 1 / 3, 2 / 3, 100.01, 0.01, 1e-7, 123456.789, -45.6789012345678]
    while len(values) < count:
        values.append(rng.uniform(-100, 100) * rng.choice((1.0, 1e-3, 1e3)))
    return values


def run_probe(client) -> dict:
    """Run every probe against `client` (a D1Client). Never touches a real table."""
    session = getattr(client, "session", None)
    recorder = None
    if session is not None:
        recorder = _RecordingSession(session)
        client.session = recorder
    findings: dict[str, Any] = {}
    try:
        client.query(f"DROP TABLE IF EXISTS {PROBE_TABLE}", [])
        client.query(f"CREATE TABLE {PROBE_TABLE} (id INTEGER PRIMARY KEY, v TEXT, r REAL)", [])

        # 1. Parameter binding.
        res = client.query(
            "SELECT typeof(?1) AS t_int, typeof(?2) AS t_float, typeof(?3) AS t_whole_float, "
            "typeof(?4) AS t_null, typeof(?5) AS t_text, ?1 + 1 AS int_plus_one",
            [42, 1.5, 3.0, None, "x"],
        )
        types = dict(zip(res["columns"], res["rows"][0])) if res["rows"] else {}
        findings["bind_types"] = types
        findings["numbers_and_null_bind_natively"] = (
            types.get("t_int") == "integer" and types.get("t_float") == "real" and types.get("t_null") == "null"
        )
        findings["response_shape"] = describe_shape(recorder.last) if recorder else "(no HTTP session)"
        findings["meta_keys"] = sorted((res.get("meta") or {}).keys())

        # 2. datetime('now').
        res = client.query("SELECT datetime('now') AS now", [])
        now = res["rows"][0][0] if res["rows"] else None
        findings["datetime_now"] = now
        findings["datetime_now_format_ok"] = bool(
            isinstance(now, str) and re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$", now))

        # 3. A 50-statement batch.
        statements = [{"sql": f"INSERT INTO {PROBE_TABLE} (id, v) VALUES (?1, ?2)", "params": [i, f"row{i}"]}
                      for i in range(1, 51)]
        try:
            results = client.batch(statements)
            count = client.query(f"SELECT COUNT(*) AS n FROM {PROBE_TABLE}", [])["rows"][0][0]
            findings["batch_50"] = f"accepted ({len(results)} results, {count} rows present)"
            findings["batch_50_ok"] = len(results) == 50 and int(count) == 50
        except DatabaseError as exc:
            findings["batch_50"] = f"REJECTED: {exc}"
            findings["batch_50_ok"] = False

        # 4. Atomicity: insert a row, then a statement that fails at run time (UNIQUE constraint).
        error_text = None
        try:
            client.batch([
                {"sql": f"INSERT INTO {PROBE_TABLE} (id, v) VALUES (1000, 'atomicity')", "params": []},
                {"sql": f"INSERT INTO {PROBE_TABLE} (id, v) VALUES (1, 'duplicate')", "params": []},
            ])
            findings["batch_failure_raised"] = False
        except DatabaseError as exc:
            findings["batch_failure_raised"] = True
            error_text = str(exc)
        findings["batch_error"] = error_text
        findings["error_response_shape"] = describe_shape(recorder.last) if recorder else "(no HTTP session)"
        survivors = client.query(f"SELECT COUNT(*) AS n FROM {PROBE_TABLE} WHERE id = 1000", [])["rows"][0][0]
        findings["batch_atomic"] = findings["batch_failure_raised"] and int(survivors) == 0

        # 5. A literal statement just under the 90,000-byte cap the copy uses.
        info = TableInfo(PROBE_TABLE, ("id", "v", "r"), {"id": "INTEGER", "v": "TEXT", "r": "REAL"}, ("id",), 1)
        big_rows = [(2000 + i, "x" * 200, None) for i in range(1000)]
        big = insert_statements(info, big_rows)[0]
        try:
            client.batch([{"sql": big, "params": []}])
            findings["large_statement"] = f"accepted ({len(big.encode('utf-8'))} bytes)"
        except DatabaseError as exc:
            findings["large_statement"] = f"REJECTED ({len(big.encode('utf-8'))} bytes): {exc}"

        # 6. Float literals: the exact form the copy uses, and plain repr for comparison.
        floats = _probe_floats()
        for label, base, render in (("exact", 10_000, float_literal), ("repr", 20_000, repr)):
            values = ", ".join(f"({base + i}, {render(f)})" for i, f in enumerate(floats))
            client.batch([{"sql": f"INSERT INTO {PROBE_TABLE} (id, r) VALUES {values}", "params": []}])
            got = client.query(
                f"SELECT id, r FROM {PROBE_TABLE} WHERE id >= ?1 AND id < ?2 ORDER BY id",
                [base, base + len(floats)])["rows"]
            bad = sum(1 for (row_id, r), f in zip(got, floats) if r is None or float(r) != f)
            bad += len(floats) - len(got)
            findings[f"float_literal_{label}_mismatches"] = f"{bad} of {len(floats)}"
    finally:
        try:
            client.query(f"DROP TABLE IF EXISTS {PROBE_TABLE}", [])
        finally:
            if recorder is not None:
                client.session = recorder.inner
    return findings


def print_probe(findings: dict) -> None:
    yes = lambda b: "yes" if b else "NO"  # noqa: E731
    print("PROBE RESULT")
    print(f"  numbers and null bind as numbers/null: {yes(findings.get('numbers_and_null_bind_natively'))} "
          f"(typeof: {findings.get('bind_types')})")
    print(f"  response shape: {findings.get('response_shape')}")
    print(f"  meta keys: {findings.get('meta_keys')}")
    print(f"  datetime('now'): {findings.get('datetime_now')!r} "
          f"(YYYY-MM-DD HH:MM:SS: {yes(findings.get('datetime_now_format_ok'))})")
    print(f"  50-statement batch: {findings.get('batch_50')}")
    print(f"  batch all-or-nothing: {yes(findings.get('batch_atomic'))} "
          f"(failing batch raised: {yes(findings.get('batch_failure_raised'))}; "
          "a row inserted before the failing statement was "
          f"{'rolled back' if findings.get('batch_atomic') else 'KEPT (or no error was raised)'})")
    print(f"  failing batch error: {findings.get('batch_error')}")
    print(f"  error response shape: {findings.get('error_response_shape')}")
    print(f"  ~89 KB literal statement: {findings.get('large_statement')}")
    print(f"  float literals read back different (exact form): {findings.get('float_literal_exact_mismatches')}")
    print(f"  float literals read back different (repr): {findings.get('float_literal_repr_mismatches')}")
    print("END PROBE RESULT")


# --------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------

def parse_seasons(text: Optional[str]) -> Optional[set]:
    if not text or not text.strip():
        return None
    try:
        seasons = {int(part) for part in text.split(",") if part.strip()}
    except ValueError:
        raise SystemExit(f"--seasons must be a comma-separated list of years, got {text!r}")
    return seasons or None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Copy and verify the pipeline tables between Postgres and D1.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true", help="Measure D1 REST behaviour in a scratch table.")
    mode.add_argument("--apply", action="store_true", help="Copy (after the dry run), then verify.")
    mode.add_argument("--verify", action="store_true", help="Only compare counts and content hashes.")
    p.add_argument("--direction", choices=DIRECTIONS, default="postgres-to-d1")
    p.add_argument("--seasons", default=None, help="Comma-separated seasons, e.g. 2025,2026 (default: all).")
    p.add_argument("--allow-over-budget", action="store_true",
                   help=f"Apply even when the projected D1 rows written exceed {WRITE_BUDGET}.")
    return p


def _print_usage(d1_backend) -> None:
    if d1_backend is None:
        return
    u = d1_backend.usage()
    print(f"D1 usage: requests={u.get('requests', 0)} rows_read={u.get('rows_read', 0)} "
          f"rows_written={u.get('rows_written', 0)} retries={u.get('retries', 0)}")


def _main(argv=None, *, postgres=None, d1=None, sleep=time.sleep) -> int:
    args = build_parser().parse_args(argv)
    wanted = parse_seasons(args.seasons)

    if d1 is None:
        d1 = db.D1Backend()
    try:
        if args.probe:
            findings = run_probe(d1.client)
            print_probe(findings)
            return 0

        if args.direction == "d1-to-postgres" and wanted is None:
            print("--direction d1-to-postgres copies one rollback scope at a time: pass --seasons.")
            return 2

        if postgres is None:
            postgres = db.PostgresBackend()
        source, target = (postgres, d1) if args.direction == "postgres-to-d1" else (d1, postgres)
        labels = ("postgres", "d1") if args.direction == "postgres-to-d1" else ("d1", "postgres")
        tables = schema_tables()
        print(f"direction={args.direction} seasons={sorted(wanted) if wanted else 'all'} "
              f"mode={'apply' if args.apply else 'verify' if args.verify else 'dry-run'}")

        if args.verify:
            return 0 if verify(source, target, tables, wanted, labels) else 1

        target_is_d1 = args.direction == "postgres-to-d1"
        if target_is_d1 and not args.apply and not table_exists(d1, "games"):
            print("note: the D1 schema has not been applied yet; --apply applies it first.")
        plan_rows, projected = plan_copy(source, target, tables, wanted, target_is_d1)
        if not args.apply:
            print("Dry run: nothing was written. Re-run with --apply to copy.")
            return 0
        if target_is_d1 and projected > WRITE_BUDGET and not args.allow_over_budget:
            print(f"REFUSING --apply: the projected {projected} D1 rows written exceed the per-run budget of "
                  f"{WRITE_BUDGET} (the D1 Free plan allows 100,000 rows written per UTC day, and this run "
                  "cannot see what was already written today). Copy fewer seasons with --seasons, spread "
                  "over UTC days, or pass --allow-over-budget.")
            return 2

        if target_is_d1:
            n = apply_schema(d1)
            print(f"Applied database/schema/d1.sql ({n} statements).")
        run_copy(source, target, tables, plan_rows, args.direction, sleep=sleep)
        return 0 if verify(source, target, tables, wanted, labels) else 1
    except DatabaseError as exc:
        db.record_failure(exc)  # D1Client errors raised outside a backend method are not logged
        raise
    finally:
        _print_usage(d1)


def main(argv=None, **kwargs) -> int:
    return run_with_db_failure_check(lambda: _main(argv, **kwargs))


if __name__ == "__main__":
    sys.exit(main())
