"""database/db.py and database/d1_client.py: no network, no live database.

D1Client is driven by a fake requests session; everything else runs on LocalSQLiteBackend, which
routes through the same /raw JSON shapes and conversion code the D1 backend uses.
"""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
import requests

from database import db
from database.d1_client import (
    MAX_SAFE_INTEGER,
    QUOTA_ERROR_PATTERNS,
    D1Client,
    DatabaseError,
    DatabaseQuotaError,
    DatabaseSchemaError,
    DatabaseTransientError,
    classify_error_message,
)


# ---------------------------------------------------------------------------------------------
# Fake HTTP transport
# ---------------------------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, status_code=200, payload=None, headers=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    """Replays queued responses (or exceptions) and records every request body."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, data=None, headers=None, timeout=None):
        self.calls.append({"url": url, "body": json.loads(data), "headers": headers, "timeout": timeout})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def ok(*entries):
    """A successful /raw body; each entry is (columns, rows, meta)."""
    return FakeResponse(200, {
        "success": True, "errors": [], "messages": [],
        "result": [{"success": True, "results": {"columns": c, "rows": r}, "meta": m} for c, r, m in entries],
    })


def err(status, message, headers=None):
    return FakeResponse(status, {"success": False, "errors": [{"code": 7500, "message": message}],
                                 "messages": [], "result": None}, headers=headers)


def client(*responses):
    session = FakeSession(*responses)
    sleeps = []
    c = D1Client("acct", "dbid", "secret-token", session=session, sleep=sleeps.append)
    return c, session, sleeps


@pytest.fixture(autouse=True)
def _clean_failures():
    db.clear_failures()
    yield
    db.clear_failures()
    db.set_backend(None)


@pytest.fixture
def local():
    backend = db.LocalSQLiteBackend(sleep=lambda s: None)
    yield backend
    backend.close()


# ---------------------------------------------------------------------------------------------
# D1Client
# ---------------------------------------------------------------------------------------------

def test_query_sends_raw_request_and_parses_columns_rows():
    c, session, _ = client(ok((["season", "n"], [[2025, 3]], {"rows_read": 7, "rows_written": 0})))
    result = c.query("SELECT season, COUNT(*) AS n FROM games WHERE season = ?", [2025])
    call = session.calls[0]
    assert call["url"] == "https://api.cloudflare.com/client/v4/accounts/acct/d1/database/dbid/raw"
    assert call["headers"]["Authorization"] == "Bearer secret-token"
    assert call["body"] == {"sql": "SELECT season, COUNT(*) AS n FROM games WHERE season = ?", "params": [2025]}
    assert result["columns"] == ["season", "n"] and result["rows"] == [[2025, 3]]
    assert c.usage == {"requests": 1, "retries": 0, "rows_read": 7, "rows_written": 0}
    assert "secret-token" not in repr(c)


def test_batch_body_and_usage_counters_sum_meta():
    c, session, _ = client(ok(([], [], {"rows_read": 1, "rows_written": 4}),
                              ([], [], {"rows_read": 2, "rows_written": 6})))
    results = c.batch([{"sql": "DELETE FROM ratings WHERE season = ?", "params": [2025]},
                       {"sql": "INSERT INTO ratings (team) VALUES (?)", "params": ["A"]}])
    assert session.calls[0]["body"] == {"batch": [
        {"sql": "DELETE FROM ratings WHERE season = ?", "params": [2025]},
        {"sql": "INSERT INTO ratings (team) VALUES (?)", "params": ["A"]},
    ]}
    assert len(results) == 2
    assert c.usage == {"requests": 1, "retries": 0, "rows_read": 3, "rows_written": 10}


def test_empty_batch_sends_nothing():
    c, session, _ = client()
    assert c.batch([]) == []
    assert session.calls == []


@pytest.mark.parametrize("failure", [
    err(429, "rate limited", headers={"Retry-After": "2"}),
    err(503, "service unavailable"),
    FakeResponse(502, None, text="<html>bad gateway</html>"),
    requests.Timeout("read timed out"),
    requests.ConnectionError("reset"),
])
def test_transient_failure_retried_when_idempotent(failure):
    c, session, sleeps = client(failure, ok((["x"], [[1]], {})))
    assert c.query("SELECT 1 AS x", idempotent=True)["rows"] == [[1]]
    assert len(session.calls) == 2
    assert len(sleeps) == 1
    assert c.usage["requests"] == 2 and c.usage["retries"] == 1


def test_retry_after_header_is_honoured():
    c, _, sleeps = client(err(429, "rate limited", headers={"Retry-After": "7"}), ok(([], [], {})))
    c.query("SELECT 1", idempotent=True)
    assert sleeps == [7.0]


def test_backoff_grows_exponentially():
    c, session, sleeps = client(*[err(500, "boom")] * 5)
    c.backoff_base, c.backoff_max = 1.0, 100.0
    with pytest.raises(DatabaseTransientError, match="gave up after 5 attempts"):
        c.query("SELECT 1", idempotent=True)
    assert len(session.calls) == 5
    assert len(sleeps) == 4
    for attempt, delay in enumerate(sleeps, start=1):
        assert 0.5 * 2 ** (attempt - 1) <= delay <= 2 ** (attempt - 1)


@pytest.mark.parametrize("failure", [err(503, "unavailable"), requests.Timeout("t")])
def test_transient_failure_not_retried_without_idempotent(failure):
    c, session, sleeps = client(failure, ok(([], [], {})))
    with pytest.raises(DatabaseTransientError, match="not retried"):
        c.query("INSERT INTO ratings (team) VALUES (?)", ["A"])
    assert len(session.calls) == 1 and sleeps == []


@pytest.mark.parametrize("message", [
    "no such table: games: SQLITE_ERROR",
    "no such column: foo: SQLITE_ERROR",
    "table games has no column named bar: SQLITE_ERROR",
])
def test_schema_errors_mapped_and_not_retried(message):
    c, session, _ = client(err(400, message), ok(([], [], {})))
    with pytest.raises(DatabaseSchemaError, match="no "):
        c.query("SELECT foo FROM games", idempotent=True)
    assert len(session.calls) == 1


@pytest.mark.parametrize("status", [400, 429, 503])
def test_quota_error_never_retried(status):
    c, session, _ = client(err(status, "D1 daily limit exceeded: rows written"), ok(([], [], {})))
    with pytest.raises(DatabaseQuotaError):
        c.query("INSERT INTO ratings (team) VALUES ('A')", idempotent=True)
    assert len(session.calls) == 1


def test_other_client_error_raises_database_error():
    c, session, _ = client(err(400, 'near "SELEC": syntax error'))
    with pytest.raises(DatabaseError) as info:
        c.query("SELEC 1", idempotent=True)
    assert type(info.value) is DatabaseError
    assert len(session.calls) == 1


def test_unexpected_response_shape_fails_loudly():
    c, _, _ = client(FakeResponse(200, {"success": True, "result": {"not": "a list"}}))
    with pytest.raises(DatabaseError, match="unexpected D1 response shape"):
        c.query("SELECT 1")


def test_classify_patterns():
    assert classify_error_message("NO SUCH TABLE: x") is DatabaseSchemaError
    assert classify_error_message("syntax error") is None
    for pattern in QUOTA_ERROR_PATTERNS:
        assert classify_error_message(f"D1_ERROR: {pattern}") is DatabaseQuotaError


def test_statement_limits_enforced_before_sending():
    c, session, _ = client()
    with pytest.raises(ValueError, match="at most 100"):
        c.query("SELECT 1", list(range(101)))
    with pytest.raises(ValueError, match="bytes"):
        c.query("SELECT '" + "x" * 100_000 + "'")
    with pytest.raises(ValueError, match="2\\*\\*53"):
        c.query("SELECT ?", [MAX_SAFE_INTEGER])
    with pytest.raises(ValueError, match="2\\*\\*53"):
        c.batch([{"sql": "SELECT ?", "params": [-MAX_SAFE_INTEGER]}])
    with pytest.raises(ValueError, match="JSON-scalar"):
        c.query("SELECT ?", [np.int64(1)])
    assert session.calls == []
    c2, _, _ = client(ok(([], [], {})))
    c2.query("SELECT ?", [MAX_SAFE_INTEGER - 1] + [0] * 99)


# ---------------------------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------------------------

def test_get_backend_builds_d1_from_cf_env(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.setenv("CF_ACCOUNT_ID", "acct")
    monkeypatch.setenv("CF_D1_DATABASE_ID", "dbid")
    monkeypatch.setenv("CF_D1_API_TOKEN", "tok")
    db.set_backend(None)
    backend = db.get_backend()
    assert isinstance(backend, db.D1Backend)
    assert backend.client.url.endswith("/accounts/acct/d1/database/dbid/raw")


def test_get_backend_d1_missing_env_names_variables_only(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    for k in ("CF_ACCOUNT_ID", "CF_D1_DATABASE_ID", "CF_D1_API_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    db.set_backend(None)
    with pytest.raises(DatabaseError, match="CF_D1_API_TOKEN"):
        db.get_backend()


def test_get_backend_ignores_a_leftover_db_backend_variable(monkeypatch):
    # The old Postgres/D1 switch is gone: whatever DB_BACKEND says, the backend is D1.
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    monkeypatch.setenv("DB_BACKEND", "postgres")
    monkeypatch.setenv("CF_ACCOUNT_ID", "acct")
    monkeypatch.setenv("CF_D1_DATABASE_ID", "dbid")
    monkeypatch.setenv("CF_D1_API_TOKEN", "tok")
    db.set_backend(None)
    assert isinstance(db.get_backend(), db.D1Backend)
    assert not hasattr(db, "PostgresBackend") and not hasattr(db, "postgres_url")


def test_module_functions_use_installed_backend(local):
    db.set_backend(local)
    db.execute("INSERT INTO ratings (team, rating, season, week) VALUES (:t, :r, :s, :w)",
               {"t": "A", "r": 1.5, "s": 2025, "w": 1})
    assert db.read_df("SELECT team FROM ratings")["team"].tolist() == ["A"]
    assert db.usage()["backend"] == "local"


# ---------------------------------------------------------------------------------------------
# Placeholders
# ---------------------------------------------------------------------------------------------

def test_named_params_become_numbered_positional():
    sql, values = db._positional(
        "SELECT * FROM t WHERE a = :season AND b = ':notaparam' AND c = :week AND d = :season -- :x",
        {"season": 2025, "week": np.int64(3), "unused": 1})
    assert sql == "SELECT * FROM t WHERE a = ?1 AND b = ':notaparam' AND c = ?2 AND d = ?1 -- :x"
    assert values == [2025, 3] and type(values[1]) is int


def test_qmark_params_count_checked():
    assert db._positional("SELECT ? , '?'", [1]) == ("SELECT ? , '?'", [1])
    with pytest.raises(ValueError, match="placeholders"):
        db._positional("SELECT ?, ?", [1])
    with pytest.raises(ValueError, match="missing"):
        db._positional("SELECT :a", {})


# ---------------------------------------------------------------------------------------------
# Write conversion
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value, expected", [
    (np.int64(5), 5),
    (np.float32(1.5), 1.5),
    (np.bool_(True), 1),
    (False, 0),
    (float("nan"), None),
    (np.nan, None),
    (pd.NA, None),
    (pd.NaT, None),
    (None, None),
    (["a.png", "b.png"], '["a.png", "b.png"]'),
    ([], "[]"),
    (np.array(["x"]), '["x"]'),
    (pd.Timestamp("2025-09-06 19:30:00"), "2025-09-06 19:30:00"),
    (pd.Timestamp("2025-09-06 15:30:00", tz="America/New_York"), "2025-09-06 19:30:00"),
    (datetime(2025, 9, 6, 19, 30, tzinfo=timezone.utc), "2025-09-06 19:30:00"),
    (np.datetime64("2025-09-06T19:30:00"), "2025-09-06 19:30:00"),
    ("text", "text"),
])
def test_to_db_value(value, expected):
    out = db.to_db_value(value)
    assert out == expected and type(out) is type(expected)


def test_start_date_column_strings_are_normalized_and_asserted():
    assert db.to_db_value("2025-09-06T19:30:00.000Z", "start_date") == "2025-09-06 19:30:00"
    assert db.to_db_value("2025-09-06 19:30:00", "start_date") == "2025-09-06 19:30:00"
    assert db.to_db_value(None, "start_date") is None
    with pytest.raises(ValueError):
        db.to_db_value(12345, "start_date")
    with pytest.raises(ValueError):
        db.to_db_value("not a date", "start_date")


def test_infinite_float_rejected():
    with pytest.raises(ValueError):
        db.to_db_value(float("inf"))


# ---------------------------------------------------------------------------------------------
# Read conversion
# ---------------------------------------------------------------------------------------------

def test_frame_from_raw_coerces_by_column_name():
    df = db.frame_from_raw(
        ["start_date", "neutral_site", "grass", "logos", "rating", "alpha", "wins"],
        [["2025-09-06 19:30:00", 1, None, '["a.png"]', 3, 1, 10],
         [None, 0, 1, "[]", 2.5, None, 9]],
    )
    assert str(df["start_date"].dtype) == "datetime64[ns]"
    assert df["start_date"].iloc[0] == pd.Timestamp("2025-09-06 19:30:00") and pd.isna(df["start_date"].iloc[1])
    assert df["neutral_site"].dtype == bool and df["neutral_site"].tolist() == [True, False]
    assert df["grass"].tolist() == [None, True]
    assert df["logos"].tolist() == [["a.png"], []]
    assert df["rating"].dtype == float and df["rating"].tolist() == [3.0, 2.5]
    assert df["alpha"].dtype == float and df["alpha"].iloc[0] == 1.0 and np.isnan(df["alpha"].iloc[1])
    assert df["wins"].dtype == np.int64


def test_frame_from_raw_empty_keeps_columns():
    df = db.frame_from_raw(["team", "rating"], [])
    assert list(df.columns) == ["team", "rating"] and df.empty


def _game(gid, **over):
    row = {"id": gid, "season": 2025, "week": 1, "season_type": "regular",
           "start_date": pd.Timestamp("2025-08-30 16:00:00"), "home_team": "Home U", "home_score": 28,
           "away_team": "Away St", "away_score": 14, "margin": 14, "winner": "Home U", "alpha": 1.0,
           "neutral_site": False, "conference_game": True, "venue": "Stadium", "venueid": 9,
           "home_conference": "SEC", "away_conference": "ACC", "notes": None,
           "playoff_round_name": None, "playoff_round_order": pd.NA, "playoff_bracket_slot": None,
           "playoff_bowl_name": None, "playoff_home_seed": pd.NA, "playoff_away_seed": pd.NA}
    row.update(over)
    return row


def test_games_round_trip_through_local_backend(local):
    frame = pd.DataFrame([_game(1), _game(2, start_date=pd.Timestamp("2025-09-06 15:30", tz="America/New_York"),
                                          neutral_site=True, alpha=np.float64(0.5), notes="Rivalry",
                                          playoff_home_seed=3)])
    frame["playoff_home_seed"] = frame["playoff_home_seed"].astype("Int64")
    assert local.upsert("games", frame, ["id"]) == 2
    df = local.read_df("SELECT * FROM games ORDER BY id")
    assert df["start_date"].tolist() == [pd.Timestamp("2025-08-30 16:00:00"), pd.Timestamp("2025-09-06 19:30:00")]
    assert df["neutral_site"].tolist() == [False, True] and df["neutral_site"].dtype == bool
    assert df["alpha"].tolist() == [1.0, 0.5] and df["alpha"].dtype == float  # 1.0 crossed the wire as 1
    assert df["notes"].tolist() == [None, "Rivalry"]
    assert df["playoff_home_seed"].iloc[1] == 3 and pd.isna(df["playoff_home_seed"].iloc[0])
    stored = local.connection.execute("SELECT start_date, neutral_site, alpha FROM games WHERE id = 1").fetchone()
    assert stored == ("2025-08-30 16:00:00", 0, 1.0)


def test_whole_number_real_comes_back_as_float(local):
    local.upsert("ratings", [{"team": "A", "rating": 3.0, "wins": 1, "losses": 0, "ties": 0,
                              "season": 2025, "week": 1}], ["season", "week", "team"])
    raw = local.client.query("SELECT rating FROM ratings", [])
    assert raw["rows"] == [[3]] and type(raw["rows"][0][0]) is int  # what D1 sends
    df = local.read_df("SELECT team, rating FROM ratings")
    assert df["rating"].tolist() == [3.0] and df["rating"].dtype == float


def test_logos_null_vs_empty_preserved(local):
    rows = [
        {"id": 1, "season": 2025, "school": "A", "logos": None},
        {"id": 2, "season": 2025, "school": "B", "logos": []},
        {"id": 3, "season": 2025, "school": "C", "logos": ["c.png", "c-dark.png"]},
    ]
    local.upsert("non_fbs_teams", rows, ["season", "school"])
    stored = local.connection.execute("SELECT logos FROM non_fbs_teams ORDER BY school").fetchall()
    assert stored == [(None,), ("[]",), ('["c.png", "c-dark.png"]',)]
    df = local.read_df("SELECT school, logos FROM non_fbs_teams ORDER BY school")
    assert df["logos"].tolist() == [None, [], ["c.png", "c-dark.png"]]
    n = local.read_df("SELECT COUNT(*) AS n FROM non_fbs_teams WHERE logos IS NOT NULL "
                      "AND json_array_length(logos) > 0")["n"].iloc[0]
    assert n == 1


def test_teams_lists_bools_and_nan(local):
    frame = pd.DataFrame([{"id": 1, "season": 2025, "school": "A", "alternatenames": ["A U"],
                           "logos": ["a.png"], "latitude": 30, "grass": True, "dome": None,
                           "capacity": np.nan}])
    local.upsert("teams", frame, ["id", "season"])
    df = local.read_df("SELECT alternatenames, logos, latitude, grass, dome, capacity FROM teams")
    assert df.loc[0, "alternatenames"] == ["A U"] and df.loc[0, "logos"] == ["a.png"]
    assert df["latitude"].dtype == float and df.loc[0, "latitude"] == 30.0
    assert df.loc[0, "grass"] is True or df.loc[0, "grass"] == True  # noqa: E712
    assert df.loc[0, "dome"] is None
    assert pd.isna(df.loc[0, "capacity"])


def test_empty_result_keeps_columns(local):
    df = local.read_df("SELECT team, rating, season FROM ratings WHERE season = ?", [1900])
    assert list(df.columns) == ["team", "rating", "season"] and len(df) == 0
    df = local.read_df("SELECT * FROM schedule_grid WHERE season = :s", {"s": 1900})
    assert len(df.columns) == 21


def test_schedule_grid_through_backend(local):
    past = (datetime.now(timezone.utc) - timedelta(days=1)).replace(tzinfo=None)
    future = datetime.now(timezone.utc) + timedelta(days=1)
    local.upsert("games", [_game(1, start_date=past), _game(2, start_date=future, home_score=0, away_score=0)], ["id"])
    df = local.read_df("SELECT game_id, home_away, status, neutral_site, start_date FROM schedule_grid "
                       "WHERE season = ? ORDER BY game_id, home_away", [2025])
    assert df["status"].tolist() == ["loss", "win", "upcoming", "upcoming"]
    assert df["neutral_site"].dtype == bool
    assert str(df["start_date"].dtype) == "datetime64[ns]"


# ---------------------------------------------------------------------------------------------
# Upsert / replace_rows / chunking
# ---------------------------------------------------------------------------------------------

class RecordingClient:
    """Wraps a LocalSQLiteClient and records each request's statements."""

    def __init__(self, inner):
        self.inner = inner
        self.batches = []
        self.usage = inner.usage

    def query(self, sql, params=None, *, idempotent=False):
        self.batches.append(("query", [{"sql": sql, "params": list(params or [])}], idempotent))
        return self.inner.query(sql, params, idempotent=idempotent)

    def batch(self, statements, *, idempotent=False):
        statements = list(statements)
        self.batches.append(("batch", statements, idempotent))
        return self.inner.batch(statements, idempotent=idempotent)


def _ratings(n, season=2025, week=1, base=0.0):
    return pd.DataFrame({"team": [f"T{i:03d}" for i in range(n)], "rating": [base + i for i in range(n)],
                         "wins": 1, "losses": 0, "ties": 0, "season": season, "week": week})


def test_upsert_chunks_at_100_params(local):
    rec = RecordingClient(local.client)
    local.client = rec
    assert local.upsert("ratings", _ratings(30), ["season", "week", "team"]) == 30
    (kind, statements, idempotent), = rec.batches
    assert kind == "batch" and idempotent is True
    # 7 columns -> 14 rows (98 params) per statement -> 14 + 14 + 2
    assert [len(s["params"]) for s in statements] == [98, 98, 14]
    assert all(s["sql"].count("(?, ?, ?, ?, ?, ?, ?)") * 7 == len(s["params"]) for s in statements)
    assert 'ON CONFLICT ("season", "week", "team") DO UPDATE SET "rating" = excluded."rating"' in statements[0]["sql"]
    assert local.read_df("SELECT COUNT(*) AS n FROM ratings")["n"].iloc[0] == 30


def test_upsert_exactly_100_params_per_statement(local):
    rec = RecordingClient(local.client)
    local.client = rec
    rows = [{f"c{j}": j for j in range(10)} for _ in range(25)]
    statements = local._insert_statements("x", list(rows[0]), [list(r.values()) for r in rows], None)
    assert [len(s["params"]) for s in statements] == [100, 100, 50]


def test_upsert_splits_into_batches(local, monkeypatch):
    monkeypatch.setattr(db, "MAX_BATCH_STATEMENTS", 2)
    rec = RecordingClient(local.client)
    local.client = rec
    local.upsert("ratings", _ratings(60), ["season", "week", "team"])
    assert [len(b[1]) for b in rec.batches] == [2, 2, 1]
    assert local.read_df("SELECT COUNT(*) AS n FROM ratings")["n"].iloc[0] == 60


def test_upsert_updates_on_conflict_and_leaves_other_rows(local):
    local.upsert("ratings", _ratings(3), ["season", "week", "team"])
    local.upsert("ratings", _ratings(3, week=2), ["season", "week", "team"])
    changed = _ratings(1, base=99.5)
    local.upsert("ratings", changed, ["season", "week", "team"])
    df = local.read_df("SELECT team, rating, week FROM ratings ORDER BY week, team")
    assert df["rating"].tolist() == [99.5, 1.0, 2.0, 0.0, 1.0, 2.0]
    assert len(df) == 6


def test_upsert_key_only_rows_do_nothing_on_conflict(local):
    local.upsert("non_fbs_teams", [{"season": 2025, "school": "A"}], ["season", "school"])
    local.upsert("non_fbs_teams", [{"season": 2025, "school": "A"}], ["season", "school"])
    assert local.read_df("SELECT COUNT(*) AS n FROM non_fbs_teams")["n"].iloc[0] == 1


def test_upsert_rejects_bad_input(local):
    with pytest.raises(ValueError):
        local.upsert("ratings", [{"team": "A"}, {"rating": 1}], ["team"])
    with pytest.raises(ValueError):
        local.upsert("ratings", [{"team": "A"}], ["season"])
    with pytest.raises(ValueError):
        local.upsert('ratings"; DROP TABLE games; --', [{"team": "A"}], ["team"])
    assert local.upsert("ratings", [], ["team"]) == 0
    assert local.upsert("ratings", pd.DataFrame(columns=["team"]), ["team"]) == 0


def test_upsert_unknown_column_is_schema_error(local):
    with pytest.raises(DatabaseSchemaError, match="has no column named"):
        local.upsert("ratings", [{"team": "A", "season": 2025, "week": 1, "bogus": 1}], ["season", "week", "team"])
    assert len(db.failures()) == 1


def test_replace_rows_rewrites_one_week_only(local):
    local.upsert("ratings", _ratings(5, week=1), ["season", "week", "team"])
    local.upsert("ratings", _ratings(5, week=2), ["season", "week", "team"])
    new_week_2 = _ratings(3, week=2, base=50)
    assert local.replace_rows("ratings", "season = :s AND week = :w", {"s": 2025, "w": 2}, new_week_2) == 3
    df = local.read_df("SELECT week, COUNT(*) AS n, MIN(rating) AS lo FROM ratings GROUP BY week ORDER BY week")
    assert df.to_dict("records") == [{"week": 1, "n": 5, "lo": 0}, {"week": 2, "n": 3, "lo": 50}]


def test_replace_rows_sends_delete_and_inserts_in_one_batch(local):
    rec = RecordingClient(local.client)
    local.client = rec
    local.replace_rows("ratings", "season = ? AND week = ?", [2025, 1], _ratings(20))
    (kind, statements, idempotent), = rec.batches
    assert kind == "batch" and idempotent is False  # retried as a whole unit by the backend
    assert statements[0] == {"sql": 'DELETE FROM "ratings" WHERE season = ? AND week = ?', "params": [2025, 1]}
    assert len(statements) == 3


def test_replace_rows_is_atomic_locally_on_failure(local):
    local.upsert("ratings", _ratings(3), ["season", "week", "team"])
    bad = _ratings(2)
    bad["team"] = None  # NOT NULL violation in the insert, after the delete
    with pytest.raises(DatabaseError):
        local.replace_rows("ratings", "season = ? AND week = ?", [2025, 1], bad)
    assert local.read_df("SELECT COUNT(*) AS n FROM ratings")["n"].iloc[0] == 3


def test_replace_rows_with_no_rows_just_deletes(local):
    local.upsert("ratings", _ratings(3), ["season", "week", "team"])
    assert local.replace_rows("ratings", "season = ?", [2025], []) == 0
    assert local.read_df("SELECT COUNT(*) AS n FROM ratings")["n"].iloc[0] == 0


class FlakyClient(RecordingClient):
    def __init__(self, inner, fail_on_request):
        super().__init__(inner)
        self.fail_on_request = set(fail_on_request)

    def batch(self, statements, *, idempotent=False):
        n = len(self.batches) + 1
        statements = list(statements)
        if n in self.fail_on_request:
            self.batches.append(("failed", statements, idempotent))
            raise DatabaseTransientError("HTTP 503")
        return super().batch(statements, idempotent=idempotent)


def test_replace_rows_retries_the_whole_unit(local, monkeypatch):
    monkeypatch.setattr(db, "MAX_BATCH_STATEMENTS", 2)
    local.upsert("ratings", _ratings(5, base=100), ["season", "week", "team"])
    flaky = FlakyClient(local.client, fail_on_request={2})  # 2nd request of the first attempt
    local.client = flaky
    assert local.replace_rows("ratings", "season = ? AND week = ?", [2025, 1], _ratings(40)) == 40
    first_sql = [b[1][0]["sql"] for b in flaky.batches]
    assert first_sql[0].startswith("DELETE") and first_sql[2].startswith("DELETE")  # restarted from DELETE
    df = local.read_df("SELECT COUNT(*) AS n, MIN(rating) AS lo FROM ratings")
    assert df.to_dict("records") == [{"n": 40, "lo": 0}]


def test_replace_rows_not_retried_when_not_idempotent(local):
    local.client = FlakyClient(local.client, fail_on_request={1})
    with pytest.raises(DatabaseTransientError):
        local.replace_rows("ratings", "season = ?", [2025], _ratings(2), idempotent=False)
    assert len(local.client.batches) == 1


def test_execute_returns_changes_and_retry_flag_passes_through(local):
    rec = RecordingClient(local.client)
    local.client = rec
    local.upsert("ratings", _ratings(4), ["season", "week", "team"])
    assert local.execute("DELETE FROM ratings WHERE team IN (?, ?)", ["T000", "T001"], idempotent=True) == 2
    assert rec.batches[-1][2] is True
    local.read_df("SELECT 1 AS x")
    assert rec.batches[-1][2] is True  # reads are always safe to retry
    local.execute("UPDATE ratings SET wins = wins + 1")
    assert rec.batches[-1][2] is False


def test_d1_backend_retries_only_idempotent_writes():
    session = FakeSession(err(503, "x"), ok(([], [], {"changes": 1, "rows_written": 1})))
    backend = db.D1Backend(D1Client("a", "d", "t", session=session, sleep=lambda s: None))
    assert backend.execute("DELETE FROM ratings WHERE season = ?", [2025], idempotent=True) == 1
    assert len(session.calls) == 2
    session = FakeSession(err(503, "x"), ok(([], [], {})))
    backend = db.D1Backend(D1Client("a", "d", "t", session=session, sleep=lambda s: None))
    with pytest.raises(DatabaseTransientError):
        backend.execute("UPDATE ratings SET wins = wins + 1")
    assert len(session.calls) == 1
    assert len(db.failures()) == 1


def test_d1_backend_read_df_parses_raw_and_coerces():
    session = FakeSession(ok((["team", "rating", "start_date", "logos"],
                              [["A", 3, "2025-08-30 16:00:00", '["a.png"]']],
                              {"rows_read": 12})))
    backend = db.D1Backend(D1Client("a", "d", "t", session=session, sleep=lambda s: None))
    df = backend.read_df("SELECT team, rating, start_date, logos FROM x WHERE season = :s AND week = :w AND y = :s",
                         {"s": 2025, "w": np.int64(4)})
    assert session.calls[0]["body"] == {
        "sql": "SELECT team, rating, start_date, logos FROM x WHERE season = ?1 AND week = ?2 AND y = ?1",
        "params": [2025, 4]}
    assert df["rating"].tolist() == [3.0] and df["logos"].tolist() == [["a.png"]]
    assert df["start_date"].iloc[0] == pd.Timestamp("2025-08-30 16:00:00")
    assert backend.usage() == {"backend": "d1", "requests": 1, "retries": 0, "rows_read": 12, "rows_written": 0}


# ---------------------------------------------------------------------------------------------
# check_columns, failure log, usage
# ---------------------------------------------------------------------------------------------

def test_check_columns(local):
    local.check_columns("games", ["id", "start_date", "playoff_away_seed"])
    local.check_columns("schedule_grid", ["team_seed"])
    with pytest.raises(DatabaseSchemaError, match="no column named bogus"):
        local.check_columns("games", ["id", "bogus"])
    with pytest.raises(DatabaseSchemaError, match="no such table"):
        local.check_columns("ratings_test", ["team"])
    assert len(db.failures()) == 2


def test_schema_error_from_query(local):
    with pytest.raises(DatabaseSchemaError):
        local.read_df("SELECT * FROM ratings_test")
    with pytest.raises(DatabaseSchemaError):
        local.read_df("SELECT nope FROM ratings")


def test_failure_log_records_each_exception_once():
    exc = DatabaseError("x")
    db.record_failure(exc)
    db.record_failure(exc)
    assert db.failures() == [exc]
    db.clear_failures()
    assert db.failures() == []


def test_failure_recorded_even_when_caller_swallows(local):
    try:
        local.read_df("SELECT * FROM missing_table")
    except DatabaseError:
        pass
    assert [type(e) for e in db.failures()] == [DatabaseSchemaError]


def test_local_usage_counts_requests_and_rows(local):
    local.upsert("ratings", _ratings(20), ["season", "week", "team"])
    local.read_df("SELECT * FROM ratings")
    u = local.usage()
    assert u["backend"] == "local"
    assert u["requests"] == 2
    assert u["rows_written"] == 20 and u["rows_read"] == 20


def test_local_enforces_d1_limits(local):
    with pytest.raises(ValueError, match="2\\*\\*53"):
        local.execute("SELECT ?", [2 ** 53])
    with pytest.raises(ValueError, match="at most 100"):
        local.execute("SELECT " + ", ".join("?" for _ in range(101)), list(range(101)))


# ---------------------------------------------------------------------------------------------
# sort_rows
# ---------------------------------------------------------------------------------------------

def test_sort_rows_is_code_point_order_whatever_the_backend_returned():
    # A case-insensitive collation returns this order; SQLite's binary order differs.
    # sort_rows must give one answer for both.
    collated = pd.DataFrame({"school": ["Ball State", "Boise State", "BYU", "Liberty", "LSU", "San José State", "SMU"],
                             "n": range(7)})
    binary = collated.iloc[[2, 0, 1, 4, 3, 6, 5]].reset_index(drop=True)
    a = db.sort_rows(collated, ["school"])
    b = db.sort_rows(binary, ["school"])
    pd.testing.assert_frame_equal(a, b)
    assert list(a["school"]) == ["BYU", "Ball State", "Boise State", "LSU", "Liberty", "SMU", "San José State"]


def test_sort_rows_empty_frame_keeps_columns():
    out = db.sort_rows(pd.DataFrame(columns=["team", "rating"]), ["team"])
    assert list(out.columns) == ["team", "rating"] and out.empty


# ---------------------------------------------------------------------------------------------
# Numbers bound to TEXT columns (D1 binds every JSON number as REAL)
# ---------------------------------------------------------------------------------------------

@pytest.fixture
def real_binding():
    backend = db.LocalSQLiteBackend(bind_numbers_as_real=True)
    yield backend
    backend.close()


def _typed(backend, sql):
    return backend.connection.execute(sql).fetchall()


def test_real_binding_mimic_reproduces_the_d1_bug_without_the_guard(real_binding):
    # Straight through the client, bypassing the seam's guard: this is what D1 did.
    real_binding.client.query("INSERT INTO games (id, playoff_bracket_slot) VALUES (?, ?)", [1, 30332])
    assert _typed(real_binding, "SELECT playoff_bracket_slot FROM games") == [("30332.0",)]
    # And without the mimic, SQLite's own integer binding does not show it.
    plain = db.LocalSQLiteBackend()
    plain.client.query("INSERT INTO games (id, playoff_bracket_slot) VALUES (?, ?)", [1, 30332])
    assert _typed(plain, "SELECT playoff_bracket_slot FROM games") == [("30332",)]
    plain.close()


@pytest.mark.parametrize("value", [30332, np.int64(30332), 30332.0, np.float64(30332.0)])
def test_upsert_sends_numbers_for_text_columns_as_text(real_binding, value):
    row = {"id": 5, "season": 2026, "school": "X", "zip": value, "capacity": 50000,
           "latitude": 33.5, "elevation": 300.0, "stadium_id": np.int64(7), "grass": True}
    real_binding.upsert("teams", [row], ["id", "season"])
    assert _typed(real_binding,
                  "SELECT zip, typeof(zip), capacity, typeof(capacity), latitude, typeof(latitude), "
                  "elevation, typeof(elevation), stadium_id, typeof(stadium_id), grass FROM teams") == [
        ("30332", "text", 50000, "integer", 33.5, "real", 300.0, "real", 7, "integer", 1)]
    # Read back through the seam: still a string.
    assert real_binding.read_df("SELECT zip FROM teams")["zip"].tolist() == ["30332"]


def test_upsert_dataframe_with_nullable_ints_in_a_text_column(real_binding):
    frame = pd.DataFrame({"id": [1, 2, 3], "season": 2026, "week": 16, "season_type": "postseason",
                          "playoff_bracket_slot": pd.array([4, None, 12], dtype="Int64"),
                          "playoff_round_order": pd.array([1, None, 2], dtype="Int64"),
                          "notes": ["a", None, "c"]})
    real_binding.upsert("games", frame, ["id"])
    assert _typed(real_binding, "SELECT id, playoff_bracket_slot, typeof(playoff_bracket_slot), "
                                "playoff_round_order, typeof(playoff_round_order) FROM games ORDER BY id") == [
        (1, "4", "text", 1, "integer"), (2, None, "null", None, "null"), (3, "12", "text", 2, "integer")]


def test_non_integral_float_keeps_its_fraction_and_strings_pass_through(real_binding):
    real_binding.upsert("teams", [{"id": 1, "season": 2026, "zip": 1.5, "state": "GA"},
                                  {"id": 2, "season": 2026, "zip": "02134", "state": "MA"}], ["id", "season"])
    assert _typed(real_binding, "SELECT zip FROM teams ORDER BY id") == [("1.5",), ("02134",)]


def test_replace_rows_sends_numbers_for_text_columns_as_text(real_binding):
    rows = [{"id": 9, "season": 2026, "week": 16, "playoff_bracket_slot": 3}]
    real_binding.replace_rows("games", "season = ? AND week = ?", [2026, 16], rows)
    real_binding.replace_rows("games", "season = ? AND week = ?", [2026, 16], rows)
    assert _typed(real_binding, "SELECT id, playoff_bracket_slot, week, typeof(week) FROM games") == [
        (9, "3", 16, "integer")]


def test_replace_rows_where_clause_on_a_text_column_matches(real_binding):
    real_binding.upsert("teams", [{"id": 1, "season": 2026, "zip": "30332"}], ["id", "season"])
    real_binding.replace_rows("teams", "zip = :z", {"z": 30332}, [])
    assert _typed(real_binding, "SELECT COUNT(*) FROM teams") == [(0,)]


def test_execute_update_and_insert_send_numbers_for_text_columns_as_text(real_binding):
    real_binding.execute("INSERT INTO games (id, playoff_bracket_slot, season) VALUES (?, ?, ?)",
                         [1, 8, 2026])
    real_binding.execute("INSERT INTO teams (id, season, zip) VALUES (:id, :season, :zip)",
                         {"id": 1, "season": 2026, "zip": np.int64(30332)})
    real_binding.execute('UPDATE games SET "playoff_bracket_slot" = :s, week = :w WHERE id = :id',
                         {"s": 7, "w": 3, "id": 1})
    assert _typed(real_binding, "SELECT playoff_bracket_slot, week, typeof(week), season, typeof(season) "
                                "FROM games") == [("7", 3, "integer", 2026, "integer")]
    assert _typed(real_binding, "SELECT zip, typeof(zip) FROM teams") == [("30332", "text")]
    # A comparison against a TEXT column in a DELETE matches the stored text.
    assert real_binding.execute("DELETE FROM teams WHERE zip = ?", [30332]) == 1


def test_execute_leaves_params_it_cannot_tie_to_a_column_alone(real_binding):
    real_binding.execute("INSERT INTO games (id, season) VALUES (1, 2026)")
    # `notes || ?` is an expression, not a column binding: left as the number it was.
    real_binding.execute("UPDATE games SET notes = 'x' || ? WHERE id = ?", [5, 1])
    assert _typed(real_binding, "SELECT notes FROM games") == [("x5.0",)]


def test_schema_tables_cost_no_lookup(real_binding):
    assert db.schema_text_columns()["teams"] >= {"zip", "school", "logos", "alternatenames"}
    assert "playoff_bracket_slot" in db.schema_text_columns()["games"]
    assert not db.schema_text_columns()["games"] & {"id", "season", "playoff_round_order", "alpha"}
    before = real_binding.usage()["requests"]
    real_binding.upsert("teams", [{"id": 1, "season": 2026, "zip": 30332}], ["id", "season"])
    real_binding.execute("UPDATE games SET playoff_bracket_slot = ? WHERE id = ?", [1, 1])
    assert real_binding.usage()["requests"] - before == 2  # the two writes, no PRAGMA


def test_other_tables_are_looked_up_once_and_only_for_numbers(real_binding):
    real_binding.connection.execute("CREATE TABLE extra (k TEXT PRIMARY KEY, label VARCHAR(8), n INTEGER)")
    before = real_binding.usage()["requests"]
    real_binding.execute("INSERT INTO extra (k, label, n) VALUES (?, ?, ?)", ["a", "x", 1])
    real_binding.upsert("extra", [{"k": "b", "label": "y", "n": 2}], ["k"])
    real_binding.upsert("extra", [{"k": "c", "label": 42, "n": 3}], ["k"])
    # 3 writes + 1 PRAGMA (on the first number), cached for the rest.
    assert real_binding.usage()["requests"] - before == 4
    assert _typed(real_binding, "SELECT k, label, n, typeof(n) FROM extra ORDER BY k") == [
        ("a", "x", 1, "integer"), ("b", "y", 2, "integer"), ("c", "42", 3, "integer")]
    before = real_binding.usage()["requests"]
    real_binding.execute("UPDATE extra SET label = :s WHERE k = :k", {"s": "z", "k": "a"})
    assert real_binding.usage()["requests"] - before == 1  # only strings: no lookup


def test_param_columns_maps_comparisons_and_insert_values():
    table, mapping = db._param_columns(
        "UPDATE games SET a = ?, b = 'k = ?' WHERE c <> ? AND d IS NOT ? -- e = ?", [1, 2, 3])
    assert table == "games" and mapping == {0: "a", 1: "c", 2: "d"}
    table, mapping = db._param_columns(
        'INSERT OR REPLACE INTO "teams" (id, "zip") VALUES (:i, :z) ON CONFLICT (id) DO NOTHING',
        {"i": 1, "z": 2})
    assert table == "teams" and mapping == {"i": "id", "z": "zip"}
    assert db._param_columns("SELECT * FROM teams WHERE zip = ?", [1]) == (None, {})
    assert db._param_columns("zip = ? AND season = ?", [1, 2], table="teams") == (
        "teams", {0: "zip", 1: "season"})


@pytest.mark.parametrize("decl, affinity", [
    ("TEXT", "TEXT"), ("VARCHAR(10)", "TEXT"), ("INTEGER", "INTEGER"), ("BIGINT", "INTEGER"),
    ("REAL", "REAL"), ("DOUBLE PRECISION", "REAL"), ("", "BLOB"), ("NUMERIC", "NUMERIC"),
])
def test_column_affinity(decl, affinity):
    assert db.column_affinity(decl) == affinity


@pytest.mark.parametrize("value, text", [(30332, "30332"), (30332.0, "30332"), (1.5, "1.5"),
                                         (-2, "-2"), ("x", "x"), (None, None)])
def test_number_as_text(value, text):
    assert db.number_as_text(value) == text

