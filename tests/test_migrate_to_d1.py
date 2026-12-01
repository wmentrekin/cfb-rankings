"""scripts/migrate_to_d1.py: schema facts, SQL literals, copy, re-copy, verify, budget, probe.

No live database is reached. "D1" is the real D1Backend + D1Client talking to FakeD1Session, an
HTTP session that answers the /raw endpoint from an in-memory sqlite3 database (all-or-nothing
batches by default; `atomic=False` commits statement by statement). "Postgres" is the conftest's
LocalSQLiteBackend, seeded with Postgres-shaped Python values through the seam.
"""
import json
import math
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np  # type: ignore
import pandas as pd  # type: ignore
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import migrate_to_d1 as mig  # noqa: E402
from database import db  # noqa: E402
from database.d1_client import D1Client, DatabaseError  # noqa: E402


# ---------------------------------------------------------------------------
# A fake D1 REST endpoint
# ---------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status, payload):
        self.status_code = status
        self.text = json.dumps(payload)
        self.headers = {}

    def json(self):
        return json.loads(self.text)


class FakeD1Session:
    """Answers POSTs to D1's /raw endpoint from sqlite3, in the documented response shape."""

    def __init__(self, conn=None, *, atomic=True, stringify_params=False, fail_requests=None,
                 fail_once_when=None):
        self.conn = conn or sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
        self.atomic = atomic
        self.stringify_params = stringify_params
        self.fail_requests = dict(fail_requests or {})  # request index -> HTTP status
        self.fail_once_when = fail_once_when  # body -> bool; answers 503 the first time it matches
        self.bodies = []

    def post(self, url, data=None, headers=None, timeout=None):
        index = len(self.bodies)
        body = json.loads(data)
        self.bodies.append(body)
        assert url.endswith("/raw")
        failing = index in self.fail_requests
        if self.fail_once_when is not None and self.fail_once_when(body):
            self.fail_once_when = None
            self.fail_requests[index] = 503
            failing = True
        if failing:
            return FakeResponse(self.fail_requests[index], {
                "success": False, "errors": [{"code": 7500, "message": "Service unavailable"}],
                "messages": [], "result": []})
        statements = body["batch"] if "batch" in body else [body]
        out = []
        try:
            if self.atomic:
                self.conn.execute("BEGIN")
            for st in statements:
                params = list(st.get("params") or [])
                if self.stringify_params:
                    params = [None if p is None else str(p) for p in params]
                cur = self.conn.execute(st["sql"], db._sqlite_bindings(st["sql"], params))
                columns = [d[0] for d in cur.description] if cur.description else []
                rows = [[db._js_number(v) for v in r] for r in cur.fetchall()] if cur.description else []
                changes = max(cur.rowcount, 0)
                out.append({"success": True, "results": {"columns": columns, "rows": rows},
                            "meta": {"rows_read": len(rows), "rows_written": changes, "changes": changes,
                                     "duration": 0.1}})
            if self.atomic:
                self.conn.execute("COMMIT")
        except sqlite3.Error as exc:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            return FakeResponse(400, {"success": False, "errors": [{"code": 7500, "message": f"{exc}: SQLITE_ERROR"}],
                                      "messages": [], "result": []})
        return FakeResponse(200, {"success": True, "errors": [], "messages": [], "result": out})


def fake_d1(**kwargs):
    session = FakeD1Session(**kwargs)
    client = D1Client("acct", "dbid", "token", session=session, sleep=lambda s: None)
    return db.D1Backend(client=client), session


# ---------------------------------------------------------------------------
# A Postgres-shaped source
# ---------------------------------------------------------------------------
TRICKY_FLOATS = [0.1, 1 / 3, 2 / 3, 100.01, 1e-7, 123456.789, -45.6789012345678,
                 5.859612554782321e+15, 87.12345678901234, 0.30000000000000004]


def seed_source(backend, seasons=(2025, 2026)):
    games, teams, non_fbs, ratings = [], [], [], []
    for season in seasons:
        for i in range(40):
            gid = season * 1000 + i
            played = i % 7 != 0
            games.append({
                "id": gid, "season": season, "week": 1 + i % 15,
                "season_type": "regular" if i < 35 else "postseason",
                "start_date": pd.Timestamp(datetime(season, 9, 1, 16) + timedelta(days=i, minutes=i)),
                "home_team": f"Team {i % 9}", "home_score": (20 + i) if played else None,
                "away_team": "O'Brien Tech" if i == 3 else f"Team {(i + 4) % 9}",
                "away_score": (10 + i % 13) if played else None,
                "margin": (10 + i) if played else None, "winner": f"Team {i % 9}" if played else None,
                "alpha": TRICKY_FLOATS[i % len(TRICKY_FLOATS)], "neutral_site": bool(i % 2),
                "conference_game": None if i == 5 else bool(i % 3), "venue": "São Paulo Arena" if i == 2 else "Stadium",
                "venueid": 7000 + i, "home_conference": "SEC", "away_conference": None,
                "notes": "Bowl; with a semicolon -- and dashes" if i == 36 else None,
                "playoff_round_name": "First Round" if i >= 37 else None,
                "playoff_round_order": 1 if i >= 37 else None, "playoff_bracket_slot": None,
                "playoff_bowl_name": None, "playoff_home_seed": 5 if i >= 37 else None,
                "playoff_away_seed": 12 if i >= 37 else None,
            })
        for i in range(12):
            teams.append({
                "id": 100 + i, "season": season, "school": ["BYU", "Ball State", "Buffalo", "byu-x"][i % 4] + f" {i}",
                "mascot": "Cougars", "abbreviation": "BYU", "alternatenames": [f"A{i}", "Ü"] if i % 3 else ([] if i % 2 else None),
                "conference": "Big 12", "division": None, "classification": "fbs", "color": "#002E5D",
                "alternatecolor": None, "logos": [f"https://x/{i}.png"] if i % 4 else [], "twitter": None,
                "stadium_id": 5000 + i, "name": "LaVell Edwards", "city": "Provo", "state": "UT", "zip": "84602",
                "countrycode": "US", "timezone": "America/Denver", "latitude": 40.2 + i / 7,
                "longitude": -111.65 - i / 11, "elevation": float(1400 + i), "capacity": 63470,
                "constructionyear": 1964, "grass": None if i % 5 == 0 else bool(i % 2), "dome": i % 4 == 0,
            })
            ratings.append({"team": f"Team {i}", "rating": TRICKY_FLOATS[i % len(TRICKY_FLOATS)] * 50,
                            "wins": i % 8, "losses": 12 - i % 8, "ties": 0, "season": season, "week": 14})
        for i in range(5):
            non_fbs.append({"id": 900 + i if i else None, "season": season, "school": f"FCS {i}", "mascot": None,
                            "abbreviation": None, "conference": "Big Sky", "classification": "fcs",
                            "color": None, "alternatecolor": None,
                            "logos": None if i == 0 else ([] if i == 1 else [f"https://x/fcs{i}.png"])})
    backend.upsert("games", games, ["id"])
    backend.upsert("teams", teams, ["id", "season"])
    backend.upsert("non_fbs_teams", non_fbs, ["season", "school"])
    backend.upsert("ratings", ratings, ["team", "season", "week"])
    return {"games": len(games), "teams": len(teams), "non_fbs_teams": len(non_fbs), "ratings": len(ratings)}


def dump(conn, table):
    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
    rows = conn.execute(f"SELECT * FROM {table} ORDER BY " + ", ".join(cols)).fetchall()
    return [tuple((type(v).__name__, v) for v in r) for r in rows]


# ---------------------------------------------------------------------------
# Schema facts
# ---------------------------------------------------------------------------
def test_write_factors_come_from_the_schema():
    tables = mig.schema_tables()
    assert {t: i.write_factor for t, i in tables.items()} == {
        "games": 3, "teams": 3, "non_fbs_teams": 2, "ratings": 2}
    assert tables["ratings"].pk == ("season", "week", "team")
    assert tables["teams"].pk == ("id", "season")
    assert tables["games"].types["alpha"] == "REAL"
    assert "ratings_test" not in tables


def test_write_factor_tracks_a_schema_change(tmp_path):
    text = db.SCHEMA_PATH.read_text() + "\nCREATE INDEX IF NOT EXISTS idx_x ON ratings (team);\n"
    path = tmp_path / "d1.sql"
    path.write_text(text)
    assert mig.schema_tables(path)["ratings"].write_factor == 3


def test_split_sql_statements_matches_executescript():
    statements = mig.split_sql_statements(db.SCHEMA_PATH.read_text())
    assert len(statements) == 10
    assert not any(s.lstrip().startswith("--") for s in statements)
    a = sqlite3.connect(":memory:")
    for s in statements:
        a.execute(s)
    b = sqlite3.connect(":memory:")
    b.executescript(db.SCHEMA_PATH.read_text())
    q = "SELECT type, name, sql FROM sqlite_master ORDER BY name"
    assert a.execute(q).fetchall() == b.execute(q).fetchall()


def test_split_sql_keeps_semicolons_and_dashes_inside_strings():
    text = "SELECT 'a;b' AS x; -- c;omment\nSELECT 'it''s -- not a comment';\n  ;"
    assert mig.split_sql_statements(text) == ["SELECT 'a;b' AS x", "SELECT 'it''s -- not a comment'"]


# ---------------------------------------------------------------------------
# SQL literals
# ---------------------------------------------------------------------------
def _eval(literal):
    return sqlite3.connect(":memory:").execute("SELECT " + literal).fetchone()[0]


@pytest.mark.parametrize("value", [None, float("nan"), pd.NaT, pd.NA, np.nan])
def test_literal_null(value):
    assert mig.sql_literal(value) == "NULL"


def test_literal_scalars():
    assert mig.sql_literal(7) == "7"
    assert mig.sql_literal(np.int64(-12)) == "-12"
    assert mig.sql_literal(True) == "1" and mig.sql_literal(np.bool_(False)) == "0"
    assert mig.sql_literal("O'Brien") == "'O''Brien'"
    assert _eval(mig.sql_literal("it's \"São\" ü 🏈 ''")) == "it's \"São\" ü 🏈 ''"
    assert mig.sql_literal(["a", "b'c"]) == "'[\"a\", \"b''c\"]'"
    assert mig.sql_literal([]) == "'[]'"
    assert mig.sql_literal(pd.Timestamp("2026-09-05 16:00:00")) == "'2026-09-05 16:00:00'"
    aware = datetime(2026, 9, 5, 12, 0, tzinfo=timezone(timedelta(hours=-4)))
    assert mig.sql_literal(aware, "start_date") == "'2026-09-05 16:00:00'"
    assert mig.sql_literal(45.0, "home_score", "INTEGER") == "45"
    assert _eval(mig.sql_literal(45.0, "rating", "REAL")) == 45.0


def test_literal_rejects_what_d1_cannot_store():
    with pytest.raises(ValueError):
        mig.sql_literal(2 ** 53)
    with pytest.raises(ValueError):
        mig.sql_literal(float("inf"))
    with pytest.raises(ValueError):
        mig.sql_literal("a\x00b")
    with pytest.raises(ValueError):
        mig.sql_literal("Sept 5", "start_date")
    with pytest.raises(TypeError):
        mig.sql_literal(object())


def test_float_literals_read_back_bit_for_bit():
    import random
    import struct

    rng = random.Random(7)
    values = TRICKY_FLOATS + [-0.0, 0.0, 1.0, -3.0, 2.0 ** 70, -(2.0 ** 1000), 5e-324, 1.7976931348623157e308]
    values += [rng.uniform(-100, 100) for _ in range(3000)]
    while len(values) < 6000:
        f = struct.unpack("d", struct.pack("Q", rng.getrandbits(64)))[0]
        if math.isfinite(f):
            values.append(f)
    conn = sqlite3.connect(":memory:")
    for f in values:
        got = conn.execute("SELECT " + mig.float_literal(f)).fetchone()[0]
        assert got == f and math.copysign(1, got) == math.copysign(1, f), (f, mig.float_literal(f), got)


def test_insert_statements_respect_the_size_cap():
    info = mig.schema_tables()["ratings"]
    rows = [(f"Team {i} " + "x" * 50, i / 7, 1, 2, 0, 2026, 3) for i in range(2000)]
    statements = mig.insert_statements(info, rows, max_bytes=5000)
    assert len(statements) > 10
    assert all(len(s.encode()) < 5000 for s in statements)
    conn = sqlite3.connect(":memory:")
    conn.executescript(db.SCHEMA_PATH.read_text())
    for s in statements:
        conn.execute(s)
    assert conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0] == 2000
    with pytest.raises(ValueError):
        mig.insert_statements(info, [("x" * 6000, 1.0, 1, 1, 0, 2026, 1)], max_bytes=5000)


def test_content_hash_is_the_same_for_postgres_and_d1_shapes():
    info = mig.schema_tables()["games"]
    pg = {c: [None, None] for c in info.columns}
    pg.update({"id": [1, 2], "season": [2026, 2026], "start_date": pd.to_datetime(["2026-09-05 16:00", "2026-09-06 01:30"]),
               "home_score": [45.0, np.nan], "neutral_site": [True, None], "alpha": [1.0, 0.1]})
    d1 = {c: [None, None] for c in info.columns}
    d1.update({"id": [1, 2], "season": [2026, 2026], "start_date": ["2026-09-05 16:00:00", "2026-09-06 01:30:00"],
               "home_score": [45, None], "neutral_site": [1, None], "alpha": [1, 0.1]})
    a, b = pd.DataFrame(pg)[list(info.columns)], pd.DataFrame(d1)[list(info.columns)]
    assert mig.content_hash(info, a) == mig.content_hash(info, b)
    b.loc[1, "alpha"] = math.nextafter(0.1, 1)
    assert mig.content_hash(info, a) != mig.content_hash(info, b)


# ---------------------------------------------------------------------------
# Copy, re-copy, verify
# ---------------------------------------------------------------------------
@pytest.fixture
def source(_isolated_database):
    counts = seed_source(_isolated_database)
    return _isolated_database, counts


def test_dry_run_writes_nothing(source, capsys):
    pg, counts = source
    d1, session = fake_d1()
    assert mig.main([], postgres=pg, d1=d1) == 0
    out = capsys.readouterr().out
    assert "Dry run: nothing was written" in out
    assert session.conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] == 0
    # 80 games x3 + 24 teams x3 + 10 non_fbs x2 + 24 ratings x2
    assert "Projected D1 rows written: 380 " in out
    assert re.search(r"games\s+2025\s+40\s+0\s+3\s+120", out)
    assert "D1 usage: requests=" in out


def test_apply_copies_everything_and_verifies(source, capsys, monkeypatch):
    pg, counts = source
    monkeypatch.setattr(mig, "MAX_STATEMENT_BYTES", 4000)   # force many statements
    monkeypatch.setattr(mig, "MAX_BATCH_STATEMENTS", 3)     # and many batches
    d1, session = fake_d1()
    assert mig.main(["--apply"], postgres=pg, d1=d1) == 0
    out = capsys.readouterr().out
    assert "MIGRATION_VERIFIED" in out and "MIGRATION_MISMATCH" not in out
    for table in mig.TABLES:
        assert dump(session.conn, table) == dump(pg.connection, table), table
    assert "_migration_probe" not in out
    # Every write was a literal: no bound parameters in any batch.
    batches = [b["batch"] for b in session.bodies if "batch" in b]
    assert batches and all(not st["params"] for batch in batches for st in batch)
    assert all(len(batch) <= 3 for batch in batches)
    assert max(len(st["sql"].encode()) for batch in batches for st in batch) < 4000
    usage = re.search(r"D1 usage: requests=(\d+) rows_read=(\d+) rows_written=(\d+)", out)
    assert usage and int(usage.group(3)) >= sum(counts.values())


def test_batches_cap_statements_and_bytes():
    assert mig.MAX_BATCH_BYTES <= 1_000_000 and mig.MAX_BATCH_STATEMENTS <= 50
    assert mig.MAX_STATEMENT_BYTES < mig.MAX_BATCH_BYTES
    # 40 statements of ~90 KB: the byte cap, not the statement cap, splits them.
    stmts = [f"-- {i:03d} " + "x" * (mig.MAX_STATEMENT_BYTES - 8) for i in range(40)]
    batches = list(mig._batches(stmts))
    assert [st["sql"] for b in batches for st in b] == stmts  # order kept, nothing lost
    for b in batches:
        assert len(b) <= mig.MAX_BATCH_STATEMENTS
        assert sum(len(st["sql"].encode("utf-8")) for st in b) <= mig.MAX_BATCH_BYTES
        assert all(st["params"] == [] for st in b)
    assert len(batches) > 1 and max(len(b) for b in batches) == mig.MAX_BATCH_BYTES // mig.MAX_STATEMENT_BYTES
    # Small statements: the statement cap applies.
    assert [len(b) for b in mig._batches(["SELECT 1"] * 120)] == [50, 50, 20]
    # Bytes are counted in UTF-8, and a statement larger than the cap goes alone.
    assert [len(b) for b in mig._batches(["é" * 3, "a" * 4, "b"], max_bytes=10)] == [2, 1]
    assert [len(b) for b in mig._batches(["a" * 20, "b", "c"], max_bytes=10)] == [1, 2]
    assert list(mig._batches([])) == []


def test_apply_respects_the_byte_cap(source, capsys, monkeypatch):
    pg, _ = source
    monkeypatch.setattr(mig, "MAX_STATEMENT_BYTES", 4000)
    monkeypatch.setattr(mig, "MAX_BATCH_BYTES", 9000)
    d1, session = fake_d1()
    assert mig.main(["--apply"], postgres=pg, d1=d1) == 0
    out = capsys.readouterr().out
    assert "MIGRATION_VERIFIED" in out
    for table in mig.TABLES:
        assert dump(session.conn, table) == dump(pg.connection, table), table
    batches = [b["batch"] for b in session.bodies if "batch" in b]
    assert batches and all(sum(len(st["sql"].encode()) for st in b) <= 9000 for b in batches)


def test_recopy_replaces_one_season_and_leaves_others(source, capsys):
    pg, _ = source
    d1, session = fake_d1()
    assert mig.main(["--apply"], postgres=pg, d1=d1) == 0
    conn = session.conn
    conn.execute("INSERT INTO ratings (team, rating, wins, losses, ties, season, week) VALUES ('Ghost', 1.0, 0, 0, 0, 2025, 14)")
    conn.execute("UPDATE games SET home_score = 99 WHERE id = 2025001")
    conn.execute("UPDATE games SET home_score = 77 WHERE id = 2026001")
    pg.execute("UPDATE ratings SET rating = 12.5 WHERE season = 2025 AND team = 'Team 1'")
    capsys.readouterr()

    assert mig.main(["--apply", "--seasons", "2025"], postgres=pg, d1=d1) == 0
    out = capsys.readouterr().out
    assert "MIGRATION_VERIFIED" in out
    assert conn.execute("SELECT COUNT(*) FROM ratings WHERE team = 'Ghost'").fetchone()[0] == 0
    assert conn.execute("SELECT home_score FROM games WHERE id = 2025001").fetchone()[0] != 99
    assert conn.execute("SELECT rating FROM ratings WHERE season = 2025 AND team = 'Team 1'").fetchone()[0] == 12.5
    assert conn.execute("SELECT home_score FROM games WHERE id = 2026001").fetchone()[0] == 77  # untouched
    # The full verify now sees the 2026 difference.
    assert mig.main(["--verify"], postgres=pg, d1=d1) == 1
    out = capsys.readouterr().out
    assert "MIGRATION_MISMATCH: 1 table/season pair(s) differ: games 2026 (rows 40 vs 40)" in out


def test_verify_catches_one_ulp_and_extra_rows(source, capsys):
    pg, _ = source
    d1, session = fake_d1()
    assert mig.main(["--apply"], postgres=pg, d1=d1) == 0
    session.conn.execute("UPDATE ratings SET rating = ? WHERE season = 2026 AND team = 'Team 2'",
                         [math.nextafter(TRICKY_FLOATS[2] * 50, 1e9)])
    session.conn.execute("INSERT INTO non_fbs_teams (season, school) VALUES (2031, 'Only in D1')")
    capsys.readouterr()
    assert mig.main(["--verify"], postgres=pg, d1=d1) == 1
    out = capsys.readouterr().out
    assert "MIGRATION_MISMATCH: 2 table/season pair(s)" in out
    assert "ratings 2026" in out and "non_fbs_teams 2031 (rows 0 vs 1)" in out


def test_apply_refuses_over_budget(source, capsys, monkeypatch):
    pg, _ = source
    monkeypatch.setattr(mig, "WRITE_BUDGET", 100)
    d1, session = fake_d1()
    assert mig.main(["--apply"], postgres=pg, d1=d1) == 2
    out = capsys.readouterr().out
    assert "REFUSING --apply" in out and "--allow-over-budget" in out
    assert session.conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] == 0
    assert mig.main(["--apply", "--allow-over-budget"], postgres=pg, d1=d1) == 0
    assert "MIGRATION_VERIFIED" in capsys.readouterr().out


def test_budget_counts_deletes_of_rows_already_there(source, capsys):
    pg, _ = source
    d1, _ = fake_d1()
    assert mig.main(["--apply"], postgres=pg, d1=d1) == 0
    capsys.readouterr()
    assert mig.main(["--seasons", "2026"], postgres=pg, d1=d1) == 0
    out = capsys.readouterr().out
    assert "Projected D1 rows written: 380 " in out  # 190 inserted + 190 deleted for 2026


def test_transient_failure_resends_the_whole_unit(source, capsys):
    pg, _ = source
    d1, session = fake_d1()
    assert mig.main(["--apply", "--seasons", "2025"], postgres=pg, d1=d1) == 0
    capsys.readouterr()
    session.fail_once_when = lambda body: any(
        st["sql"].startswith('DELETE FROM "non_fbs_teams"') for st in body.get("batch", []))
    assert mig.main(["--apply", "--seasons", "2025"], postgres=pg, d1=d1) == 0
    out = capsys.readouterr().out
    assert "resending the unit" in out and "MIGRATION_VERIFIED" in out
    assert session.fail_once_when is None


def test_hard_failure_ends_with_db_failure(source, capsys):
    pg, _ = source
    d1, session = fake_d1()
    session.conn.execute("CREATE TABLE ratings (team TEXT)")  # a wrong pre-existing table
    with pytest.raises(DatabaseError):
        mig.main(["--apply", "--seasons", "2025"], postgres=pg, d1=d1)
    assert "DB_FAILURE" in capsys.readouterr().out


def test_rollback_direction_needs_seasons_and_copies_back(source, capsys):
    pg, _ = source
    d1, session = fake_d1()
    assert mig.main(["--apply"], postgres=pg, d1=d1) == 0
    assert mig.main(["--direction", "d1-to-postgres"], postgres=pg, d1=d1) == 2
    # A change made on D1 after cutover is copied back for that season only.
    session.conn.execute("UPDATE ratings SET rating = 3.25, wins = 11 WHERE season = 2026 AND team = 'Team 3'")
    session.conn.execute("DELETE FROM games WHERE id = 2026039")
    session.conn.execute("UPDATE ratings SET rating = 9.75 WHERE season = 2025 AND team = 'Team 3'")
    capsys.readouterr()
    assert mig.main(["--direction", "d1-to-postgres", "--seasons", "2026", "--apply"], postgres=pg, d1=d1) == 0
    out = capsys.readouterr().out
    assert "MIGRATION_VERIFIED" in out and "Applied database/schema" not in out
    conn = pg.connection
    assert conn.execute("SELECT rating, wins FROM ratings WHERE season = 2026 AND team = 'Team 3'").fetchone() == (3.25, 11)
    assert conn.execute("SELECT COUNT(*) FROM games WHERE id = 2026039").fetchone()[0] == 0
    assert conn.execute("SELECT rating FROM ratings WHERE season = 2025 AND team = 'Team 3'").fetchone()[0] != 9.75
    for table in mig.TABLES:
        a = [r for r in dump(conn, table)]
        b = [r for r in dump(session.conn, table)]
        if table == "ratings":
            continue
        assert a == b, table


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------
def _probe(capsys, **kwargs):
    d1, session = fake_d1(**kwargs)
    session.conn.execute("CREATE TABLE ratings (team TEXT)")
    assert mig.main(["--probe"], d1=d1) == 0
    out = capsys.readouterr().out
    block = out[out.index("PROBE RESULT"):out.index("END PROBE RESULT")]
    tables = [r[0] for r in session.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    return block, tables, session


def test_probe_reports_an_atomic_d1(capsys):
    block, tables, session = _probe(capsys)
    assert tables == ["ratings"]  # the scratch table is dropped; nothing else is created
    assert "numbers and null bind as numbers/null: yes" in block
    assert "'t_whole_float': " in block  # reported; on D1's JS runtime JSON 3.0 may bind as integer
    assert re.search(r"datetime\('now'\): '\d{4}-\d\d-\d\d \d\d:\d\d:\d\d' \(YYYY-MM-DD HH:MM:SS: yes\)", block)
    assert "50-statement batch: accepted (50 results, 50 rows present)" in block
    assert "batch all-or-nothing: yes" in block and "rolled back" in block
    assert "UNIQUE constraint failed" in block
    assert "response shape: {success: bool, errors: [], messages: [], result: [{success: bool, results:" in block
    assert "'rows_written'" in block
    assert "~89 KB literal statement: accepted (8" in block
    assert "(exact form): 0 of 200" in block
    assert all(not b.get("sql", "").startswith(("DELETE FROM \"ratings\"", "INSERT INTO \"ratings\""))
               for b in session.bodies)


def test_probe_reports_a_non_atomic_batch(capsys):
    block, tables, _ = _probe(capsys, atomic=False)
    assert "batch all-or-nothing: NO" in block and "KEPT" in block
    assert tables == ["ratings"]


def test_probe_reports_string_only_params(capsys):
    block, _, _ = _probe(capsys, stringify_params=True)
    assert "numbers and null bind as numbers/null: NO" in block


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------
WORKFLOW = REPO / ".github" / "workflows" / "migrate-to-d1.yml"


def test_workflow_wiring():
    src = WORKFLOW.read_text()
    assert "workflow_dispatch:" in src and "schedule:" not in src
    for value in ("probe", "dry_run", "apply", "verify", "postgres-to-d1", "d1-to-postgres", "allow_over_budget", "seasons"):
        assert value in src
    assert "group: weekly-rankings" in src and "cancel-in-progress: false" in src
    for secret in ("DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD", "DB_PORT",
                   "CF_ACCOUNT_ID", "CF_D1_DATABASE_ID", "CF_D1_API_TOKEN"):
        assert f"{secret}: ${{{{ secrets.{secret} }}}}" in src
    assert "DB_BACKEND" not in src.split("\non:", 1)[1]  # backends are built explicitly
    for marker in ("DB_FAILURE", "MIGRATION_MISMATCH", "COMPARE_RESULT: FAIL"):
        assert f'grep -q "{marker}"' in src
    assert "scripts/migrate_to_d1.py" in src and "python-version: '3.12'" in src
    assert "uv sync --frozen --extra pipeline" in src
    assert "|| true" not in src and "continue-on-error" not in src
