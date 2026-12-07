"""database/schema/d1.sql: loads into SQLite, keeps the production column lists, and the views
behave as designed (rankings_games, schedule_grid)."""

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SCHEMA = Path(__file__).resolve().parent.parent / "database" / "schema" / "d1.sql"

# Column order of the production tables and views (snapshot 2026-12-01). SELECT * callers rely
# on it, so a change here is deliberate.
GAMES_COLUMNS = [
    "id", "season", "week", "season_type", "start_date", "home_team", "home_score", "away_team",
    "away_score", "margin", "winner", "alpha", "neutral_site", "conference_game", "venue",
    "venueid", "home_conference", "away_conference", "notes", "playoff_round_name",
    "playoff_round_order", "playoff_bracket_slot", "playoff_bowl_name", "playoff_home_seed",
    "playoff_away_seed",
]
TEAMS_COLUMNS = [
    "id", "season", "school", "mascot", "abbreviation", "alternatenames", "conference",
    "division", "classification", "color", "alternatecolor", "logos", "twitter", "stadium_id",
    "name", "city", "state", "zip", "countrycode", "timezone", "latitude", "longitude",
    "elevation", "capacity", "constructionyear", "grass", "dome",
]
NON_FBS_COLUMNS = [
    "id", "season", "school", "mascot", "abbreviation", "conference", "classification", "color",
    "alternatecolor", "logos",
]
RATINGS_COLUMNS = ["team", "rating", "wins", "losses", "ties", "season", "week"]
# rankings_games predates notes/playoff_* and has always had exactly the first 18 columns.
RANKINGS_GAMES_COLUMNS = GAMES_COLUMNS[:18]
SCHEDULE_GRID_COLUMNS = [
    "game_id", "season", "week", "season_type", "team", "opponent", "conference", "home_away",
    "team_score", "opp_score", "status", "neutral_site", "conference_game", "start_date", "notes",
    "playoff_round_name", "playoff_round_order", "playoff_bracket_slot", "playoff_bowl_name",
    "team_seed", "opp_seed",
]


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    c.executescript(SCHEMA.read_text())
    yield c
    c.close()


def _columns(conn, relation):
    return [r[1] for r in conn.execute(f"PRAGMA table_info({relation})")]


def _insert_game(conn, **values):
    row = {"id": 1, "season": 2025, "week": 1, "season_type": "regular",
           "start_date": "2025-08-30 16:00:00", "home_team": "Home U", "home_score": 0,
           "away_team": "Away St", "away_score": 0, "neutral_site": 0, "conference_game": 1,
           "home_conference": "SEC", "away_conference": "ACC"}
    row.update(values)
    cols = ", ".join(row)
    conn.execute(f"INSERT INTO games ({cols}) VALUES ({', '.join('?' for _ in row)})", list(row.values()))


def _utc(delta):
    return (datetime.now(timezone.utc) + delta).strftime("%Y-%m-%d %H:%M:%S")


def test_schema_is_rerunnable(conn):
    conn.executescript(SCHEMA.read_text())


def test_schema_avoids_statements_d1_rejects():
    text = SCHEMA.read_text().upper()
    code = "\n".join(line.split("--")[0] for line in text.splitlines())
    for word in ("BEGIN", "COMMIT", "PRAGMA", "CREATE OR REPLACE", "::", "NOW()"):
        assert word not in code


@pytest.mark.parametrize("relation, expected", [
    ("games", GAMES_COLUMNS),
    ("teams", TEAMS_COLUMNS),
    ("non_fbs_teams", NON_FBS_COLUMNS),
    ("ratings", RATINGS_COLUMNS),
    ("rankings_games", RANKINGS_GAMES_COLUMNS),
    ("schedule_grid", SCHEDULE_GRID_COLUMNS),
])
def test_column_lists_match_production(conn, relation, expected):
    assert _columns(conn, relation) == expected


def test_ratings_test_not_created(conn):
    assert _columns(conn, "ratings_test") == []


def test_primary_keys(conn):
    def pk(table):
        rows = sorted((r[5], r[1]) for r in conn.execute(f"PRAGMA table_info({table})") if r[5])
        return [name for _, name in rows]

    assert pk("games") == ["id"]
    assert pk("teams") == ["id", "season"]
    assert pk("non_fbs_teams") == ["season", "school"]
    assert pk("ratings") == ["season", "week", "team"]


def test_only_the_two_planned_indexes(conn):
    names = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_autoindex%'")}
    assert names == {"idx_games_season_week", "idx_teams_season"}


def test_rankings_games_is_regular_season_only(conn):
    _insert_game(conn, id=1, season_type="regular")
    _insert_game(conn, id=2, season_type="postseason")
    assert [r[0] for r in conn.execute("SELECT id FROM rankings_games")] == [1]


def test_schedule_grid_two_rows_per_game_with_flipped_sides(conn):
    _insert_game(conn, id=7, home_score=31, away_score=10, playoff_home_seed=1, playoff_away_seed=8,
                 start_date=_utc(-timedelta(days=2)))
    rows = conn.execute(
        "SELECT home_away, team, opponent, team_score, opp_score, conference, team_seed, opp_seed, status "
        "FROM schedule_grid WHERE game_id = 7 ORDER BY home_away DESC").fetchall()
    assert rows == [
        ("home", "Home U", "Away St", 31, 10, "SEC", 1, 8, "win"),
        ("away", "Away St", "Home U", 10, 31, "ACC", 8, 1, "loss"),
    ]


@pytest.mark.parametrize("start_delta, home, away, expected_home, expected_away", [
    (timedelta(hours=3), 0, 0, "upcoming", "upcoming"),       # future, unplayed 0-0
    (timedelta(hours=3), 21, 14, "upcoming", "upcoming"),     # future wins over any score
    (-timedelta(hours=3), 21, 14, "win", "loss"),
    (-timedelta(hours=3), 3, 24, "loss", "win"),
    (-timedelta(hours=3), 0, 0, "upcoming", "upcoming"),      # kicked off, not yet scored
    (-timedelta(seconds=90), 7, 0, "win", "loss"),            # just started: compared to now in UTC
])
def test_schedule_grid_status_around_now(conn, start_delta, home, away, expected_home, expected_away):
    _insert_game(conn, id=1, start_date=_utc(start_delta), home_score=home, away_score=away)
    status = dict(conn.execute("SELECT home_away, status FROM schedule_grid"))
    assert status == {"home": expected_home, "away": expected_away}


def test_datetime_now_has_the_start_date_format(conn):
    (now,) = conn.execute("SELECT datetime('now')").fetchone()
    datetime.strptime(now, "%Y-%m-%d %H:%M:%S")


@pytest.mark.parametrize("sql, params", [
    ("SELECT * FROM schedule_grid WHERE season = ?", (2025,)),
    ("SELECT * FROM schedule_grid WHERE season = ? ORDER BY game_id, home_away", (2025,)),
    ("SELECT * FROM schedule_grid WHERE season = ? AND week = ?", (2025, 3)),
])
def test_schedule_grid_season_filter_uses_index_in_both_union_arms(conn, sql, params):
    plan = [r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + sql, params)]
    games_steps = [step for step in plan if " games " in f" {step} "]
    assert len(games_steps) == 2, plan
    assert all("USING INDEX idx_games_season_week" in step for step in games_steps), plan
    assert not any(step.startswith("SCAN games") for step in plan), plan


def test_teams_season_filter_uses_index(conn):
    plan = [r[3] for r in conn.execute("EXPLAIN QUERY PLAN SELECT * FROM teams WHERE season = ?", (2025,))]
    assert any("idx_teams_season" in step for step in plan), plan


def test_ratings_week_lookup_uses_primary_key(conn):
    plan = [r[3] for r in conn.execute(
        "EXPLAIN QUERY PLAN SELECT team, rating FROM ratings WHERE season = ? AND week = ?", (2025, 5))]
    assert any("sqlite_autoindex_ratings" in step or "PRIMARY KEY" in step for step in plan), plan
