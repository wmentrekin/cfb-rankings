"""End to end on the SQLite schema D1 runs: ingest -> ratings -> rankings / Season Grid / Playoffs.

Everything here runs on db.LocalSQLiteBackend (database/schema/d1.sql in process, with every
parameter and result sent through the same /raw JSON shapes and conversion code as the D1
backend). Only the CFBD HTTP layer is faked (`cfbd_get` in the three ingest modules); the ingest
writers, the rating model, model_to_db and the artifact builders are the real ones. Nothing is
uploaded: the payloads come from the same load_*_payload functions the publishers call.

What is pinned:
  * what the ingest stores: start_date as naive-UTC 'YYYY-MM-DD HH:MM:SS', booleans as 0/1,
    lists as JSON text with NULL and '[]' kept apart, and that re-running an ingest is an upsert;
  * the ratings the model computed are exactly the rows read back;
  * the three payloads are sensible (ranks, records, deltas, logos, grid cells, a 12-team field);
  * the payloads are STABLE: the same data ingested in reverse order gives identical payloads
    and identical ratings (the ORDER BY on every read the model and builders use, plan R2);
  * main.py on this backend: a healthy --no-publish run writes ratings, uploads nothing and
    reports no DB_FAILURE; --staging writes no ratings; a schema mismatch or any database error
    (even one a step tolerates) ends the run with a DB_FAILURE line and exit code 1.
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd  # type: ignore
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main  # noqa: E402
from artifacts import playoffs as playoffs_artifact  # noqa: E402
from artifacts import rankings as rankings_artifact  # noqa: E402
from artifacts import schedule as schedule_artifact  # noqa: E402
from database import db, get_games, get_non_fbs_teams, get_teams  # noqa: E402
from database.db_failures import run_with_db_failure_check  # noqa: E402
from database.model_to_db import insert_model_results_to_db, ratings_to_df  # noqa: E402
from model import process_data  # noqa: E402
from model.model import get_ratings  # noqa: E402

SEASON = 2026
PRIOR = 2025
CONFERENCES = {
    "ACC": ["Clemson", "Duke", "Miami", "Virginia"],
    "Big Ten": ["Indiana", "Michigan", "Ohio State", "Oregon"],
    "SEC": ["Alabama", "Georgia", "LSU", "Texas"],
    "Big 12": ["BYU", "Kansas", "TCU", "Utah"],
    "Sun Belt": ["Appalachian State", "Georgia Southern", "James Madison", "Troy"],
}
INDEPENDENT = "Notre Dame"
FBS = [t for teams in CONFERENCES.values() for t in teams] + [INDEPENDENT]
CONFERENCE_OF = {t: c for c, teams in CONFERENCES.items() for t in teams}
CONFERENCE_OF[INDEPENDENT] = "FBS Independents"
# Non-FBS opponents: one with a logo, one CFBD has no logo for ([]), one with no logos key at all.
FCS_WITH_LOGO, FCS_EMPTY_LOGOS, FCS_NO_LOGO_KEY = "Montana State", "Valparaiso", "Mercyhurst"
RATED_WEEKS = (2, 3)


def _logos(name):
    slug = name.lower().replace(" ", "-")
    return [f"https://a.espncdn.com/i/teamlogos/ncaa/500/{slug}.png",
            f"https://a.espncdn.com/i/teamlogos/ncaa/500-dark/{slug}.png",
            f"https://a.espncdn.com/i/teamlogos/ncaa/logos-dark/32/{slug}.png"]


def _fbs_team_json(team_id, school):
    return {
        "id": team_id, "school": school, "mascot": f"{school} Mascots", "abbreviation": school[:4].upper(),
        "alternateNames": [school, school.upper()] if team_id % 3 else [],
        "conference": CONFERENCE_OF[school], "division": None, "classification": "fbs",
        "color": "#000000", "alternateColor": "#ffffff", "logos": _logos(school),
        "twitter": f"@{school.replace(' ', '')}",
        "location": {
            "id": 5000 + team_id, "name": f"{school} Stadium", "city": "Town", "state": "ST",
            "zip": "00000", "countryCode": "US", "timezone": "America/New_York",
            "latitude": 30.5 + team_id / 7, "longitude": -90.25 - team_id / 11, "elevation": 100.0 + team_id,
            "capacity": 50000 + team_id, "constructionYear": 1920 + team_id,
            # grass/dome exercise True, False and NULL.
            "grass": None if team_id % 5 == 0 else bool(team_id % 2), "dome": team_id % 4 == 0,
        },
    }


def _all_teams_json():
    fbs = [_fbs_team_json(100 + i, school) for i, school in enumerate(FBS)]
    non_fbs = [
        {"id": 900, "school": FCS_WITH_LOGO, "mascot": "Bobcats", "abbreviation": "MTST",
         "conference": "Big Sky", "classification": "fcs", "color": "#002", "alternateColor": "#ccc",
         "logos": _logos(FCS_WITH_LOGO)},
        {"id": 901, "school": FCS_EMPTY_LOGOS, "mascot": "Beacons", "abbreviation": "VALP",
         "conference": "Pioneer", "classification": "fcs", "color": "#630", "alternateColor": "#ff0",
         "logos": []},
        {"id": 902, "school": FCS_NO_LOGO_KEY, "mascot": "Lakers", "abbreviation": "MERC",
         "conference": "NEC", "classification": "fcs", "color": "#063", "alternateColor": "#fff"},
    ]
    return fbs, non_fbs


def _round_robin(teams):
    """Three rounds of two games for a four-team conference."""
    a, b, c, d = teams
    return [[(a, b), (c, d)], [(a, c), (b, d)], [(a, d), (b, c)]]


def _games_json(season):
    """Regular-season weeks 1-3 played (conference round robins plus a few non-conference and
    FCS games), week 4 scheduled and unplayed (0-0, no points from CFBD)."""
    games = []
    gid = season * 1000

    def add(week, home, away, home_pts, away_pts, *, conference_game, neutral=False, played=True, notes=None):
        nonlocal gid
        gid += 1
        kickoff = datetime(season, 9, 5, 16, 0) + timedelta(days=7 * (week - 1), hours=gid % 5)
        games.append({
            "id": gid, "season": season, "week": week, "seasonType": "regular",
            "startDate": kickoff.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            "homeTeam": home, "homePoints": home_pts if played else None,
            "awayTeam": away, "awayPoints": away_pts if played else None,
            "neutralSite": neutral, "conferenceGame": conference_game,
            "venue": f"{home} Stadium", "venueId": 7000 + gid % 100,
            "homeConference": CONFERENCE_OF.get(home, "Big Sky"),
            "awayConference": CONFERENCE_OF.get(away, "Big Sky"),
            "notes": notes,
        })

    strength = {t: (len(FBS) - i) for i, t in enumerate(sorted(FBS, key=lambda t: (hash_name(t) + season) % 97))}
    for conference, teams in CONFERENCES.items():
        for week, pairs in enumerate(_round_robin(teams), start=1):
            for home, away in pairs:
                hs = 17 + strength[home] + (week * 3) % 7
                as_ = 14 + strength[away] + (week * 5) % 6
                if hs == as_:
                    hs += 3
                add(week, home, away, hs, as_, conference_game=True, neutral=(conference == "Big 12" and week == 2))
    add(1, INDEPENDENT, FCS_WITH_LOGO, 45, 10, conference_game=False)
    add(2, "Alabama", FCS_EMPTY_LOGOS, 52, 7, conference_game=False)
    add(2, FCS_NO_LOGO_KEY, "Miami", 13, 10, conference_game=False, notes="FCS upset")
    add(3, INDEPENDENT, "Ohio State", 24, 27, conference_game=False, neutral=True, notes="Shamrock Series")
    add(3, "Troy", "LSU", 20, 31, conference_game=False)
    add(4, "Georgia", "Clemson", None, None, conference_game=False, played=False)
    add(4, INDEPENDENT, "Utah", None, None, conference_game=False, played=False)
    return games


def hash_name(name):
    """A stable (unsalted) per-team number, so the fixture's scores never depend on PYTHONHASHSEED."""
    return sum(ord(ch) * (i + 1) for i, ch in enumerate(name))


class FakeCFBD:
    """Answers the three CFBD endpoints the ingest calls, from the fixture above."""

    def __init__(self, reverse=False):
        self.reverse = reverse
        self.calls = []

    def _order(self, items):
        return list(reversed(items)) if self.reverse else list(items)

    def __call__(self, url, headers=None, params=None, **kwargs):
        self.calls.append((url, dict(params or {})))
        if url.endswith("/teams/fbs") or "/teams/fbs?" in url:
            payload = self._order(_all_teams_json()[0])
        elif url.endswith("/teams"):
            fbs, non_fbs = _all_teams_json()
            payload = self._order(fbs + non_fbs)
        elif url.endswith("/games"):
            params = params or {}
            if params.get("seasonType") != "regular":
                payload = []
            else:
                payload = [g for g in _games_json(int(params["year"]))
                           if not params.get("week") or g["week"] == int(params["week"])]
                payload = self._order(payload)
        else:
            raise AssertionError(f"unexpected CFBD call {url}")
        response = mock.Mock()
        response.json.return_value = json.loads(json.dumps(payload))
        return response


class _CFBD:
    """Context manager patching cfbd_get in every ingest module."""

    def __init__(self, fake):
        self.fake = fake
        self.patches = [mock.patch.object(m, "cfbd_get", fake) for m in (get_games, get_teams, get_non_fbs_teams)]

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self.fake

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()


def ingest_and_rate(reverse=False):
    """The real ingest writers for both seasons, then the real model + model_to_db for each
    rated week. Returns {week: ratings DataFrame as computed in memory}."""
    with _CFBD(FakeCFBD(reverse=reverse)):
        for year in (PRIOR, SEASON):
            get_teams.load_teams_to_db(year)
            get_non_fbs_teams.load_non_fbs_teams_to_db(year)
            weeks = (1, 2, 3, 4)
            for week in (reversed(weeks) if reverse else weeks):
                get_games.load_games_to_db(year, week)
            get_games.load_games_to_db(year, week=None, season_type="postseason")
    computed = {}
    for week in RATED_WEEKS:
        ratings, records = get_ratings(SEASON, week)
        df = ratings_to_df(ratings, records, SEASON, week)
        insert_model_results_to_db(df)
        computed[week] = df
    return computed


def build_payloads(backend=None):
    rankings = rankings_artifact.load_rankings_payload(SEASON, RATED_WEEKS[-1], backend)
    grid = schedule_artifact.load_schedule_payload(SEASON, backend)
    bracket = playoffs_artifact.load_playoffs_payload(SEASON, backend)
    return rankings, grid, bracket


def read_everything():
    """Every read the model and the artifact builders make, from the current backend, as plain
    ordered Python values (row order and dict key order included)."""
    import season_end

    def rows(df):
        return json.loads(df.to_json(orient="split", date_format="iso"))

    state = season_end.read_season_state(SEASON)
    return {
        "model games": rows(process_data.get_games_by_year_week(SEASON, 3)),
        "model teams": rows(process_data.get_fbs_teams_by_year(SEASON)),
        "ratings with conference": rows(rankings_artifact.get_ratings_with_conference(None, SEASON, 3)),
        "schedule_grid rows": json.loads(json.dumps(schedule_artifact._fetch_schedule_grid_rows(None, SEASON), default=str)),
        "teams meta": list(schedule_artifact._fetch_teams_meta(None, SEASON).items()),
        "non-FBS logos": list(schedule_artifact._fetch_non_fbs_logos(None, SEASON).items()),
        "team ranks": list(schedule_artifact._fetch_team_ranks(None, SEASON).items()),
        "season state": [state.final_week, sorted(state.rated_weeks), [str(d) for d in state.start_dates],
                         [str(d) for d in state.unresolved_start_dates]],
    }


def _without_timestamps(payload):
    payload = json.loads(json.dumps(payload))
    payload.pop("generated_at_utc", None)
    return payload


@pytest.fixture
def loaded(_isolated_database):
    """The conftest's fresh LocalSQLiteBackend, with the fixture ingested and two weeks rated."""
    computed = ingest_and_rate()
    return _isolated_database, computed


# ---------------------------------------------------------------------------
# What the ingest stores
# ---------------------------------------------------------------------------
def test_ingest_stores_d1_formats(loaded):
    backend, _ = loaded
    conn = backend.connection
    n_games = conn.execute("SELECT COUNT(*) FROM games WHERE season = ?", [SEASON]).fetchone()[0]
    assert n_games == len(_games_json(SEASON))
    starts = [r[0] for r in conn.execute("SELECT start_date FROM games")]
    assert starts and all(len(s) == 19 and s[10] == " " for s in starts), starts[:3]
    first = conn.execute(
        "SELECT start_date, neutral_site, conference_game, home_score, away_score, winner, margin "
        "FROM games WHERE id = ?", [SEASON * 1000 + 1]).fetchone()
    assert first[0] == "2026-09-05 17:00:00"  # 16:00Z + (id % 5) hours, stored naive UTC
    assert first[1] in (0, 1) and first[2] == 1
    unplayed = conn.execute(
        "SELECT home_score, away_score, winner FROM games WHERE season = ? AND week = 4", [SEASON]).fetchall()
    assert unplayed and all(r == (0, 0, None) for r in unplayed)

    logos = dict(conn.execute("SELECT school, logos FROM non_fbs_teams WHERE season = ?", [SEASON]).fetchall())
    assert json.loads(logos[FCS_WITH_LOGO]) == _logos(FCS_WITH_LOGO)
    assert logos[FCS_EMPTY_LOGOS] == "[]" and logos[FCS_NO_LOGO_KEY] == "[]"
    team = conn.execute(
        "SELECT alternatenames, logos, grass, dome, latitude FROM teams WHERE season = ? AND id = 100",
        [SEASON]).fetchone()
    assert json.loads(team[1]) == _logos(FBS[0])
    assert json.loads(team[0]) == [FBS[0], FBS[0].upper()]
    assert team[2] is None and team[3] == 1  # grass NULL, dome True
    empty_names, grass, dome = conn.execute(
        "SELECT alternatenames, grass, dome FROM teams WHERE season = ? AND id = 102", [SEASON]).fetchone()
    assert empty_names == "[]" and (grass, dome) == (0, 0)  # an empty list stays '[]', False is 0
    assert team[4] == pytest.approx(30.5 + 100 / 7)

    # Read back through the seam: the Python types callers get from Postgres.
    df = db.read_df("SELECT * FROM games WHERE season = :s ORDER BY id", {"s": SEASON})
    assert str(df["start_date"].dtype) == "datetime64[ns]"
    assert df["neutral_site"].map(type).eq(bool).all()
    teams = db.read_df("SELECT * FROM teams WHERE season = :s ORDER BY school", {"s": SEASON})
    assert list(teams["school"]) == sorted(FBS)
    assert isinstance(teams["logos"].iloc[0], list) and isinstance(teams["alternatenames"].iloc[0], list)


def test_re_ingesting_is_an_upsert_not_a_duplicate(loaded):
    backend, _ = loaded
    conn = backend.connection
    before = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("games", "teams", "non_fbs_teams")}
    with _CFBD(FakeCFBD()):
        get_teams.load_teams_to_db(SEASON)  # was a to_sql append: a repeat now updates (plan R6)
        get_non_fbs_teams.load_non_fbs_teams_to_db(SEASON)
        get_games.load_games_to_db(SEASON, 3)
        assert get_games.load_upcoming_games_to_db(SEASON, 3) == 2
    after = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("games", "teams", "non_fbs_teams")}
    assert after == before


def test_stored_ratings_are_exactly_what_the_model_computed(loaded):
    backend, computed = loaded
    for week, df in computed.items():
        stored = db.read_df(
            "SELECT team, rating, wins, losses, ties, season, week FROM ratings "
            "WHERE season = :s AND week = :w ORDER BY team", {"s": SEASON, "w": week})
        expected = df.sort_values("team").reset_index(drop=True)
        assert list(stored["team"]) == list(expected["team"]) == sorted(FBS)
        assert list(stored["rating"]) == list(expected["rating"])  # bit-for-bit floats
        for col in ("wins", "losses", "ties", "season", "week"):
            assert [int(v) for v in stored[col]] == [int(v) for v in expected[col]], col


# ---------------------------------------------------------------------------
# The three payloads
# ---------------------------------------------------------------------------
def test_rankings_payload_is_sensible(loaded):
    rankings, _, _ = build_payloads()
    assert rankings["season"] == SEASON and rankings["week"] == RATED_WEEKS[-1]
    rows = rankings["rankings"]
    assert [r["rank"] for r in rows] == list(range(1, len(FBS) + 1))
    assert sorted(r["team"] for r in rows) == sorted(FBS)
    ratings = [r["rating"] for r in rows]
    assert ratings == sorted(ratings, reverse=True)
    by_team = {r["team"]: r for r in rows}
    assert by_team["Notre Dame"]["record"] == "1-1"  # beat Montana State (FCS), lost to Ohio State
    expected = {t: [0, 0] for t in FBS}  # every played game through week 3, FCS games included
    for g in _games_json(SEASON):
        if g["week"] <= RATED_WEEKS[-1] and g["homePoints"] is not None:
            won, lost = ((g["homeTeam"], g["awayTeam"]) if g["homePoints"] > g["awayPoints"]
                         else (g["awayTeam"], g["homeTeam"]))
            if won in expected:
                expected[won][0] += 1
            if lost in expected:
                expected[lost][1] += 1
    assert {t: r["record"] for t, r in by_team.items()} == {t: f"{w}-{l}" for t, (w, l) in expected.items()}
    assert by_team["Alabama"]["logo"] == _logos("Alabama")[2]
    assert by_team["Alabama"]["conference"] == "SEC" and by_team["Ohio State"]["conference"] == "BIG 10"
    assert by_team["Notre Dame"]["conference"] == "FBS Independent"
    assert any(r["delta"] != 0 for r in rows), "week 3 must move against week 2"
    week2 = rankings_artifact.load_rankings_payload(SEASON, 2)
    rank2 = {r["team"]: r["rank"] for r in week2["rankings"]}
    assert all(r["delta"] == rank2[r["team"]] - r["rank"] for r in rows)


def test_season_grid_payload_is_sensible(loaded):
    _, grid, _ = build_payloads()
    assert grid["season"] == SEASON
    conferences = {c["name"]: c for c in grid["conferences"]}
    teams = [t for c in grid["conferences"] for t in c["teams"]]
    assert sorted(t["team"] for t in teams) == sorted(FBS)
    nd = next(t for t in teams if t["team"] == INDEPENDENT)
    cells = [w for w in nd["weeks"] if w.get("opponent")]
    opponents = {w["opponent"]: w for w in cells}
    assert {FCS_WITH_LOGO, "Ohio State", "Utah"} <= set(opponents)
    assert opponents[FCS_WITH_LOGO]["status"] == "win"
    assert opponents["Ohio State"]["status"] == "loss"
    assert opponents["Utah"]["status"] == "upcoming"
    assert json.dumps(grid).count(_logos(FCS_WITH_LOGO)[2]) >= 1, "the FCS opponent's logo comes from non_fbs_teams"
    assert len(conferences) == 6  # five conferences plus the independents


def test_playoffs_payload_is_a_twelve_team_projection(loaded):
    _, _, bracket = build_payloads()
    assert bracket is not None
    assert bracket["season"] == SEASON and bracket["kind"] == "projected"
    assert bracket["as_of_week"] == RATED_WEEKS[-1]
    assert len(bracket["teams"]) == 12
    assert sorted(t["seed"] for t in bracket["teams"]) == list(range(1, 13))
    assert len({t["team"] for t in bracket["teams"]}) == 12


def test_payloads_and_ratings_do_not_depend_on_insertion_order(loaded):
    """The same data ingested in reverse order into a second database gives identical ratings and
    identical payloads: every read the model and the builders use is explicitly ordered."""
    forward_backend, forward_ratings = loaded
    forward = [_without_timestamps(p) for p in build_payloads(forward_backend)]
    # Building twice from the same database is stable too.
    assert forward == [_without_timestamps(p) for p in build_payloads(forward_backend)]

    forward_reads = read_everything()

    reverse_backend = db.LocalSQLiteBackend()
    db.set_backend(reverse_backend)
    try:
        reverse_ratings = ingest_and_rate(reverse=True)
        reverse = [_without_timestamps(p) for p in build_payloads(reverse_backend)]
        reverse_reads = read_everything()
    finally:
        db.set_backend(forward_backend)
        reverse_backend.close()

    # Each read is ordered by its declared key (plan R2), so Postgres -- whose unordered row
    # order differs from SQLite's -- returns the same sequence.
    grid_keys = [(r["game_id"], r["home_away"]) for r in schedule_artifact._fetch_schedule_grid_rows(None, SEASON)]
    assert grid_keys == sorted(grid_keys) and len(grid_keys) == 2 * len(_games_json(SEASON))
    games = forward_reads["model games"]
    ids = [row[games["columns"].index("id")] for row in games["data"]]
    assert ids == sorted(ids)
    teams = forward_reads["model teams"]
    assert [row[teams["columns"].index("school")] for row in teams["data"]] == sorted(FBS)
    ratings = forward_reads["ratings with conference"]
    assert [row[0] for row in ratings["data"]] == sorted(FBS)

    # Row for row, in order: what every read function hands the model and the builders.
    assert forward_reads.keys() == reverse_reads.keys()
    for name in forward_reads:
        assert forward_reads[name] == reverse_reads[name], name

    for week in RATED_WEEKS:
        a = forward_ratings[week].sort_values("team").reset_index(drop=True)
        b = reverse_ratings[week].sort_values("team").reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert forward[0] == reverse[0], "rankings payload"
    assert forward[1] == reverse[1], "Season Grid payload"
    assert forward[2] == reverse[2], "Playoffs payload"


# ---------------------------------------------------------------------------
# main.py on this backend
# ---------------------------------------------------------------------------
@pytest.fixture
def clean_run_logger():
    import logging
    yield
    logger = logging.getLogger("cfb_lp")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def _no_r2():
    raise AssertionError("nothing may be uploaded to R2 in this run")


def _run_main(tmp_path, monkeypatch, *args):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["main.py", "--year", str(SEASON), "--week", "3", *args])
    with _CFBD(FakeCFBD()), \
            mock.patch("artifacts.r2.get_r2_client", side_effect=_no_r2), \
            mock.patch("artifacts.schedule.get_r2_client", side_effect=_no_r2), \
            mock.patch("artifacts.playoffs.get_r2_client", side_effect=_no_r2), \
            mock.patch.object(main, "apply_game_result_overrides",
                              return_value={"applied": [], "failures": []}):
        code = main.main()
    log = (tmp_path / f"run_{SEASON}_w3.log").read_text()
    return code, log


def _seed_prior_season():
    """main.py only ingests the season it runs; the model also reads the prior season."""
    with _CFBD(FakeCFBD()):
        get_teams.load_teams_to_db(PRIOR)
        for week in (1, 2, 3, 4):
            get_games.load_games_to_db(PRIOR, week)


def test_main_no_publish_ingests_writes_ratings_and_uploads_nothing(tmp_path, monkeypatch, capsys,
                                                                     clean_run_logger, _isolated_database):
    _seed_prior_season()
    code, log = _run_main(tmp_path, monkeypatch, "--no-publish")
    out = capsys.readouterr().out
    assert code == 0
    assert "DB_FAILURE" not in out and "INGEST_FAILURE" not in log
    assert db.failures() == []
    assert "db_backend=local" in log
    assert main.NOTHING_TO_PUBLISH_MARKER in log  # so a workflow does not fire the deploy hook
    assert "Skipping rankings artifact publish because --no-publish was set." in log
    conn = _isolated_database.connection
    assert conn.execute("SELECT COUNT(*) FROM teams WHERE season = ?", [SEASON]).fetchone()[0] == len(FBS)
    assert conn.execute("SELECT COUNT(*) FROM non_fbs_teams WHERE season = ?", [SEASON]).fetchone()[0] == 3
    # Week 3, plus week 4 from the look-ahead ingest; weeks 1-2 were never asked for.
    assert {w for (w,) in conn.execute("SELECT DISTINCT week FROM games WHERE season = ?", [SEASON])} == {3, 4}
    rated = conn.execute("SELECT COUNT(*) FROM ratings WHERE season = ? AND week = 3", [SEASON]).fetchone()[0]
    assert rated == len(FBS)


def test_main_staging_computes_ratings_but_writes_none(tmp_path, monkeypatch, capsys,
                                                      clean_run_logger, _isolated_database):
    _seed_prior_season()
    code, log = _run_main(tmp_path, monkeypatch, "--staging")
    assert code == 0 and "DB_FAILURE" not in capsys.readouterr().out
    assert "Model returned" in log and "Not writing" in log and "because --staging was set" in log
    assert _isolated_database.connection.execute("SELECT COUNT(*) FROM ratings").fetchone()[0] == 0
    # Ingest still runs in staging.
    assert _isolated_database.connection.execute("SELECT COUNT(*) FROM games").fetchone()[0] > 0


def test_main_schema_mismatch_stops_before_writing_and_reports_db_failure(tmp_path, monkeypatch, capsys,
                                                                          clean_run_logger, _isolated_database):
    """A missing column (an unapplied migration) is caught by the pre-write check (plan R13)."""
    conn = _isolated_database.connection
    conn.execute("DROP VIEW rankings_games")
    conn.execute("DROP VIEW schedule_grid")
    conn.execute("ALTER TABLE games DROP COLUMN notes")
    code, log = _run_main(tmp_path, monkeypatch, "--no-publish")
    out = capsys.readouterr().out
    assert code == 1
    assert "INGEST_FAILURE" in log and "Schema check (games)" in log and "notes" in log
    assert conn.execute("SELECT COUNT(*) FROM teams").fetchone()[0] == 0, "nothing written"
    db_lines = [line for line in out.splitlines() if line.startswith("DB_FAILURE: ")]
    assert len(db_lines) == 1 and "DatabaseSchemaError" in db_lines[0] and "notes" in db_lines[0]


def test_a_tolerated_database_error_still_ends_the_run_with_db_failure(tmp_path, monkeypatch, capsys,
                                                                       clean_run_logger, _isolated_database):
    """regular_week_has_games treats a failed check as "has games" and the run carries on, but
    the error still turns the run red (plan R1, decision: tolerated errors count)."""
    _seed_prior_season()
    client = _isolated_database.client
    real_query = client.query

    def flaky(sql, params=None, **kwargs):
        if "COUNT(*) AS n FROM games" in sql:
            raise db.DatabaseTransientError("D1 request failed: HTTP 503")
        return real_query(sql, params, **kwargs)

    monkeypatch.setattr(client, "query", flaky)
    code, log = _run_main(tmp_path, monkeypatch, "--no-publish")
    out = capsys.readouterr().out
    assert code == 1
    assert "Run finished successfully" in log, "the tolerated error did not stop the run"
    assert "DB_FAILURE: 1 database error(s) during this run (backend=local): " \
           "DatabaseTransientError: D1 request failed: HTTP 503" in out.splitlines()


def test_db_failure_check_keeps_a_scripts_own_exit_code_and_fails_a_clean_exit(capsys):
    def ok():
        return 0

    assert run_with_db_failure_check(ok) == 0
    assert capsys.readouterr().out == ""

    db.record_failure(db.DatabaseQuotaError("daily rows written limit exceeded"))
    with pytest.raises(SystemExit) as stop:
        run_with_db_failure_check(ok)
    assert stop.value.code == 1
    with pytest.raises(SystemExit) as stop:
        run_with_db_failure_check(lambda: sys.exit(3))
    assert stop.value.code == 3
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and all(line.startswith("DB_FAILURE: 1 database error(s)") for line in out)
    assert "DatabaseQuotaError: daily rows written limit exceeded" in out[0]


def test_repair_script_runs_on_sqlite(capsys, _isolated_database):
    """The `rows` alias it used is an SQLite keyword; the renamed query runs on D1's dialect."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "repair_unplayed_game_winners",
        Path(__file__).resolve().parent.parent / "scripts" / "repair_unplayed_game_winners.py")
    repair = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repair)
    _isolated_database.connection.executemany(
        "INSERT INTO games (id, season, week, home_team, away_team, home_score, away_score, winner, start_date) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(1, 2024, 5, "Liberty", "App State", 0, 0, "App State", "2024-09-28 16:00:00"),
         (2, 2024, 5, "A", "B", 21, 14, "A", "2024-09-28 16:00:00"),
         (3, 2026, 12, "C", "D", 0, 0, "D", "2026-11-21 17:00:00")])
    with mock.patch.object(sys, "argv", ["repair_unplayed_game_winners.py", "--apply"]):
        repair.main()
    out = capsys.readouterr().out
    assert "Repaired 2 row(s)." in out and "Verified" in out and "DB_FAILURE" not in out
    winners = dict(_isolated_database.connection.execute("SELECT id, winner FROM games").fetchall())
    assert winners == {1: None, 2: "A", 3: None}


def test_call_site_sql_also_runs_through_the_postgres_backend_code_path():
    """The Postgres backend turns `?` and `:name` into SQLAlchemy binds; run the call sites' own
    SQL through that path too (SQLAlchemy over SQLite with the same schema, since there is no
    Postgres here). No value conversion happens on this path, as on real Postgres."""
    import importlib.util
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool

    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    raw = engine.raw_connection()
    raw.driver_connection.executescript(db.SCHEMA_PATH.read_text())
    raw.driver_connection.executemany(
        "INSERT INTO games (id, season, week, season_type, home_team, away_team, home_score, away_score, "
        "neutral_site, winner, margin, alpha, start_date) VALUES (?, 2026, ?, 'regular', ?, ?, ?, ?, 0, ?, ?, ?, ?)",
        [(i, 1 + i % 3, f"H{i}", f"A{i}", 20, 10, f"H{i}", 10, 0.8, f"2026-09-0{1 + i % 3} 16:00:00")
         for i in range(1, 151)])
    raw.driver_connection.commit()
    pg = db.PostgresBackend(engine=engine)
    db.set_backend(pg)

    spec = importlib.util.spec_from_file_location(
        "backfill_games", Path(__file__).resolve().parent.parent / "scripts" / "backfill_games.py")
    backfill = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backfill)
    spec = importlib.util.spec_from_file_location(
        "rerun_published_weeks", Path(__file__).resolve().parent.parent / "scripts" / "rerun_published_weeks.py")
    rerun = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rerun)

    assert backfill._existing_ids(list(range(100, 260))) == set(range(100, 151))
    assert main.regular_week_has_games(2026, 2) is True and main.regular_week_has_games(2026, 9) is False
    assert main.teams_exist_for_year(2026) is False
    assert len(process_data.get_games_by_year_week(2026, 2)) == 100

    week = pd.DataFrame([{"team": "H1", "rating": 3.5, "wins": 1, "losses": 0, "ties": 0, "season": 2026, "week": 2}])
    rerun.write_all({(2026, 2): week})
    rerun.write_all({(2026, 2): week})
    assert rerun.published_weeks() == [(2026, 2)] and rerun.newest_week() == (2026, 2)
    assert rerun.stored_rows() == {(2026, 2): {"H1": (1, 0)}}
    ranked = rankings_artifact.get_ratings_with_conference(None, 2026, 2)
    assert ranked["team"].tolist() == ["H1"] and rankings_artifact.previous_week_with_data(None, 2026, 2) is None

    from database.game_overrides import UPDATE_GAME, SELECT_GAME
    assert pg.read_df(SELECT_GAME, {"game_id": 7})["home_team"].tolist() == ["H7"]
    assert pg.execute(UPDATE_GAME, {"game_id": 7, "home_score": 3, "away_score": 10, "winner": "A7",
                                    "margin": 7, "alpha": 1.2}, idempotent=True) == 1
    assert db.failures() == []
    pg.close()


def test_logo_coverage_treats_null_and_empty_logos_as_missing(loaded):
    """main.non_fbs_logo_coverage_is_complete without Postgres's array_length: an opponent with
    no non_fbs_teams row (NULL) and one stored with '[]' both count as uncovered."""
    backend, _ = loaded
    conn = backend.connection
    assert main.non_fbs_logo_coverage_is_complete(SEASON) is False  # Valparaiso and Mercyhurst: '[]'
    conn.execute("UPDATE non_fbs_teams SET logos = ? WHERE school IN (?, ?)",
                 [json.dumps(["x.png"]), FCS_EMPTY_LOGOS, FCS_NO_LOGO_KEY])
    assert main.non_fbs_logo_coverage_is_complete(SEASON) is True
    conn.execute("DELETE FROM non_fbs_teams WHERE school = ?", [FCS_NO_LOGO_KEY])  # no row: NULL
    assert main.non_fbs_logo_coverage_is_complete(SEASON) is False
    conn.execute("INSERT INTO non_fbs_teams (season, school, logos) VALUES (?, ?, NULL)", [SEASON, FCS_NO_LOGO_KEY])
    assert main.non_fbs_logo_coverage_is_complete(SEASON) is False
    conn.execute("DELETE FROM non_fbs_teams")
    assert main.non_fbs_logo_coverage_is_complete(SEASON) is False  # no rows at all
    assert db.failures() == []
