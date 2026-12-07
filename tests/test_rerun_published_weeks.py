"""scripts/rerun_published_weeks.py: the parts that can run without a live database or R2.

Database reads and the per-week rewrite run against an in-process db.LocalSQLiteBackend (the
real D1 schema) installed with db.set_backend and removed again after each test."""
import importlib.util
import io
import json
from pathlib import Path

import pandas as pd  # type: ignore
import pytest  # type: ignore

from database import db
import model.model as weekly_model
import model.prior_model as prior_model
import model.process_data as process_data

_SPEC = importlib.util.spec_from_file_location(
    "rerun_published_weeks", Path(__file__).resolve().parent.parent / "scripts" / "rerun_published_weeks.py")
rerun = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rerun)

TEAMS = ["Alpha", "Bravo", "Charlie", "Delta"]


def _game(week, home, hs, away, as_):
    winner = home if hs > as_ else away
    return {"season": 2026, "week": week, "home_team": home, "home_score": hs, "away_team": away,
            "away_score": as_, "margin": abs(hs - as_), "winner": winner, "alpha": 0.8 if winner == home else 1.2}


GAMES = pd.DataFrame([
    _game(1, "Alpha", 24, "Bravo", 21), _game(1, "Charlie", 17, "Delta", 27),
    _game(2, "Alpha", 35, "Charlie", 14), _game(2, "Bravo", 38, "Delta", 10),
])


@pytest.fixture
def no_database(monkeypatch):
    monkeypatch.setattr(process_data, "get_games_by_year_week",
                        lambda year, week=None: (GAMES[GAMES["week"] <= week] if week else GAMES).copy())
    monkeypatch.setattr(process_data, "get_fbs_teams_by_year", lambda year: pd.DataFrame({"school": TEAMS}))


def test_solve_all_solves_each_week_and_the_prior_season_once(no_database, monkeypatch):
    calls = []
    real = prior_model.get_prior_ratings

    def counting(year, *args, **kwargs):
        calls.append(year)
        return real(year, *args, **kwargs)

    monkeypatch.setattr(weekly_model, "get_prior_ratings", counting)
    before = weekly_model.get_prior_ratings
    solved = rerun.solve_all([(2026, 1), (2026, 2)])

    assert sorted(solved) == [(2026, 1), (2026, 2)]
    assert calls == [2025]  # one prior solve, shared by both weeks
    assert weekly_model.get_prior_ratings is before  # the patch is undone
    week2 = solved[(2026, 2)]
    assert sorted(week2["team"]) == TEAMS  # the FCS stand-in is not a row
    assert set(week2["week"]) == {2} and set(week2["season"]) == {2026}
    assert week2.sort_values("rating", ascending=False).iloc[0]["team"] == "Alpha"
    assert week2["rating"].min() == pytest.approx(0.01)


class _FakeR2:
    def __init__(self, payload):
        self.payload = payload
        self.keys = []

    def get_object(self, Bucket, Key):
        self.keys.append(Key)
        return {"Body": io.BytesIO(json.dumps(self.payload).encode())}


def _df():
    return pd.DataFrame([
        {"team": "Alpha", "rating": 12.345, "season": 2026, "week": 3},
        {"team": "Bravo", "rating": 4.0, "season": 2026, "week": 3},
    ])


def test_verify_accepts_a_matching_file_and_reads_the_zero_padded_key(capsys):
    client = _FakeR2({"rankings": [{"team": "Alpha", "rating": 12.35}, {"team": "Bravo", "rating": 4.0}]})
    rerun.verify_rankings(client, "bucket", 2026, 3, _df())
    assert client.keys == ["rankings/2026/week-03.json"]
    assert "VERIFIED" in capsys.readouterr().out


@pytest.mark.parametrize("payload", [
    {"rankings": [{"team": "Bravo", "rating": 12.35}, {"team": "Alpha", "rating": 4.0}]},  # wrong leader
    {"rankings": [{"team": "Alpha", "rating": 30.1}, {"team": "Bravo", "rating": 4.0}]},    # stale rating
    {"rankings": [{"team": "Alpha", "rating": 12.35}]},                                     # missing team
])
def test_verify_fails_on_a_file_that_does_not_match_this_run(payload):
    with pytest.raises(SystemExit) as stop:
        rerun.verify_rankings(_FakeR2(payload), "bucket", 2026, 3, _df())
    assert stop.value.code == 1


def test_verify_fails_when_one_team_far_down_the_file_is_stale():
    payload = {"rankings": [{"team": "Alpha", "rating": 12.35}, {"team": "Bravo", "rating": 0.01}]}
    with pytest.raises(SystemExit):
        rerun.verify_rankings(_FakeR2(payload), "bucket", 2026, 3, _df())


STARTED = rerun.datetime(2026, 11, 24, 12, 0, tzinfo=rerun.timezone.utc)


def test_fresh_check_accepts_a_file_written_during_the_run_and_rejects_an_older_one():
    rerun.verify_fresh(_FakeR2({"generated_at_utc": "2026-11-24T12:03:00+00:00"}), "b", "schedule/2026/latest.json", STARTED)
    for stale in ("2026-11-23T23:40:00+00:00", None, "not a time"):
        with pytest.raises(SystemExit):
            rerun.verify_fresh(_FakeR2({"generated_at_utc": stale}), "b", "schedule/2026/latest.json", STARTED)


def test_latest_check_fails_when_the_keys_point_at_another_week():
    rerun.verify_latest(_FakeR2({"season": 2026, "week": 12}), "b", 2026, 12)
    with pytest.raises(SystemExit):
        rerun.verify_latest(_FakeR2({"season": 2025, "week": 15}), "b", 2026, 12)


def _wire(monkeypatch, order, newest=(2026, 12)):
    monkeypatch.setenv("R2_BUCKET_NAME", "bucket")
    monkeypatch.setattr(rerun, "get_r2_client", lambda: object())
    monkeypatch.setattr(rerun, "publish_rankings_artifact", lambda s, w: order.append(("rankings", s, w)))
    monkeypatch.setattr(rerun, "verify_rankings", lambda *a: None)
    monkeypatch.setattr(rerun, "verify_fresh", lambda *a: None)
    monkeypatch.setattr(rerun, "verify_latest", lambda c, b, s, w: order.append(("latest", s, w)))
    monkeypatch.setattr(rerun, "publish_schedule_artifact", lambda s: order.append(("grid", s)))
    monkeypatch.setattr(rerun, "publish_playoffs_artifact", lambda s: order.append(("playoffs", s)))
    monkeypatch.setattr(rerun, "newest_week", lambda: newest)


def test_publish_stops_before_uploading_when_r2_is_not_configured(monkeypatch):
    published = []
    monkeypatch.setattr(rerun, "get_r2_client", lambda: None)
    monkeypatch.setattr(rerun, "publish_rankings_artifact", lambda s, w: published.append((s, w)))
    with pytest.raises(SystemExit):
        rerun.publish_all({(2026, 3): _df()}, STARTED)
    assert published == []


def test_publish_ends_on_the_newest_week_in_the_database(monkeypatch):
    """A --season 2025 run publishes only 2025 weeks, each of which rewrites the global
    "latest" key. The last publish must be the newest week in the database, then checked."""
    order = []
    _wire(monkeypatch, order)
    rerun.publish_all({(2025, 15): _df(), (2025, 14): _df()}, STARTED)
    assert order == [
        ("rankings", 2025, 14), ("rankings", 2025, 15), ("grid", 2025), ("playoffs", 2025),
        ("rankings", 2026, 12), ("latest", 2026, 12),
    ]


def test_publish_repoints_latest_even_when_a_week_fails_its_check(monkeypatch):
    order = []
    _wire(monkeypatch, order)

    def failing(client, bucket, season, week, df):
        if (season, week) == (2026, 2):
            rerun._fail("stale")

    monkeypatch.setattr(rerun, "verify_rankings", failing)
    with pytest.raises(SystemExit):
        rerun.publish_all({(2026, 1): _df(), (2026, 2): _df(), (2026, 3): _df()}, STARTED)
    assert order == [("rankings", 2026, 1), ("rankings", 2026, 2), ("rankings", 2026, 12), ("latest", 2026, 12)]


def test_playoffs_are_republished_only_for_seasons_that_have_playoff_rules(monkeypatch):
    order = []
    _wire(monkeypatch, order, newest=(2024, 15))
    rerun.publish_all({(2024, 15): _df()}, STARTED)
    assert ("playoffs", 2024) not in order and ("grid", 2024) in order


def test_drift_report_names_added_dropped_and_changed_teams(capsys):
    solved = {(2026, 3): pd.DataFrame([
        {"team": "Alpha", "rating": 5.0, "wins": 3, "losses": 0},
        {"team": "Bravo", "rating": 1.0, "wins": 1, "losses": 2},
        {"team": "Newcomer", "rating": 0.01, "wins": 0, "losses": 3},
    ])}
    stored = {(2026, 3): {"Alpha": (3, 0), "Bravo": (2, 1), "Departed": (0, 3)}}
    rerun.print_drift(solved, stored)
    out = capsys.readouterr().out
    assert "['Newcomer']" in out and "['Departed']" in out and "['Bravo']" in out
    rerun.print_drift({(2026, 3): solved[(2026, 3)].iloc[:1]}, {(2026, 3): {"Alpha": (3, 0)}})
    assert "none: every week" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Database reads and the per-week rewrite, on the real schema in SQLite
# ---------------------------------------------------------------------------
@pytest.fixture
def local_db():
    backend = db.LocalSQLiteBackend()
    db.set_backend(backend)
    yield backend
    db.set_backend(None)
    backend.close()


def _store(backend, rows):
    backend.connection.executemany(
        "INSERT INTO ratings (team, rating, wins, losses, ties, season, week) VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
    )


def _ratings(backend):
    return backend.connection.execute(
        "SELECT season, week, team, rating, wins, losses, ties FROM ratings ORDER BY season, week, team"
    ).fetchall()


def test_reads_list_weeks_newest_and_stored_records(local_db):
    _store(local_db, [
        ("Alpha", 9.0, 2, 0, 0, 2026, 2), ("Bravo", 1.0, 0, 2, 0, 2026, 2),
        ("Alpha", 5.0, 1, 0, 0, 2026, 1), ("Zulu", 3.0, 1, 0, 0, 2025, 15),
        ("Alpha", 0.5, 0, 0, 0, 2026, 0),
    ])
    assert rerun.published_weeks() == [(2025, 15), (2026, 1), (2026, 2)]  # week 0 never published
    assert rerun.published_weeks(2026) == [(2026, 1), (2026, 2)]
    assert rerun.newest_week() == (2026, 2)
    stored = rerun.stored_rows()
    assert stored[(2026, 2)] == {"Alpha": (2, 0), "Bravo": (0, 2)}
    assert stored[(2025, 15)] == {"Zulu": (1, 0)}


def test_newest_week_is_none_on_an_empty_table(local_db):
    assert rerun.newest_week() is None
    assert rerun.published_weeks() == []


def test_write_all_replaces_each_week_drops_stale_teams_and_is_idempotent(local_db, capsys):
    _store(local_db, [
        ("Alpha", 30.0, 2, 0, 0, 2026, 2), ("Departed", 7.0, 0, 2, 0, 2026, 2),
        ("Alpha", 20.0, 1, 0, 0, 2026, 1),
        ("Other", 4.0, 1, 1, 0, 2026, 3),  # a week this run did not re-solve: untouched
    ])
    week2 = pd.DataFrame([
        {"team": "Alpha", "rating": 12.5, "wins": 2, "losses": 0, "ties": 0, "season": 2026, "week": 2},
        {"team": "Bravo", "rating": 0.01, "wins": 0, "losses": 2, "ties": 0, "season": 2026, "week": 2},
    ])
    week1 = pd.DataFrame([
        {"team": "Alpha", "rating": 6.25, "wins": 1, "losses": 0, "ties": 0, "season": 2026, "week": 1},
    ])
    solved = {(2026, 2): week2, (2026, 1): week1}
    expected = [
        (2026, 1, "Alpha", 6.25, 1, 0, 0),
        (2026, 2, "Alpha", 12.5, 2, 0, 0), (2026, 2, "Bravo", 0.01, 0, 2, 0),
        (2026, 3, "Other", 4.0, 1, 1, 0),
    ]
    rerun.write_all(solved)
    assert _ratings(local_db) == expected
    assert "Rewrote 3 rating rows across 2 weeks." in capsys.readouterr().out
    rerun.write_all(solved)  # a second run (after a failure, say) leaves the same rows
    assert _ratings(local_db) == expected


def test_undo_point_is_printed_on_d1_only(local_db, capsys):
    stamp = rerun.datetime(2026, 12, 6, 15, 4, 5, 123456, tzinfo=rerun.timezone.utc)
    assert rerun.print_undo_point(stamp) == ""  # local backend: no Time Travel, nothing to print
    assert capsys.readouterr().out == ""

    class _D1Named:
        name = "d1"

    db.set_backend(_D1Named())
    assert rerun.print_undo_point(stamp) == "2026-12-06T15:04:05Z"
    out = capsys.readouterr().out
    assert "D1 Time Travel restore to 2026-12-06T15:04:05Z" in out
    assert "wrangler d1 time-travel restore cfb-rankings --timestamp=2026-12-06T15:04:05Z" in out
    assert "reverts every write made after that moment" in out


def test_apply_prints_the_undo_point_before_the_first_write(monkeypatch):
    order = []
    monkeypatch.setattr(rerun.sys, "argv", ["rerun_published_weeks.py", "--apply"])
    monkeypatch.setattr(rerun, "published_weeks", lambda season=None: [(2026, 1)])
    monkeypatch.setattr(rerun, "solve_all", lambda weeks: {(2026, 1): _df()})
    monkeypatch.setattr(rerun, "print_summary", lambda solved: None)
    monkeypatch.setattr(rerun, "stored_rows", lambda: {})
    monkeypatch.setattr(rerun, "print_drift", lambda solved, stored: None)
    monkeypatch.setattr(rerun, "print_undo_point", lambda: order.append("undo point"))
    monkeypatch.setattr(rerun, "write_all", lambda solved: order.append("write"))
    monkeypatch.setattr(rerun, "publish_all", lambda solved, started: order.append("publish"))
    rerun.main()
    assert order == ["undo point", "write", "publish"]


def test_a_database_error_ends_the_run_with_db_failure(monkeypatch, capsys):
    """The read raises (so the script exits non-zero with a traceback), and the DB_FAILURE line
    is printed on the way out for the workflow to grep."""
    broken = db.LocalSQLiteBackend()
    broken.connection.execute("DROP TABLE ratings")
    db.set_backend(broken)
    try:
        monkeypatch.setattr(rerun.sys, "argv", ["rerun_published_weeks.py"])
        with pytest.raises(db.DatabaseSchemaError):
            rerun.main()
        out = capsys.readouterr().out
        assert any(line.startswith("DB_FAILURE: ") for line in out.splitlines()), out
        assert "no such table: ratings" in out
    finally:
        db.set_backend(None)
        db.clear_failures()
        broken.close()
