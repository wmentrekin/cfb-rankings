"""scripts/compare_backends.py, the cutover gate, on two in-process databases.

"Postgres" is a LocalSQLiteBackend loaded by test_d1_end_to_end's real ingest + model + ratings
write. "D1" is the real D1Backend + D1Client over FakeD1Session (test_migrate_to_d1), filled by
scripts/migrate_to_d1.py --apply from the first. So an identical copy must PASS every check, and
a one-ulp or one-score change must FAIL the right one. Nothing live is reached.
"""
import math
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd  # type: ignore
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))

import compare_backends as cb  # noqa: E402
import migrate_to_d1 as mig  # noqa: E402
import test_d1_end_to_end as e2e  # noqa: E402
from test_migrate_to_d1 import fake_d1  # noqa: E402
from database import db  # noqa: E402

SEASON, WEEK = e2e.SEASON, e2e.RATED_WEEKS[-1]
TODAY = date(2026, 12, 1)


@pytest.fixture(scope="module")
def loaded_postgres():
    """The fixture season ingested and rated once per module (the model solve is the slow part)."""
    pg = db.LocalSQLiteBackend()
    previous = db._BACKEND
    db.set_backend(pg)
    try:
        e2e.ingest_and_rate()
    finally:
        db.set_backend(previous)
    yield pg
    pg.close()


@pytest.fixture
def pair(loaded_postgres, capsys):
    d1, session = fake_d1()
    assert mig.main(["--apply"], postgres=loaded_postgres, d1=d1) == 0
    assert "MIGRATION_VERIFIED" in capsys.readouterr().out
    return loaded_postgres, d1, session


def _run(argv, pg, d1, capsys, **kwargs):
    code = cb.main(argv, postgres=pg, d1=d1, today=TODAY, **kwargs)
    return code, capsys.readouterr().out


def _section(out, letter):
    start = out.index(f"=== ({letter})")
    end = out.index("SECTION", start)
    return out[start:out.index("\n", end)]


def test_identical_backends_pass_every_check(pair, capsys):
    pg, d1, _ = pair
    code, out = _run([], pg, d1, capsys)  # defaults: current season, latest rated week in Postgres
    assert code == 0, out
    assert f"season {SEASON} week {WEEK}" in out
    for letter in "abcd":
        assert _section(out, letter).rstrip().endswith("PASS"), _section(out, letter)
    assert "FAIL " not in out
    a = _section(out, "a")
    for name in ("get_games_by_year_week", "get_fbs_teams_by_year", "read_season_state", "get_ratings_with_conference",
                 "_fetch_schedule_grid_rows", "_fetch_teams_meta", "_fetch_non_fbs_logos", "_fetch_team_ranks",
                 "_fetch_ratings_week", "teams_exist_for_year", "non_fbs_logo_coverage_is_complete",
                 "regular_week_has_games", "resolve_target_week"):
        assert name in a, name
    b = _section(out, "b")
    assert "PASS  Postgres re-rate == D1 re-rate" in b and "max abs diff 0.0" in b
    assert "PASS  Postgres re-rate == Postgres stored ratings" in b
    c = _section(out, "c")
    assert c.count("PASS  ") == 3 and "rankings" in c and "season grid" in c and "playoffs" in c
    assert out.rstrip().endswith(cb.RESULT_PASS)
    assert "DB_FAILURE" not in out
    assert re.search(r"d1 usage: requests=\d+ rows_read=\d+ rows_written=0", out)


def test_stored_ratings_only_catches_one_ulp(pair, capsys):
    pg, d1, session = pair
    stored = session.conn.execute(
        "SELECT rating FROM ratings WHERE season = ? AND week = ? AND team = 'Georgia'", [SEASON, WEEK]).fetchone()[0]
    session.conn.execute("UPDATE ratings SET rating = ? WHERE season = ? AND week = ? AND team = 'Georgia'",
                         [math.nextafter(stored, 1e9), SEASON, WEEK])
    code, out = _run(["--stored-ratings-only", "--season", str(SEASON), "--week", str(WEEK)], pg, d1, capsys)
    assert code == 1
    assert "=== (a)" not in out and "=== (d)" in out
    assert "column 'rating'" in out and "FAIL  ratings rows" in out
    assert out.rstrip().endswith(cb.RESULT_FAIL)


def test_stored_ratings_only_fails_when_d1_has_none(pair, capsys):
    pg, d1, session = pair
    session.conn.execute("DELETE FROM ratings WHERE season = ? AND week = ?", [SEASON, WEEK])
    code, out = _run(["--stored-ratings-only"], pg, d1, capsys)
    assert code == 1 and "d1 has 0 rows" in out


def test_a_changed_score_fails_reads_rerate_and_payloads(pair, capsys):
    pg, d1, session = pair
    session.conn.execute("UPDATE games SET home_score = home_score + 30, margin = margin + 30 "
                         "WHERE season = ? AND week = 2 AND home_team = 'Georgia'", [SEASON])
    code, out = _run(["--season", str(SEASON), "--week", str(WEEK)], pg, d1, capsys)
    assert code == 1
    a = _section(out, "a")
    assert a.rstrip().endswith("FAIL")
    assert re.search(r"FAIL  process_data.get_games_by_year_week\(2026, 3\).*\n\s+row \d+ column 'home_score'", a)
    assert _section(out, "b").rstrip().endswith("FAIL")
    assert "FAIL  season grid" in _section(out, "c")
    assert _section(out, "d").rstrip().endswith("PASS")  # stored rows were not touched
    assert out.rstrip().endswith(cb.RESULT_FAIL)


def test_resolve_prints_defaults(pair, capsys):
    pg, d1, _ = pair
    code, out = _run(["--resolve"], pg, d1, capsys)
    assert code == 0 and out.splitlines() == [f"season={SEASON}", f"week={WEEK}"]
    code, out = _run(["--resolve", "--season", "2019"], pg, d1, capsys)
    assert code == 2 and "week=\n" in out


# ---------------------------------------------------------------------------
# Units: the re-rate check against stored ratings (plan R2), without a solve
# ---------------------------------------------------------------------------
def _stored_backend(ratings):
    backend = db.LocalSQLiteBackend()
    backend.upsert("ratings", [{"team": t, "rating": r, "wins": 1, "losses": 0, "ties": 0, "season": 2026, "week": 3}
                               for t, r in ratings.items()], ["team", "season", "week"])
    return backend


def _rerate_section(stored, rerated, capsys, other=None):
    pg = _stored_backend(stored)
    d1 = _stored_backend(stored)
    report = cb.Report()
    calls = iter([rerated, other or rerated])

    def rate(season, week):
        r = dict(next(calls))
        return {**r, "fcs": -1.0}, {t: [1, 0, 0] for t in r}

    cb.check_rerate(report, pg, d1, 2026, 3, rate)
    return report, capsys.readouterr().out


def test_rerate_exact_match_passes(capsys):
    report, out = _rerate_section({"A": 10.5, "B": 9.25}, {"A": 10.5, "B": 9.25}, capsys)
    assert not report.failed and "max abs diff 0.0" in out


def test_rerate_below_published_precision_passes_with_note(capsys):
    report, out = _rerate_section({"A": 10.5, "B": 9.25}, {"A": 10.5 + 1e-9, "B": 9.25}, capsys)
    assert not report.failed
    assert "not bit-identical, but every rank and 2-place rating is unchanged" in out


def test_rerate_rank_change_against_stored_fails(capsys):
    report, out = _rerate_section({"A": 10.5, "B": 9.25}, {"A": 9.0, "B": 9.25}, capsys)
    assert report.failed
    assert "FAIL  Postgres re-rate == Postgres stored ratings" in out
    assert "2 rank change(s)" in out
    assert "A: re-rate #2 vs stored #1" in out and "max abs diff 1.5" in out


def test_rerate_backends_must_agree_exactly(capsys):
    report, out = _rerate_section({"A": 10.5, "B": 9.25}, {"A": 10.5, "B": 9.25}, capsys,
                                  other={"A": 10.5, "B": math.nextafter(9.25, 10)})
    assert report.failed and "FAIL  Postgres re-rate == D1 re-rate" in out


def test_rerate_d1_failure_still_compares_postgres_with_stored(capsys):
    pg = _stored_backend({"A": 10.5, "B": 9.25})
    d1 = _stored_backend({"A": 10.5, "B": 9.25})
    report = cb.Report()

    def rate(season, week):
        if db._BACKEND is d1:
            raise RuntimeError("d1 down")
        return {"A": 10.5, "B": 9.25, "fcs": -1.0}, {"A": [1, 0, 0], "B": [1, 0, 0]}

    cb.check_rerate(report, pg, d1, 2026, 3, rate)
    out = capsys.readouterr().out
    assert report.failed
    assert "FAIL  Postgres re-rate == D1 re-rate" in out and "d1: RuntimeError: d1 down" in out
    assert "PASS  Postgres re-rate == Postgres stored ratings (2 teams)" in out


def test_rerate_postgres_failure_is_reported(capsys):
    pg = _stored_backend({"A": 10.5})
    report = cb.Report()

    def rate(season, week):
        raise RuntimeError("solver blew up")

    cb.check_rerate(report, pg, None, 2026, 3, rate)
    out = capsys.readouterr().out
    assert report.failed and "FAIL  Postgres re-rate == Postgres stored ratings" in out
    assert "solver blew up" in out and "D1 re-rate" not in out


class _NoD1:
    def __getattr__(self, name):
        raise AssertionError(f"--postgres-only touched D1 ({name})")


def _postgres_only(stored, rerated, capsys, monkeypatch):
    def no_d1(*a, **k):
        raise AssertionError("--postgres-only built a D1Backend")

    monkeypatch.setattr(cb.db, "D1Backend", no_d1)
    pg = _stored_backend(stored)

    def rate(season, week):
        return {**rerated, "fcs": -1.0}, {t: [1, 0, 0] for t in rerated}

    code = cb.main(["--postgres-only", "--season", "2026", "--week", "3"], postgres=pg, d1=_NoD1(),
                   today=TODAY, rate=rate)
    return code, capsys.readouterr().out


def test_postgres_only_passes_without_d1(capsys, monkeypatch):
    code, out = _postgres_only({"A": 10.5, "B": 9.25}, {"A": 10.5, "B": 9.25}, capsys, monkeypatch)
    assert code == 0, out
    assert "=== (b)" in out and "(Postgres only)" in out
    for absent in ("=== (a)", "=== (c)", "=== (d)", "D1 re-rate", "d1 usage"):
        assert absent not in out, absent
    assert "PASS  Postgres re-rate == Postgres stored ratings (2 teams)" in out
    assert out.rstrip().endswith(cb.RESULT_PASS)


def test_postgres_only_fails_on_a_rank_change(capsys, monkeypatch):
    code, out = _postgres_only({"A": 10.5, "B": 9.25}, {"A": 9.0, "B": 9.25}, capsys, monkeypatch)
    assert code == 1
    assert "FAIL  Postgres re-rate == Postgres stored ratings" in out
    assert out.rstrip().endswith(cb.RESULT_FAIL)


def test_postgres_only_on_the_real_fixture(loaded_postgres, capsys, monkeypatch):
    monkeypatch.setattr(cb.db, "D1Backend", lambda *a, **k: pytest.fail("built a D1Backend"))
    code, out = _run(["--postgres-only"], loaded_postgres, _NoD1(), capsys)
    assert code == 0, out
    assert f"{SEASON} week {WEEK}" in out
    assert "PASS  Postgres re-rate == Postgres stored ratings" in out
    assert out.rstrip().endswith(cb.RESULT_PASS)


def test_postgres_only_and_stored_ratings_only_conflict(capsys, monkeypatch):
    pg = _stored_backend({"A": 10.5})
    code = cb.main(["--postgres-only", "--stored-ratings-only", "--season", "2026", "--week", "3"],
                   postgres=pg, d1=_NoD1(), today=TODAY)
    out = capsys.readouterr().out
    assert code == 1 and out.rstrip().endswith(cb.RESULT_FAIL)


# ---------------------------------------------------------------------------
# Units: normalisation and diffs
# ---------------------------------------------------------------------------
def test_diff_frames_values_order_and_dtypes():
    a = pd.DataFrame({"team": ["A", "B"], "score": [45.0, 46.0], "flag": [True, None]})
    b = pd.DataFrame({"team": ["A", "B"], "score": [45, 46], "flag": [True, None]})
    diffs, notes = cb.diff_frames(a, b)
    assert diffs == [] and notes and "score" in notes[0]
    diffs, _ = cb.diff_frames(a, b.iloc[::-1].reset_index(drop=True))
    assert diffs and "row 0 column 'team'" in diffs[0]
    diffs, _ = cb.diff_frames(a, b.rename(columns={"flag": "x"}))
    assert diffs[0].startswith("columns differ")
    c = b.copy()
    c["flag"] = [1, None]  # a bool that came back as an integer is a difference
    assert cb.diff_frames(a, c)[0]


def test_payload_timestamps_are_ignored_but_nothing_else():
    a = {"season": 2026, "generated_at_utc": "x", "rankings": [{"rank": 1, "rating": 9.5}]}
    b = {"season": 2026, "generated_at_utc": "y", "rankings": [{"rank": 1, "rating": 9.5}]}
    assert cb.strip_timestamps(a) == cb.strip_timestamps(b)
    b["rankings"][0]["rating"] = 9.51
    assert cb.diff_values(cb.strip_timestamps(a), cb.strip_timestamps(b)) == [
        "rankings[0].rating: postgres=9.5 d1=9.51 (diff 0.01)"]


def test_timestamp_keys_are_the_only_generated_times_in_the_builders():
    for path in ("artifacts/rankings.py", "artifacts/schedule.py", "artifacts/playoffs.py"):
        src = (REPO / path).read_text()
        keys = set(re.findall(r'"(\w+)":\s*datetime\.now\(', src))
        assert keys <= cb.TIMESTAMP_KEYS, (path, keys)


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------
WORKFLOW = REPO / ".github" / "workflows" / "compare-backends.yml"


def _steps(src):
    parts = re.split(r"\n(?=      - )", src)
    return [p for p in parts if p.startswith("      - ")]


def test_workflow_wiring():
    src = WORKFLOW.read_text()
    assert "workflow_dispatch:" in src and "schedule:" not in src
    assert "group: weekly-rankings" in src and "cancel-in-progress: false" in src
    steps = _steps(src)
    shadow = next(s for s in steps if "main.py" in s)
    assert "inputs.shadow" in shadow and "--no-publish" in shadow and "--week" in shadow
    assert "DB_BACKEND: d1" in shadow and "API_KEY: ${{ secrets.CFBD_API_KEY }}" in shadow
    for absent in ("R2_", "DEPLOY_HOOK", "DB_HOST", "DB_PASSWORD"):
        assert absent not in shadow, absent
    assert "DEPLOY_HOOK" not in src and "R2_" not in src
    stored = next(s for s in steps if "--stored-ratings-only" in s)
    assert "inputs.shadow" in stored
    full = next(s for s in steps if "- name: Full comparison" in s)
    # (1) full comparison before D1 is touched, (2) shadow run, (3) stored ratings; no full re-run.
    assert steps.index(full) < steps.index(shadow) < steps.index(stored)
    assert [s for s in steps if "compare_backends.py --season" in s and "--stored-ratings-only" not in s
            and "--postgres-only" not in s] == [full]
    assert "inputs.shadow" not in full and "--stored-ratings-only" not in full
    # Shadow steps run only when the full comparison passed: no always()/failure() overrides.
    for step in (shadow, stored):
        assert "always()" not in step and "failure()" not in step
        assert "inputs.postgres_only != 'true'" in step
    assert "inputs.postgres_only != 'true'" in full
    # postgres_only: Postgres secrets only, just the Postgres re-rate vs stored ratings.
    assert "postgres_only:" in src and "type: boolean" in src.split("postgres_only:")[1].split("concurrency:")[0]
    pg_only = next(s for s in steps if "--postgres-only" in s)
    assert "inputs.postgres_only == 'true'" in pg_only
    assert "DB_HOST: ${{ secrets.DB_HOST }}" in pg_only
    for absent in ("CF_", "DB_BACKEND", "R2_", "API_KEY"):
        assert absent not in pg_only, absent
    assert steps.index(pg_only) < steps.index(full)
    for step in steps:
        if "uv run python" in step:
            for marker in ("DB_FAILURE", "MIGRATION_MISMATCH", "COMPARE_RESULT: FAIL"):
                assert f'grep -q "{marker}"' in step, (marker, step[:80])
    assert "|| true" not in src and "continue-on-error" not in src
