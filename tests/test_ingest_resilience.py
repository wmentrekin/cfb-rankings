"""A transient CFBD failure must not turn into a silently stale, mislabelled publish.

BACKGROUND: on 2026-10-25 CFBD's gateway returned a 504 (after 120s) for the week 8 /games
request. The bare requests.get had no timeout or retry, main.py's generic handler logged "they
may already be loaded" and carried on, and the run rated the previous week's games, labelled the
result week 8, and published it -- every step green. See database/cfbd_http.py and
main._log_ingest_fetch_failure.

Three layers are pinned here, each against the real thing rather than a mock of it:
  1. cfbd_get against a local HTTP server that actually returns 504s / hangs / returns 401.
  2. main() with the ingest patched to fail: it must stop before the model and publish.
  3. Static guards: no bare requests.get in database/, and the INGEST_FAILURE token main.py
     emits is the literal string both workflows grep for.

MUTATION-CHECK LOG: (a) restoring `requests.get` in get_games.py failed the static guard;
(b) restoring the old `logger.warning(...)`/continue in main's regular-season handler failed
test_regular_season_ingest_failure_stops_before_model_and_publish; (c) removing 504 from
RETRY_STATUSES failed test_retries_a_504_then_succeeds; (d) removing the timeout
argument failed test_a_hung_server_is_abandoned_not_awaited; (e) removing retry_after_max made
test_a_huge_retry_after_is_capped_not_slept_through hang until killed (urllib3 sleeps for the
header, up to six hours); (f) disabling the empty-week check failed
test_an_empty_week_after_a_successful_ingest_stops_the_run; (g) making a week-15 postseason failure
non-blocking failed the postseason-gating test. Each was reverted afterwards.

LOOK-AHEAD INGEST (load_upcoming_games_to_db, section 2b) MUTATION-CHECK LOG: (h) removing the
`week > after_week` filter failed test_load_upcoming_games_upserts_only_weeks_after_the_target;
(i) making main's upcoming handler re-raise failed test_upcoming_ingest_failure_never_gates_the_run
(both params); (j) logging the upcoming failure through _log_ingest_fetch_failure (INGEST_FAILURE
token) failed the same test on its token assertion; (k) moving the upcoming call after
apply_game_result_overrides failed test_override_step_is_positioned_between_ingest_and_model.
Each was reverted afterwards.
"""
import ast
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pytest  # type: ignore
import requests  # type: ignore

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import main  # noqa: E402
from database import cfbd_http  # noqa: E402


# ---------------------------------------------------------------------------
# 1. cfbd_get against a real local server
# ---------------------------------------------------------------------------
class _Server:
    """Serves a scripted sequence of (status, body, delay) responses, then repeats the last."""

    def __init__(self, script):
        self.script = list(script)
        self.hits = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 -- http.server API
                index = min(outer.hits, len(outer.script) - 1)
                outer.hits += 1
                status, body, delay, *rest = outer.script[index]
                extra_headers = rest[0] if rest else {}
                if delay:
                    time.sleep(delay)
                payload = body.encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    for key, value in extra_headers.items():
                        self.send_header(key, value)
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client gave up on a delayed response, which is the point

            def log_message(self, *args):  # silence
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/games"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture(autouse=True)
def _fast_backoff(monkeypatch):
    monkeypatch.setattr(cfbd_http, "RETRY_BACKOFF", 0)


@pytest.fixture(autouse=True)
def _clean_run_logger():
    """utils.setup_logging never clears handlers on the shared "cfb_lp" logger, so each main()
    call in this process would otherwise add another stdout and file handler to it."""
    import logging
    yield
    logger = logging.getLogger("cfb_lp")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def test_retries_a_504_then_succeeds():
    """The 2026-10-25 failure shape: gateway errors first, then a healthy response."""
    with _Server([(504, "{}", 0), (504, "{}", 0), (200, '[{"id": 1}]', 0)]) as server:
        response = cfbd_http.cfbd_get(server.url, headers={"Authorization": "Bearer x"})
    assert response.json() == [{"id": 1}]
    assert server.hits == 3


def test_exhausted_retries_raise_the_same_httperror_callers_always_got():
    with _Server([(504, "{}", 0)]) as server:
        with pytest.raises(requests.HTTPError):
            cfbd_http.cfbd_get(server.url)
    assert server.hits == cfbd_http.RETRY_TOTAL + 1


def test_a_deterministic_4xx_is_not_retried():
    with _Server([(401, "{}", 0)]) as server:
        with pytest.raises(requests.HTTPError):
            cfbd_http.cfbd_get(server.url)
    assert server.hits == 1, "a bad key is not transient; retrying it only delays the failure"


def test_a_huge_retry_after_is_capped_not_slept_through(monkeypatch):
    """urllib3 honours Retry-After and by default will sleep up to six hours for it -- past the
    job's 60-minute timeout. The cap makes the wait bounded."""
    monkeypatch.setattr(cfbd_http, "RETRY_AFTER_MAX", 0.2)
    started = time.monotonic()
    with _Server([(429, "{}", 0, {"Retry-After": "99999"}), (200, "[]", 0)]) as server:
        response = cfbd_http.cfbd_get(server.url)
        elapsed = time.monotonic() - started
    assert response.status_code == 200
    assert server.hits == 2
    assert elapsed < 3, f"slept {elapsed:.0f}s on a Retry-After of 99999"


def test_a_hung_server_is_abandoned_not_awaited(monkeypatch):
    """The original bug waited the gateway's full 120s because nothing bounded the read."""
    monkeypatch.setattr(cfbd_http, "READ_TIMEOUT", 0.2)
    monkeypatch.setattr(cfbd_http, "RETRY_TOTAL", 1)
    with _Server([(200, "[]", 2.0)]) as server:
        started = time.monotonic()
        with pytest.raises(requests.RequestException):
            cfbd_http.cfbd_get(server.url)
        # Measured inside the block: leaving it waits for the slow handler, which says nothing
        # about how long the CLIENT waited.
        elapsed = time.monotonic() - started
    assert elapsed < 1.5, f"the client waited {elapsed:.1f}s on a server that took 2s to answer"


# ---------------------------------------------------------------------------
# 2. main() when the ingest fails
# ---------------------------------------------------------------------------
def _run_main(tmp_path, monkeypatch, load_games, *, week=8, has_games=True, load_upcoming=None):
    """Run main() with every collaborator stubbed except the ingest handling under test.

    Returns the mocks that must (or must not) have been reached, and the run's log text.
    """
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["main.py", "--year", "2026", "--week", str(week)])
    mocks = {
        "get_ratings": mock.Mock(return_value=None),  # None -> main logs and exits cleanly
        "publish_rankings_artifact": mock.Mock(),
        "publish_schedule_artifact": mock.Mock(),
        "load_upcoming": load_upcoming if load_upcoming is not None else mock.Mock(return_value=0),
    }
    with mock.patch.object(main, "teams_exist_for_year", return_value=True), \
            mock.patch.object(main, "non_fbs_logo_coverage_is_complete", return_value=True), \
            mock.patch.object(main, "regular_week_has_games", return_value=has_games), \
            mock.patch.object(main, "load_games_to_db", side_effect=load_games), \
            mock.patch.object(main, "load_upcoming_games_to_db", mocks["load_upcoming"]), \
            mock.patch.object(main, "apply_game_result_overrides",
                              return_value={"applied": [], "failures": []}), \
            mock.patch.object(main, "get_ratings", mocks["get_ratings"]), \
            mock.patch.object(main, "publish_rankings_artifact", mocks["publish_rankings_artifact"]), \
            mock.patch.object(main, "publish_schedule_artifact", mocks["publish_schedule_artifact"]):
        main.main()
    log = (tmp_path / f"run_2026_w{week}.log").read_text()
    return mocks, log


def _http_504():
    return requests.HTTPError("504 Server Error: Gateway Timeout for url: https://api.collegefootballdata.com/games")


def test_regular_season_ingest_failure_stops_before_model_and_publish(tmp_path, monkeypatch):
    """THE regression: week 8's /games call failed; the run must not rate and publish week 7's data."""
    def load_games(year, week=None, season_type="regular"):
        raise _http_504()

    mocks, log = _run_main(tmp_path, monkeypatch, load_games)

    mocks["get_ratings"].assert_not_called()
    mocks["publish_rankings_artifact"].assert_not_called()
    mocks["publish_schedule_artifact"].assert_not_called()
    assert "INGEST_FAILURE" in log
    assert "Regular-season" in log


def test_postseason_ingest_failure_is_flagged_but_does_not_block_the_week(tmp_path, monkeypatch):
    """The postseason slate does not gate the regular-season week, so it alarms without stopping."""
    def load_games(year, week=None, season_type="regular"):
        if season_type == "postseason":
            raise _http_504()

    mocks, log = _run_main(tmp_path, monkeypatch, load_games)

    mocks["get_ratings"].assert_called_once()
    assert "INGEST_FAILURE" in log
    assert "Postseason" in log


def test_postseason_ingest_failure_stops_the_run_once_postseason_results_feed_the_rankings(tmp_path, monkeypatch):
    """From week 15 the model reads postseason rows, so publishing without them is stale-as-new."""
    def load_games(year, week=None, season_type="regular"):
        if season_type == "postseason":
            raise _http_504()

    mocks, log = _run_main(tmp_path, monkeypatch, load_games, week=main.POSTSEASON_GATES_FROM_WEEK)

    mocks["get_ratings"].assert_not_called()
    mocks["publish_rankings_artifact"].assert_not_called()
    assert "INGEST_FAILURE" in log and "Postseason" in log


def test_an_empty_week_after_a_successful_ingest_stops_the_run(tmp_path, monkeypatch):
    """CFBD answering [] mid-outage raises nothing; the games table then has no rows for the week."""
    mocks, log = _run_main(tmp_path, monkeypatch, lambda *a, **k: None, has_games=False)

    mocks["get_ratings"].assert_not_called()
    mocks["publish_rankings_artifact"].assert_not_called()
    assert "INGEST_FAILURE" in log
    assert "no games" in log


def test_regular_week_has_games_never_blocks_on_its_own_failure():
    """If the check cannot run (no DB), it must say True and let the next step fail with its own error.
    The error is still recorded, so the run ends with DB_FAILURE (plan R1)."""
    from database import db

    with mock.patch.object(db.get_backend().client, "query",
                           side_effect=db.DatabaseTransientError("no database")):
        assert main.regular_week_has_games(2026, 8) is True
    assert [str(e) for e in db.failures()] == ["no database"]


def test_regular_week_has_games_counts_only_that_weeks_regular_games():
    from database import db

    db.get_backend().connection.executemany(
        "INSERT INTO games (id, season, week, season_type) VALUES (?, ?, ?, ?)",
        [(1, 2026, 8, "regular"), (2, 2026, 9, "regular"), (3, 2026, 8, "postseason"), (4, 2025, 8, "regular")],
    )
    assert main.regular_week_has_games(2026, 8) is True
    assert main.regular_week_has_games(2026, 10) is False
    db.get_backend().connection.execute("DELETE FROM games WHERE id = 1")
    assert main.regular_week_has_games(2026, 8) is False  # postseason and other seasons do not count
    assert db.failures() == []


def test_healthy_ingest_emits_no_failure_token_and_reaches_the_model(tmp_path, monkeypatch):
    mocks, log = _run_main(tmp_path, monkeypatch, lambda *a, **k: None)

    mocks["get_ratings"].assert_called_once()
    assert "INGEST_FAILURE" not in log


# ---------------------------------------------------------------------------
# 2b. Best-effort look-ahead ingest of later regular-season weeks
# ---------------------------------------------------------------------------
def test_healthy_run_calls_the_upcoming_ingest_once_with_year_and_target_week(tmp_path, monkeypatch):
    mocks, log = _run_main(tmp_path, monkeypatch, lambda *a, **k: None, week=8)

    mocks["load_upcoming"].assert_called_once_with(2026, 8)
    mocks["get_ratings"].assert_called_once()
    assert "INGEST_FAILURE" not in log


@pytest.mark.parametrize("exc", [
    _http_504(),
    main.DatabaseSchemaError("table games has no column named notes"),
])
def test_upcoming_ingest_failure_never_gates_the_run(tmp_path, monkeypatch, exc):
    """AC4: a failed look-ahead (fetch error, or a schema error) warns and the run goes on."""
    mocks, log = _run_main(
        tmp_path, monkeypatch, lambda *a, **k: None, load_upcoming=mock.Mock(side_effect=exc),
    )

    mocks["load_upcoming"].assert_called_once()
    mocks["get_ratings"].assert_called_once()
    assert "INGEST_FAILURE" not in log
    assert "Upcoming-weeks ingest" in log and "WARNING" in log


def test_upcoming_ingest_is_skipped_when_the_gated_ingest_stops_the_run(tmp_path, monkeypatch):
    def load_games(year, week=None, season_type="regular"):
        raise _http_504()

    mocks, _ = _run_main(tmp_path, monkeypatch, load_games)

    mocks["load_upcoming"].assert_not_called()


def test_load_upcoming_games_upserts_only_weeks_after_the_target():
    import pandas as pd  # type: ignore
    from database import get_games

    fetched = pd.DataFrame({"id": [1, 2, 3, 4], "week": [7, 8, 9, 14]})
    with mock.patch.object(get_games, "get_games_by_year_week", return_value=fetched) as fetch, \
            mock.patch.object(get_games, "_upsert_games", side_effect=lambda df: len(df)) as upsert:
        count = get_games.load_upcoming_games_to_db(2026, 8)

    fetch.assert_called_once_with(2026, week=None, season_type="regular")
    upserted = upsert.call_args.args[0]
    assert list(upserted["id"]) == [3, 4]
    assert count == 2


# ---------------------------------------------------------------------------
# 3. Static guards
# ---------------------------------------------------------------------------
def test_no_database_module_calls_requests_get_directly():
    """A bare requests.get has no timeout and no retry -- the original bug. Use cfbd_get."""
    offenders = []
    for path in sorted((REPO / "database").glob("*.py")):
        if path.name == "cfbd_http.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"get", "post", "request"}
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "requests"):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, f"bare requests calls (no timeout/retry): {offenders}"


def test_ingest_failure_token_matches_between_main_and_workflows():
    token = main.INGEST_FAILURE_MARKER
    assert token == "INGEST_FAILURE"
    for name in ("weekly-update.yml", "test-week-run.yml"):
        src = (REPO / ".github" / "workflows" / name).read_text()
        assert re.search(rf'grep -q "{token}" output\.log', src), (
            f"{name} must grep output.log for the literal {token!r} main.py emits; without it a "
            "failed ingest goes green behind `|| true`"
        )
