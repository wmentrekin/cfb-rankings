import argparse
from typing import Dict, Optional
from model.model import get_ratings
from database.model_to_db import ratings_to_df, insert_model_results_to_db
from database.get_games import GAME_COLUMNS, load_games_to_db, load_upcoming_games_to_db
from database import db
from database.db import DatabaseSchemaError
from database.db_failures import report_db_failures
from database.get_teams import load_teams_to_db
from database.get_non_fbs_teams import load_non_fbs_teams_to_db
from database.game_overrides import apply_game_result_overrides
from artifacts.r2 import publish_rankings_artifact
from artifacts.playoffs import publish_playoffs_artifact
from artifacts.schedule import publish_schedule_artifact
from utils import football_day, get_cfb_week, season_start_for, setup_logging
import season_end
import pandas as pd #type: ignore
import sys
from datetime import datetime, date, timezone

def teams_exist_for_year(year):
    """
    Check whether the teams table already has any rows for the given season.
    Args:
        year (int): Season year to check.
    Returns:
        bool: True if at least one teams row exists for that season.
    """
    count_df = db.read_df("SELECT COUNT(*) AS n FROM teams WHERE season = :season;", {"season": int(year)})
    return int(count_df['n'].iloc[0]) > 0

def non_fbs_logo_coverage_is_complete(year):
    """
    Check whether every non-FBS opponent on this season's FBS schedules already has a
    usable logo stored, so the ingest can be skipped.

    Coverage, deliberately, not "has the table got rows". A count-based gate ("at least one
    row with logos") is satisfied for the whole season by a SINGLE row, so an FCS opponent
    added to a schedule after the first ingest -- a late-season non-conference booking, or a
    school CFBD renames -- would never be fetched, and its cell would render as a text name
    for the rest of the season with no automated run able to repair it. This asks the
    question the feature actually cares about instead: is any opponent we will need a logo
    for missing one?

    "Usable" is a non-empty logos array. 41 of 2026's 545 non-FBS rows have none (mostly DII
    and DIII teams CFBD has no logo data for), which is why this is scoped to the opponents
    that appear on an FBS schedule rather than to the table as a whole -- otherwise those 41
    would force a pointless re-ingest every single week, which is the redundancy this gate
    exists to remove.

    Timing note: main() calls this BEFORE the week's games are ingested, so schedule_grid
    still reflects the previous run. A newly-scheduled opponent is therefore picked up on the
    NEXT run rather than the one that first ingests its game -- one week of text fallback,
    then self-healing, versus never.
    Args:
        year (int): Season year to check.
    Returns:
        bool: True only if the season has non_fbs_teams rows AND every non-FBS opponent in
              schedule_grid for that season has a non-empty logos array. False on any
              failure -- the caller then re-ingests, which is the safe direction for a check
              whose only purpose is skipping redundant work.
    """
    try:
        rows_present = int(db.read_df(
            "SELECT COUNT(*) AS n FROM non_fbs_teams WHERE season = :season;", {"season": int(year)}
        )['n'].iloc[0])
        # The non-FBS opponents on this season's schedules, each with its stored logos (NULL
        # when it has no non_fbs_teams row). "Has a usable logo" -- a non-NULL, non-empty logos
        # array, what Postgres's array_length(logos, 1) > 0 tested -- is decided in Python
        # below, because array_length is Postgres-only and logos is text[] there but JSON text
        # on D1; the seam hands back a list (or None) on both.
        opponents = db.read_df(
            "SELECT o.school AS school, n.logos AS logos FROM ("
            "  SELECT DISTINCT sg.opponent AS school FROM schedule_grid sg "
            "  LEFT JOIN teams t ON t.school = sg.opponent AND t.season = sg.season "
            "  WHERE sg.season = :season AND sg.opponent IS NOT NULL AND t.school IS NULL"
            ") o "
            "LEFT JOIN non_fbs_teams n ON n.school = o.school AND n.season = :season "
            "ORDER BY o.school;",
            {"season": int(year)},
        )
        uncovered = sum(1 for logos in opponents['logos'] if not _has_logo(logos))
        return rows_present > 0 and uncovered == 0
    except Exception:
        return False


def _has_logo(logos) -> bool:
    """True for a non-empty logos array. NULL (None/NaN) and an empty array are both "no logo",
    exactly as `logos IS NOT NULL AND array_length(logos, 1) > 0` was in Postgres (array_length
    of an empty array is NULL there, so `> 0` is not true)."""
    if logos is None:
        return False
    if isinstance(logos, float) and pd.isnull(logos):
        return False
    return len(logos) > 0

# A run delayed past more than this many week boundaries is an operational anomaly, not
# something to silently resolve: walking back arbitrarily far lets a single stale
# future-dated row drag the published week backwards. Beyond the cap the run keeps the
# date-derived week and says so loudly; --week is the deliberate override for a genuinely
# long delay.
MAX_WALK_BACK_WEEKS = 2


def _naive_utc(value) -> Optional[datetime]:
    """Coerce one start_date to a naive-UTC datetime, or None if it cannot be read.

    `games.start_date` is naive UTC today, but a NULL (NaT) or a tz-aware value must not
    take down the run -- week selection is a convenience, never a reason to publish nothing.
    """
    if value is None:
        return None
    try:
        stamp = pd.Timestamp(value)
    except (ValueError, TypeError):
        return None
    if stamp is pd.NaT or pd.isna(stamp):
        return None
    moment = stamp.to_pydatetime()
    if moment.tzinfo is not None:
        moment = moment.astimezone(timezone.utc).replace(tzinfo=None)
    return moment


def resolve_week_from_starts(candidate: int, start_dates, now: datetime, season_start_override=None) -> int:
    """The pure decision behind resolve_target_week(), split out so it is testable without a DB.

    Returns the greatest week at or below `candidate` that BOTH has games and has no game
    still waiting to kick off. Requiring "has games" matters: without it an empty bucket --
    e.g. week 16 in a season whose regular slate ends at 15 -- reads as vacuously complete
    and the run republishes it as though it were new.

    `now` must be naive UTC, matching `games.start_date`.
    """
    games_by_week: Dict[int, int] = {}
    unstarted_by_week: Dict[int, int] = {}
    for raw in start_dates:
        start = _naive_utc(raw)
        if start is None:
            continue
        bucket = get_cfb_week(football_day(start), season_start_override)
        games_by_week[bucket] = games_by_week.get(bucket, 0) + 1
        if start > now:
            unstarted_by_week[bucket] = unstarted_by_week.get(bucket, 0) + 1

    floor = max(1, candidate - MAX_WALK_BACK_WEEKS)
    for week in range(candidate, floor - 1, -1):
        if games_by_week.get(week, 0) == 0:
            print(f"resolve_target_week: week {week} has no games; looking further back.")
            continue
        if unstarted_by_week.get(week, 0) > 0:
            print(
                f"resolve_target_week: week {week} still has {unstarted_by_week[week]} of "
                f"{games_by_week[week]} game(s) yet to kick off; looking further back."
            )
            continue
        if week != candidate:
            print(f"resolve_target_week: resolved to week {week} (date-derived week was {candidate}).")
        return week

    print(
        f"resolve_target_week: no completed week found within {MAX_WALK_BACK_WEEKS} week(s) of "
        f"the date-derived week {candidate}; keeping {candidate}. Pass --week to override."
    )
    return candidate


def resolve_target_week(year: int, today: date, season_start_override=None) -> int:
    """The week this run should publish: the last one whose games have all kicked off.

    get_cfb_week(today) answers "which week is it now", which is only the same question as
    "which week should we publish" because the cron happens to fire on a Sunday. A run that
    slips past a week boundary mislabels the rankings -- the delayed 2026 Week 1 run (Tue
    Sep 8, after a Mon Sep 7 game) computed week 2 and would have published Week 1's slate
    as Week 2, which is why that one run was hand-pinned with --week 1.

    Never raises: week selection is a convenience, and a failure here must not stop the run.
    Any problem falls back to the date-derived week, which is today's behavior.
    """
    candidate = get_cfb_week(today=today, season_start_override=season_start_override)
    if candidate < 1:
        return candidate

    try:
        games_df = db.read_df(
            "SELECT start_date FROM games WHERE season = :season AND season_type = 'regular' ORDER BY id;",
            {"season": int(year)},
        )

        if games_df.empty:
            print(f"resolve_target_week: no {year} games loaded yet; using date-derived week={candidate}.")
            return candidate

        # Naive UTC to match games.start_date -- datetime.now() is naive LOCAL time, which is
        # only correct by accident on a UTC CI runner.
        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        return resolve_week_from_starts(
            candidate, list(games_df["start_date"]), now_utc, season_start_override
        )
    except Exception as exc:  # noqa: BLE001 -- never let week selection break the run
        print(f"resolve_target_week: week selection failed ({exc}); falling back to week={candidate}.")
        return candidate


# A schema mismatch is not "they may already be loaded".
#
# load_games_to_db reflects the live `games` table and does insert(table).values(**row).
# When get_games.py starts emitting a column the database does not have yet -- the exact
# state between merging a migration and applying it -- SQLAlchemy raises CompileError
# ("Unconsumed column names: ...") at compile time, before a single row is written. The
# blocks below used to fold that in with every other exception and log "they may already be
# loaded", so ingest died completely, the run carried on against stale games, rated them,
# and published the result. Every subsequent run would fail identically and report success.
#
# So a schema-shaped failure is separated out: it stops the run rather than publishing
# rankings derived from data that was never loaded, and it carries a marker the workflow
# greps for, because main.py's own exit code is invisible behind `|| true`.
#
# Every database backend (database/db.py) raises DatabaseSchemaError for a missing table or
# column: on Postgres that is the CompileError/ProgrammingError this tuple used to name, on D1
# SQLite's "no such table/column" and "has no column named".
INGEST_FAILURE_MARKER = "INGEST_FAILURE"
_SCHEMA_ERRORS = (DatabaseSchemaError,)

# The columns main.py's own writes need. Checked once, before the first write of a run (plan
# R13), so a missing migration stops the run up front instead of part-way through.
RATINGS_COLUMNS = ("team", "rating", "wins", "losses", "ties", "season", "week")


# From this display week on, the postseason slate is part of what the published rankings are
# built from (Army-Navy, then the bowls and CFP; model/process_data reads rankings_games with no
# season_type filter), so a postseason fetch failure there would publish rankings that are
# missing the newest results under the current label. Earlier in the season the slate is empty
# or irrelevant to the week, so a failure only alarms.
POSTSEASON_GATES_FROM_WEEK = 15

# Logged when a run from December on cannot work out whether the rankings are finished and so
# stops. The weekly workflow greps for it, like the two markers above, because the run step
# ends in `|| true`.
SEASON_END_CHECK_FAILED_MARKER = "SEASON_END_CHECK_FAILED"
# Logged whenever a run ends having published nothing because there was nothing to publish:
# the season is over, or the next one has not started. The workflow reads it to skip the site
# rebuild.
NOTHING_TO_PUBLISH_MARKER = "NOTHING_TO_PUBLISH"


def regular_week_has_games(year, week) -> bool:
    """True if the games table holds at least one regular-season game for this CFBD week.

    The fetch-failure handling only catches an ingest that RAISES. CFBD answering `[]` for the
    week (mid-outage) is not an exception: the ingest "succeeds" with nothing, the model rates
    the previous week's rows, and the result is published under this week's label -- the same
    failure the retries and the handler exist to prevent. Every real regular-season week has
    games, and the date-derived week is already required to (resolve_week_from_starts).

    Returns True when the check itself cannot run: a database problem will surface at the next
    step with its own error, and this guard must never be the thing that blocks a healthy run.
    (database.db still records the error, so the run ends with DB_FAILURE and the job goes red.)
    """
    try:
        count_df = db.read_df(
            "SELECT COUNT(*) AS n FROM games WHERE season = :season "
            "AND season_type = 'regular' AND week = :week;",
            {"season": int(year), "week": int(week)},
        )
        return int(count_df["n"].iloc[0]) > 0
    except Exception:
        return True


def _log_ingest_fetch_failure(logger, label, exc, *, stops_run):
    """An ingest that failed for a reason other than schema -- CFBD unavailable, or the database.

    Added after the 2026-10-25 run: a 504 on the week 8 /games request was caught by the
    generic handler below, logged as "they may already be loaded", and the run went on to rate
    the previous week's games, label the result week 8, and publish it, with every step green.
    The "may already be loaded" reading is only true when the games ARE loaded; nothing here can
    know that, and the cost of guessing wrong is a wrong public ranking. So a failure that
    survived the fetch retries is now loud.
    """
    outcome = (
        "Refusing to continue, because the alternative is rating and publishing stale games "
        "under this week's label."
        if stops_run else
        "Continuing, because this slate does not gate the week being published, but the job is "
        "marked failed so the gap is not silent."
    )
    logger.error(
        "%s: %s ingest failed (CFBD fetch failed after retries, or a database error). %s Exception: %s: %s",
        INGEST_FAILURE_MARKER, label, outcome, type(exc).__name__, exc,
    )


def _log_ingest_schema_failure(logger, label, exc):
    logger.error(
        "%s: %s ingest could not run because the database schema does not match what the code "
        "emits -- an unapplied migration is the usual cause. Refusing to continue, because the "
        "alternative is rating and publishing stale games as if nothing were wrong. Exception: %s",
        INGEST_FAILURE_MARKER, label, exc,
    )


def run_postseason_update(args, logger, state, rechoose) -> Optional[int]:
    """The weekly run once the rankings are finished: results in, Season Grid and Playoffs out.

    No model run, no ratings write, no rankings file. Does nothing at all once the season is
    finished (season_end.season_is_finished).

    Returns None when it has done its job. Returns a WEEK when the ingest below shows the
    rankings are not finished after all -- a later rankings week was not stored when the mode
    was chosen -- and the caller must rate that week instead. `rechoose` is main()'s own
    decision, run again on the fresh data: () -> (season_end.Decision, rated weeks).
    """
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    if season_end.season_is_finished(now_utc, args.year, state.start_dates, state.unresolved_start_dates):
        logger.info(
            "%s: the %s season is over and every result is in. Nothing to ingest or publish; "
            "the next run that does anything will be next season's Week 1.",
            NOTHING_TO_PUBLISH_MARKER, args.year,
        )
        return None

    # Regular-season games after the final rankings week: in practice Army-Navy, for its
    # Season Grid cell. It does not stop the run, but in this mode it is the only route for
    # that result, so a failure marks the job failed.
    try:
        count = load_upcoming_games_to_db(args.year, args.week)
        logger.info("Later regular-season games upserted: %s row(s).", count)
    except Exception as e:
        _log_ingest_fetch_failure(logger, "Later regular-season", e, stops_run=False)

    # The mode was chosen from the games stored BEFORE that ingest. If it has just stored a
    # later week with real games (title games that were not in the database yet), the rankings
    # may not be finished. Ask the same question again, with the same rules: the week is only
    # handed back when it is a rankings week whose games have all kicked off (the week
    # resolver) and it has not been rated. A later week that merely EXISTS is not enough --
    # rating it early would publish last week's results under its label.
    try:
        decision, rated_weeks = rechoose()
        if decision.mode == season_end.MODE_RANKINGS and decision.week not in rated_weeks:
            logger.info(
                "Now that later games are stored, week %s is a rankings week that has not been "
                "rated (%s). Switching to a rankings run for week %s.",
                decision.week, decision.reason, decision.week,
            )
            return decision.week
    except Exception as e:
        logger.warning("Could not re-check the season after the ingest (%s). Continuing the postseason update.", e)

    # Bowls and playoff games: the reason this mode exists. A failure stops the run, because
    # republishing without new results would only restate what is already published.
    try:
        logger.info("Loading postseason games into DB for year=%s", args.year)
        load_games_to_db(args.year, week=None, season_type='postseason')
    except _SCHEMA_ERRORS as e:
        _log_ingest_schema_failure(logger, "Postseason", e)
        return
    except Exception as e:
        _log_ingest_fetch_failure(logger, "Postseason", e, stops_run=True)
        return

    try:
        override_result = apply_game_result_overrides(args.year)
        for game_id in override_result["applied"]:
            logger.info("Applied manual result override for game_id=%s.", game_id)
        for failure in override_result["failures"]:
            logger.error("OVERRIDE_FAILURE: game_id=%s reason=%s", failure.get("game_id"), failure.get("reason"))
    except Exception as e:
        logger.exception("OVERRIDE_FAILURE: applying manual result overrides raised an unexpected exception. Continuing. Exception: %s", e)

    if not _publishing(args):
        logger.info("Skipping Season Grid and Playoffs publishes because %s was set.", _no_publish_flag(args))
        if getattr(args, "no_publish", False) and not args.staging:
            logger.info("%s: --no-publish was set, so no artifact was uploaded.", NOTHING_TO_PUBLISH_MARKER)
    else:
        for label, publish in (("Schedule", publish_schedule_artifact), ("Playoffs", publish_playoffs_artifact)):
            try:
                publish(args.year)
            except Exception as ex:
                logger.exception("%s artifact publish step failed unexpectedly: %s", label, ex)
    logger.info("Postseason update finished for year=%s. No rankings were computed or published.", args.year)
    return None


def _publishing(args) -> bool:
    """Whether this run uploads artifacts to R2. --staging and --no-publish both turn it off."""
    return not (args.staging or getattr(args, "no_publish", False))


def _no_publish_flag(args) -> str:
    return "--staging" if args.staging else "--no-publish"


def check_write_schema(logger, staging: bool) -> bool:
    """Check, before the first write of the run, that the tables main.py writes have the columns
    it writes (plan R13): games always (the ingest), ratings unless --staging (which writes none).

    False -- after logging INGEST_FAILURE -- on a missing table or column, so the run stops
    before writing anything rather than part-way through. Any other database error here is left
    for the steps that follow, which already handle it in their own way; database.db records
    it either way, so the run still ends with DB_FAILURE.
    """
    tables = [("games", GAME_COLUMNS)] + ([] if staging else [("ratings", RATINGS_COLUMNS)])
    for table, columns in tables:
        try:
            db.check_columns(table, columns)
        except DatabaseSchemaError as e:
            _log_ingest_schema_failure(logger, f"Schema check ({table})", e)
            return False
        except Exception as e:
            logger.warning("Could not check the %s table's columns before writing (%s). Continuing.", table, e)
    return True


def main():
    """Run the pipeline (see _run), then report any database error it hit.

    Every database error -- including one a step deliberately tolerated, such as
    regular_week_has_games treating a failed check as "has games" -- is recorded by
    database/db.py. If there were any, a line starting with DB_FAILURE is printed to stdout at
    the very end, like the INGEST_FAILURE and OVERRIDE_FAILURE markers, for the workflow to grep
    (the run step ends in `|| true`, so the exit code alone is not seen there). Returns 1 in that
    case, else 0; the __main__ block exits with it.
    """
    try:
        _run()
    finally:
        failed = report_db_failures()
    return 1 if failed else 0


def _run():
    """
    Main function to run the model and handle data loading and saving.
    Args:
        year (int): Year of the season
        week (int, optional): Week number. Defaults to None.
        staging (bool, optional): Compute and log ratings only: no ratings rows written and no
            artifacts published. Ingest still runs. Defaults to False.
        no_publish (bool, optional): Ingest and write ratings as normal, but upload nothing to R2
            (the shadow run uses it). Logs NOTHING_TO_PUBLISH so a workflow does not rebuild the
            site. Defaults to False.
        season_start (str, optional): YYYY-MM-DD to override season start date for week calculation
    Returns:
        None
    Raises:
        Various exceptions for data loading, model execution, and database insertion
    Notes:
        - Uses argparse for command line arguments
        - Logs progress and errors
        - Loads game data into the database before running the model
        - Converts model results to DataFrame and inserts into database
    """
    # PARSE ARGS
    parser = argparse.ArgumentParser(description="Run CFB QP model and prepare data for DB upload.")
    parser.add_argument('--year', type=int, default=None, help='Season year (e.g., 2024). If not provided, current year is used.')
    parser.add_argument('--week', type=int, default=None, help='Week number (optional). If omitted, computed from date.')
    parser.add_argument('--staging', action='store_true', help='Compute and log ratings without writing any ratings rows or publishing anything (ingest still runs).')
    parser.add_argument('--no-publish', action='store_true', help='Ingest and write ratings as normal, but upload nothing to R2 and log NOTHING_TO_PUBLISH so no site rebuild is triggered.')
    parser.add_argument('--season-start', type=str, default=None, help='Optional YYYY-MM-DD to override season start date for week calc.')
    args = parser.parse_args()

    # DETERMINE YEAR AND WEEK
    # A run in January still belongs to the season that started the previous August: its bowl
    # and playoff results are what the postseason update below is for.
    today = datetime.now(timezone.utc).date()
    if args.year is None:
        args.year = season_end.default_season(today)
    season_start_override = None
    if args.season_start:
        try:
            y, m, d = [int(x) for x in args.season_start.split("-")]
            season_start_override = date(y, m, d)
        except Exception:
            print("Invalid --season-start format; expected YYYY-MM-DD. Ignoring override.")
            season_start_override = None
    explicit_week = args.week is not None
    if args.week is None:
        # Number the weeks from the season's own start when the calendar year has moved on.
        # In-season this is the anchor get_cfb_week would have derived from today's date anyway.
        if season_start_override is None and args.year != today.year:
            season_start_override = season_start_for(args.year)
        args.week = resolve_target_week(args.year, today, season_start_override)
        print(f"No --week provided: computed week={args.week} (last week whose games have all started).")

    # SETUP LOGGING
    logger = setup_logging(args.year, args.week)
    try:
        backend_name = db.get_backend().name
    except Exception as e:
        # A misconfigured backend (DB_BACKEND=d1 without its CF_* settings, or an unknown value).
        # Building it is not itself a database call, so record it for the DB_FAILURE line.
        db.record_failure(e)
        logger.exception("Cannot open the database (%s). Exiting before any work.", e)
        return
    logger.info(
        "Starting model run: year=%s week=%s staging=%s no_publish=%s db_backend=%s",
        args.year, args.week, args.staging, args.no_publish, backend_name,
    )

    # GUARD AGAINST WEEK-0 (OR EARLIER) RUNS
    # The system doesn't produce meaningful ratings before Week 1 games have been played (week 0
    # is the pre-season placeholder get_cfb_week() returns before the season's first Sunday).
    # Applies identically whether --week was omitted (auto-computed) or passed explicitly as 0/negative.
    if args.week < 1:
        logger.error(
            "Refusing to run for year=%s week=%s: the system doesn't produce meaningful ratings "
            "before Week 1 games have been played. Exiting before any data load, model run, DB "
            "write, or artifact publish. (%s)",
            args.year, args.week, NOTHING_TO_PUBLISH_MARKER,
        )
        return

    # RANKINGS, POSTSEASON, OR FINISHED? (see season_end.py)
    # Only for a run that chose its own week. The rankings end with conference championship
    # week; after that this run must not rate or publish another week, but the Season Grid and
    # the Playoffs bracket still need bowl and playoff results until the season's last game.
    if explicit_week:
        # Someone asked for this week by name: rate and publish it, whatever the calendar says.
        state, decision = None, season_end.Decision(season_end.MODE_RANKINGS, args.week, "the week was given explicitly")
    else:
        try:
            state = season_end.read_season_state(args.year)
            decision = season_end.choose_mode(
                today, args.year, args.week, state.final_week,
                state.final_week in state.rated_weeks, explicit_week,
            )
        except Exception as e:
            if today >= date(args.year, *season_end.POSTSEASON_EARLIEST):
                # From December on, carrying on blind could publish a week after the rankings have
                # ended. Stop, and let the workflow's last step turn the job red.
                logger.exception(
                    "%s: could not tell whether the %s rankings are finished. Refusing to continue "
                    "this late in the season. Exception: %s", SEASON_END_CHECK_FAILED_MARKER, args.year, e,
                )
                return
            logger.warning(
                "Could not check for the end of the %s rankings (%s). It is before December, so "
                "continuing with the normal weekly run.", args.year, e,
            )
            state, decision = None, season_end.Decision(season_end.MODE_RANKINGS, args.week, "the check could not run")
    logger.info("Run mode: %s (%s).", decision.mode, decision.reason)
    if decision.week != args.week:
        logger.info("Publishing week %s, not the date-derived week %s.", decision.week, args.week)
        args.week = decision.week
    # Every path below writes (teams, non-FBS teams, games, ratings): check their columns first.
    if not check_write_schema(logger, args.staging):
        return

    if decision.mode == season_end.MODE_POSTSEASON:
        try:
            def rechoose():
                fresh = season_end.read_season_state(args.year)
                week = resolve_target_week(args.year, today, season_start_override)
                return season_end.choose_mode(
                    today, args.year, week, fresh.final_week,
                    fresh.final_week in fresh.rated_weeks, explicit_week,
                ), fresh.rated_weeks

            rate_week = run_postseason_update(args, logger, state, rechoose)
        except Exception as e:
            # The run step ends in `|| true`: without a marker a crash here would be a green
            # job that published nothing, every week, with nothing to show it.
            logger.exception("%s: the postseason update crashed. Exception: %s", SEASON_END_CHECK_FAILED_MARKER, e)
            return
        if rate_week is None:
            return
        args.week = rate_week

    # ENSURE TEAMS LOADED
    try:
        if teams_exist_for_year(args.year):
            logger.info("Teams already present in DB for year=%s; skipping team load.", args.year)
        else:
            logger.info("No teams found in DB for year=%s; loading FBS teams before game ingestion.", args.year)
            load_teams_to_db(args.year)
            logger.info("Teams for year=%s loaded into DB.", args.year)
    except Exception as e:
        logger.exception("Team loading check/load failed for year=%s: %s", args.year, e)
        logger.error("Exiting: cannot proceed with game ingestion without a teams table for year=%s.", args.year)
        return

    # LOAD NON-FBS TEAM LOGO DATA (supplementary, not a model input)
    # `non_fbs_teams` is a separate table from `teams` -- it does NOT feed the
    # model's team list or the games/schedule-grid ingestion, so a failure
    # here must never block the pipeline.
    #
    # Gated, like the FBS teams block above, but on COVERAGE rather than mere
    # existence. This is reference data, not weekly data: a team's logo does not
    # change between weeks, so re-fetching all ~545 non-FBS teams and re-upserting
    # every row on every weekly run bought nothing. What a count-based gate would
    # cost, though, is repair: one stored row would satisfy it for the whole
    # season, so an opponent added to a schedule later would never be fetched.
    # See non_fbs_logo_coverage_is_complete. To force a full refresh (a corrected
    # logo upstream, say), delete the season's rows and let the next run repopulate.
    try:
        if non_fbs_logo_coverage_is_complete(args.year):
            logger.info(
                "Every non-FBS opponent for year=%s already has a stored logo; "
                "skipping re-ingest.", args.year,
            )
        else:
            logger.info("Loading non-FBS Division-I team logo data for year=%s", args.year)
            non_fbs_result = load_non_fbs_teams_to_db(args.year)
            logger.info(
                "Non-FBS teams for year=%s: %s stored, %s with a non-empty logos array.",
                args.year, non_fbs_result.get('stored'), non_fbs_result.get('with_logos'),
            )
    except Exception as e:
        logger.warning("Non-FBS team logo loading raised an exception. Continuing. Exception: %s", e)

    # PULL DATA
    try:
        logger.info("Loading games into DB for year=%s week=%s", args.year, args.week)
        load_games_to_db(args.year, args.week)
    except _SCHEMA_ERRORS as e:
        _log_ingest_schema_failure(logger, "Regular-season", e)
        return
    except Exception as e:
        _log_ingest_fetch_failure(logger, "Regular-season", e, stops_run=True)
        return

    if not regular_week_has_games(args.year, args.week):
        logger.error(
            "%s: Regular-season ingest returned no games for year=%s week=%s. Refusing to continue, "
            "because the alternative is rating and publishing the previous week's games under "
            "this week's label.",
            INGEST_FAILURE_MARKER, args.year, args.week,
        )
        return

    # PULL LATER REGULAR-SEASON WEEKS (best effort)
    # The ingest above only covers the target week, so games CFBD adds or re-times for later
    # weeks (conference championships, mid-season flex games) would not reach `games` until their
    # own week runs -- after they were played. One regular-season fetch, keeping only
    # week > args.week: past weeks are not rewritten wholesale on every run (see scripts/
    # backfill_games.py, "WHY A DRY RUN MATTERS"). Unplayed rows are 0-0 with winner NULL and the
    # model skips them, so this cannot move ratings. It never gates the run: the gated ingest
    # above already proved the schema and the fetch path, so any failure here (schema included)
    # only warns, deliberately WITHOUT the INGEST_FAILURE token. Runs before the overrides so
    # they are still re-asserted after every ingest (K3).
    try:
        logger.info("Loading later regular-season weeks into DB for year=%s after week=%s", args.year, args.week)
        upcoming_count = load_upcoming_games_to_db(args.year, args.week)
        logger.info("Upcoming-weeks ingest upserted %s row(s).", upcoming_count)
    except _SCHEMA_ERRORS as e:
        logger.warning(
            "Upcoming-weeks ingest hit a database schema error (non-blocking; the gated ingest "
            "above succeeded). Continuing. Exception: %s", e,
        )
    except Exception as e:
        logger.warning("Upcoming-weeks ingest failed (non-blocking). Continuing. Exception: %s: %s", type(e).__name__, e)

    # PULL POSTSEASON DATA
    # Postseason week numbers are a different, colliding numbering scheme from
    # the regular-season pipeline-week cursor (args.week) -- always fetch the
    # whole postseason slate (week=None) rather than reusing args.week, which
    # would silently fetch the wrong/empty postseason games every run. Cheap
    # (a few dozen games) and safe given load_games_to_db's upsert idempotency.
    try:
        logger.info("Loading postseason games into DB for year=%s", args.year)
        load_games_to_db(args.year, week=None, season_type='postseason')
    except _SCHEMA_ERRORS as e:
        _log_ingest_schema_failure(logger, "Postseason", e)
        return
    except Exception as e:
        _log_ingest_fetch_failure(
            logger, "Postseason", e, stops_run=args.week >= POSTSEASON_GATES_FROM_WEEK,
        )
        if args.week >= POSTSEASON_GATES_FROM_WEEK:
            return

    # APPLY MANUAL RESULT OVERRIDES
    # Re-asserts every checked-in override (database/game_result_overrides.json) for this
    # season, after both ingest calls above and before the model reads games, so a re-ingest
    # can never win (K3). apply_game_result_overrides never raises for a per-entry problem --
    # this try/except is a second line of defense (K5): an unexpected exception here must not
    # cost the season its rankings, so it is logged and the run continues regardless.
    try:
        override_result = apply_game_result_overrides(args.year)
        for game_id in override_result["applied"]:
            logger.info("Applied manual result override for game_id=%s.", game_id)
        for failure in override_result["failures"]:
            logger.error(
                "OVERRIDE_FAILURE: game_id=%s reason=%s",
                failure.get("game_id"), failure.get("reason"),
            )
        for skipped in override_result.get("skipped_other_season_entries", []):
            # Logged per-entry, not just as a count: overrides_for_season filters a
            # wrong-season entry out before the identity check (AC6), so it can never turn
            # this job red by construction -- a fat-fingered season would otherwise sit
            # silently unapplied forever under a green check, indistinguishable in the logs
            # from the correct steady state once the year rolls over. game_id and the
            # entry's own declared season are what an operator needs to tell those apart.
            logger.info(
                "Skipped override for game_id=%s: declared for season=%s, not the season "
                "being run (year=%s).",
                skipped.get("game_id"), skipped.get("season"), args.year,
            )
    except Exception as e:
        # The token has to appear here too. Without it an unexpected exception in this step
        # leaves the job green, which is the exact blind spot the workflow check exists to close.
        logger.exception("OVERRIDE_FAILURE: applying manual result overrides raised an unexpected exception. Continuing. Exception: %s", e)

    # RUN MODEL
    logger.info("Running model.get_ratings(year=%s, week=%s)", args.year, args.week)
    results = None
    try:
        results = get_ratings(args.year, args.week)
    except Exception as ex:
        logger.exception("Model raised an exception: %s", ex)
        logger.error("Exiting due to model error.")
        return
    if results is None:
        logger.error("Model returned None. Exiting.")
        return

    # PROCESS RESULTS
    try:
        ratings, records = results[0], results[1]
    except Exception:
        logger.exception("Unexpected return signature from get_ratings(). Expected (ratings, records).")
        return
    try:
        ratings_df = ratings_to_df(ratings, records, args.year, args.week)
    except Exception as ex:
        logger.exception("Failed to convert model results to DataFrame: %s", ex)
        return

    logger.info("Model returned %d rating rows; sample:", len(ratings_df))
    logger.info("\n%s", ratings_df.head(20).to_string(index=False))

    # INSERT TO DB
    # --staging computes and logs the ratings above and writes none (there is no staging table).
    if args.staging:
        logger.info("Not writing %d rating rows because --staging was set.", len(ratings_df))
    else:
        try:
            insert_model_results_to_db(ratings_df)
            logger.info("Insert complete.")
        except Exception as ex:
            logger.exception("Insert failed: %s", ex)
            return

    publish_artifacts = _publishing(args)

    # PUBLISH RANKINGS ARTIFACT
    if publish_artifacts:
        try:
            publish_rankings_artifact(args.year, args.week)
        except Exception as ex:
            logger.exception("Rankings artifact publish step failed unexpectedly: %s", ex)
    else:
        logger.info("Skipping rankings artifact publish because %s was set.", _no_publish_flag(args))

    # PUBLISH SCHEDULE (SEASON GRID) ARTIFACT
    # Season-scoped, not per-week -- no `week` argument. Own try/except so a schedule-publish
    # failure never affects (or is affected by) the rankings publish above.
    if publish_artifacts:
        try:
            publish_schedule_artifact(args.year)
        except Exception as ex:
            logger.exception("Schedule artifact publish step failed unexpectedly: %s", ex)
    else:
        logger.info("Skipping schedule artifact publish because %s was set.", _no_publish_flag(args))

    # PUBLISH PLAYOFFS ARTIFACT
    # Season-scoped like the schedule artifact; seasons without playoff rules are skipped inside.
    # Own try/except so it can never affect (or be affected by) the publishes above.
    if publish_artifacts:
        try:
            publish_playoffs_artifact(args.year)
        except Exception as ex:
            logger.exception("Playoffs artifact publish step failed unexpectedly: %s", ex)
    else:
        logger.info("Skipping playoffs artifact publish because %s was set.", _no_publish_flag(args))

    if args.no_publish and not args.staging:
        # Nothing went to R2, so a workflow must not rebuild the site for this run.
        logger.info("%s: --no-publish was set, so no artifact was uploaded.", NOTHING_TO_PUBLISH_MARKER)

    logger.info("Run finished successfully for year=%s week=%s", args.year, args.week)

if __name__ == "__main__":
    sys.exit(main())