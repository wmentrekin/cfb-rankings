"""
The D1 cutover gate (plan R3): prove that the pipeline reads, rates and publishes the same thing
from Cloudflare D1 as from Supabase Postgres. Read-only on both databases; uploads nothing.

Run it from the `Manual - Compare Backends` workflow (.github/workflows/compare-backends.yml).
Both backends are built explicitly (PostgresBackend() and D1Backend()); DB_BACKEND is not read.
Functions that read through the process-wide backend are run once per backend with
database.db.set_backend.

CHECKS, for one season (default: the current one, season_end.default_season) and week (default:
the latest week with ratings in Postgres):

  (a) READS. Every read the pipeline makes, run on both backends and compared: DataFrames by
      columns, row count, row order and every value after normalisation (NULL/NaN/NaT -> null,
      numpy -> Python, a whole float equal to the same int, datetimes as 'YYYY-MM-DD
      HH:MM:SS'; floats must be equal exactly). A dtype difference is printed as a NOTE only;
      the payload check (c) is what catches a type change that reaches published JSON.
      Covered: model.process_data.get_games_by_year_week (the week, the whole season, and the
      prior season the prior model reads), get_fbs_teams_by_year (season and prior season),
      season_end.read_season_state, artifacts.rankings.get_ratings_with_conference and
      previous_week_with_data, artifacts.schedule._fetch_schedule_grid_rows / _fetch_teams_meta
      / _fetch_non_fbs_logos / _fetch_team_ranks, artifacts.playoffs._fetch_ratings_week, and
      main.py's teams_exist_for_year, non_fbs_logo_coverage_is_complete,
      regular_week_has_games and resolve_target_week.
  (b) RE-RATE. model.model.get_ratings(season, week) in memory from each backend; the ratings
      must be identical (max abs diff 0) and the records equal. Then the Postgres re-rate is
      compared with the ratings stored in Postgres for that week (plan R2: proves the ORDER BY
      added to every read did not change published numbers). Exact is a PASS; otherwise it
      passes only if no rank changed and every rating rounds (2 places, as published) the
      same. The max abs diff and any rank changes are printed either way. If the D1 re-rate
      fails it is reported as a FAIL and the Postgres-vs-stored comparison still runs.
      --postgres-only runs just the Postgres-vs-stored part: no D1 backend is built, so no
      CF_* settings are needed.
  (c) PAYLOADS. The rankings, Season Grid and Playoffs payloads built from each backend with
      load_rankings_payload / load_schedule_payload / load_playoffs_payload, compared as JSON
      text (key order included) after removing the generation timestamps ("generated_at_utc",
      the only generated-time key the three builders write).
  (d) STORED RATINGS. D1's stored ratings rows for the season and week against Postgres's,
      exactly. --stored-ratings-only runs just this check (used after the shadow run of main.py
      on D1).

OUTPUT: a section per check with PASS/FAIL per item and the first differences, then a final line
`COMPARE_RESULT: PASS` or `COMPARE_RESULT: FAIL` (exit 1). Any database error also ends the run
with DB_FAILURE.

USAGE
  python scripts/compare_backends.py                         # current season, latest rated week
  python scripts/compare_backends.py --season 2026 --week 14
  python scripts/compare_backends.py --season 2026 --week 14 --stored-ratings-only
  python scripts/compare_backends.py --season 2026 --week 14 --postgres-only
  python scripts/compare_backends.py --resolve               # print season=/week= and exit
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import math
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Optional

# Running this file directly only puts scripts/ on sys.path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # type: ignore  # noqa: E402
import pandas as pd  # type: ignore  # noqa: E402

from database import db  # noqa: E402
from database.d1_client import DatabaseError  # noqa: E402
from database.db_failures import run_with_db_failure_check  # noqa: E402

RESULT_PASS = "COMPARE_RESULT: PASS"
RESULT_FAIL = "COMPARE_RESULT: FAIL"
TIMESTAMP_KEYS = frozenset({"generated_at_utc"})
MAX_DIFFS = 8
LABELS = ("postgres", "d1")


# --------------------------------------------------------------------------------------------
# Normalising and diffing
# --------------------------------------------------------------------------------------------

def _missing(v: Any) -> bool:
    if v is None or v is pd.NA or v is pd.NaT:
        return True
    if isinstance(v, (float, np.floating)) and math.isnan(v):
        return True
    if isinstance(v, np.datetime64) and np.isnat(v):
        return True
    return False


def normalise(v: Any) -> Any:
    """A plain, comparable Python value (see the module docstring)."""
    if isinstance(v, pd.DataFrame):
        return {"columns": [str(c) for c in v.columns],
                "rows": [[normalise(x) for x in row] for row in v.itertuples(index=False, name=None)]}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {f.name: normalise(getattr(v, f.name)) for f in dataclasses.fields(v)}
    if isinstance(v, dict):
        return {str(k): normalise(x) for k, x in v.items()}
    if isinstance(v, (set, frozenset)):
        return sorted(normalise(x) for x in v)
    if isinstance(v, (list, tuple, np.ndarray)):
        return [normalise(x) for x in v]
    if _missing(v):
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return int(f) if f.is_integer() and abs(f) < 2 ** 53 else f
    if isinstance(v, (datetime, pd.Timestamp, np.datetime64)):
        return db.to_db_value(v)
    if isinstance(v, date):
        return v.isoformat()
    return v


def _show(v: Any) -> str:
    text = repr(v)
    return text if len(text) <= 120 else text[:117] + "..."


def diff_values(a: Any, b: Any, path: str = "", out: Optional[list] = None, limit: int = MAX_DIFFS) -> list:
    """The first `limit` differences between two normalised/JSON values, as text lines."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    where = path or "(top)"
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a.keys()) != list(b.keys()):
            only_a = [k for k in a if k not in b]
            only_b = [k for k in b if k not in a]
            if only_a or only_b:
                out.append(f"{where}: keys only in {LABELS[0]} {only_a[:5]}, only in {LABELS[1]} {only_b[:5]}")
            else:
                out.append(f"{where}: key order differs")
        for k in a:
            if k in b:
                diff_values(a[k], b[k], f"{path}.{k}" if path else str(k), out, limit)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{where}: {len(a)} items in {LABELS[0]}, {len(b)} in {LABELS[1]}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff_values(x, y, f"{path}[{i}]", out, limit)
            if len(out) >= limit:
                break
        return out
    if type(a) is not type(b) or a != b:
        if isinstance(a, float) and isinstance(b, float):
            out.append(f"{where}: {LABELS[0]}={a!r} {LABELS[1]}={b!r} (diff {abs(a - b):.3g})")
        else:
            out.append(f"{where}: {LABELS[0]}={_show(a)} {LABELS[1]}={_show(b)}")
    return out


def diff_frames(a: pd.DataFrame, b: pd.DataFrame, limit: int = MAX_DIFFS) -> tuple[list, list]:
    """(differences, notes) between two DataFrames: columns, row count, then values row by row."""
    notes = []
    cols_a, cols_b = [str(c) for c in a.columns], [str(c) for c in b.columns]
    if cols_a != cols_b:
        return [f"columns differ: {LABELS[0]}={cols_a} {LABELS[1]}={cols_b}"], notes
    dtype_diffs = [f"{c}: {a[c].dtype} vs {b[c].dtype}" for c in cols_a if str(a[c].dtype) != str(b[c].dtype)]
    if dtype_diffs and len(a) and len(b):
        notes.append("dtypes differ (values compared after normalisation): " + "; ".join(dtype_diffs))
    diffs = []
    if len(a) != len(b):
        diffs.append(f"row count: {LABELS[0]}={len(a)} {LABELS[1]}={len(b)}")
    for i, (ra, rb) in enumerate(zip(a.itertuples(index=False, name=None), b.itertuples(index=False, name=None))):
        for col, x, y in zip(cols_a, ra, rb):
            nx_, ny_ = normalise(x), normalise(y)
            if type(nx_) is not type(ny_) or nx_ != ny_:
                diffs.append(f"row {i} column {col!r}: {LABELS[0]}={_show(nx_)} {LABELS[1]}={_show(ny_)}")
                if len(diffs) >= limit:
                    return diffs, notes
    return diffs, notes


def strip_timestamps(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {k: strip_timestamps(v) for k, v in payload.items() if k not in TIMESTAMP_KEYS}
    if isinstance(payload, list):
        return [strip_timestamps(v) for v in payload]
    return payload


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------

class Report:
    def __init__(self):
        self.failed = False
        self._title = None
        self._ok = True

    def section(self, title: str) -> None:
        self._title, self._ok = title, True
        print(f"\n=== {title} ===", flush=True)

    def result(self, name: str, ok: bool, details=(), notes=()) -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
        for line in details:
            print(f"        {line}")
        for line in notes:
            print(f"        NOTE: {line}")
        if not ok:
            self._ok = False
            self.failed = True

    def end_section(self) -> None:
        print(f"SECTION {self._title}: {'PASS' if self._ok else 'FAIL'}", flush=True)


@contextlib.contextmanager
def using(backend):
    """Make `backend` the process-wide database.db backend for the block."""
    previous = db._BACKEND
    db.set_backend(backend)
    try:
        yield backend
    finally:
        db.set_backend(previous)


def _run_on_both(fn: Callable, pg, d1):
    """fn(backend) on each backend; returns ((value, error), (value, error))."""
    out = []
    for backend in (pg, d1):
        try:
            with using(backend):
                out.append((fn(backend), None))
        except Exception as exc:  # noqa: BLE001 - reported as a FAIL; database errors are also logged
            out.append((None, f"{type(exc).__name__}: {exc}"))
    return out


def _compare(report: Report, name: str, a, b) -> None:
    (va, ea), (vb, eb) = a, b
    if ea or eb:
        report.result(name, False, [f"{LABELS[0]} raised {ea}" if ea else f"{LABELS[0]} ok",
                                    f"{LABELS[1]} raised {eb}" if eb else f"{LABELS[1]} ok"])
        return
    if isinstance(va, pd.DataFrame) and isinstance(vb, pd.DataFrame):
        diffs, notes = diff_frames(va, vb)
        report.result(f"{name}  [{len(va)} rows]", not diffs, diffs, notes)
        return
    na, nb = normalise(va), normalise(vb)
    diffs = diff_values(na, nb)
    size = f"  [{len(na)} items]" if isinstance(na, (list, dict)) else f"  [= {_show(na)}]"
    report.result(f"{name}{size}", not diffs, diffs)


# --------------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------------

def read_checks(season: int, week: int, today: date) -> list:
    """(name, fn(backend)) for every pipeline read compared in check (a)."""
    import main as pipeline_main
    import season_end
    from artifacts import playoffs, rankings, schedule
    from model import process_data

    prior = season - 1
    return [
        (f"process_data.get_games_by_year_week({season}, {week})",
         lambda b: process_data.get_games_by_year_week(season, week)),
        (f"process_data.get_games_by_year_week({season})", lambda b: process_data.get_games_by_year_week(season)),
        (f"process_data.get_games_by_year_week({prior})", lambda b: process_data.get_games_by_year_week(prior)),
        (f"process_data.get_fbs_teams_by_year({season})", lambda b: process_data.get_fbs_teams_by_year(season)),
        (f"process_data.get_fbs_teams_by_year({prior})", lambda b: process_data.get_fbs_teams_by_year(prior)),
        (f"season_end.read_season_state({season})", lambda b: season_end.read_season_state(season)),
        (f"rankings.get_ratings_with_conference({season}, {week})",
         lambda b: rankings.get_ratings_with_conference(b, season, week)),
        (f"rankings.previous_week_with_data({season}, {week})",
         lambda b: rankings.previous_week_with_data(b, season, week)),
        (f"schedule._fetch_schedule_grid_rows({season})", lambda b: schedule._fetch_schedule_grid_rows(b, season)),
        (f"schedule._fetch_teams_meta({season})", lambda b: schedule._fetch_teams_meta(b, season)),
        (f"schedule._fetch_non_fbs_logos({season})", lambda b: schedule._fetch_non_fbs_logos(b, season)),
        (f"schedule._fetch_team_ranks({season})", lambda b: schedule._fetch_team_ranks(b, season)),
        (f"playoffs._fetch_ratings_week({season})", lambda b: playoffs._fetch_ratings_week(b, season)),
        (f"main.teams_exist_for_year({season})", lambda b: pipeline_main.teams_exist_for_year(season)),
        (f"main.non_fbs_logo_coverage_is_complete({season})",
         lambda b: pipeline_main.non_fbs_logo_coverage_is_complete(season)),
        (f"main.regular_week_has_games({season}, {week})", lambda b: pipeline_main.regular_week_has_games(season, week)),
        (f"main.resolve_target_week({season}, {today})", lambda b: pipeline_main.resolve_target_week(season, today)),
    ]


def check_reads(report: Report, pg, d1, season: int, week: int, today: date) -> None:
    report.section("(a) pipeline reads, Postgres vs D1")
    for name, fn in read_checks(season, week, today):
        a, b = _run_on_both(fn, pg, d1)
        _compare(report, name, a, b)
    report.end_section()


def _default_rate(season: int, week: int):
    from model.model import get_ratings

    return get_ratings(season, week)


def _ranks(ratings: dict) -> dict:
    ordered = sorted(ratings.items(), key=lambda kv: (-kv[1], kv[0]))
    return {team: i + 1 for i, (team, _) in enumerate(ordered)}


def _ratings_diff(a: dict, b: dict, labels=LABELS) -> tuple[list, float, list]:
    """(problems, max abs diff, rank changes) between two {team: rating} maps."""
    problems = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a or only_b:
        problems.append(f"teams only in {labels[0]}: {only_a[:10]}, only in {labels[1]}: {only_b[:10]}")
    common = sorted(set(a) & set(b))
    max_diff = max((abs(float(a[t]) - float(b[t])) for t in common), default=0.0)
    ra, rb = _ranks({t: a[t] for t in common}), _ranks({t: b[t] for t in common})
    changes = [f"{t}: {labels[0]} #{ra[t]} vs {labels[1]} #{rb[t]}"
               for t in sorted(common, key=lambda t: rb[t]) if ra[t] != rb[t]]
    return problems, max_diff, changes


def _rerate(backend, season: int, week: int, rate: Callable[[int, int], Any]):
    """(ratings, records, error) from rate(season, week) with `backend` as the process-wide backend."""
    try:
        with using(backend):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):  # the solver's own diagnostics
                ratings, records = rate(season, week)
        return dict(ratings), {k: list(v) for k, v in records.items()}, None
    except Exception as exc:  # noqa: BLE001 - reported as a FAIL
        return None, None, f"{type(exc).__name__}: {exc}"


def check_rerate(report: Report, pg, d1, season: int, week: int,
                 rate: Callable[[int, int], Any] = _default_rate) -> None:
    """Check (b). With d1=None (--postgres-only) only the Postgres re-rate vs stored ratings runs.

    A D1 re-rate failure is a FAIL, but the Postgres-vs-stored comparison still runs."""
    report.section(f"(b) re-rate {season} week {week} in memory"
                   + (" (Postgres only)" if d1 is None else ""))
    ra, rec_a, ea = _rerate(pg, season, week, rate)
    if d1 is not None:
        rb, rec_b, eb = _rerate(d1, season, week, rate)
        if ea or eb:
            report.result("Postgres re-rate == D1 re-rate", False,
                          [f"{LABELS[0]}: {ea or 'ok'}", f"{LABELS[1]}: {eb or 'ok'}"])
        else:
            problems, max_diff, changes = _ratings_diff(ra, rb)
            exact = not problems and all(ra[t] == rb[t] for t in ra) and rec_a == rec_b
            details = problems + [f"max abs diff {max_diff!r}"] + changes[:MAX_DIFFS]
            if rec_a != rec_b:
                details.append("records differ: " + "; ".join(diff_values(normalise(rec_a), normalise(rec_b))[:5]))
            report.result(f"Postgres re-rate == D1 re-rate ({len(ra)} teams incl. fcs)", exact, details)
    if ea:
        report.result("Postgres re-rate == Postgres stored ratings", False, [f"{LABELS[0]} re-rate: {ea}"])
        report.end_section()
        return
    _check_rerate_vs_stored(report, pg, season, week, ra, rec_a)
    report.end_section()


def _check_rerate_vs_stored(report: Report, pg, season: int, week: int, ra: dict, rec_a: dict) -> None:
    """R2: the Postgres re-rate against what Postgres has stored (and published) for the week."""
    stored = pg.read_df(
        "SELECT team, rating, wins, losses, ties FROM ratings WHERE season = :season AND week = :week ORDER BY team",
        {"season": int(season), "week": int(week)})
    if stored.empty:
        report.result("Postgres re-rate == Postgres stored ratings", False,
                      [f"Postgres has no stored ratings for {season} week {week}"])
        return
    stored_map = {t: float(r) for t, r in zip(stored["team"], stored["rating"])}
    rerated = {t: float(r) for t, r in ra.items() if t != "fcs"}
    labels = ("re-rate", "stored")
    problems, max_diff, changes = _ratings_diff(rerated, stored_map, labels)
    stored_records = {t: [int(w), int(lo), int(ti) if not _missing(ti) else 0]
                      for t, w, lo, ti in zip(stored["team"], stored["wins"], stored["losses"], stored["ties"])}
    record_diffs = [f"{t}: re-rate {rec_a[t]} stored {stored_records[t]}"
                    for t in sorted(stored_records) if t in rec_a and list(rec_a[t]) != stored_records[t]]
    exact = not problems and not record_diffs and all(rerated[t] == stored_map[t] for t in stored_map)
    published_same = (not problems and not record_diffs and not changes
                      and all(round(rerated[t], 2) == round(stored_map[t], 2) for t in stored_map))
    details = problems + [f"max abs diff {max_diff!r}"] + changes[:MAX_DIFFS] + record_diffs[:MAX_DIFFS]
    if changes:
        details.insert(len(problems) + 1, f"{len(changes)} rank change(s)")
    notes = [] if exact else (["not bit-identical, but every rank and 2-place rating is unchanged"]
                              if published_same else [])
    report.result(f"Postgres re-rate == Postgres stored ratings ({len(stored_map)} teams)",
                  exact or published_same, details, notes)


def build_payloads(backend, season: int, week: int) -> dict:
    from artifacts.playoffs import load_playoffs_payload
    from artifacts.rankings import load_rankings_payload
    from artifacts.schedule import load_schedule_payload

    return {
        "rankings": lambda: load_rankings_payload(season, week, backend),
        "season grid (schedule)": lambda: load_schedule_payload(season, backend),
        "playoffs": lambda: load_playoffs_payload(season, backend),
    }


def check_payloads(report: Report, pg, d1, season: int, week: int) -> None:
    report.section(f"(c) published payloads for {season} (rankings week {week}), timestamps ignored")
    names = list(build_payloads(pg, season, week))
    for name in names:
        texts, values, errors = [], [], []
        for backend in (pg, d1):
            try:
                with using(backend):
                    payload = build_payloads(backend, season, week)[name]()
                stripped = strip_timestamps(payload)
                text = json.dumps(stripped)
                texts.append(text)
                values.append(json.loads(text))
                errors.append(None)
            except Exception as exc:  # noqa: BLE001
                texts.append(None)
                values.append(None)
                errors.append(f"{type(exc).__name__}: {exc}")
        if any(errors):
            report.result(name, False, [f"{lbl}: {err or 'ok'}" for lbl, err in zip(LABELS, errors)])
            continue
        same = texts[0] == texts[1]
        diffs = [] if same else (diff_values(values[0], values[1]) or ["JSON text differs (number formatting)"])
        report.result(f"{name}  [{len(texts[0])} bytes of JSON]", same, diffs)
    report.end_section()


STORED_RATINGS_SQL = (
    "SELECT team, rating, wins, losses, ties, season, week FROM ratings "
    "WHERE season = :season AND week = :week ORDER BY team"
)


def check_stored_ratings(report: Report, pg, d1, season: int, week: int) -> None:
    report.section(f"(d) stored ratings rows {season} week {week}, Postgres vs D1")
    frames = []
    for label, backend in zip(LABELS, (pg, d1)):
        try:
            frames.append(db.sort_rows(backend.read_df(STORED_RATINGS_SQL, {"season": season, "week": week}), ["team"]))
        except Exception as exc:  # noqa: BLE001
            frames.append(f"{type(exc).__name__}: {exc}")
    if any(isinstance(f, str) for f in frames):
        report.result("ratings rows", False, [f"{lbl}: {f if isinstance(f, str) else 'ok'}"
                                              for lbl, f in zip(LABELS, frames)])
    elif frames[0].empty or frames[1].empty:
        report.result("ratings rows", False, [f"{lbl} has {len(f)} rows" for lbl, f in zip(LABELS, frames)])
    else:
        diffs, notes = diff_frames(frames[0], frames[1])
        a = dict(zip(frames[0]["team"], frames[0]["rating"].astype(float)))
        b = dict(zip(frames[1]["team"], frames[1]["rating"].astype(float)))
        _, max_diff, changes = _ratings_diff(a, b)
        report.result(f"ratings rows  [{len(frames[0])} rows]", not diffs,
                      diffs + ([f"max abs diff {max_diff!r}"] if diffs else []) + changes[:MAX_DIFFS], notes)
    report.end_section()


# --------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------

def resolve_season_week(pg, season: Optional[int], week: Optional[int], today: date) -> tuple[int, Optional[int]]:
    import season_end

    season = int(season) if season is not None else season_end.default_season(today)
    if week is None:
        df = pg.read_df("SELECT MAX(week) AS week FROM ratings WHERE season = :season", {"season": season})
        value = df["week"].iloc[0] if len(df) else None
        week = None if _missing(value) else int(value)
    return season, week


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare what the pipeline reads and publishes from Postgres and D1.")
    p.add_argument("--season", type=int, default=None)
    p.add_argument("--week", type=int, default=None)
    p.add_argument("--stored-ratings-only", action="store_true",
                   help="Only compare D1's stored ratings rows with Postgres's (after the shadow run).")
    p.add_argument("--postgres-only", action="store_true",
                   help="Only re-rate from Postgres in memory and compare with Postgres's stored ratings "
                        "(no D1 connection or D1 settings needed).")
    p.add_argument("--resolve", action="store_true",
                   help="Print the season and week the comparison would use (season=N, week=N) and exit.")
    return p


def _main(argv=None, *, postgres=None, d1=None, today: Optional[date] = None,
          rate: Callable[[int, int], Any] = _default_rate) -> int:
    args = build_parser().parse_args(argv)
    today = today or date.today()
    pg = postgres if postgres is not None else db.PostgresBackend()
    season, week = resolve_season_week(pg, args.season, args.week, today)
    if args.resolve:
        print(f"season={season}")
        print(f"week={week if week is not None else ''}")
        return 0 if week is not None else 2
    if week is None:
        print(f"Postgres has no ratings for {season}; pass --week.")
        print(RESULT_FAIL)
        return 1
    if args.postgres_only and args.stored_ratings_only:
        print("--postgres-only and --stored-ratings-only cannot be combined.")
        print(RESULT_FAIL)
        return 1
    if args.postgres_only:
        d1 = None  # never built: no D1 settings are read and nothing reaches Cloudflare
        print(f"Re-rating {season} week {week} from Postgres and comparing with Postgres's stored ratings. "
              "Nothing is written or uploaded.")
    else:
        d1 = d1 if d1 is not None else db.D1Backend()
        print(f"Comparing Postgres and D1 for season {season} week {week}"
              f"{' (stored ratings only)' if args.stored_ratings_only else ''}. Nothing is written or uploaded.")
    backends = [b for b in (pg, d1) if b is not None]
    report = Report()
    start = {id(b): dict(b.usage()) for b in backends}
    try:
        if args.postgres_only:
            check_rerate(report, pg, None, season, week, rate)
        elif not args.stored_ratings_only:
            check_reads(report, pg, d1, season, week, today)
            check_rerate(report, pg, d1, season, week, rate)
            check_payloads(report, pg, d1, season, week)
        if not args.postgres_only:
            check_stored_ratings(report, pg, d1, season, week)
    except DatabaseError as exc:
        db.record_failure(exc)
        raise
    finally:
        for backend in backends:  # this run's share of each backend's counters
            u, s0 = backend.usage(), start[id(backend)]
            n = {k: int(u.get(k, 0) or 0) - int(s0.get(k, 0) or 0) for k in ("requests", "rows_read", "rows_written")}
            print(f"{u.get('backend')} usage: requests={n['requests']} rows_read={n['rows_read']} "
                  f"rows_written={n['rows_written']}")
    print()
    print(RESULT_FAIL if report.failed else RESULT_PASS)
    return 1 if report.failed else 0


def main(argv=None, **kwargs) -> int:
    return run_with_db_failure_check(lambda: _main(argv, **kwargs))


if __name__ == "__main__":
    sys.exit(main())
