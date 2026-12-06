"""
Write hand-entered rows into `games` (or take them back out), for games CFBD has not listed yet.

WHY
---
The 2026 College Football Playoff bracket was announced on Dec 6, 2026, but CFBD lists no
postseason games for some time after Selection Day. Until it does, the Playoffs artifact stays on
its projection (artifacts/playoffs.py switches to the real bracket only once stored CFP rows name
all 12 seeds) and the Season Grid shows no playoff cell. This script loads a JSON file of `games`
rows -- database/manual_games/2026_cfp.json -- so both show the real bracket now.

FILE FORMAT
-----------
{"_note": "...", "games": [{<games row>}, ...]}. Each row carries every column of
database/get_games.GAME_COLUMNS and nothing else, except keys starting with "_" (comments such
as "_note"), which are stripped and never written. start_date is naive UTC "YYYY-MM-DD HH:MM:SS".
A null home_conference/away_conference is filled from `teams.conference` of that season, as CFBD
would have sent it. "TBD" is CFBD's placeholder for an opponent not decided yet; it is the only
team name allowed that is not in `teams`, and only after the first round.

Ids must be 990000000 or more: CFBD ids are around 4e8, so a manual row can never overwrite a
CFBD game, and --remove can never delete one.

BLAST RADIUS
------------
Default: read-only SELECTs (teams, and which of the file's ids exist). Prints every row.
`--apply`: upserts the file's rows into `games` by id, then reads them back. Nothing else.
`--remove`: a dry run of the removal -- prints which of the file's ids are stored.
`--remove --apply`: deletes exactly the file's ids from `games` (for when CFBD lists the real
games, which carry their own ids), then checks none is left.
No artifact is republished: run the playoffs and schedule publishers afterwards.

Usage:
    python scripts/manual_games.py --file database/manual_games/2026_cfp.json            # dry run
    python scripts/manual_games.py --file database/manual_games/2026_cfp.json --apply    # write
    python scripts/manual_games.py --file database/manual_games/2026_cfp.json --remove --apply
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Running this file directly only puts scripts/ on sys.path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from database import db  # noqa: E402
from database.db_failures import run_with_db_failure_check  # noqa: E402
from database.game_derivations import compute_alpha, compute_margin, compute_winner  # noqa: E402
from database.get_games import GAME_COLUMNS  # noqa: E402

MIN_MANUAL_ID = 990_000_000
MAX_MANUAL_ID = 999_999_999
# Opponent placeholders allowed although they are not in `teams` (CFBD's own spelling).
PLACEHOLDER_TEAMS = frozenset({"TBD"})
FIRST_ROUND_NAME = "First Round"
_START_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
# Ids per `IN (...)` statement: D1 binds at most 100 parameters per statement.
IDS_PER_QUERY = 100

APPLIED_MARKER = "MANUAL_GAMES_APPLIED"
REMOVED_MARKER = "MANUAL_GAMES_REMOVED"


class ManualGamesError(ValueError):
    """The file is not a valid set of manual `games` rows."""


def load_rows(path) -> List[Dict[str, Any]]:
    """The file's rows with "_" comment keys stripped, structurally validated. Raises
    ManualGamesError listing every problem found. Touches no database."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ManualGamesError(f"cannot read {path}: {e}") from e
    raw = doc.get("games") if isinstance(doc, dict) else None
    if not isinstance(raw, list) or not raw:
        raise ManualGamesError(f"{path}: expected an object with a non-empty \"games\" list")

    problems: List[str] = []
    rows: List[Dict[str, Any]] = []
    seen_ids = set()
    for index, item in enumerate(raw):
        where = f"games[{index}]"
        if not isinstance(item, dict):
            problems.append(f"{where}: not an object")
            continue
        row = {k: v for k, v in item.items() if not str(k).startswith("_")}
        where = f"games[{index}] (id={row.get('id')})"
        unknown = sorted(set(row) - set(GAME_COLUMNS))
        missing = [c for c in GAME_COLUMNS if c not in row]
        if unknown:
            problems.append(f"{where}: unknown column(s) {unknown}")
        if missing:
            problems.append(f"{where}: missing column(s) {missing}")
        if unknown or missing:
            continue

        gid = row["id"]
        if not isinstance(gid, int) or isinstance(gid, bool) or not MIN_MANUAL_ID <= gid <= MAX_MANUAL_ID:
            problems.append(f"{where}: id must be an integer in [{MIN_MANUAL_ID}, {MAX_MANUAL_ID}]")
        elif gid in seen_ids:
            problems.append(f"{where}: duplicate id")
        seen_ids.add(gid)
        if not isinstance(row["season"], int) or isinstance(row["season"], bool):
            problems.append(f"{where}: season must be an integer")
        if not isinstance(row["start_date"], str) or not _START_DATE_RE.match(row["start_date"]):
            problems.append(f"{where}: start_date must be naive UTC 'YYYY-MM-DD HH:MM:SS'")
        for side in ("home_team", "away_team"):
            if not isinstance(row[side], str) or not row[side].strip():
                problems.append(f"{where}: {side} must be a team name")
        if row["home_team"] in PLACEHOLDER_TEAMS:
            problems.append(f"{where}: the home team cannot be a placeholder")
        if row["away_team"] in PLACEHOLDER_TEAMS and row["playoff_round_name"] == FIRST_ROUND_NAME:
            # artifacts/playoffs.py never treats a first-round side as unknown.
            problems.append(f"{where}: a first-round game cannot have a placeholder opponent")
        for flag in ("neutral_site", "conference_game"):
            if not isinstance(row[flag], bool):
                problems.append(f"{where}: {flag} must be true or false")

        # winner / margin / alpha must be what ingest would derive (database/game_derivations).
        hs, as_ = row["home_score"], row["away_score"]
        if hs is None or as_ is None:
            if hs is not None or as_ is not None or row["winner"] is not None or row["margin"] is not None:
                problems.append(f"{where}: an unplayed game has both scores, winner and margin null")
            expected_winner = None
        else:
            expected_winner = compute_winner(row["home_team"], row["away_team"], hs, as_)
            if row["winner"] != expected_winner or row["margin"] != compute_margin(hs, as_):
                problems.append(f"{where}: winner/margin do not match the scores")
        if isinstance(row["neutral_site"], bool):
            expected_alpha = compute_alpha(row["home_team"], expected_winner, row["neutral_site"])
            if row["alpha"] != expected_alpha:
                problems.append(f"{where}: alpha must be {expected_alpha} (as ingest derives it)")
        rows.append(row)
    if problems:
        raise ManualGamesError("; ".join(problems))
    return rows


def _season_teams(season: int, backend=None) -> Dict[str, Optional[str]]:
    """{school: conference} from `teams` for `season`."""
    backend = backend if backend is not None else db.get_backend()
    df = backend.read_df(
        "SELECT school, conference FROM teams WHERE season = :season ORDER BY school;", {"season": int(season)}
    )
    return {
        school: (None if pd.isnull(conf) else conf)
        for school, conf in zip(df["school"].tolist(), df["conference"].tolist())
    }


def check_teams_and_fill_conferences(rows: List[Dict[str, Any]], backend=None) -> List[Dict[str, Any]]:
    """Every team (placeholders aside) must be in `teams` for the row's season. Returns copies of
    the rows with a null home_conference/away_conference filled from `teams`. Raises
    ManualGamesError naming every unknown team."""
    teams_by_season = {season: _season_teams(season, backend) for season in sorted({r["season"] for r in rows})}
    problems = []
    filled = []
    for row in rows:
        teams = teams_by_season[row["season"]]
        row = dict(row)
        for side, conf_key in (("home_team", "home_conference"), ("away_team", "away_conference")):
            name = row[side]
            if name in PLACEHOLDER_TEAMS:
                continue
            if name not in teams:
                problems.append(f"id={row['id']}: {side} {name!r} is not in teams for season {row['season']}")
                continue
            if row[conf_key] is None:
                row[conf_key] = teams[name]
        filled.append(row)
    if problems:
        raise ManualGamesError("; ".join(problems))
    return filled


def existing_ids(game_ids, backend=None) -> set:
    """The subset of `game_ids` stored in `games` (chunked `id IN (?, ...)`, runs on every backend)."""
    ids = list(dict.fromkeys(int(i) for i in game_ids))
    backend = backend if backend is not None else db.get_backend()
    found = set()
    for start in range(0, len(ids), IDS_PER_QUERY):
        chunk = ids[start:start + IDS_PER_QUERY]
        df = backend.read_df(
            f"SELECT id FROM games WHERE id IN ({', '.join('?' for _ in chunk)}) ORDER BY id", chunk
        )
        found.update(int(i) for i in df["id"].tolist())
    return found


def rows_frame(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """The rows as a games-shaped frame. dtype=object keeps ints as ints next to nulls (a numeric
    column with a null would otherwise turn 12 into 12.0)."""
    return pd.DataFrame([[r[c] for c in GAME_COLUMNS] for r in rows], columns=list(GAME_COLUMNS), dtype=object)


def delete_ids(game_ids, backend=None) -> None:
    backend = backend if backend is not None else db.get_backend()
    ids = [int(i) for i in game_ids]
    for start in range(0, len(ids), IDS_PER_QUERY):
        chunk = ids[start:start + IDS_PER_QUERY]
        backend.execute(f"DELETE FROM games WHERE id IN ({', '.join('?' for _ in chunk)})", chunk)


def _describe(row: Dict[str, Any], stored: bool) -> str:
    def side(team, seed):
        return f"({seed}) {team}" if seed is not None else team
    return (
        f"  [{'EXISTING' if stored else 'NEW     '}] id={row['id']} {row['season']} {row['season_type']} "
        f"wk{row['week']} {row['start_date']} UTC  {row['playoff_round_name'] or '-'}: "
        f"{side(row['away_team'], row['playoff_away_seed'])} @ {side(row['home_team'], row['playoff_home_seed'])}"
        f"  neutral={row['neutral_site']} alpha={row['alpha']} conf={row['away_conference']}/{row['home_conference']}"
        f" bowl={row['playoff_bowl_name']!r} notes={row['notes']!r}"
    )


def main() -> int:
    """Run it; a database error anywhere ends it with DB_FAILURE and a non-zero exit."""
    return run_with_db_failure_check(_main)


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", required=True, help="JSON file of manual games rows")
    parser.add_argument("--apply", action="store_true", help="Actually write (or, with --remove, delete).")
    parser.add_argument("--remove", action="store_true", help="Delete the file's ids instead of upserting them.")
    args = parser.parse_args(argv)

    try:
        rows = load_rows(args.file)
    except ManualGamesError as e:
        print(f"ERROR: {e}")
        return 1
    ids = [r["id"] for r in rows]
    stored = existing_ids(ids)

    if args.remove:
        print(f"{args.file}: {len(ids)} id(s), {len(stored)} stored in `games`:")
        for row in rows:
            print(_describe(row, row["id"] in stored))
        if not args.apply:
            print(f"\nDRY RUN: nothing deleted. Pass --remove --apply to delete the {len(stored)} stored id(s).")
            return 0
        delete_ids(ids)
        left = sorted(existing_ids(ids))
        if left:
            print(f"ERROR: {len(left)} id(s) still in `games` after the delete: {left}")
            return 1
        print(f"Verified: none of the file's {len(ids)} id(s) is in `games`.")
        print(f"{REMOVED_MARKER} file={args.file} deleted={len(stored)}")
        return 0

    try:
        rows = check_teams_and_fill_conferences(rows)
    except ManualGamesError as e:
        print(f"ERROR: {e}")
        return 1
    print(f"{args.file}: {len(rows)} row(s):")
    for row in rows:
        print(_describe(row, row["id"] in stored))
    new_count = sum(1 for i in ids if i not in stored)
    print(f"\n{new_count} new, {len(ids) - new_count} already present.")
    if not args.apply:
        print("\nDRY RUN: nothing written. Pass --apply to upsert these rows.")
        return 0

    db.upsert("games", rows_frame(rows), ["id"])
    missing = sorted(set(ids) - existing_ids(ids))
    if missing:
        print(f"ERROR: {len(missing)} row(s) are NOT in `games` after the upsert: {missing}")
        return 1
    print(f"Verified: all {len(ids)} row(s) present in `games` after upsert.")
    print(f"{APPLIED_MARKER} file={args.file} rows={len(ids)} new={new_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
