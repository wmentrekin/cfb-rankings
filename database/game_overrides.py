"""Apply checked-in, operator-declared game-result overrides.

CFBD's result for a game is not always the one the rankings should use -- a disputed officiating
decision, for example. Overrides live in database/game_result_overrides.json rather than in the
database, so they are reviewable in the PR and re-assert themselves on every pipeline run: a
re-ingest of the CFBD result can never win, whereas a manual database edit would simply be
overwritten. main.py applies them immediately after ingest and before the model runs.

WRITING AN OVERRIDE
-------------------
Append an entry to the `overrides` array in database/game_result_overrides.json:

    {
      "game_id": 401858428,
      "season": 2026,
      "week": 1,
      "season_type": "regular",
      "home_team": "Michigan",
      "away_team": "Western Michigan",
      "home_score": 7,
      "away_score": 12,
      "reason": "Why this correction was made.",
      "declared_on": "2026-09-09"
    }

`game_id` is the CFBD game id (find it via `games.id`); `home_score` and `away_score` are the
CORRECTED final score. An entry must match the game it names on season, week, season_type,
home_team AND away_team -- a mismatch is skipped and logged rather than silently corrupting a
different game, surfaced as OVERRIDE_FAILURE in the run log and failed in CI by
.github/workflows/weekly-update.yml.

`neutral_site` is deliberately NOT part of an entry: it is read from the stored `games` row,
since it is not something the operator is declaring. `winner`, `margin` and `alpha` are
re-derived from the declared scores by database/game_derivations.py -- the same helpers ingest
itself uses -- so the two can never drift apart.

This module never raises for a per-entry problem, nor for a whole-file
problem (a missing or malformed override file). Every failure mode is
reported back in the returned `failures` list instead, so a bad override
entry -- or a bad override file -- cannot take down the pipeline run that
calls it. (main.py wraps the call in its own try/except as a second line of
defense per K5, but this module's own contract is: never raise.)

All database access goes through the database seam (database/db.py) with bound
parameters: one SELECT and one UPDATE per entry, so the same SQL runs on Postgres, D1
and the in-process SQLite backend the tests use.
"""
import json
from pathlib import Path
from typing import Optional

from database import db
from database.game_derivations import compute_alpha, compute_margin, compute_winner

DEFAULT_OVERRIDES_PATH = Path(__file__).resolve().parent / "game_result_overrides.json"

# The five identity fields verified against the stored row before any write
# (K2/K7 -- season_type is included because a regular/postseason collision on
# one numeric CFBD id is exactly the case this check exists to prevent).
IDENTITY_FIELDS = ("season", "week", "season_type", "home_team", "away_team")

_REQUIRED_ENTRY_FIELDS = {
    "game_id", "season", "week", "season_type", "home_team", "away_team",
    "home_score", "away_score", "reason", "declared_on",
}

# Fields required to be a genuine int (not a float, and not a bool -- `isinstance(True, int)`
# is True in Python, so a JSON `true`/`false` would otherwise silently pass an int check).
_INT_FIELDS = ("game_id", "season", "week", "home_score", "away_score")
_STR_FIELDS = ("season_type", "home_team", "away_team", "reason", "declared_on")


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)

SELECT_GAME = (
    "SELECT season, week, season_type, home_team, away_team, neutral_site "
    "FROM games WHERE id = :game_id"
)

UPDATE_GAME = (
    "UPDATE games "
    "SET home_score = :home_score, away_score = :away_score, "
    "winner = :winner, margin = :margin, alpha = :alpha "
    "WHERE id = :game_id"
)


def _plain(value):
    """numpy/pandas scalar -> plain Python, so comparisons and failure messages read as before."""
    if value is None:
        return None
    try:
        import pandas as pd  # type: ignore
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value.item() if hasattr(value, "item") else value


def load_overrides(path: Optional[str] = None) -> list:
    """Load and validate database/game_result_overrides.json (or `path`).

    Raises (FileNotFoundError, json.JSONDecodeError, ValueError) on a missing,
    unreadable, or malformed file/schema -- including a wrong field type (a
    float or bool where an int is declared) and a duplicate game_id, both of
    which would otherwise apply silently with a last-write-wins result.
    apply_game_result_overrides is responsible for turning any of this into a
    reported failure rather than letting it crash the caller.
    """
    target = Path(path) if path is not None else DEFAULT_OVERRIDES_PATH
    with open(target, "r") as f:
        data = json.load(f)

    if not isinstance(data, dict) or "overrides" not in data:
        raise ValueError(f"{target}: missing top-level 'overrides' key")

    overrides = data["overrides"]
    if not isinstance(overrides, list):
        raise ValueError(f"{target}: 'overrides' must be a list")

    for i, entry in enumerate(overrides):
        if not isinstance(entry, dict):
            raise ValueError(f"{target}: overrides[{i}] is not an object")
        missing = _REQUIRED_ENTRY_FIELDS - set(entry)
        if missing:
            raise ValueError(f"{target}: overrides[{i}] missing field(s): {sorted(missing)}")

        bad_int_fields = [f for f in _INT_FIELDS if not _is_strict_int(entry[f])]
        if bad_int_fields:
            raise ValueError(
                f"{target}: overrides[{i}] field(s) must be int, not "
                f"{[type(entry[f]).__name__ for f in bad_int_fields]}: {bad_int_fields}"
            )

        bad_str_fields = [f for f in _STR_FIELDS if not isinstance(entry[f], str)]
        if bad_str_fields:
            raise ValueError(
                f"{target}: overrides[{i}] field(s) must be str, not "
                f"{[type(entry[f]).__name__ for f in bad_str_fields]}: {bad_str_fields}"
            )

    game_ids = [entry["game_id"] for entry in overrides]
    duplicates = sorted({g for g in game_ids if game_ids.count(g) > 1})
    if duplicates:
        raise ValueError(f"{target}: duplicate game_id(s) declared more than once: {duplicates}")

    return overrides


def overrides_for_season(overrides: list, season: int) -> list:
    """Overrides declared for exactly this season.

    A non-matching season is a silent no-op (AC6), not a failure -- callers
    filter with this *before* the identity check, so it never reaches
    `failures`.
    """
    return [entry for entry in overrides if entry["season"] == season]


def apply_game_result_overrides(year: int, backend: Optional["db.Backend"] = None) -> dict:
    """Apply every override declared for `year` against the stored `games` rows.

    Re-derives winner/margin/alpha from the override's declared scores (not
    from whatever the row currently holds) via database/game_derivations.py,
    so a second run is idempotent. `neutral_site` is read from the stored row,
    never from the override entry (K7).

    Never raises. Returns:
        {"applied": [game_id, ...], "skipped_other_season": n,
         "skipped_other_season_entries": [{"game_id": ..., "season": ...}, ...],
         "failures": [{"game_id": ..., "reason": ...}, ...]}

    `skipped_other_season_entries` carries the identity of each skipped entry
    (not just the count) -- a wrong-season entry can never turn the CI job red
    (AC6: it is filtered out before the identity check, by design), so this is
    the only signal that distinguishes a fat-fingered season from the correct
    steady state once the year rolls over. Additive alongside
    `skipped_other_season`, which existing callers keep reading unchanged.

    `backend` defaults to the process-wide database backend (database.db.get_backend()); tests
    pass a db.LocalSQLiteBackend. Each entry is one SELECT then one UPDATE; the UPDATE sets
    absolute values derived from the entry, so it is safe to repeat (idempotent=True).
    """
    try:
        all_overrides = load_overrides()
    except Exception as exc:
        return {
            "applied": [],
            "skipped_other_season": 0,
            "skipped_other_season_entries": [],
            "failures": [{"game_id": None, "reason": f"could not load override file: {exc}"}],
        }

    season_overrides = overrides_for_season(all_overrides, year)
    skipped_entries = [entry for entry in all_overrides if entry["season"] != year]
    skipped_other_season_entries = [
        {"game_id": entry.get("game_id"), "season": entry.get("season")} for entry in skipped_entries
    ]

    applied: list = []
    failures: list = []

    try:
        if backend is None:
            backend = db.get_backend()

        for entry in season_overrides:
            game_id = entry.get("game_id")
            try:
                found = backend.read_df(SELECT_GAME, {"game_id": game_id})
                if found.empty:
                    raise LookupError(f"no games row found for id={game_id}")
                row = {k: _plain(v) for k, v in found.iloc[0].to_dict().items()}

                mismatches = [f for f in IDENTITY_FIELDS if row[f] != entry[f]]
                if mismatches:
                    detail = "; ".join(
                        f"{f}: stored={row[f]!r} override={entry[f]!r}" for f in mismatches
                    )
                    raise ValueError(f"identity mismatch on {mismatches}: {detail}")

                home_score = entry["home_score"]
                away_score = entry["away_score"]
                neutral_site = row["neutral_site"]  # K7: from the stored row, never the entry
                winner = compute_winner(entry["home_team"], entry["away_team"], home_score, away_score)
                margin = compute_margin(home_score, away_score)
                alpha = float(compute_alpha(entry["home_team"], winner, neutral_site))

                backend.execute(UPDATE_GAME, {
                    "game_id": game_id,
                    "home_score": home_score,
                    "away_score": away_score,
                    "winner": winner,
                    "margin": margin,
                    "alpha": alpha,
                }, idempotent=True)
                applied.append(game_id)
            except Exception as exc:
                failures.append({"game_id": game_id, "reason": str(exc)})
    except Exception as exc:
        # Anything that escapes the per-entry try above is a whole-run problem -- most
        # realistically building the database backend itself failing (e.g. a required
        # environment variable missing). BEHAVIOR CHANGE (cycle-1 review item 3): this used to
        # sit outside the try entirely, so it raised straight out of this function -- violating
        # the "never raises" contract documented above, even though main.py's own try/except
        # happened to catch it anyway. Folded into `failures` here instead, so a transient
        # database outage reds the weekly job via OVERRIDE_FAILURE rather than logging main.py's
        # generic warning and returning green. An unreachable database silently leaving every
        # override unapplied is exactly the kind of failure this feature exists to surface.
        failures.append({"game_id": None, "reason": f"could not apply overrides: {exc}"})

    return {
        "applied": applied,
        "skipped_other_season": len(skipped_entries),
        "skipped_other_season_entries": skipped_other_season_entries,
        "failures": failures,
    }
