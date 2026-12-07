import pandas as pd # type: ignore
from dotenv import load_dotenv # type: ignore
import os

from database import db
from database.cfbd_http import cfbd_get
from database.game_derivations import compute_margin, compute_winner, compute_alpha

load_dotenv()
API_KEY = os.getenv("API_KEY")
BASE_URL = "https://api.collegefootballdata.com"

# Every column get_games_by_year_week returns and _upsert_games writes to `games`.
GAME_COLUMNS = (
    "id", "season", "week", "season_type", "start_date", "home_team", "home_score",
    "away_team", "away_score", "neutral_site", "conference_game", "venue", "venueid",
    "home_conference", "away_conference", "margin", "winner", "alpha", "notes",
    "playoff_round_name", "playoff_round_order", "playoff_bracket_slot", "playoff_bowl_name",
    "playoff_home_seed", "playoff_away_seed",
)


def _extract_playoff_fields(game: dict) -> None:
    """Defensive extraction of the nested `playoff` object CFBD's /games response carries
    (present only on CFP-affiliated games -- most games, including all regular-season and
    non-CFP postseason games, have no `playoff` object at all). Mutates `game` in place, adding
    the camelCase keys the DataFrame column-selection step below expects. Never raises on a
    missing object or a missing/renamed field within it -- default to None so the vast majority
    of rows simply carry nulls here.

    GamePlayoff has exactly eight fields (confirmed against the OpenAPI-generated CFBD client):
    competition, format, round, round_name, bracket_slot, home_seed, away_seed, bowl_name.
    round_order is NOT one of them -- it lives on PlayoffMatchup, which belongs to a different
    endpoint (/playoffs/cfp), never called here. Reading playoff.get("round_order") was
    therefore reading a key that cannot exist on this object, silently returning None every time
    (why playoff_round_order has been NULL for every season, not just 2025 -- see the games
    notes at the top of database/schema/d1.sql). `round` is the field that does exist and was presumably intended; the DB
    column name is unchanged (playoff_round_order), only this extraction's source key changes.

    Pulled out to a standalone function (rather than an inline loop in get_games_by_year_week)
    specifically so it can be unit-tested against a synthetic games_data list, with no network or
    DB call -- see tests/test_get_games_playoff_extraction.py. The `round_order` regression this
    exists to guard against (a `.get()` on a key that cannot exist, silently returning None) went
    unnoticed for a year precisely because nothing exercised this loop in isolation before.
    """
    playoff = game.get("playoff") or {}
    if not isinstance(playoff, dict):
        playoff = {}
    game["playoffRoundName"] = playoff.get("round_name") or playoff.get("roundName")
    game["playoffRoundOrder"] = playoff.get("round")
    game["playoffBracketSlot"] = playoff.get("bracket_slot") or playoff.get("bracketSlot")
    game["playoffBowlName"] = playoff.get("bowl_name") or playoff.get("bowlName")
    game["playoffHomeSeed"] = playoff.get("home_seed") or playoff.get("homeSeed")
    game["playoffAwaySeed"] = playoff.get("away_seed") or playoff.get("awaySeed")


def get_games_by_year_week(year, week=None, season_type='regular'):
    """
    Fetches game data from the College Football Data API for a given year and optional week.
    Args:
        year (int): Year of the season
        week (int, optional): Week number. Defaults to None.
        season_type (str, optional): Type of season ('regular', 'postseason', etc.). Defaults to 'regular'.
    Returns:
        pd.DataFrame: DataFrame containing game data
    """
    api_key = API_KEY
    url = f"{BASE_URL}/games"
    headers = {"Authorization": f"Bearer {api_key}"}
    params = {
        "year": year,
        "seasonType": season_type,
    }
    if week:
        params["week"] = week
    response = cfbd_get(url, headers=headers, params=params)

    games_data = response.json()

    # CFBD legitimately returns an empty list for a season/season_type with no
    # games yet (e.g. a future season's postseason before conference championship
    # week has happened) -- pd.DataFrame([]) has zero columns, so the column
    # selection below would raise KeyError on every such call. Short-circuit with
    # an empty DataFrame carrying the correct final columns so load_games_to_db's
    # empty-iterrows loop is a clean no-op instead of a raised (if caught)
    # exception on every weekly pipeline run until real data appears.
    if not games_data:
        return pd.DataFrame(columns=list(GAME_COLUMNS))

    for game in games_data:
        _extract_playoff_fields(game)

    games_df = pd.DataFrame(games_data)
    games_df = games_df[["id","season","week","seasonType", "startDate","homeTeam","homePoints","awayTeam","awayPoints","neutralSite","conferenceGame","venue","venueId","homeConference","awayConference","notes","playoffRoundName","playoffRoundOrder","playoffBracketSlot","playoffBowlName","playoffHomeSeed","playoffAwaySeed"]]
    games_df["id"] = pd.to_numeric(games_df["id"], errors="coerce").fillna(0).astype("Int64")
    games_df["venueId"] = pd.to_numeric(games_df["venueId"], errors="coerce").fillna(0).astype(int)
    games_df["homePoints"] = pd.to_numeric(games_df["homePoints"], errors="coerce").fillna(0).astype("Int64")
    games_df["awayPoints"] = pd.to_numeric(games_df["awayPoints"], errors="coerce").fillna(0).astype("Int64")
    games_df["margin"] = games_df.apply(
        lambda row: compute_margin(row["homePoints"], row["awayPoints"]), axis=1,
    )
    # The unplayed-game (0-0) guard lives in compute_winner's docstring now
    # (database/game_derivations.py) -- see it there rather than here.
    games_df["winner"] = games_df.apply(
        lambda row: compute_winner(row["homeTeam"], row["awayTeam"], row["homePoints"], row["awayPoints"]),
        axis=1,
    )
    games_df["alpha"] = games_df.apply(
        lambda row: compute_alpha(row["homeTeam"], row["winner"], row["neutralSite"]), axis=1,
    )

    games_df = games_df.rename(columns={
        'seasonType': 'season_type',
        'startDate': 'start_date',
        'homeTeam': 'home_team',
        'homePoints': 'home_score',
        'awayTeam': 'away_team',
        'awayPoints': 'away_score',
        'neutralSite': 'neutral_site',
        'conferenceGame': 'conference_game',
        'venueId': 'venueid',
        'homeConference': 'home_conference',
        'awayConference': 'away_conference',
        'playoffRoundName': 'playoff_round_name',
        'playoffRoundOrder': 'playoff_round_order',
        'playoffBracketSlot': 'playoff_bracket_slot',
        'playoffBowlName': 'playoff_bowl_name',
        'playoffHomeSeed': 'playoff_home_seed',
        'playoffAwaySeed': 'playoff_away_seed',
    })

    games_df['home_score'] = games_df['home_score'].astype('Int64')
    games_df['away_score'] = games_df['away_score'].astype('Int64')
    games_df['margin'] = games_df['margin'].astype('Int64')
    games_df['venueid'] = games_df['venueid'].astype('Int64')
    games_df['alpha'] = games_df['alpha'].astype(float)
    games_df['neutral_site'] = games_df['neutral_site'].astype(bool)
    games_df['conference_game'] = games_df['conference_game'].astype(bool)
    games_df['start_date'] = pd.to_datetime(games_df['start_date'])
    # playoff_round_order: nullable int, no fillna -- absent for the vast
    # majority of rows (non-playoff games), and that null is the correct
    # value, not a default to paper over.
    games_df['playoff_round_order'] = pd.to_numeric(games_df['playoff_round_order'], errors="coerce").astype("Int64")
    # playoff_home_seed/playoff_away_seed: same nullable-int, no-fillna discipline as
    # playoff_round_order above -- null for every non-CFP-bracket row, which is correct, not a
    # gap. K8: schema-confirmed only (GamePlayoff's home_seed/away_seed), never verified against
    # a live CFBD payload from this sandbox -- see the games notes in database/schema/d1.sql.
    games_df['playoff_home_seed'] = pd.to_numeric(games_df['playoff_home_seed'], errors="coerce").astype("Int64")
    games_df['playoff_away_seed'] = pd.to_numeric(games_df['playoff_away_seed'], errors="coerce").astype("Int64")
    # playoff_bracket_slot is documented by CFBD as a STRING field (not
    # numeric) -- do not cast it. A numeric coercion here would silently
    # null out any real value that isn't purely digits (e.g. a bracket
    # label), which is exactly the kind of silent data loss this column
    # exists to avoid.

    # Get FBS teams from teams table
    fbs_teams = db.read_df(
        "SELECT school FROM teams WHERE season = :season ORDER BY school", {"season": int(year)}
    )
    fbs_team_list = set(fbs_teams['school'].tolist())

    # Filter games_df to only FBS teams
    games_df = games_df[
        games_df['home_team'].isin(fbs_team_list) | games_df['away_team'].isin(fbs_team_list)
    ]

    return games_df

def _upsert_games(games_df):
    """Upsert a games DataFrame (as returned by get_games_by_year_week) into `games`.

    Shared by load_games_to_db and load_upcoming_games_to_db so there is one upsert code path.
    Returns the number of rows upserted.

    Every column of the frame is written and every non-id column is updated on conflict
    (ON CONFLICT (id) DO UPDATE). start_date is a tz-aware UTC timestamp from CFBD; the D1 seam
    stores it as naive-UTC 'YYYY-MM-DD HH:MM:SS' (database/db.py).
    """
    games_df = games_df.where(pd.notnull(games_df), None)
    return db.upsert("games", games_df, ["id"])


def load_games_to_db(year, week=None, season_type='regular'):
    """
    Loads game data into the database for a given year and optional week.
    Uses upsert (insert/update) to handle existing records.
    
    Args:
        year (int): Year of the season
        week (int, optional): Week number. Defaults to None.
        season_type (str, optional): Type of season ('regular', 'postseason', etc.). Defaults to 'regular'.
    """
    games_df = get_games_by_year_week(year, week, season_type)
    _upsert_games(games_df)
    print(f"Games for year {year} week {week} loaded into DB (upsert completed).")
    if season_type == 'postseason':
        retired = retire_manual_cfp_rows(year)
        if retired:
            print(f"Retired {retired} hand-entered CFP row(s) for {year}: CFBD now lists those games.")


# Hand-entered games (scripts/manual_games.py) use ids from here up; CFBD's are around 4e8.
MANUAL_ID_FLOOR = 990_000_000

# A hand-entered CFP game is retired as soon as CFBD lists a CFP game for its HOME team (the
# hand-entered home side is always a real seeded team; the away side may be "TBD", so it is never
# used to match). Matching on the team rather than the round name keeps this independent of
# CFBD's exact round labels, and it is safe: a team's earliest CFBD CFP row is the game it was
# hand-entered for (a bye team first appears in its quarterfinal).
_RETIRE_MANUAL_CFP_SQL = (
    "DELETE FROM games WHERE season = :season AND id >= :floor "
    "AND playoff_round_name IS NOT NULL AND playoff_round_name <> '' "
    "AND EXISTS (SELECT 1 FROM games c WHERE c.season = :season AND c.id < :floor "
    "AND c.playoff_round_name IS NOT NULL AND c.playoff_round_name <> '' "
    "AND (c.home_team = games.home_team OR c.away_team = games.home_team))"
)


def retire_manual_cfp_rows(year):
    """Delete hand-entered CFP rows that CFBD's own rows now cover, so a game is never stored
    twice. Returns the number of rows deleted. Idempotent; a no-op when nothing was hand-entered."""
    return db.execute(
        _RETIRE_MANUAL_CFP_SQL, {"season": int(year), "floor": MANUAL_ID_FLOOR}, idempotent=True,
    ) or 0


def load_upcoming_games_to_db(year, after_week):
    """Upsert the regular-season games of every week STRICTLY AFTER `after_week`.

    One CFBD fetch of the whole regular season, filtered to week > after_week before the upsert.
    The filter is deliberate: weeks at or before the target are the gated ingest's business, and
    past weeks must not be rewritten wholesale on every run (see "WHY A DRY RUN MATTERS" in
    scripts/backfill_games.py). This exists so games CFBD adds or re-times for later weeks (a
    conference championship, mid-season flex games) reach the table before their own week runs.

    Look-ahead rows cannot affect ratings: unplayed games are stored 0-0 with winner NULL
    (database/game_derivations.compute_winner) and model/process_data.py skips rows with a null
    winner.

    Returns the number of rows upserted.
    """
    games_df = get_games_by_year_week(year, week=None, season_type='regular')
    upcoming = games_df[games_df['week'] > after_week]
    count = _upsert_games(upcoming)
    print(f"Upcoming games for year {year} after week {after_week}: {count} upserted.")
    return count
