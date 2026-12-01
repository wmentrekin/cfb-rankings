-- Cloudflare D1 (SQLite) schema for cfb-rankings.
--
-- The schema of the pipeline's database (games, teams, non_fbs_teams, ratings and the
-- rankings_games / schedule_grid views). It replaced the previous database's schema and its
-- numbered migrations: column names and order were kept, so SELECT * returns the same
-- columns as before. A schema change is an edit here, applied to D1 by hand
-- (wrangler d1 execute --remote --file) before the code that needs it merges.
--
-- Table semantics carried over from the retired migrations:
--   games          bronze, one row per CFBD game (all season types). Unplayed and future
--                  games carry home_score = away_score = 0, not NULL. notes and the playoff_*
--                  columns come from CFBD's /games response (notes, and the nested playoff
--                  object: round_name, round, bracket_slot, bowl_name, home_seed, away_seed)
--                  and are NULL outside CFP games, which is correct, not a gap.
--                  playoff_round_order holds playoff.round (round_order is not a field of
--                  that object), and seasons ingested before that fix may still hold NULL there
--                  unless re-ingested. playoff_bracket_slot is TEXT on purpose: CFBD documents it
--                  as a string, so a non-digit value must not be lost. The seeds are
--                  schema-level only (never confirmed populated), so consumers degrade to a
--                  plain bye label when a seed is NULL.
--   teams          the model's definition of the FBS universe. Every reader (the model's
--                  team list, the ingest's game filter, the Season Grid's team set, main.py's
--                  season-has-teams guard) assumes every row is FBS.
--   non_fbs_teams  non-FBS opponents (fcs, ii, ii/iii, iii ...), kept out of teams for that
--                  reason. Keyed on (season, school) because school is the join key everywhere
--                  else (games.home_team/away_team, schedule_grid.team, ratings.team). Holds
--                  only the label/logo columns. classification is not constrained: the ingest
--                  enforces "not fbs".
--   ratings        one row per team per season/week, written by the model.
--
-- Type mapping:
--   bigint, integer              -> INTEGER
--   real, double precision       -> REAL
--   text                         -> TEXT
--   boolean                      -> INTEGER (0 or 1, NULL stays NULL)
--   timestamp (naive UTC)        -> TEXT 'YYYY-MM-DD HH:MM:SS' (sorts and compares as text,
--                                   and in the same format as datetime('now'))
--   text[]                       -> TEXT holding a JSON array ('[]' and NULL are different)
-- database/db.py converts these back to the Python types callers expect (bool, list,
-- datetime). D1 binds every JSON number parameter as REAL, so database/db.py also sends a
-- number bound for a TEXT column (teams.zip, games.playoff_bracket_slot) as text.
--
-- Safe to re-run: tables and indexes use IF NOT EXISTS, views are dropped and recreated
-- (SQLite has no CREATE OR REPLACE VIEW). No BEGIN or COMMIT and no PRAGMA, which D1 rejects
-- or restricts. Indexes are kept to the minimum because every index entry counts as a row
-- written against the D1 Free plan's daily limit: games(season, week) and teams(season) only.
-- The ratings primary key is (season, week, team) so it doubles as the season/week index.
-- (Note for editors: keep semicolons out of comments, in case a tool splits on them.)

CREATE TABLE IF NOT EXISTS games (
  id INTEGER NOT NULL PRIMARY KEY,
  season INTEGER,
  week INTEGER,
  season_type TEXT,
  start_date TEXT,
  home_team TEXT,
  home_score INTEGER,
  away_team TEXT,
  away_score INTEGER,
  margin INTEGER,
  winner TEXT,
  alpha REAL,
  neutral_site INTEGER,
  conference_game INTEGER,
  venue TEXT,
  venueid INTEGER,
  home_conference TEXT,
  away_conference TEXT,
  notes TEXT,
  playoff_round_name TEXT,
  playoff_round_order INTEGER,
  playoff_bracket_slot TEXT,
  playoff_bowl_name TEXT,
  playoff_home_seed INTEGER,
  playoff_away_seed INTEGER
);

CREATE INDEX IF NOT EXISTS idx_games_season_week ON games (season, week);

CREATE TABLE IF NOT EXISTS teams (
  id INTEGER NOT NULL,
  season INTEGER NOT NULL,
  school TEXT,
  mascot TEXT,
  abbreviation TEXT,
  alternatenames TEXT,
  conference TEXT,
  division TEXT,
  classification TEXT,
  color TEXT,
  alternatecolor TEXT,
  logos TEXT,
  twitter TEXT,
  stadium_id INTEGER,
  name TEXT,
  city TEXT,
  state TEXT,
  zip TEXT,
  countrycode TEXT,
  timezone TEXT,
  latitude REAL,
  longitude REAL,
  elevation REAL,
  capacity INTEGER,
  constructionyear INTEGER,
  grass INTEGER,
  dome INTEGER,
  PRIMARY KEY (id, season)
);

CREATE INDEX IF NOT EXISTS idx_teams_season ON teams (season);

CREATE TABLE IF NOT EXISTS non_fbs_teams (
  id INTEGER,
  season INTEGER NOT NULL,
  school TEXT NOT NULL,
  mascot TEXT,
  abbreviation TEXT,
  conference TEXT,
  classification TEXT,
  color TEXT,
  alternatecolor TEXT,
  logos TEXT,
  PRIMARY KEY (season, school)
);

CREATE TABLE IF NOT EXISTS ratings (
  team TEXT NOT NULL,
  rating REAL,
  wins INTEGER,
  losses INTEGER,
  ties INTEGER,
  season INTEGER NOT NULL,
  week INTEGER NOT NULL,
  PRIMARY KEY (season, week, team)
);

-- rankings_games: the model's regular-season view (conference championship games are
-- season_type 'regular' too). It has always had exactly these 18 columns -- it predates notes
-- and the playoff columns -- so they are listed explicitly to keep it that way.
DROP VIEW IF EXISTS rankings_games;
CREATE VIEW rankings_games AS
SELECT
  id,
  season,
  week,
  season_type,
  start_date,
  home_team,
  home_score,
  away_team,
  away_score,
  margin,
  winner,
  alpha,
  neutral_site,
  conference_game,
  venue,
  venueid,
  home_conference,
  away_conference
FROM games
WHERE season_type = 'regular';

-- schedule_grid: one row per team per game (home and away perspectives, UNION ALL, every
-- season type), each from that team's point of view: scores, conference and CFP seed are
-- flipped here once so no consumer has to re-derive its side from home_away. game_id lets a
-- consumer pair the two rows of one game. Grain (season, team, season_type, week):
-- postseason week numbers collide with regular-season ones.
-- status is derived from start_date, never from score nullness (unplayed games are 0-0):
-- 'upcoming' while start_date is in the future (datetime('now') is UTC in start_date's text
-- format), then win or loss by score, and 'upcoming' again for an equal score -- a game not
-- yet scored, since ties no longer happen. The view never emits 'bye' (a bye is the absence
-- of a row, filled in by artifacts/schedule.py) or 'tbd': "opponent not in teams" is no
-- signal for an undetermined opponent, because real games against non-FBS teams look the
-- same.
DROP VIEW IF EXISTS schedule_grid;
CREATE VIEW schedule_grid AS
SELECT
  game_id,
  season,
  week,
  season_type,
  team,
  opponent,
  conference,
  home_away,
  team_score,
  opp_score,
  CASE
    WHEN start_date > datetime('now') THEN 'upcoming'
    WHEN team_score > opp_score THEN 'win'
    WHEN team_score < opp_score THEN 'loss'
    ELSE 'upcoming'
  END AS status,
  neutral_site,
  conference_game,
  start_date,
  notes,
  playoff_round_name,
  playoff_round_order,
  playoff_bracket_slot,
  playoff_bowl_name,
  team_seed,
  opp_seed
FROM (
  SELECT
    id AS game_id, season, week, season_type, start_date,
    home_team AS team, away_team AS opponent,
    home_score AS team_score, away_score AS opp_score,
    home_conference AS conference,
    'home' AS home_away,
    neutral_site, conference_game, notes,
    playoff_round_name, playoff_round_order, playoff_bracket_slot, playoff_bowl_name,
    playoff_home_seed AS team_seed, playoff_away_seed AS opp_seed
  FROM games

  UNION ALL

  SELECT
    id AS game_id, season, week, season_type, start_date,
    away_team AS team, home_team AS opponent,
    away_score AS team_score, home_score AS opp_score,
    away_conference AS conference,
    'away' AS home_away,
    neutral_site, conference_game, notes,
    playoff_round_name, playoff_round_order, playoff_bracket_slot, playoff_bowl_name,
    playoff_away_seed AS team_seed, playoff_home_seed AS opp_seed
  FROM games
) team_games;
