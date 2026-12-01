-- Cloudflare D1 (SQLite) schema for cfb-rankings.
--
-- Port of the live Supabase Postgres schema (games, teams, non_fbs_teams, ratings and the
-- rankings_games / schedule_grid views). ratings_test is deliberately not created. Column
-- names and order match Postgres exactly, so SELECT * returns the same columns on both
-- backends.
--
-- Type mapping:
--   bigint, integer              -> INTEGER
--   real, double precision       -> REAL
--   text                         -> TEXT
--   boolean                      -> INTEGER (0 or 1, NULL stays NULL)
--   timestamp (naive UTC)        -> TEXT 'YYYY-MM-DD HH:MM:SS' (sorts and compares as text,
--                                   and in the same format as datetime('now'))
--   text[]                       -> TEXT holding a JSON array ('[]' and NULL are different)
-- database/db.py converts these back to the Python types callers get from Postgres.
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

-- rankings_games: the model's regular-season view. In Postgres it was created as
-- SELECT * before migration 0002 added notes and the playoff columns, and Postgres froze the
-- column list at creation, so the live view has exactly these 18 columns. Listed explicitly
-- here to keep it that way.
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

-- schedule_grid: one row per team per game (home and away perspectives, UNION ALL), as in
-- migrations 0003 and 0006. status is 'upcoming' while start_date is in the future, then
-- win or loss by score, and 'upcoming' again for an equal score (a game not yet scored).
-- now() becomes datetime('now'), which is UTC in the same text format as start_date.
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
