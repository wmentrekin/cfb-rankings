"""Hand-entered `games` rows (scripts/manual_games.py, database/manual_games/2026_cfp.json).

Two halves:
  - the loader: file validation, team check against `teams`, conference fill, dry run, --apply
    upsert with read-back, --remove;
  - the end-to-end switch: the real 2026 file loaded through the real schema into the conftest's
    LocalSQLiteBackend, read back through the real schedule_grid view, must turn the Playoffs
    payload from the projection into the actual bracket and give each playoff team its Season
    Grid CFP cell. This is the path the stored rows take in production, including the view's
    away-perspective row for the "TBD" quarterfinal opponent, which hand-built rows lack.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from artifacts import playoffs, schedule  # noqa: E402
from database import db  # noqa: E402
from database.get_games import GAME_COLUMNS  # noqa: E402

SCRIPT_PATH = REPO / "scripts" / "manual_games.py"
CFP_FILE = REPO / "database" / "manual_games" / "2026_cfp.json"



# Announced Dec 6, 2026: the top seeds chose their quarterfinal bowls; kickoffs are ET, stored UTC.
_BOWLS = {"Georgia": "Peach Bowl", "Utah": "Fiesta Bowl", "Notre Dame": "Cotton Bowl", "Wake Forest": "Rose Bowl"}
_KICKOFFS_UTC = {
    "BYU": "2026-12-19 01:00:00", "Tennessee": "2026-12-19 17:00:00", "Texas": "2026-12-19 20:30:00",
    "Miami": "2026-12-20 00:30:00", "Utah": "2026-12-31 00:30:00", "Notre Dame": "2027-01-01 17:00:00",
    "Georgia": "2027-01-01 21:00:00", "Wake Forest": "2027-01-02 01:00:00",
}

def _load_script():
    spec = importlib.util.spec_from_file_location("manual_games", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mg = _load_script()

# 2026 teams the file names, plus the committee's first four teams out (SEASON_RULES[2026]).
_CONF_2026 = {
    "Georgia": "SEC", "Utah": "Big 12", "Notre Dame": "FBS Independents", "Wake Forest": "ACC",
    "Texas": "SEC", "Tennessee": "SEC", "Miami": "ACC", "BYU": "Big 12", "Indiana": "Big Ten",
    "Texas Tech": "Big 12", "Iowa": "Big Ten", "Boise State": "Pac-12",
    "USC": "Big Ten", "Alabama": "SEC", "Oklahoma": "SEC", "UCLA": "Big Ten",
}
_SEEDS = {
    "Georgia": 1, "Utah": 2, "Notre Dame": 3, "Wake Forest": 4, "Texas": 5, "Tennessee": 6,
    "Miami": 7, "BYU": 8, "Indiana": 9, "Texas Tech": 10, "Iowa": 11, "Boise State": 12,
}
# A little regular season, so standings, records and week columns are not empty.
_REGULAR = [
    ("Georgia", "Alabama", 28, 21), ("Utah", "BYU", 24, 17), ("Notre Dame", "USC", 31, 24),
    ("Wake Forest", "Miami", 27, 24), ("Texas", "Tennessee", 30, 20), ("Indiana", "Iowa", 21, 14),
    ("Texas Tech", "Boise State", 35, 28),
]


def _seed_teams(backend, season=2026):
    backend.upsert("teams", [
        {"id": i, "season": season, "school": school, "conference": conf, "division": None,
         "classification": "fbs", "logos": [f"https://x/logos/{i}.png"]}
        for i, (school, conf) in enumerate(_CONF_2026.items(), start=1)
    ], ["id", "season"])


def _seed_regular_season(backend, season=2026):
    rows = []
    for i, (home, away, hs, as_) in enumerate(_REGULAR, start=1):
        rows.append({
            "id": 401900000 + i, "season": season, "week": 13, "season_type": "regular",
            "start_date": f"{season}-11-21 20:00:00", "home_team": home, "home_score": hs,
            "away_team": away, "away_score": as_, "margin": abs(hs - as_), "winner": home if hs > as_ else away,
            "alpha": 0.8, "neutral_site": False,
            "conference_game": _CONF_2026[home] == _CONF_2026[away] != "FBS Independents",
            "venue": None, "venueid": None, "home_conference": _CONF_2026[home], "away_conference": _CONF_2026[away],
            "notes": None, "playoff_round_name": None, "playoff_round_order": None, "playoff_bracket_slot": None,
            "playoff_bowl_name": None, "playoff_home_seed": None, "playoff_away_seed": None,
        })
    backend.upsert("games", rows, ["id"])


def _write(tmp_path, games, name="games.json"):
    path = tmp_path / name
    path.write_text(json.dumps({"_note": "test", "games": games}))
    return path


def _file_rows():
    return json.loads(CFP_FILE.read_text())["games"]


def _stored(backend):
    df = backend.read_df("SELECT * FROM games WHERE id >= 990000000 ORDER BY id;")
    return df.to_dict("records")


# ---------------------------------------------------------------------------
# The 2026 file itself
# ---------------------------------------------------------------------------
def test_2026_file_is_the_announced_bracket():
    rows = mg.load_rows(CFP_FILE)
    assert [r["id"] for r in rows] == list(range(990002601, 990002609))
    assert all(set(r) == set(GAME_COLUMNS) for r in rows)  # "_note" stripped
    first = [(r["home_team"], r["playoff_home_seed"], r["away_team"], r["playoff_away_seed"])
             for r in rows if r["playoff_round_name"] == "First Round"]
    assert first == [("Texas", 5, "Boise State", 12), ("BYU", 8, "Indiana", 9),
                     ("Tennessee", 6, "Iowa", 11), ("Miami", 7, "Texas Tech", 10)]
    quarters = [(r["home_team"], r["playoff_home_seed"], r["away_team"], r["playoff_away_seed"])
                for r in rows if r["playoff_round_name"] == "Quarterfinal"]
    assert {r["home_team"]: r["start_date"] for r in rows} == _KICKOFFS_UTC
    assert quarters == [("Georgia", 1, "TBD", None), ("Utah", 2, "TBD", None),
                        ("Notre Dame", 3, "TBD", None), ("Wake Forest", 4, "TBD", None)]
    for r in rows:
        assert (r["season"], r["week"], r["season_type"], r["conference_game"]) == (2026, 1, "postseason", False)
        assert r["home_score"] is r["away_score"] is r["winner"] is r["margin"] is None
        assert r["playoff_bracket_slot"] is None
        assert r["playoff_bowl_name"] == _BOWLS.get(r["home_team"])
        is_first = r["playoff_round_name"] == "First Round"
        assert r["neutral_site"] is (not is_first)
        assert r["alpha"] == (1.2 if is_first else 1.0)


# ---------------------------------------------------------------------------
# Loader validation
# ---------------------------------------------------------------------------
def _one(**changes):
    row = {k: v for k, v in _file_rows()[0].items() if not k.startswith("_")}
    row.update(changes)
    return row


@pytest.mark.parametrize("changes, message", [
    ({"id": 401234567}, "id must be an integer in"),
    ({"bogus": 1}, "unknown column(s) ['bogus']"),
    ({"start_date": "2026-12-19T17:00:00Z"}, "start_date must be naive UTC"),
    ({"alpha": 1.0}, "alpha must be 1.2"),
    ({"winner": "Texas"}, "an unplayed game has both scores"),
    ({"away_team": "TBD", "playoff_away_seed": None}, "a first-round game cannot have a placeholder"),
    ({"home_team": "TBD"}, "the home team cannot be a placeholder"),
    ({"neutral_site": 0}, "neutral_site must be true or false"),
])
def test_load_rows_rejects_bad_rows(tmp_path, changes, message):
    with pytest.raises(mg.ManualGamesError) as info:
        mg.load_rows(_write(tmp_path, [_one(**changes)]))
    assert message in str(info.value)


def test_load_rows_rejects_a_missing_column_and_duplicate_ids(tmp_path):
    row = _one()
    partial = {k: v for k, v in row.items() if k != "venue"}
    with pytest.raises(mg.ManualGamesError, match=r"missing column\(s\) \['venue'\]"):
        mg.load_rows(_write(tmp_path, [partial]))
    with pytest.raises(mg.ManualGamesError, match="duplicate id"):
        mg.load_rows(_write(tmp_path, [row, dict(row)]))


def test_unknown_team_is_refused_and_conferences_fill_from_teams(_isolated_database):
    _seed_teams(_isolated_database)
    rows = mg.check_teams_and_fill_conferences(mg.load_rows(CFP_FILE))
    by_id = {r["id"]: r for r in rows}
    assert (by_id[990002601]["home_conference"], by_id[990002601]["away_conference"]) == ("SEC", "Pac-12")
    assert (by_id[990002607]["home_conference"], by_id[990002607]["away_conference"]) == ("FBS Independents", None)
    bad = [dict(_one(), away_team="Boise St")]
    with pytest.raises(mg.ManualGamesError, match="'Boise St' is not in teams for season 2026"):
        mg.check_teams_and_fill_conferences(bad)
    # a season with no teams at all
    with pytest.raises(mg.ManualGamesError, match="'Texas' is not in teams for season 2027"):
        mg.check_teams_and_fill_conferences([dict(_one(), season=2027)])


# ---------------------------------------------------------------------------
# Dry run / --apply / --remove
# ---------------------------------------------------------------------------
def test_dry_run_writes_nothing(_isolated_database, capsys):
    _seed_teams(_isolated_database)
    assert mg._main(["--file", str(CFP_FILE)]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "8 new, 0 already present" in out
    assert "(12) Boise State @ (5) Texas" in out and "TBD @ (1) Georgia" in out
    assert mg.APPLIED_MARKER not in out
    assert _stored(_isolated_database) == []


def test_apply_upserts_reads_back_and_is_idempotent(_isolated_database, capsys):
    _seed_teams(_isolated_database)
    assert mg._main(["--file", str(CFP_FILE), "--apply"]) == 0
    assert mg.APPLIED_MARKER in capsys.readouterr().out
    stored = _stored(_isolated_database)
    assert len(stored) == 8
    texas = stored[0]
    assert (texas["home_team"], texas["away_team"], texas["playoff_home_seed"], texas["playoff_away_seed"]) == ("Texas", "Boise State", 5, 12)
    assert texas["home_score"] is None and texas["winner"] is None and texas["neutral_site"] is False
    assert str(texas["start_date"]) == "2026-12-19 20:30:00"
    assert (texas["home_conference"], texas["away_conference"]) == ("SEC", "Pac-12")
    georgia = stored[4]
    assert (georgia["home_team"], georgia["away_team"], georgia["playoff_home_seed"]) == ("Georgia", "TBD", 1)
    assert georgia["playoff_away_seed"] is None or georgia["playoff_away_seed"] != georgia["playoff_away_seed"]

    assert mg._main(["--file", str(CFP_FILE), "--apply"]) == 0
    assert "0 new, 8 already present" in capsys.readouterr().out
    assert len(_stored(_isolated_database)) == 8


def test_apply_refuses_an_unknown_team_and_writes_nothing(_isolated_database, tmp_path, capsys):
    _seed_teams(_isolated_database)
    path = _write(tmp_path, [_one(away_team="Boise St")])
    assert mg._main(["--file", str(path), "--apply"]) == 1
    assert "not in teams" in capsys.readouterr().out
    assert _stored(_isolated_database) == []


def test_remove_is_a_dry_run_without_apply_and_deletes_only_the_files_ids(_isolated_database, capsys):
    _seed_teams(_isolated_database)
    _seed_regular_season(_isolated_database)
    assert mg._main(["--file", str(CFP_FILE), "--apply"]) == 0
    capsys.readouterr()

    assert mg._main(["--file", str(CFP_FILE), "--remove"]) == 0
    assert "DRY RUN: nothing deleted" in capsys.readouterr().out
    assert len(_stored(_isolated_database)) == 8

    assert mg._main(["--file", str(CFP_FILE), "--remove", "--apply"]) == 0
    out = capsys.readouterr().out
    assert f"{mg.REMOVED_MARKER} file={CFP_FILE} deleted=8" in out
    assert _stored(_isolated_database) == []
    regular = _isolated_database.read_df("SELECT COUNT(*) AS n FROM games;")["n"].iloc[0]
    assert regular == len(_REGULAR)


def test_main_reports_a_database_error_as_db_failure(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["manual_games.py", "--file", str(CFP_FILE)])

    class _Broken(db.LocalSQLiteBackend):
        def read_df(self, sql, params=None):
            err = RuntimeError("boom")
            db.record_failure(err)
            raise err

    broken = _Broken()
    db.set_backend(broken)
    try:
        with pytest.raises(BaseException):
            mg.main()
    finally:
        broken.close()
    assert "DB_FAILURE" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# End to end: the stored rows switch 2026 to the actual bracket
# ---------------------------------------------------------------------------
@pytest.fixture
def loaded_2026(_isolated_database):
    _seed_teams(_isolated_database)
    _seed_regular_season(_isolated_database)
    assert mg._main(["--file", str(CFP_FILE), "--apply"]) == 0
    return _isolated_database


def _side(side):
    return (side["seed"], side["team"], side["from"])


def test_view_gives_tbd_rows_of_its_own(loaded_2026):
    rows = loaded_2026.read_df(
        "SELECT team, opponent, team_seed, opp_seed FROM schedule_grid WHERE team = 'TBD' ORDER BY game_id;"
    ).to_dict("records")
    assert [r["opponent"] for r in rows] == ["Georgia", "Utah", "Notre Dame", "Wake Forest"]


def test_stored_2026_cfp_rows_switch_the_playoffs_payload_to_the_actual_bracket(loaded_2026):
    payload = playoffs.load_playoffs_payload(2026)
    assert payload["kind"] == "actual" and payload["as_of_week"] is None and payload["selection_date"] is None
    assert {t["team"]: t["seed"] for t in payload["teams"]} == _SEEDS
    assert [t["bye"] for t in payload["teams"]] == [True] * 4 + [False] * 8
    assert [(t["team"], t["cfp_rank"]) for t in payload["first_out"]] == [("USC", 12), ("Alabama", 13), ("Oklahoma", 14), ("UCLA", 15)]

    games = {g["slot"]: g for g in payload["games"]}
    assert len(payload["games"]) == 11
    assert all(g["status"] == "scheduled" and g["winner"] is None for g in payload["games"])
    first_round = [(_side(games[s]["top"]), _side(games[s]["bottom"]), games[s]["date"]) for s in ("FR1", "FR2", "FR3", "FR4")]
    assert first_round == [
        ((8, "BYU", None), (9, "Indiana", None), "2026-12-18"),  # 8 p.m. ET Friday = 01:00 UTC Sat
        ((5, "Texas", None), (12, "Boise State", None), "2026-12-19"),
        ((7, "Miami", None), (10, "Texas Tech", None), "2026-12-19"),
        ((6, "Tennessee", None), (11, "Iowa", None), "2026-12-19"),
    ]
    quarters = [(_side(games[s]["top"]), games[s]["bottom"], games[s]["name"], games[s]["date"])
                for s in ("QF1", "QF2", "QF3", "QF4")]
    unknown = {"seed": None, "team": None, "score": None}
    assert quarters == [
        ((1, "Georgia", None), {**unknown, "from": "FR1"}, "Peach Bowl", "2027-01-01"),
        ((4, "Wake Forest", None), {**unknown, "from": "FR2"}, "Rose Bowl", "2027-01-01"),
        ((2, "Utah", None), {**unknown, "from": "FR3"}, "Fiesta Bowl", "2026-12-30"),
        ((3, "Notre Dame", None), {**unknown, "from": "FR4"}, "Cotton Bowl", "2027-01-01"),
    ]
    # Semifinals and the final have no stored rows yet: named and dated from SEASON_RULES.
    later = [(games[s]["name"], games[s]["date"], games[s]["top"]["from"], games[s]["bottom"]["from"])
             for s in ("SF1", "SF2", "CH")]
    assert later == [
        ("Orange Bowl", "2027-01-14", "QF1", "QF2"),   # Peach (Georgia) v Rose (Wake Forest) winners
        ("Sugar Bowl", "2027-01-15", "QF3", "QF4"),    # Fiesta (Utah) v Cotton (Notre Dame) winners
        ("National Championship", "2027-01-25", "SF1", "SF2"),
    ]
    assert "TBD" not in json.dumps(payload)
    assert [r["dates_label"] for r in payload["rounds"]] == ["Dec 18-19", "Dec 30 - Jan 1", "Jan 14-15", "Jan 25"]


def test_without_the_manual_rows_2026_is_not_actual(_isolated_database):
    _seed_teams(_isolated_database)
    _seed_regular_season(_isolated_database)
    payload = playoffs.load_playoffs_payload(2026)
    assert payload is None or payload["kind"] == "projected"


def test_stored_2026_cfp_rows_give_each_playoff_team_its_season_grid_cell(loaded_2026):
    payload = schedule.load_schedule_payload(2026)
    teams = {t["team"]: t for c in payload["conferences"] for t in c["teams"]}
    assert "TBD" not in teams and set(teams) == set(_CONF_2026)
    assert "TBD" not in json.dumps(payload)

    def bowls(team):
        return next(w for w in teams[team]["weeks"] if w["slot_id"] == "cfp-r1-bowls")

    for team, seed in _SEEDS.items():
        cell = bowls(team)
        assert (cell["status"], cell["playoff_round"], cell["cfp_seed"], cell["game_name"]) == (
            "cfp", "CFP", seed, "College Football Playoff"), team
    assert bowls("Texas")["opponent"] is None and bowls("Georgia")["opponent"] is None
    for team in ("USC", "Alabama"):
        assert bowls(team)["status"] != "cfp"
    # the CFP rows do not touch the regular-season record
    assert teams["Texas"]["record"]["wins"] == 1 and teams["Texas"]["record"]["losses"] == 0


def test_an_unplayed_cfbd_game_stored_0_0_shows_no_score(loaded_2026):
    # CFBD lists an unplayed game with home_score = away_score = 0; the bracket must not print 0-0.
    loaded_2026.execute("UPDATE games SET home_score = 0, away_score = 0 WHERE id = 990002601", idempotent=True)
    payload = playoffs.load_playoffs_payload(2026)
    texas = next(g for g in payload["games"] if g["top"]["team"] == "Texas")
    assert texas["status"] == "scheduled"
    assert texas["top"]["score"] is None and texas["bottom"]["score"] is None
