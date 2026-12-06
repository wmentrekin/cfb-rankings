"""Hand-entered CFP rows are retired once CFBD lists the same teams' CFP games."""
import json
from pathlib import Path

from database import db
from database.get_games import GAME_COLUMNS, retire_manual_cfp_rows

MANUAL = Path(__file__).resolve().parents[1] / "database" / "manual_games" / "2026_cfp.json"


def _insert(backend, row):
    cols = list(GAME_COLUMNS)
    backend.connection.execute(
        f"INSERT INTO games ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
        [db.to_db_value(row.get(c), c) for c in cols],
    )
    backend.connection.commit()


def _manual_rows():
    rows = json.loads(MANUAL.read_text())["games"]
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]


def _cfbd(gid, round_name, home, away, season=2026):
    return {"id": gid, "season": season, "week": 1, "season_type": "postseason",
            "start_date": "2026-12-19 20:00:00", "home_team": home, "away_team": away,
            "home_score": 0, "away_score": 0, "playoff_round_name": round_name}


def _ids(backend):
    return sorted(r[0] for r in backend.connection.execute("SELECT id FROM games").fetchall())


def test_no_cfbd_cfp_rows_keeps_every_manual_row():
    backend = db.get_backend()
    for row in _manual_rows():
        _insert(backend, row)
    assert retire_manual_cfp_rows(2026) == 0
    assert len(_ids(backend)) == 8


def test_cfbd_first_round_only_retires_just_the_first_round_rows():
    backend = db.get_backend()
    for row in _manual_rows():
        _insert(backend, row)
    for gid, (home, away) in enumerate([("Texas", "Boise State"), ("BYU", "Indiana"),
                                        ("Tennessee", "Iowa"), ("Miami", "Texas Tech")], start=401900001):
        _insert(backend, _cfbd(gid, "First Round", home, away))
    assert retire_manual_cfp_rows(2026) == 4
    left = [i for i in _ids(backend) if i >= 990000000]
    assert left == [990002605, 990002606, 990002607, 990002608]  # quarterfinals stay


def test_cfbd_quarterfinal_with_tbd_retires_only_its_own_bye_team():
    backend = db.get_backend()
    for row in _manual_rows():
        _insert(backend, row)
    _insert(backend, _cfbd(401900010, "Quarterfinal", "Utah", "TBD"))
    assert retire_manual_cfp_rows(2026) == 1  # Utah's row only; "TBD" never matches Georgia etc.
    assert 990002606 not in _ids(backend)
    assert 990002605 in _ids(backend)


def test_other_seasons_and_non_cfp_rows_are_untouched():
    backend = db.get_backend()
    for row in _manual_rows():
        _insert(backend, row)
    _insert(backend, _cfbd(401900020, "First Round", "Texas", "Boise State", season=2025))
    bowl = _cfbd(401900021, None, "Georgia", "Ohio State")
    _insert(backend, bowl)
    assert retire_manual_cfp_rows(2026) == 0
    assert retire_manual_cfp_rows(2026) == 0  # idempotent
