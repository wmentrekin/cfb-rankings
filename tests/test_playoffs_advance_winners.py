"""
Winners of final CFP games are carried into their side of the next round's game.

Fixture: the real 2026 bracket as hand-entered in database/manual_games/2026_cfp.json -- first-round
games at campus sites, and each bye team's quarterfinal stored against a literal "TBD" -- with
BYU (8) beating Indiana (9) the night of Dec 18. Before this, the Peach Bowl showed Georgia v
"Winner of 8/9" until CFBD listed BYU on the quarterfinal row.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from artifacts.playoffs import advance_winners, build_actual_bracket, build_playoffs_payload  # noqa: E402

_CONF = {
    "Georgia": "SEC", "Utah": "Big 12", "Notre Dame": "FBS Independents", "Wake Forest": "ACC",
    "Texas": "SEC", "Tennessee": "SEC", "Miami": "ACC", "BYU": "Big 12", "Indiana": "Big Ten",
    "Texas Tech": "Big 12", "Iowa": "Big Ten", "Boise State": "Mountain West",
}
_FIRST_ROUND = [  # (game_id, home, seed, away, seed, kickoff UTC)
    (990002601, "Texas", 5, "Boise State", 12, "2026-12-19T20:30"),
    (990002602, "BYU", 8, "Indiana", 9, "2026-12-19T01:00"),
    (990002603, "Tennessee", 6, "Iowa", 11, "2026-12-19T17:00"),
    (990002604, "Miami", 7, "Texas Tech", 10, "2026-12-20T00:30"),
]
_QUARTERS = [  # (game_id, bye team, seed, bowl, kickoff UTC)
    (990002605, "Georgia", 1, "Peach Bowl", "2027-01-01T21:00"),
    (990002606, "Utah", 2, "Fiesta Bowl", "2026-12-31T00:30"),
    (990002607, "Notre Dame", 3, "Cotton Bowl", "2027-01-01T17:00"),
    (990002608, "Wake Forest", 4, "Rose Bowl", "2027-01-02T01:00"),
]


def _row(gid, round_name, bowl, team, opp, tseed, oseed, tscore, oscore, kickoff, side):
    played = tscore is not None and oscore is not None
    return dict(
        game_id=gid, season=2026, season_type="postseason",
        start_date=datetime.fromisoformat(kickoff).replace(tzinfo=timezone.utc),
        playoff_round_name=round_name, playoff_bracket_slot=None, playoff_bowl_name=bowl,
        notes=bowl or "College Football Playoff First Round Game", conference_game=False,
        team=team, opponent=opp, team_score=tscore, opp_score=oscore, team_seed=tseed, opp_seed=oseed,
        home_away=side, conference=_CONF.get(team),
        status=(("win" if tscore > oscore else "loss") if played else "upcoming"),
    )


def _rows(scores=None):
    """scores: {game_id: (home_score, away_score)} for first-round games that are final."""
    scores = scores or {}
    rows = []
    for gid, home, hseed, away, aseed, kickoff in _FIRST_ROUND:
        hs, as_ = scores.get(gid, (None, None))
        rows.append(_row(gid, "First Round", None, home, away, hseed, aseed, hs, as_, kickoff, "home"))
        rows.append(_row(gid, "First Round", None, away, home, aseed, hseed, as_, hs, kickoff, "away"))
    for gid, bye, seed, bowl, kickoff in _QUARTERS:
        rows.append(_row(gid, "Quarterfinal", bowl, bye, "TBD", seed, None, None, None, kickoff, "home"))
        rows.append(_row(gid, "Quarterfinal", bowl, "TBD", bye, None, seed, None, None, kickoff, "away"))
    return rows


def _teams_meta():
    return {t: {"conference": c, "division": None, "logos": []} for t, c in _CONF.items()}


def _by_slot(games):
    return {g["slot"]: g for g in games}


def _side(side):
    return (side["seed"], side["team"], side["score"], side["from"])


def test_byu_win_puts_byu_against_georgia_in_the_peach_bowl():
    payload = build_playoffs_payload(_rows({990002602: (31, 24)}), _teams_meta(), 2026, {t: i for i, t in enumerate(_CONF, 1)})
    assert payload["kind"] == "actual"
    games = _by_slot(payload["games"])
    assert games["FR1"]["status"] == "final" and games["FR1"]["winner"] == "top"
    peach = games["QF1"]
    assert peach["name"] == "Peach Bowl" and peach["status"] == "scheduled" and peach["winner"] is None
    assert _side(peach["top"]) == (1, "Georgia", None, None)
    assert _side(peach["bottom"]) == (8, "BYU", None, "FR1")
    # games not yet played still wait on their feeder
    for slot in ("QF2", "QF3", "QF4"):
        assert games[slot]["bottom"]["team"] is None and games[slot]["bottom"]["from"] is not None


def test_lower_seed_winner_advances_too():
    games = _by_slot(build_actual_bracket(_rows({990002602: (17, 20)}), 2026)["games"])
    assert _side(games["QF1"]["bottom"]) == (9, "Indiana", None, "FR1")


def test_every_first_round_winner_fills_its_quarterfinal():
    # Texas (5), Iowa (11, upset), Texas Tech (10, upset), BYU (8)
    scores = {990002601: (35, 14), 990002602: (31, 24), 990002603: (10, 13), 990002604: (21, 28)}
    games = _by_slot(build_actual_bracket(_rows(scores), 2026)["games"])
    assert [(_side(games[s]["top"])[:2], _side(games[s]["bottom"])) for s in ("QF1", "QF2", "QF3", "QF4")] == [
        ((1, "Georgia"), (8, "BYU", None, "FR1")),
        ((4, "Wake Forest"), (5, "Texas", None, "FR2")),
        ((2, "Utah"), (10, "Texas Tech", None, "FR3")),
        ((3, "Notre Dame"), (11, "Iowa", None, "FR4")),
    ]
    # semifinals stay open until the quarterfinals are played
    assert games["SF1"]["top"]["team"] is None and games["SF2"]["bottom"]["team"] is None


def _final(slot, rnd, order, top, bottom, winner):
    return {"slot": slot, "round": rnd, "order": order, "name": None, "date": None, "status": "final",
            "top": dict(zip(("seed", "team", "score", "from"), top)),
            "bottom": dict(zip(("seed", "team", "score", "from"), bottom)), "winner": winner}


def _open(slot, rnd, order, top, bottom):
    game = _final(slot, rnd, order, top, bottom, None)
    game["status"] = "scheduled"
    return game


def test_winners_cascade_through_semifinal_and_championship_sides():
    games = [
        _final("QF1", "quarterfinal", 0, (1, "Georgia", 30, None), (8, "BYU", 20, "FR1"), "top"),
        _final("QF2", "quarterfinal", 1, (4, "Wake Forest", 10, None), (5, "Texas", 27, "FR2"), "bottom"),
        _open("SF1", "semifinal", 0, (None, None, None, "QF1"), (None, None, None, "QF2")),
        _final("QF4", "quarterfinal", 3, (3, "Notre Dame", 24, None), (11, "Iowa", 21, "FR4"), "top"),
        _open("SF2", "semifinal", 1, (None, None, None, "QF3"), (None, None, None, "QF4")),
        _open("CH", "championship", 0, (None, None, None, "SF1"), (None, None, None, "SF2")),
    ]
    out = _by_slot(advance_winners(games))
    assert _side(out["SF1"]["top"]) == (1, "Georgia", None, "QF1")
    assert _side(out["SF1"]["bottom"]) == (5, "Texas", None, "QF2")
    assert _side(out["SF2"]["top"]) == (None, None, None, "QF3")
    assert _side(out["SF2"]["bottom"]) == (3, "Notre Dame", None, "QF4")
    assert out["CH"]["top"]["team"] is None and out["CH"]["bottom"]["team"] is None
    assert games[2]["top"]["team"] is None  # input untouched

    games[2] = _final("SF1", "semifinal", 0, (1, "Georgia", 14, "QF1"), (5, "Texas", 17, "QF2"), "bottom")
    assert _side(_by_slot(advance_winners(games))["CH"]["top"]) == (5, "Texas", None, "SF1")


def test_a_team_named_on_a_stored_row_is_never_overwritten():
    games = [
        _final("FR1", "first_round", 0, (8, "BYU", 31, None), (9, "Indiana", 24, None), "top"),
        _open("QF1", "quarterfinal", 0, (1, "Georgia", None, None), (9, "Indiana", None, "FR1")),
    ]
    assert _by_slot(advance_winners(games))["QF1"]["bottom"]["team"] == "Indiana"


def test_tie_or_unplayed_game_advances_nobody():
    games = [
        _final("FR1", "first_round", 0, (8, "BYU", 0, None), (9, "Indiana", 0, None), None),
        _open("QF1", "quarterfinal", 0, (1, "Georgia", None, None), (None, None, None, "FR1")),
    ]
    assert _by_slot(advance_winners(games))["QF1"]["bottom"]["team"] is None
