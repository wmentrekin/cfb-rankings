"""Tests for T1 (conference records exclude the conference championship game) and T2
(conference champions sort first), from the season-grid-postseason-format work, batch B1.

The conference-record exclusion (T1) had ZERO characterization before this file -- neither the
happy path nor the K1 regression it guards against. Every fixture below is invented; real team
names (Duke, Virginia, the Sun Belt's App State/Coastal Carolina/Troy/Arkansas State) are used
only where a test is reproducing a specific documented live case, never because the win/loss
numbers describe an actual season.

Covers:
  1. Duke 6-2 / Virginia 7-1 for a 2025-shaped ACC fixture (the exact live case
     season-grid-postseason-format requirements verified), and overall win/loss
     records left untouched by the exclusion.
  2. The championship game's winner (Duke) sorts first despite a WORSE displayed conference
     percentage than the team it beat (Virginia) -- K3.
  3. An identified-but-UNPLAYED championship game changes no team's championship_status (the K1
     regression) and crowns no champion, so the conference sorts exactly as it would with no
     knowledge of championships at all.
  4. A champion that lost the EARLIER regular-season head-to-head to the team it is now tied
     with on conference record still sorts first -- K4, the head-to-head grouping fix.
  5. A divisional conference (Sun Belt shape) whose champion has the WORSE in-division record
     leads its own division only; the other division's block is untouched -- K9.
  6. A conference with no identified championship game, mid-season: ordering identical to a
     plain re-sort that has never heard of championships -- AC3.
  7. Independents: no conference record, no championship status, unaffected by any of this --
     AC4.
  8. `_is_champion` never appears anywhere in the published payload -- K10.

Note: tests/test_division_championship_status.py's Sun Belt fixture was deliberately built to
AVOID identifying a championship game (see that file's own comments), so it cannot be reused or
lightly edited for case 5 above -- a fresh fixture that DOES trip
identify_conference_championship_games' "lone game, later than the regular slate" rule is needed.

MUTATION-CHECK LOG (defect injected into a working tree copy of artifacts/schedule.py, target
test re-run to confirm it fails, change reverted -- see the task report for the full table):
  every test function below was checked this way at least once.

Run: python -m pytest tests/ -q
     (or: python tests/test_conference_championship_records.py)
"""
import itertools
import sys

import pytest
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from artifacts import schedule_standings  # noqa: E402
from artifacts.schedule import (  # noqa: E402
    ARMY_NAVY_SLOT_ID,
    CONF_CHAMPIONSHIP_SLOT_ID,
    _build_tiebreak_inputs,
    _exclude_championship_games_from_conf_records,
    _head_to_head_winner,
    _placement_pct,
    _resolve_conference_champions,
    _sort_conference_teams,
    build_schedule_payload,
)

SEASON = 2025
ACC = "ACC"
SUN_BELT = "Sun Belt"

# A Saturday that lands in get_cfb_week's week-0 bucket for the 2025 anchor (Tuesday on/before
# Aug 24, 2025 = Aug 19). Every _row() below defaults week_offset to game_id - 1, so sequential
# game_ids land in sequential, strictly-increasing week buckets up to (and including) the
# week-16 cap -- exactly the "lone game, later than the regular slate" shape
# identify_conference_championship_games looks for, without needing an explicit same-bucket
# trick unless a fixture deliberately wants one (see the no-championship-identified fixture).
_SEASON_START = date(2025, 8, 23)


# ---------------------------------------------------------------------------
# Shared fixture helpers
# ---------------------------------------------------------------------------
def _row(game_id, team, opponent, status, conference, week_offset=None, neutral_site=False):
    """One team-oriented schedule_grid row -- only the columns compute_team_records,
    identify_conference_championship_games and build_schedule_payload actually read."""
    offset = game_id - 1 if week_offset is None else week_offset
    return dict(
        game_id=game_id,
        season=SEASON,
        season_type="regular",
        team=team,
        opponent=opponent,
        conference=conference,
        conference_game=True,
        status=status,
        start_date=(_SEASON_START + timedelta(days=7 * offset)).isoformat() + " 19:00:00",
        home_away="home",
        neutral_site=neutral_site,
    )


def _played(game_id, winner, loser, conference, week_offset=None, neutral_site=False):
    """Both team-oriented rows for one completed conference game."""
    return [
        _row(game_id, winner, loser, "win", conference, week_offset=week_offset, neutral_site=neutral_site),
        _row(game_id, loser, winner, "loss", conference, week_offset=week_offset, neutral_site=neutral_site),
    ]


def _scheduled(game_id, team_a, team_b, conference, week_offset=None, neutral_site=False):
    """Both team-oriented rows for a not-yet-played conference game (status='upcoming')."""
    return [
        _row(game_id, team_a, team_b, "upcoming", conference, week_offset=week_offset, neutral_site=neutral_site),
        _row(game_id, team_b, team_a, "upcoming", conference, week_offset=week_offset, neutral_site=neutral_site),
    ]


def _teams_meta(teams, conference, divisions=None):
    divisions = divisions or {}
    return {t: {"conference": conference, "division": divisions.get(t), "logos": None} for t in teams}


def _conf_entries(payload, display_name):
    for conf in payload["conferences"]:
        if conf["name"] == display_name:
            return conf["teams"]
    raise AssertionError(
        f"{display_name!r} not present in payload conferences: "
        f"{[c['name'] for c in payload['conferences']]}"
    )


def _conf_names(payload, display_name):
    return [e["team"] for e in _conf_entries(payload, display_name)]


def _cell(entry, slot_id):
    return next(w for w in entry["weeks"] if w["slot_id"] == slot_id)


# ---------------------------------------------------------------------------
# Cases 1 & 2: the live Duke/Virginia 2025 case (T1's exclusion, T2's champion sort)
# ---------------------------------------------------------------------------
# 8 lightly-used opponents. Their own records are never asserted on -- they exist only to give
# Duke and Virginia their 8-game non-championship conference slates each, and to satisfy
# identify_conference_championship_games' >=4-distinct-member gate.
_FILLERS = [f"ACC Filler {i}" for i in range(1, 9)]


def _duke_virginia_2025_rows():
    """
    A 2025-shaped ACC fixture reproducing the exact live case
    season-grid-postseason-format requirements verified: Duke and Virginia each play
    an 8-game non-championship conference slate, then meet in the ACC title game (game_id 17,
    alone in the latest week bucket), which Duke wins.

    Duke's other 8 games: 6-2. Virginia's other 8 games: 7-1. Counting the championship game
    (today's bug), both read 7-2 -- exactly "Both teams currently show 7-2 in conference" from
    the requirements. Excluding it (T1) must give Duke 6-2, Virginia 7-1, while each team's
    OVERALL record (which does count the championship game) stays 7-2.
    """
    rows = []
    game_id = 1
    # Duke: 6 wins (vs Filler 1-6), then 2 losses (vs Filler 7-8).
    for opponent in _FILLERS[:6]:
        rows += _played(game_id, "Duke", opponent, ACC)
        game_id += 1
    for opponent in _FILLERS[6:]:
        rows += _played(game_id, opponent, "Duke", ACC)
        game_id += 1
    # Virginia: 7 wins (vs Filler 1-7), then 1 loss (vs Filler 8).
    for opponent in _FILLERS[:7]:
        rows += _played(game_id, "Virginia", opponent, ACC)
        game_id += 1
    rows += _played(game_id, _FILLERS[7], "Virginia", ACC)
    game_id += 1
    # ACC Championship: Duke over Virginia, neutral site -- alone in the latest week bucket.
    rows += _played(game_id, "Duke", "Virginia", ACC, neutral_site=True)
    return rows


def _duke_virginia_teams_meta():
    return _teams_meta(["Duke", "Virginia"] + _FILLERS, ACC)


def test_duke_virginia_2025_conf_record_excludes_championship_game():
    rows = _duke_virginia_2025_rows()
    payload = build_schedule_payload(rows, _duke_virginia_teams_meta(), SEASON)
    entries = {e["team"]: e for e in _conf_entries(payload, "ACC")}

    assert entries["Duke"]["conf_record"] == {"wins": 6, "losses": 2}, entries["Duke"]["conf_record"]
    assert entries["Virginia"]["conf_record"] == {"wins": 7, "losses": 1}, entries["Virginia"]["conf_record"]

    # Overall win/loss must be untouched by the exclusion -- both are 7-2 including the
    # championship game, matching the live 2025 numbers exactly.
    assert entries["Duke"]["record"] == {"wins": 7, "losses": 2}, entries["Duke"]["record"]
    assert entries["Virginia"]["record"] == {"wins": 7, "losses": 2}, entries["Virginia"]["record"]


def test_champion_sorts_above_better_conference_record():
    """K3/AC1: Duke -- the actual game's winner -- must sort above Virginia despite Virginia's
    better DISPLAYED conference percentage (7-1 = .875 vs Duke's 6-2 = .750), because Duke is
    the identified championship game's resolved winner."""
    rows = _duke_virginia_2025_rows()
    payload = build_schedule_payload(rows, _duke_virginia_teams_meta(), SEASON)
    names = _conf_names(payload, "ACC")

    assert names.index("Duke") < names.index("Virginia"), names


# ---------------------------------------------------------------------------
# Case 3: identified-but-UNPLAYED championship game (the K1 regression)
# ---------------------------------------------------------------------------
_K1_FILLERS = [f"K1 Filler {i}" for i in range(1, 15)]


def _k1_unplayed_championship_rows():
    """
    Boundary-exact regression fixture for K1. Duke and Virginia are the ACC's two unbeaten
    teams (3-0 conference, 1 game left -- the still-UNPLAYED ACC championship against each
    other). TeamC and TeamD have ALREADY banked 4 conference wins apiece with none left to play.

    Chosen so the CORRECT math sits exactly on the elimination boundary:
        B_Duke = W_Duke + R_Duke = 3 + 1 = 4; the 2nd-highest OTHER banked-win total in the
        4-team pool is also 4 (TeamC and TeamD) -- 4 < 4 is False, so Duke/Virginia are
        correctly "possible", never eliminated.
    The K1 bug (excluding the still-unplayed championship row from the TALLY compute_standings
    feeds compute_conference_championship_status, instead of only from the DISPLAYED conf_record
    afterward) would shrink R_Duke/R_Virginia to 0, making B_Duke = 3 < 4 -- wrongly
    "Eliminated", during championship week, exactly the defect K1 exists to prevent.

    Because Duke and Virginia are themselves playing in the identified game, their OWN
    conf-championship cell renders the real (still-upcoming) game, not a computed status -- so
    TeamC/TeamD, bystanders who are NOT in the game, are what actually surface the regression:
    the bug shrinks Duke/Virginia's best-case win total from 4 to 3, which flips TeamC/TeamD
    from correctly "possible" to a premature "clinched" (nobody else can reach their own banked
    4 wins once Duke/Virginia can supposedly no longer reach it either).
    """
    rows = []
    game_id = 1
    for opponent in _K1_FILLERS[0:3]:
        rows += _played(game_id, "Duke", opponent, ACC)
        game_id += 1
    for opponent in _K1_FILLERS[3:6]:
        rows += _played(game_id, "Virginia", opponent, ACC)
        game_id += 1
    for opponent in _K1_FILLERS[6:10]:
        rows += _played(game_id, "TeamC", opponent, ACC)
        game_id += 1
    for opponent in _K1_FILLERS[10:14]:
        rows += _played(game_id, "TeamD", opponent, ACC)
        game_id += 1
    # The ACC championship: NOT yet played. identify_conference_championship_games does not
    # gate on status, so this is still identified (alone in the latest week bucket).
    rows += _scheduled(game_id, "Duke", "Virginia", ACC)
    return rows


def _k1_teams_meta():
    return _teams_meta(["Duke", "Virginia", "TeamC", "TeamD"] + _K1_FILLERS, ACC)


def test_identified_but_unplayed_championship_game_does_not_change_status():
    rows = _k1_unplayed_championship_rows()

    # The math itself, independent of schedule.py's wiring: compute_standings must see the
    # UNMODIFIED rows (the still-unplayed championship game counted normally in
    # conf_games_remaining), so nobody in the pool is wrongly eliminated or prematurely clinched.
    direct = schedule_standings.compute_standings(rows, SEASON)
    for team in ("Duke", "Virginia", "TeamC", "TeamD"):
        assert direct[team]["championship_status"] == "possible", (team, direct[team])

    payload = build_schedule_payload(rows, _k1_teams_meta(), SEASON)
    entries = {e["team"]: e for e in _conf_entries(payload, "ACC")}

    # Fix-cycle-1: pin the DISPLAYED conf_record itself, not just championship_status -- an
    # unplayed championship game must leave conf_record identical to what compute_standings
    # produced, for both participants. Widening the win/loss gate in
    # _exclude_championship_games_from_conf_records to also match status='upcoming' passed every
    # existing assertion in this test (championship_status alone doesn't catch it) while actually
    # producing a negative loss count, e.g. {"wins": 3, "losses": -1}, during championship week.
    for team in ("Duke", "Virginia"):
        assert entries[team]["conf_record"] == direct[team]["conf_record"], (team, entries[team]["conf_record"])
        assert entries[team]["conf_record"] == {"wins": 3, "losses": 0}, entries[team]["conf_record"]

    # Duke/Virginia are playing IN the identified game, so their own cell is the real
    # (still-upcoming) game, not a placeholder status.
    assert _cell(entries["Duke"], CONF_CHAMPIONSHIP_SLOT_ID)["status"] == "upcoming"
    assert _cell(entries["Virginia"], CONF_CHAMPIONSHIP_SLOT_ID)["status"] == "upcoming"

    # TeamC/TeamD are the bystanders that actually surface the K1 regression (see the fixture's
    # docstring): they must still read "possible", never a premature "clinched".
    assert _cell(entries["TeamC"], CONF_CHAMPIONSHIP_SLOT_ID)["status"] == "possible", \
        _cell(entries["TeamC"], CONF_CHAMPIONSHIP_SLOT_ID)
    assert _cell(entries["TeamD"], CONF_CHAMPIONSHIP_SLOT_ID)["status"] == "possible", \
        _cell(entries["TeamD"], CONF_CHAMPIONSHIP_SLOT_ID)

    # K3: an identified-but-unplayed game crowns no champion, so the conference sorts exactly as
    # a re-sort that has never heard of championships would.
    #
    # T4: the baseline must be re-sorted through the SAME tiebreaker inputs the payload path
    # uses, so that championship status is the only variable between the two. Calling
    # _sort_conference_teams bare here would compare the ACC's configured procedure against the
    # pre-engine ordering and fail on that difference instead -- which is a real difference, and
    # the right one: all four of TeamC (4-0), TeamD (4-0), Duke (3-0) and Virginia (3-0) are at
    # conference 1.000, so they form ONE tied group of four. The pre-engine path had no
    # multi-team procedure, fell through to team name, and put Duke first; the engine's fallback
    # applies the larger-record-wins rule and puts the two 4-0 teams ahead of the two 3-0 ones.
    baseline_entries = [
        {"team": e["team"], "record": e["record"], "conf_record": e["conf_record"],
         "rank": e.get("rank")}
        for e in entries.values()
    ]
    baseline_tiebreak = _build_tiebreak_inputs(ACC, baseline_entries, SEASON, None)
    baseline_order = [
        e["team"]
        for e in _sort_conference_teams(baseline_entries, rows, SEASON, None, baseline_tiebreak)
    ]
    assert _conf_names(payload, "ACC") == baseline_order
    # And pin the consequence above, so a regression to name-ordering inside one tied group
    # cannot pass this test by making both sides equally wrong.
    assert baseline_order[:4] == ["TeamC", "TeamD", "Duke", "Virginia"], baseline_order[:4]


def test_exclude_championship_games_ignores_a_non_conference_game_row():
    """Fix-cycle-1 hardening: _exclude_championship_games_from_conf_records now also requires
    conference_game=True on the row itself, duplicating the invariant
    identify_conference_championship_games already enforces when it builds champ_game_ids.
    Structurally unreachable through the real pipeline today (every row sharing a champ_game_ids
    game_id already IS a conference game, since both perspectives of one game share a
    conference_game value) -- so exercised directly against the function, the only way to
    construct the case: a row that shares a champ_game_ids game_id but carries
    conference_game=False must not be subtracted."""
    standings = {"Duke": {"conf_record": {"wins": 5, "losses": 1}}}
    rows = [dict(season=SEASON, game_id=99, team="Duke", status="win", conference_game=False)]
    _exclude_championship_games_from_conf_records(standings, rows, SEASON, {99})
    assert standings["Duke"]["conf_record"] == {"wins": 5, "losses": 1}


def test_resolve_conference_champions_warns_on_a_shared_game_id_collision(caplog):
    """Fix-cycle-1 hardening: champ_games_by_conf (Dict[conference -> game_id]) inverted into
    Dict[game_id -> conference] is silently LOSSY if two different conferences were ever
    identified against the SAME game_id -- should be structurally impossible (a conference_game
    row belongs to exactly one conference), but every neighbouring 'shouldn't happen' case in
    this file logs rather than silently proceeding. Exercised directly against the function,
    since the real pipeline cannot construct this input."""
    champ_games_by_conf = {"ACC": 1, "SEC": 1}
    rows = [dict(season=SEASON, game_id=1, team="Duke", status="win")]
    with caplog.at_level("WARNING"):
        champions = _resolve_conference_champions(champ_games_by_conf, rows, SEASON)
    assert any("shared" in record.getMessage() for record in caplog.records), caplog.records
    # Only one conference actually gets a champion out of this -- the drop itself is not fixed,
    # only now logged, per the coordinator's explicit ask.
    assert len(champions) == 1


# ---------------------------------------------------------------------------
# Case 4: champion tied with, and previously beaten by, the same team (K4)
# ---------------------------------------------------------------------------
def _k4_head_to_head_rows():
    """
    Alpha and Beta meet TWICE: an earlier regular-season game Beta wins, and later the ACC
    championship (alone in the latest bucket), which Alpha wins -- making Alpha the champion.
    Gamma and Delta exist ONLY to give Alpha a compensating win and Beta a compensating loss (so
    their DISPLAYED, post-exclusion conference records tie at 1-1) and to satisfy
    identify_conference_championship_games' >=4-distinct-member gate. They are deliberately left
    OUT of teams_meta (see _k4_teams_meta) so they never become their own sorted ACC entries,
    keeping Alpha and Beta the only two rows in the conference and therefore guaranteed adjacent
    after sorting -- which is what actually exercises the head-to-head grouping logic below.
    """
    rows = []
    rows += _played(1, "Beta", "Alpha", ACC)         # earlier regular-season meeting: Beta wins
    rows += _played(2, "Alpha", "Gamma", ACC)         # Alpha's compensating win
    rows += _played(3, "Delta", "Beta", ACC)          # Beta's compensating loss
    # ACC Championship: Alpha over Beta -- alone in the latest bucket.
    rows += _played(4, "Alpha", "Beta", ACC, neutral_site=True)
    return rows


def _k4_teams_meta():
    # Deliberately Alpha/Beta only -- see the fixture's docstring.
    return _teams_meta(["Alpha", "Beta"], ACC)


def test_champion_not_swapped_below_team_that_beat_it_head_to_head():
    rows = _k4_head_to_head_rows()
    payload = build_schedule_payload(rows, _k4_teams_meta(), SEASON)
    entries = {e["team"]: e for e in _conf_entries(payload, "ACC")}

    # Sanity-check the tie the test depends on.
    assert entries["Alpha"]["conf_record"] == {"wins": 1, "losses": 1}, entries["Alpha"]["conf_record"]
    assert entries["Beta"]["conf_record"] == {"wins": 1, "losses": 1}, entries["Beta"]["conf_record"]

    names = _conf_names(payload, "ACC")
    assert names == ["Alpha", "Beta"], (
        f"got {names}. Alpha is the actual champion (it won the LATER championship meeting) and "
        "must sort first despite Beta having won their EARLIER regular-season meeting. If this "
        "reads ['Beta', 'Alpha'] instead, the head-to-head tiebreak grouped a champion with a "
        "team tied on conference record without also requiring matching _is_champion (K4), and "
        "the group-of-two swap fired on their earlier meeting -- silently undoing the "
        "champion-first rule from the sort key above it."
    )


# ---------------------------------------------------------------------------
# Case 4b: _is_champion in the grouping key can split a three-way tie the pure-percentage
# grouping would otherwise protect (fix-cycle-1: documented in _sort_conference_teams, pinned
# here -- see the long comment there for the full mechanics).
# ---------------------------------------------------------------------------
def _three_way_tie_entries(champion_team=None):
    """A, B, C all tied 1-1 in conference record -- a group of exactly THREE on conf_pct, which
    _sort_conference_teams' grouping normally protects from the head-to-head swap (the swap only
    fires on a group of exactly two). champion_team, if given, marks one of them _is_champion."""
    return [
        {"team": t, "record": {"wins": 1, "losses": 1}, "conf_record": {"wins": 1, "losses": 1},
         "_is_champion": (t == champion_team)}
        for t in ("A", "B", "C")
    ]


def _three_way_tie_rows():
    # The only meeting _sort_conference_teams' head-to-head tiebreak can see: B beat A,
    # head-to-head, in a regular-season conference game.
    return _played(1, "B", "A", ACC)


def test_three_way_tie_with_no_champion_sorts_by_name_not_head_to_head():
    """Baseline: with no champion, all three group together (three-way, not two), so the
    B-beat-A head-to-head result never gets a chance to fire -- falls back to name order."""
    entries = _three_way_tie_entries()
    rows = _three_way_tie_rows()
    sorted_teams = [e["team"] for e in _sort_conference_teams(entries, rows, SEASON)]
    assert sorted_teams == ["A", "B", "C"], sorted_teams


def test_three_way_tie_with_a_champion_splits_the_group_and_exposes_head_to_head():
    """C as champion sorts first, alone (a unique True never groups with a False). That leaves
    A and B -- the two it excludes from its own group -- as a group of exactly two, which
    re-enables THEIR head-to-head swap: B beat A, so B now sorts above A. Different final order
    from the no-champion baseline above, from the SAME underlying record and head-to-head
    result -- a direct, documented consequence of narrowing the grouping key (see the comment in
    _sort_conference_teams), not a bug in the champion-first rule itself."""
    entries = _three_way_tie_entries(champion_team="C")
    rows = _three_way_tie_rows()
    sorted_teams = [e["team"] for e in _sort_conference_teams(entries, rows, SEASON)]
    assert sorted_teams == ["C", "B", "A"], sorted_teams


# ---------------------------------------------------------------------------
# Case 5: divisional champion leads only its own division (K9)
# ---------------------------------------------------------------------------
_EAST = ["App State", "Coastal Carolina"]
_WEST = ["Troy", "Arkansas State"]
_SUN_BELT_DIVISIONS = {**{t: "East" for t in _EAST}, **{t: "West" for t in _WEST}}


def _sun_belt_divisional_champion_rows():
    """
    A minimal Sun Belt fixture where the WEST champion (Troy) has the WORSE in-division record
    of the two West teams -- Arkansas State actually beat Troy in the regular season -- yet Troy
    is the team that wins the later championship game outright. This isolates K9: the champion
    tier must promote Troy to the top of its OWN division (West) only, while the East block
    (App State, Coastal Carolina) is untouched and still precedes West entirely -- the division
    enumeration/concatenation itself is out of scope for this batch, and this fixture would fail
    loudly if anything hoisted Troy above the East block instead of just to the top of West.
    """
    rows = []
    rows += _played(1, "App State", "Coastal Carolina", SUN_BELT)   # East, non-championship
    rows += _played(2, "Arkansas State", "Troy", SUN_BELT)          # West, non-championship
    # Sun Belt Championship: Troy (West) over App State (East) -- alone in the latest bucket.
    rows += _played(3, "Troy", "App State", SUN_BELT, neutral_site=True)
    return rows


def _sun_belt_teams_meta():
    return _teams_meta(_EAST + _WEST, SUN_BELT, divisions=_SUN_BELT_DIVISIONS)


def test_divisional_champion_leads_only_its_own_division():
    rows = _sun_belt_divisional_champion_rows()
    payload = build_schedule_payload(rows, _sun_belt_teams_meta(), SEASON)
    entries = {e["team"]: e for e in _conf_entries(payload, "SBC")}

    # Sanity-check the reversal the test depends on: Troy's DISPLAYED record is worse than
    # Arkansas State's, so if Troy still leads West it can only be because it is the champion.
    assert entries["Troy"]["conf_record"] == {"wins": 0, "losses": 1}, entries["Troy"]["conf_record"]
    assert entries["Arkansas State"]["conf_record"] == {"wins": 1, "losses": 0}, \
        entries["Arkansas State"]["conf_record"]

    names = _conf_names(payload, "SBC")
    assert names == ["App State", "Coastal Carolina", "Troy", "Arkansas State"], (
        f"got {names}. Expected the untouched East block (App State, Coastal Carolina) first, "
        "then the West block with Troy -- the actual champion, despite the worse in-division "
        "record -- leading it (K9): a divisional champion sorts first within its OWN division "
        "only, never hoisted above the other division's block."
    )


# ---------------------------------------------------------------------------
# Case 6: no identified championship game, in-progress season (AC3)
# ---------------------------------------------------------------------------
def _no_championship_identified_rows():
    """
    The shape identify_conference_championship_games is built to reject: the latest week bucket
    holds TWO distinct games (a make-up game sharing the weekend, or -- more commonly -- an
    in-progress season where nothing has separated out yet), so nothing is identified and the
    conference must sort exactly as it always has.
    """
    rows = []
    rows += _played(1, "A", "B", ACC)
    rows += _played(2, "C", "D", ACC)
    rows += _played(3, "A", "C", ACC)
    rows += _played(4, "B", "D", ACC, week_offset=2)  # deliberately shares game 3's bucket
    return rows


def test_conference_with_no_identified_championship_game_sorts_unchanged():
    rows = _no_championship_identified_rows()
    teams_meta = _teams_meta(["A", "B", "C", "D"], ACC)

    payload = build_schedule_payload(rows, teams_meta, SEASON)

    # No exclusion should have applied at all -- these are the raw, un-adjusted tallies.
    entries = {e["team"]: e for e in _conf_entries(payload, "ACC")}
    assert entries["A"]["conf_record"] == {"wins": 2, "losses": 0}
    assert entries["B"]["conf_record"] == {"wins": 1, "losses": 1}
    assert entries["C"]["conf_record"] == {"wins": 1, "losses": 1}
    assert entries["D"]["conf_record"] == {"wins": 0, "losses": 2}

    # Byte-identical to a sort that has never heard of championships: rebuild the same entries
    # WITHOUT an _is_champion key at all (exactly the pre-T2 shape) and re-sort independently.
    baseline = [
        {"team": e["team"], "record": e["record"], "conf_record": e["conf_record"]}
        for e in _conf_entries(payload, "ACC")
    ]
    baseline_order = [e["team"] for e in _sort_conference_teams(baseline, rows, SEASON)]
    assert _conf_names(payload, "ACC") == baseline_order == ["A", "B", "C", "D"]


# ---------------------------------------------------------------------------
# Case 7: Independents unaffected (AC4)
# ---------------------------------------------------------------------------
def _independents_rows():
    def _indep_row(game_id, team, opponent, status, week_offset):
        return dict(
            game_id=game_id,
            season=SEASON,
            season_type="regular",
            team=team,
            opponent=opponent,
            conference=schedule_standings.INDEPENDENT_CONFERENCE_VALUE,
            conference_game=False,
            status=status,
            start_date=(_SEASON_START + timedelta(days=7 * week_offset)).isoformat() + " 19:00:00",
            home_away="home",
            neutral_site=False,
        )

    return [
        _indep_row(1, "Indy Alpha", "Opponent X", "win", 0),
        _indep_row(2, "Indy Alpha", "Opponent Y", "win", 1),
        _indep_row(3, "Indy Beta", "Opponent Z", "loss", 0),
        _indep_row(4, "Indy Beta", "Opponent W", "loss", 1),
    ]


def test_independents_unaffected():
    rows = _independents_rows()
    teams_meta = _teams_meta(
        ["Indy Alpha", "Indy Beta"], schedule_standings.INDEPENDENT_CONFERENCE_VALUE
    )

    payload = build_schedule_payload(rows, teams_meta, SEASON)
    entries = {e["team"]: e for e in _conf_entries(payload, "FBS Independent")}

    assert entries["Indy Alpha"]["conf_record"] is None
    assert entries["Indy Beta"]["conf_record"] is None
    # No qualifying/divisional conference ever claims Independents, so championship_status is
    # always None, which renders as the plain 'bye' placeholder for that column.
    assert _cell(entries["Indy Alpha"], CONF_CHAMPIONSHIP_SLOT_ID)["status"] == "bye"
    assert _cell(entries["Indy Beta"], CONF_CHAMPIONSHIP_SLOT_ID)["status"] == "bye"

    names = _conf_names(payload, "FBS Independent")
    assert names == ["Indy Alpha", "Indy Beta"], (
        f"got {names}. Independents (2-0 and 0-2 overall) must still sort purely by overall "
        "record, exactly as before this batch."
    )

    # Defensive unit check on the T1 exclusion helper directly: even if a champion game_id were
    # -- incorrectly -- ever passed in for a team with no conference record at all, it must
    # never crash trying to subtract from a None conf_record.
    standings = {"Indy Alpha": {"conf_record": None}}
    _exclude_championship_games_from_conf_records(standings, rows, SEASON, champ_game_ids={1})
    assert standings["Indy Alpha"]["conf_record"] is None


# ---------------------------------------------------------------------------
# Case 8: _is_champion never leaks into the published payload (K10)
# ---------------------------------------------------------------------------
def _find_underscore_keys(obj, path=""):
    """Recursively collect every dict key starting with '_' anywhere in `obj`, with a path for
    a useful failure message. The published payload must contain none -- every underscore-
    prefixed field (_placement_pct, _conf_pct, _conf_played, _tier, _is_champion, _is_ccg_loser)
    is scratch state that
    _sort_conference_teams strips before its entries are returned."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_path = f"{path}.{k}" if path else str(k)
            if isinstance(k, str) and k.startswith("_"):
                found.append(key_path)
            found += _find_underscore_keys(v, key_path)
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            found += _find_underscore_keys(v, f"{path}[{idx}]")
    return found


def test_is_champion_absent_from_published_payload():
    rows = _duke_virginia_2025_rows()
    payload = build_schedule_payload(rows, _duke_virginia_teams_meta(), SEASON)

    leaked = _find_underscore_keys(payload)
    assert leaked == [], (
        f"internal scratch field(s) leaked into the published payload: {leaked}. K10: "
        "_is_champion (and its neighbors _conf_pct/_conf_played/_placement_pct/_tier) are scratch state "
        "and must be popped/deleted before _sort_conference_teams returns its entries."
    )


# ---------------------------------------------------------------------------
# T2/K8: _head_to_head_winner direct tests -- the tallying fix for a split series.
# ---------------------------------------------------------------------------
def test_head_to_head_1_1_split_returns_none():
    """A split series is a WASH, not a tiebreak -- the exact defect (issue 7) this task fixes."""
    rows = _played(1, "Alpha", "Beta", ACC) + _played(2, "Beta", "Alpha", ACC)
    assert _head_to_head_winner(rows, SEASON, "Alpha", "Beta") is None


def test_head_to_head_2_2_split_returns_none():
    rows = (
        _played(1, "Alpha", "Beta", ACC)
        + _played(2, "Beta", "Alpha", ACC)
        + _played(3, "Alpha", "Beta", ACC)
        + _played(4, "Beta", "Alpha", ACC)
    )
    assert _head_to_head_winner(rows, SEASON, "Alpha", "Beta") is None


def test_head_to_head_2_0_sweep_returns_the_winner():
    rows = _played(1, "Alpha", "Beta", ACC) + _played(2, "Alpha", "Beta", ACC)
    assert _head_to_head_winner(rows, SEASON, "Alpha", "Beta") == "Alpha"
    # Order of the two teams passed in must not matter.
    assert _head_to_head_winner(rows, SEASON, "Beta", "Alpha") == "Alpha"


def test_head_to_head_no_meeting_returns_none():
    rows = _played(1, "Alpha", "Gamma", ACC) + _played(2, "Beta", "Delta", ACC)
    assert _head_to_head_winner(rows, SEASON, "Alpha", "Beta") is None


def test_head_to_head_single_meeting_counted_once_not_twice():
    """K8's actual trap: every played game contributes TWO team-oriented rows sharing one
    game_id. A single meeting must be tallied ONCE, not read as a 2-0 sweep."""
    rows = _played(1, "Alpha", "Beta", ACC)  # one game: Alpha's win row + Beta's loss row
    assert _head_to_head_winner(rows, SEASON, "Alpha", "Beta") == "Alpha"

    # Proof it wasn't double-counted: dropping Beta's own-perspective row (the one a correct
    # implementation never needed in the first place) must not change the outcome. If the
    # winner had depended on tallying wins_a=1 from Alpha's row AND wins_b(as a loss for
    # Alpha)=... this assertion isolates that only Alpha's own-perspective row ever mattered.
    only_alpha_perspective = [r for r in rows if r["team"] == "Alpha"]
    assert _head_to_head_winner(only_alpha_perspective, SEASON, "Alpha", "Beta") == "Alpha"


# ---------------------------------------------------------------------------
# T2/K5: a CCG LOSER (tier 1) tied with, and previously beaten by, a non-participant (tier 0)
# must not be swapped below it -- the loser-tier analog of the champion test above (K4), pinning
# that the head-to-head grouping predicate keys on _tier, not _is_champion.
# ---------------------------------------------------------------------------
def _k4_loser_tier_rows():
    """Gamma wins the ACC championship against Alpha, making Alpha the CCG LOSER (tier 1), not
    the champion. Beta ties Alpha 1-1 on (post-exclusion) conference record and beat it EARLIER
    in the regular season. Eta/Theta/Iota are fillers (Alpha's/Beta's/Gamma's compensating
    results) left OUT of teams_meta, same trick as _k4_head_to_head_rows, both to satisfy
    identify_conference_championship_games' >=4-distinct-member gate and to keep Alpha and Beta
    the only two teams_meta entries so they are guaranteed adjacent after sorting."""
    rows = []
    rows += _played(1, "Beta", "Alpha", ACC)   # earlier regular-season meeting: Beta wins
    rows += _played(2, "Alpha", "Eta", ACC)    # Alpha's compensating win
    rows += _played(3, "Theta", "Beta", ACC)   # Beta's compensating loss
    rows += _played(4, "Gamma", "Iota", ACC)   # Gamma's own conference involvement (unrelated)
    # ACC Championship: Gamma over Alpha -- alone in the latest bucket.
    rows += _played(5, "Gamma", "Alpha", ACC, neutral_site=True)
    return rows


def _k4_loser_tier_teams_meta():
    # Deliberately Alpha/Beta only -- see the fixture's docstring.
    return _teams_meta(["Alpha", "Beta"], ACC)


def test_ccg_loser_not_swapped_below_team_that_beat_it_head_to_head():
    rows = _k4_loser_tier_rows()
    payload = build_schedule_payload(rows, _k4_loser_tier_teams_meta(), SEASON)
    entries = {e["team"]: e for e in _conf_entries(payload, "ACC")}

    # Sanity-check the tie the test depends on.
    assert entries["Alpha"]["conf_record"] == {"wins": 1, "losses": 1}, entries["Alpha"]["conf_record"]
    assert entries["Beta"]["conf_record"] == {"wins": 1, "losses": 1}, entries["Beta"]["conf_record"]

    names = _conf_names(payload, "ACC")
    assert names == ["Alpha", "Beta"], (
        f"got {names}. Alpha is the CCG LOSER (tier 1) and must sort above Beta (tier 0) despite "
        "Beta having won their EARLIER regular-season meeting. If this reads ['Beta', 'Alpha'] "
        "instead, the head-to-head grouping predicate keyed on _is_champion instead of _tier "
        "(K5): Alpha is not a champion, so it would have grouped with Beta (both False) and the "
        "swap would have fired on their earlier meeting, silently undoing the loser-tier rule."
    )


# ---------------------------------------------------------------------------
# T2/K6: _placement_pct direct tests. These matter as their OWN tests, not just via the
# sort-order tests below: placement pct only changes an ORDER when two teams differ on it
# while tied on conference pct, so a fixture that happens to separate its teams earlier in
# the key would let a broken _placement_pct pass unnoticed. Exercised directly against the
# function so its arithmetic is pinned independently of any particular fixture's shape.
# ---------------------------------------------------------------------------
def test_placement_pct_excludes_postseason_rows():
    entry = {"team": "Team", "record": {"wins": 10, "losses": 3}}
    rows = [dict(season=SEASON, team="Team", season_type="postseason", status="loss", game_id=201)]
    # (10, 3) displayed, minus the 1 postseason loss found in `rows` -> (10, 2).
    assert _placement_pct(entry, rows, SEASON, champ_game_ids=set()) == 10 / 12


def test_placement_pct_excludes_the_identified_championship_game():
    entry = {"team": "Team", "record": {"wins": 10, "losses": 3}}
    rows = [dict(season=SEASON, team="Team", season_type="regular", status="win", game_id=99)]
    # (10, 3) displayed, minus the 1 championship-game win (game_id 99 is in champ_game_ids)
    # -> (9, 3). Deliberately season_type='regular' (a CCG always is) so this cannot pass merely
    # because of the postseason branch above.
    assert _placement_pct(entry, rows, SEASON, champ_game_ids={99}) == 9 / 12


def test_placement_pct_clamps_at_zero_on_an_inconsistent_entry():
    """PR #16 review finding. The subtraction trusts that entry["record"] already counts every
    row this function can find -- true of compute_team_records in the real pipeline, not true
    of a hand-built entry. Without the clamp this returns -0.5, which sorts a team BELOW a
    genuine 0.000 team instead of above it: a silently wrong ORDER, the exact failure class
    _placement_pct exists to fix."""
    entry = {"team": "Team", "record": {"wins": 1, "losses": 3}}
    rows = [
        dict(season=SEASON, team="Team", season_type="postseason", status="win", game_id=1),
        dict(season=SEASON, team="Team", season_type="postseason", status="win", game_id=2),
    ]
    # 1 - 2 = -1 wins before clamping; 3 losses survive untouched.
    pct = _placement_pct(entry, rows, SEASON, champ_game_ids=set())
    assert pct == 0.0, pct
    assert pct >= 0.0


def test_placement_pct_no_counted_games_uses_0_5_sentinel():
    entry = {"team": "Team", "record": {"wins": 1, "losses": 0}}
    # The team's only game is the championship game itself -- once excluded, 0 counted games.
    rows = [dict(season=SEASON, team="Team", season_type="regular", status="win", game_id=1)]
    assert _placement_pct(entry, rows, SEASON, champ_game_ids={1}) == 0.5


# ---------------------------------------------------------------------------
# T2/K4-K8: the full 2025 SEC shape -- champion, CCG loser, then the remaining teams by
# conference record with tiebreakers (issue 4), verified against the exact live 2025 numbers.
# This fixture is the one that distinguishes the two candidate tiebreak orders, so it is worth
# stating what it proves. Placement win% is compared BEFORE model rank (see the long comment
# above _sort_conference_teams): Oklahoma and Vanderbilt tie at .833 placement (post-bowl
# exclusion) while Texas sits at .75, so Texas sorts last despite ranking 11 to Vanderbilt's 14.
# A rank-first key would instead produce Oklahoma, Texas, Vanderbilt, promoting a 9-3 team over
# a 10-2 one on rating alone. Rank still decides Ole Miss over Texas A&M, who are tied on BOTH
# conference and placement record and never played -- the exhausted case rank exists for.
# ---------------------------------------------------------------------------
_SEC = "SEC"
_SEC_TEAMS = ["Georgia", "Alabama", "Ole Miss", "Texas A&M", "Oklahoma", "Texas", "Vanderbilt"]
_SEC_RANKS = {
    "Georgia": 5, "Ole Miss": 6, "Texas A&M": 8, "Oklahoma": 10, "Texas": 11, "Alabama": 12,
    "Vanderbilt": 14,
}


def _sec_single_row(game_id, team, opponent, status, conference_game, season_type, week_offset,
                    neutral_site=False, notes=None):
    """One team-oriented row against a unique filler opponent never added to teams_meta -- same
    trick as _row()/_played() above, extended with an explicit season_type so postseason rows
    can be built directly (the shared _row() helper always hardcodes season_type='regular')."""
    return dict(
        game_id=game_id,
        season=SEASON,
        season_type=season_type,
        team=team,
        opponent=opponent,
        conference=_SEC,
        conference_game=conference_game,
        status=status,
        start_date=(_SEASON_START + timedelta(days=7 * week_offset)).isoformat() + " 19:00:00",
        home_away="home",
        neutral_site=neutral_site,
        notes=notes,
    )


def _sec_conf_block(game_id_iter, team, wins, losses):
    """`wins` + `losses` conference games at weeks 0..(wins+losses-1) -- a normal regular slate
    with several teams' games sharing each early bucket, which identify_conference_championship_
    games never inspects (only the LATEST bucket matters)."""
    rows = []
    week = 0
    for w in range(wins):
        rows.append(_sec_single_row(next(game_id_iter), team, f"{team} Conf W{w}", "win", True, "regular", week))
        week += 1
    for l in range(losses):
        rows.append(_sec_single_row(next(game_id_iter), team, f"{team} Conf L{l}", "loss", True, "regular", week))
        week += 1
    return rows


def _sec_rest_block(game_id_iter, team, start_week, nonconf_w, nonconf_l, post_w, post_l):
    """Non-conference regular-season games, then postseason games, starting at `start_week`."""
    rows = []
    week = start_week
    for w in range(nonconf_w):
        rows.append(_sec_single_row(next(game_id_iter), team, f"{team} NonConf W{w}", "win", False, "regular", week))
        week += 1
    for l in range(nonconf_l):
        rows.append(_sec_single_row(next(game_id_iter), team, f"{team} NonConf L{l}", "loss", False, "regular", week))
        week += 1
    for w in range(post_w):
        rows.append(_sec_single_row(next(game_id_iter), team, f"{team} Bowl W{w}", "win", False, "postseason", week))
        week += 1
    for l in range(post_l):
        rows.append(_sec_single_row(next(game_id_iter), team, f"{team} Bowl L{l}", "loss", False, "postseason", week))
        week += 1
    return rows


# The two shapes CFBD has emitted for a conference championship game. Both must produce the
# same standings, and the SEC fixture below is built under each in turn -- see the docstring on
# test_2025_sec_seven_team_standings_order for why running only one of them is not enough.
_LEGACY_SHAPE = {"conference_game": True, "notes": None}
_CFBD_2025_SHAPE = {"conference_game": False, "notes": "SEC Championship"}


def _sec_seven_team_rows(ccg_shape=_LEGACY_SHAPE):
    game_id_iter = itertools.count(1)
    rows = []

    # Conference slate: 8 games each, weeks 0-7.
    rows += _sec_conf_block(game_id_iter, "Georgia", 7, 1)
    rows += _sec_conf_block(game_id_iter, "Alabama", 7, 1)
    rows += _sec_conf_block(game_id_iter, "Ole Miss", 7, 1)
    rows += _sec_conf_block(game_id_iter, "Texas A&M", 7, 1)
    rows += _sec_conf_block(game_id_iter, "Oklahoma", 6, 2)
    rows += _sec_conf_block(game_id_iter, "Texas", 6, 2)
    rows += _sec_conf_block(game_id_iter, "Vanderbilt", 6, 2)

    # SEC Championship: Georgia over Alabama, week 8. Under _LEGACY_SHAPE it is identified
    # structurally (alone in its bucket, strictly later than every team's week 0-7 slate);
    # under _CFBD_2025_SHAPE the structural rule cannot see it at all -- conference_game is
    # False -- and only the notes signal identifies it. The two shapes also reach Georgia's
    # and Alabama's displayed 7-1 conference record by OPPOSITE routes: legacy counts the
    # title game into the tally and subtracts it back out, while 2025 never counts it.
    ccg_id = next(game_id_iter)
    rows.append(_sec_single_row(ccg_id, "Georgia", "Alabama", "win", ccg_shape["conference_game"],
                                "regular", 8, neutral_site=True, notes=ccg_shape["notes"]))
    rows.append(_sec_single_row(ccg_id, "Alabama", "Georgia", "loss", ccg_shape["conference_game"],
                                "regular", 8, neutral_site=True, notes=ccg_shape["notes"]))

    # Non-conference regular season + postseason, per team -- see the ground-truth table in the
    # task brief. Georgia/Alabama start at week 9 (after their own week-8 CCG row); every other
    # team starts at week 8 (they have no CCG row to collide with).
    rows += _sec_rest_block(game_id_iter, "Georgia", 9, 4, 0, 0, 1)
    rows += _sec_rest_block(game_id_iter, "Alabama", 9, 3, 1, 1, 1)
    rows += _sec_rest_block(game_id_iter, "Ole Miss", 8, 4, 0, 2, 1)
    rows += _sec_rest_block(game_id_iter, "Texas A&M", 8, 4, 0, 0, 1)
    rows += _sec_rest_block(game_id_iter, "Oklahoma", 8, 4, 0, 0, 1)
    rows += _sec_rest_block(game_id_iter, "Texas", 8, 3, 1, 1, 0)
    rows += _sec_rest_block(game_id_iter, "Vanderbilt", 8, 4, 0, 0, 1)

    return rows


def _sec_teams_meta():
    return _teams_meta(_SEC_TEAMS, _SEC)


@pytest.mark.parametrize("ccg_shape", [_LEGACY_SHAPE, _CFBD_2025_SHAPE], ids=["legacy", "cfbd-2025"])
def test_2025_sec_seven_team_standings_order(ccg_shape):
    """Runs under BOTH CFBD championship-game shapes. Running only the legacy one -- which is
    what this test originally did -- would have passed without the identification fix this
    feature exists to deliver, because the structural rule alone already identifies a legacy-
    shaped title game. The live 2025 season is the cfbd-2025 shape; the legacy case stays so a
    future change cannot quietly break the seasons still stored that way."""
    rows = _sec_seven_team_rows(ccg_shape)
    payload = build_schedule_payload(rows, _sec_teams_meta(), SEASON, team_ranks=_SEC_RANKS)
    entries = {e["team"]: e for e in _conf_entries(payload, "SEC")}

    # Displayed record/conf_record, verified against the live 2025 DB (task brief) -- unchanged
    # by the ordering work (K6 never touches these).
    assert entries["Georgia"]["record"] == {"wins": 12, "losses": 2}, entries["Georgia"]["record"]
    assert entries["Georgia"]["conf_record"] == {"wins": 7, "losses": 1}, entries["Georgia"]["conf_record"]
    assert entries["Alabama"]["record"] == {"wins": 11, "losses": 4}, entries["Alabama"]["record"]
    assert entries["Alabama"]["conf_record"] == {"wins": 7, "losses": 1}, entries["Alabama"]["conf_record"]
    assert entries["Ole Miss"]["record"] == {"wins": 13, "losses": 2}, entries["Ole Miss"]["record"]
    assert entries["Ole Miss"]["conf_record"] == {"wins": 7, "losses": 1}, entries["Ole Miss"]["conf_record"]
    assert entries["Texas A&M"]["record"] == {"wins": 11, "losses": 2}, entries["Texas A&M"]["record"]
    assert entries["Texas A&M"]["conf_record"] == {"wins": 7, "losses": 1}, entries["Texas A&M"]["conf_record"]
    assert entries["Oklahoma"]["record"] == {"wins": 10, "losses": 3}, entries["Oklahoma"]["record"]
    assert entries["Texas"]["record"] == {"wins": 10, "losses": 3}, entries["Texas"]["record"]
    assert entries["Vanderbilt"]["record"] == {"wins": 10, "losses": 3}, entries["Vanderbilt"]["record"]

    names = _conf_names(payload, "SEC")
    assert names == [
        "Georgia", "Alabama", "Ole Miss", "Texas A&M", "Oklahoma", "Vanderbilt", "Texas",
    ], (
        f"got {names}. Expected the champion (Georgia), then the CCG loser (Alabama), then the "
        "remaining teams by conference record with tiebreakers -- Ole Miss ahead of Texas A&M "
        "purely on model rank (6 vs 8, tied on BOTH conference and placement record, and they "
        "never played each other); then Oklahoma and Vanderbilt (both .833 placement) ahead of "
        "Texas (.75), because placement record is compared before rank, so Texas's better rank "
        "(11 vs Vanderbilt's 14) does not lift it over a whole game of record."
    )


# ---------------------------------------------------------------------------
# R2 (standings-gaps T3): Army-Navy excluded from AAC conference records.
# ---------------------------------------------------------------------------
AAC = "American Athletic"


def _army_navy_fixture_rows():
    """
    Minimal American Athletic fixture: Army and Navy each play one AAC filler opponent (their
    own win), then meet each other with Navy winning -- conference_game=True on every row,
    matching CFBD's real tagging (R2's whole premise: Army-Navy is conference_game=true despite
    being a rivalry game the conference itself does not count).

    Week placement: Navy's two filler games (weeks 0 and 1) and Army's filler game (week 1,
    shared with Navy's -- a different TEAM, so no per-team collision) are the only candidate
    rows identify_conference_championship_games ever sees for the AAC (Army-Navy itself is
    excluded from candidates by that function's own carve-out) -- and week 1 holds TWO distinct
    game_ids, so `len(latest_game_ids) != 1` stops anything from being identified (see that
    function's bucket-isolation gate). Army-Navy sits alone in week 5, much later, but never
    becomes a candidate at all. Deliberate: this fixture must exercise ONLY the Army-Navy
    carve-out (R2), with no championship-game machinery (R3, K3/K4) in play. Filler1/Filler2/
    Filler3 are left OUT of teams_meta (same trick as _k4_teams_meta above) so only Army and
    Navy become their own AAC entries in the payload.
    """
    rows = []
    rows += _played(1, "Navy", "Filler1", AAC, week_offset=0)
    rows += _played(2, "Navy", "Filler2", AAC, week_offset=1)
    rows += _played(3, "Army", "Filler3", AAC, week_offset=1)
    # Army-Navy itself: Navy wins, neutral site (matches the real game), much later in the
    # season so it never collides with either team's own filler game week.
    rows += _played(4, "Navy", "Army", AAC, week_offset=5, neutral_site=True)
    return rows


def _army_navy_teams_meta():
    return _teams_meta(["Army", "Navy"], AAC)


def test_army_navy_excluded_from_both_participants_conf_record():
    """R2 test 4: Army-Navy must not count toward EITHER participant's conf_record, while each
    team's OVERALL record still counts it (the game really happened).

    BUGGY (pre-fix) result: compute_team_records's conf_rows included every conference_game=True
    row unconditionally, so Navy's conf_record would read {"wins": 3, "losses": 0} (the Army win
    folded in) instead of {"wins": 2, "losses": 0}, and Army's would read {"wins": 1, "losses": 1}
    instead of {"wins": 1, "losses": 0} -- both differ from the fixed assertions below, so this
    fixture discriminates the fix from the bug for both participants at once.
    """
    rows = _army_navy_fixture_rows()
    payload = build_schedule_payload(rows, _army_navy_teams_meta(), SEASON)
    entries = {e["team"]: e for e in _conf_entries(payload, "American")}

    assert entries["Navy"]["record"] == {"wins": 3, "losses": 0}, entries["Navy"]["record"]
    assert entries["Navy"]["conf_record"] == {"wins": 2, "losses": 0}, entries["Navy"]["conf_record"]
    assert entries["Army"]["record"] == {"wins": 1, "losses": 1}, entries["Army"]["record"]
    assert entries["Army"]["conf_record"] == {"wins": 1, "losses": 0}, entries["Army"]["conf_record"]


def test_excluded_conference_game_id_does_not_inflate_conf_games_remaining():
    """R2 test 5: an UNPLAYED excluded game (Army-Navy's real shape when scheduled but not yet
    played: conference_game=True, status='upcoming') must not count toward conf_games_remaining
    for either participant. Exercised directly against compute_team_records (the function R2
    actually changed), with a SECOND, non-excluded upcoming conference game as a control -- an
    unplayed game is never a win or a loss either way, so the overall win/loss tally alone would
    pass with or without the fix; conf_games_remaining is the field this specifically guards.

    BUGGY (pre-fix) result: conf_rows was every conference_game=True row unconditionally, so
    Alpha's conf_games_remaining would read 2 (both game 100 and game 101 counted) instead of 1.
    """
    rows = [
        # Excluded: Alpha vs Beta, upcoming, conference_game=True (Army-Navy's real shape).
        dict(season=SEASON, game_id=100, team="Alpha", opponent="Beta", conference=ACC,
             conference_game=True, status="upcoming"),
        dict(season=SEASON, game_id=100, team="Beta", opponent="Alpha", conference=ACC,
             conference_game=True, status="upcoming"),
        # Control: Alpha vs Gamma, upcoming, conference_game=True, NOT excluded.
        dict(season=SEASON, game_id=101, team="Alpha", opponent="Gamma", conference=ACC,
             conference_game=True, status="upcoming"),
        dict(season=SEASON, game_id=101, team="Gamma", opponent="Alpha", conference=ACC,
             conference_game=True, status="upcoming"),
    ]
    records = schedule_standings.compute_team_records(rows, SEASON, excluded_conference_game_ids={100})

    assert records["Alpha"]["conf_games_remaining"] == 1, records["Alpha"]
    assert records["Beta"]["conf_games_remaining"] == 0, records["Beta"]
    # Overall win/loss is untouched either way -- an upcoming game is never a win or a loss.
    assert records["Alpha"]["wins"] == 0 and records["Alpha"]["losses"] == 0, records["Alpha"]


def test_army_navy_still_renders_in_its_own_display_slot():
    """R2 test 6: the conf_record exclusion must not have been implemented by filtering the
    Army-Navy row out of `rows` wholesale before the display path -- it must still render in its
    own ARMY_NAVY_SLOT_ID column, with the real game result, for both participants."""
    rows = _army_navy_fixture_rows()
    payload = build_schedule_payload(rows, _army_navy_teams_meta(), SEASON)
    entries = {e["team"]: e for e in _conf_entries(payload, "American")}

    navy_cell = _cell(entries["Navy"], ARMY_NAVY_SLOT_ID)
    army_cell = _cell(entries["Army"], ARMY_NAVY_SLOT_ID)
    assert navy_cell["status"] == "win", navy_cell
    assert navy_cell["opponent"] == "Army", navy_cell
    assert army_cell["status"] == "loss", army_cell
    assert army_cell["opponent"] == "Navy", army_cell


# ---------------------------------------------------------------------------
# R3 (standings-gaps T3): a PLAYED conference championship game eliminates every
# non-participant, including one merely TIED on conf_wins with the CCG LOSER -- the exact 2025
# SEC shape (Ole Miss/Texas A&M tied with Alabama at 7, Alabama having lost the SEC title game
# to Georgia). Exercised directly against compute_conference_championship_status (the function
# R3 actually changed) with hand-built records, mirroring the direct-`records` style already
# used by tests/test_division_championship_status.py, so each fixture pins exactly the inputs
# the override reads (conf_wins, conf_games_remaining, ccg_participants) with nothing else able
# to explain the result.
# ---------------------------------------------------------------------------
def _ccg_record(conference, conf_wins, conf_games_remaining, conf_games=None):
    """One compute_team_records()-shaped entry for the championship-status tests below.

    `conf_games` is the team's full conference schedule length; conference losses are whatever
    is left after wins and remaining games. Pass it wherever a test relies on a team being
    "eliminated": the elimination test compares win percentages when teams are on different
    numbers of counted games, so a fixture with no losses at all reads a 1-0 team as ahead of a
    3-1 one. Left out, losses are 0 (the older fixtures, where that does not matter)."""
    conf_losses = 0 if conf_games is None else conf_games - conf_wins - conf_games_remaining
    return {
        "conference": conference,
        "wins": conf_wins,
        "losses": conf_losses,
        "conf_wins": conf_wins,
        "conf_losses": conf_losses,
        "conf_games_remaining": conf_games_remaining,
    }


def test_played_ccg_eliminates_a_non_participant_tied_with_the_loser():
    """R3 test 7 -- THE KEY TEST. Georgia (champion) and Alabama (CCG loser) actually played the
    SEC title game; Ole Miss and Texas A&M did not, and are each tied EXACTLY on conf_wins (7)
    with Alabama, the game's LOSER. The season is over for all four (conf_games_remaining=0).

    Ole Miss/Texas A&M must resolve to 'eliminated' now that the game is known to be played and
    lost by the team they are tied with -- under the OLD strict '<' inequality alone they never
    would (see the BUGGY result below), which is exactly the reported defect: these two teams
    showed 'In the Hunt' forever.

    The tie must be EXACT: B[Ole Miss] = W[Ole Miss] + R[Ole Miss] = 7 + 0 = 7. The 2nd-highest
    OTHER banked-win total in the 4-team pool (top_n=2) is Alabama's 7 (Georgia's 8 is the
    highest). 7 < 7 is False, so the plain B_T < nth_highest_other_w inequality -- unchanged by
    this fix, per K5/the non_requirements -- never eliminates Ole Miss or Texas A&M on its own.
    One win fewer (6) would let the OLD inequality already eliminate it (6 < 7), proving nothing
    about the fix; the exact tie is what isolates R3's override as the actual cause.

    BUGGY (pre-fix) result: with no ccg_participants override, Ole Miss and Texas A&M's status
    -- both eliminated=False (7 < 7 is False) and clinched=False (3 other teams' B >= their own
    L of 7, which exceeds top_n-1=1) -- resolves to 'possible', matching the reported bug
    exactly. Alabama itself also computes to 'possible' by the same math (untouched by the
    override, since it's a participant) -- this test does not depend on Alabama's own status.
    """
    records = {
        "Georgia": _ccg_record(_SEC, 8, 0),
        "Alabama": _ccg_record(_SEC, 7, 0),
        "Ole Miss": _ccg_record(_SEC, 7, 0),
        "Texas A&M": _ccg_record(_SEC, 7, 0),
    }
    ccg_participants = {_SEC: {"Georgia", "Alabama"}}

    result = schedule_standings.compute_conference_championship_status(
        records, ccg_participants=ccg_participants
    )

    assert result["Ole Miss"]["status"] == "eliminated", result["Ole Miss"]
    assert result["Texas A&M"]["status"] == "eliminated", result["Texas A&M"]
    # The two actual participants are never touched by the override -- their real game result is
    # rendered elsewhere (T4b's own game-result display), not through this status field.
    assert result["Georgia"]["status"] != "eliminated", result["Georgia"]
    assert result["Alabama"]["status"] != "eliminated", result["Alabama"]


def test_identified_but_unplayed_ccg_does_not_eliminate_a_tied_bystander():
    """R3 test 8 -- the over-elimination guard from the task brief, run through the FULL
    PIPELINE (build_schedule_payload), not just compute_conference_championship_status in
    isolation: this is deliberate, because the "identified vs. played" gate does not live in
    compute_conference_championship_status at all -- it has no notion of a championship game,
    only of whatever `ccg_participants` it is handed (see that function's own docstring). The
    gate lives entirely in schedule.py's WIRING: _resolve_conference_championship_outcomes
    (which builds ccg_participants_by_conf) only ever returns a winner/loser for a game that has
    actually been PLAYED (K3/K4) -- an identified-but-unplayed game contributes to neither dict,
    so ccg_participants never gets an entry for that conference. A test that instead calls
    compute_conference_championship_status directly with a hand-built, empty ccg_participants
    dict (an earlier draft of this test did exactly that) never exercises schedule.py's wiring at
    all and would stay green even if that wiring forced participants through on mere
    identification -- a survivor, caught only by actually running the mutation below.

    Reuses the K1 fixture above (_k1_unplayed_championship_rows): Duke and Virginia are the
    ACC's two unbeaten teams, still scheduled (status='upcoming', not yet played) to meet each
    other in the identified ACC title game; TeamC and TeamD have already banked 4 conference wins
    of their own with none left to play, and are legitimate bystanders, still mathematically
    alive (see that fixture's own docstring for the exact B/W arithmetic).

    BUGGY-MUTANT result: if schedule.py's ccg_participants_by_conf were instead built from the
    championship game's two IDENTIFIED participants (Duke, Virginia) regardless of whether the
    game has actually been PLAYED, TeamC and TeamD -- true bystanders, not merely tied with
    anyone -- would be wrongly forced to 'eliminated' the moment the game is scheduled, weeks
    before the season is actually decided.
    """
    rows = _k1_unplayed_championship_rows()
    payload = build_schedule_payload(rows, _k1_teams_meta(), SEASON)
    entries = {e["team"]: e for e in _conf_entries(payload, "ACC")}

    assert _cell(entries["TeamC"], CONF_CHAMPIONSHIP_SLOT_ID)["status"] == "possible", \
        _cell(entries["TeamC"], CONF_CHAMPIONSHIP_SLOT_ID)
    assert _cell(entries["TeamD"], CONF_CHAMPIONSHIP_SLOT_ID)["status"] == "possible", \
        _cell(entries["TeamD"], CONF_CHAMPIONSHIP_SLOT_ID)


def test_conference_with_no_championship_game_is_unaffected():
    """R3 test 9: a conference with no championship game at all this season (2025 Pac-12 shape)
    must be byte-identical whether ccg_participants is omitted, passed as None, or passed as an
    empty dict -- i.e. the override must never fire for a conference it has no entry for, no
    matter how that "no entry" is spelled by the caller."""
    records = {
        "Pac12-A": _ccg_record("Pac-12", 6, 0),
        "Pac12-B": _ccg_record("Pac-12", 4, 2),
        "Pac12-C": _ccg_record("Pac-12", 2, 2),
        "Pac12-D": _ccg_record("Pac-12", 0, 4),
    }
    baseline = schedule_standings.compute_conference_championship_status(records)
    with_none = schedule_standings.compute_conference_championship_status(records, ccg_participants=None)
    with_empty = schedule_standings.compute_conference_championship_status(records, ccg_participants={})
    # An unrelated conference's participants must not affect the Pac-12 either.
    with_other_conf = schedule_standings.compute_conference_championship_status(
        records, ccg_participants={_SEC: {"Georgia", "Alabama"}}
    )

    assert baseline == with_none == with_empty == with_other_conf
    # Sanity: the pool is genuinely still contested (not a degenerate all-eliminated result),
    # so this is proof of "unaffected," not an accident of every team already being eliminated.
    assert any(v["status"] != "eliminated" for v in baseline.values()), baseline


# ---------------------------------------------------------------------------
# MUST-FIX (post-review): the override must refuse to run for a pool where it would
# contradict the W/R/B/L math's own "clinched" verdict, or where it would eliminate a pool
# with no real participant in it -- both are high-confidence signs `ccg_participants` itself
# is wrong for this pool (see identify_conference_championship_games' documented false
# positive: a make-up/postponed game sitting alone in a late bucket gets identified as the
# title game even though it is not one), not a genuine result to publish.
# ---------------------------------------------------------------------------
def test_ccg_override_skipped_for_pool_where_it_would_eliminate_a_clinched_team(caplog):
    """Reproduces the reviewer's verified defect end-to-end against
    compute_conference_championship_status directly: Alpha and Charlie are both 4-0 with the
    season over (0 remaining) in a 4-team SEC pool (top_n=2) -- each computes 'clinched' by the
    plain W/R/B/L math alone (only 1 other team, Charlie/Alpha respectively, can reach its
    banked-win floor of 4, and top_n-1=1). Bravo (3 banked conference wins) and Delta (0), both
    also with the season over, are already 'eliminated' by the same math. (Every team is on a
    four-game conference schedule, so losses are four minus wins minus remaining.)

    `ccg_participants` names Bravo and Delta as the pair that supposedly played the SEC title
    game -- exactly the false-positive shape identify_conference_championship_games documents
    (a make-up game between two also-ran teams, misidentified as the championship). Applying the
    override unconditionally would force Alpha and Charlie -- both undefeated, both already
    'clinched' -- to 'eliminated'.

    BUGGY (pre-guard) result: Alpha and Charlie both come back 'eliminated' despite being 4-0
    and mathematically clinched, with no log line -- the exact silent over-elimination the
    review reproduced through the full pipeline.
    """
    records = {
        "Alpha": _ccg_record(_SEC, 4, 0, 4),
        "Charlie": _ccg_record(_SEC, 4, 0, 4),
        "Bravo": _ccg_record(_SEC, 3, 0, 4),
        "Delta": _ccg_record(_SEC, 0, 0, 4),
    }
    ccg_participants = {_SEC: {"Bravo", "Delta"}}

    with caplog.at_level("ERROR"):
        result = schedule_standings.compute_conference_championship_status(
            records, ccg_participants=ccg_participants
        )

    # The two undefeated leaders keep the status the plain math gave them -- the override never
    # ran for this pool at all.
    assert result["Alpha"]["status"] == "clinched", result["Alpha"]
    assert result["Charlie"]["status"] == "clinched", result["Charlie"]
    assert any(
        "CLINCHED" in record.getMessage() and "SEC" in record.getMessage()
        for record in caplog.records
    ), caplog.records


def test_ccg_override_skipped_for_pool_with_no_participant_among_its_own_teams(caplog):
    """Sun Belt shape: the West pool's `ccg_participants` (keyed by conference, per the
    docstring) actually names two EAST teams -- the intra-division false positive the review
    named ("a divisional conference whose identified game is intra-division"). No member of the
    West pool is in that participant set at all, so applying the override would eliminate every
    team in the West pool, including two that are still genuinely mathematically alive
    ('possible', not 'eliminated', by the plain math).

    Troy (West) has 3 banked conference wins with 1 conference game remaining (B=4) and
    Arkansas State has 2 with 1 remaining (B=3) -- neither is eliminated (nobody else's banked
    wins exceed their best case) nor clinched (each other could still catch up), so both are
    legitimately 'possible' before the override. Louisiana (1 banked win) and South Alabama (0)
    are done and already 'eliminated' by the plain math regardless. (Every team is on a four-game conference schedule, so losses
    are four minus wins minus remaining.)

    BUGGY (pre-guard) result: every West team, including Troy and Arkansas State, comes back
    'eliminated' -- a 100%-of-pool wipe from a participant set that does not even overlap with
    the pool.

    The caplog assertion is load-bearing, not decoration: Troy and Arkansas State are
    'possible' under the plain W/R/B/L math too, so the status assertions alone hold just as
    well in a build where the whole played-championship-game override has been DELETED -- they
    would prove nothing about the guard. Only guard (b)'s own logger.error distinguishes
    "the override ran and this pool's participant set was rejected" from "there is no override
    here at all", which is why it is asserted specifically (by the guard's own wording and this
    pool's label) rather than just checking that some error was logged.
    """
    # A fresh 4-per-division map (min_members=4 needs 4, unlike this file's own 2-per-division
    # _SUN_BELT_DIVISIONS above, which is sized for a different, unrelated test).
    east = ["App State", "Coastal Carolina", "Georgia Southern", "Georgia State"]
    west = ["Troy", "Arkansas State", "Louisiana", "South Alabama"]
    divisions = {**{t: "East" for t in east}, **{t: "West" for t in west}}

    records = {
        # East: mirrors the West shape below exactly, so this pool's own override application
        # (participants ARE East teams) is uneventful and not what this test is about.
        "App State": _ccg_record(SUN_BELT, 3, 1, 4),
        "Coastal Carolina": _ccg_record(SUN_BELT, 2, 1, 4),
        "Georgia Southern": _ccg_record(SUN_BELT, 1, 0, 4),
        "Georgia State": _ccg_record(SUN_BELT, 0, 0, 4),
        # West: the pool actually under test.
        "Troy": _ccg_record(SUN_BELT, 3, 1, 4),
        "Arkansas State": _ccg_record(SUN_BELT, 2, 1, 4),
        "Louisiana": _ccg_record(SUN_BELT, 1, 0, 4),
        "South Alabama": _ccg_record(SUN_BELT, 0, 0, 4),
    }
    # Both named participants are East teams -- disjoint from the West pool's own `teams`.
    ccg_participants = {SUN_BELT: {"App State", "Coastal Carolina"}}

    with caplog.at_level("ERROR"):
        result = schedule_standings.compute_conference_championship_status(
            records, divisions=divisions, ccg_participants=ccg_participants
        )

    assert result["Troy"]["status"] == "possible", result["Troy"]
    assert result["Arkansas State"]["status"] == "possible", result["Arkansas State"]
    assert result["Louisiana"]["status"] == "eliminated", result["Louisiana"]
    assert result["South Alabama"]["status"] == "eliminated", result["South Alabama"]
    # Guard (b) specifically -- and for the WEST pool, the one under test (the East pool's own
    # participants are its own teams, so its override applies uneventfully and logs nothing).
    assert any(
        "no member among this pool's own teams" in record.getMessage()
        and "West division" in record.getMessage()
        for record in caplog.records
    ), caplog.records


def test_ccg_override_skip_withdraws_the_whole_pool_not_just_the_clinched_team(caplog):
    """Pins the single most important SAFETY JUDGEMENT in the guard: when a pool's participant
    set is rejected, ALL of that pool's overridden eliminations are withdrawn -- not just the
    one contradicted (clinched) team.

    test_ccg_override_skipped_for_pool_where_it_would_eliminate_a_clinched_team above cannot
    pin this, because in its fixture the set of teams the override would eliminate is exactly
    the set that already clinched, so "skip the whole pool" and the NARROWED alternative "skip
    only the contradicting team, eliminate the other non-participants" produce identical
    output. This fixture makes the two DIVERGE by giving the pool a non-participant that is
    merely 'possible' alongside the clinched one.

    Flat SEC pool, top_n=2, banked conference wins (W) and games remaining (R):
      - Alpha   W=8 R=0 -> CLINCHED: no other team's best case reaches its floor of 8
                           (Bravo tops out at 7), and top_n-1 = 1 allows one that does.
      - Bravo   W=5 R=2 -> POSSIBLE: B=7 clears the 2nd-highest OTHER banked total (Charlie's
                           6), so not eliminated; two others (Alpha 8, Charlie 6) can reach
                           its floor of 5, so not clinched.
      - Charlie W=6 R=0 -> participant; 'possible' by the plain math.
      - Delta   W=3 R=0 -> participant; already 'eliminated' by the plain math.

    `ccg_participants` names Charlie and Delta -- the misidentified-make-up-game shape again,
    but this time with one of the pair (Delta) a team the math had already eliminated, so the
    pair sits INSIDE the pool and guard (b) never applies. The override would eliminate both
    non-participants, Alpha and Bravo; only Alpha contradicts a 'clinched' verdict.

    MUTANT this test exists to kill (verified RED): narrowing the guard to
        for t in would_eliminate:
            if statuses[t] != "clinched":
                statuses[t] = "eliminated"
    leaves Alpha 'clinched' -- so every other assertion here, and every one of the other 480
    tests, still passes -- while Bravo, a team with two conference games still to play and no
    involvement whatsoever in the discredited game, is published 'Eliminated' on the authority
    of a participant set this very function has just decided not to trust. Bravo staying
    'possible' is true ONLY under the whole-pool design.
    """
    records = {
        "Alpha": _ccg_record(_SEC, 8, 0, 8),
        "Bravo": _ccg_record(_SEC, 5, 2, 8),
        "Charlie": _ccg_record(_SEC, 6, 0, 8),
        "Delta": _ccg_record(_SEC, 3, 0, 8),
    }
    ccg_participants = {_SEC: {"Charlie", "Delta"}}

    with caplog.at_level("ERROR"):
        result = schedule_standings.compute_conference_championship_status(
            records, ccg_participants=ccg_participants
        )

    # THE discriminating assertion: the merely-'possible' non-participant is left alone too.
    assert result["Bravo"]["status"] == "possible", result["Bravo"]
    # The contradicted team keeps its clinch (true under both designs -- context, not proof).
    assert result["Alpha"]["status"] == "clinched", result["Alpha"]
    # And the rest of the pool is likewise exactly what the plain W/R/B/L math gave it.
    assert result["Charlie"]["status"] == "possible", result["Charlie"]
    assert result["Delta"]["status"] == "eliminated", result["Delta"]
    assert any(
        "CLINCHED" in record.getMessage() and "SEC" in record.getMessage()
        for record in caplog.records
    ), caplog.records


# ---------------------------------------------------------------------------
# SHOULD-FIX (post-review): conditional_opponent must be cleared for BOTH participants of a
# played championship game, even when one of them (typically the loser) is still "possible" by
# the plain W/R/B/L math -- otherwise it comes back naming the very team it just played (and,
# for the loser, already lost to) as who it "would play".
# ---------------------------------------------------------------------------
def test_conditional_opponent_cleared_for_both_participants_of_a_played_ccg():
    """Georgia (champion, 8 conf wins) and Alabama (CCG loser, 7) actually played the SEC title
    game. Ole Miss and Texas A&M (also 7, not participants) are force-eliminated by the R3
    override, same as test_played_ccg_eliminates_a_non_participant_tied_with_the_loser above.

    Georgia's own W/R/B/L math clinches it outright (nobody else's best case reaches its banked
    floor of 8), so Georgia was never going to carry a conditional_opponent regardless of this
    fix (clinched teams never do). Alabama is the load-bearing case: at 7 banked wins with the
    season over, it is not eliminated (Georgia's 8 is the only OTHER banked total that beats it,
    and top_n=2 needs 2 such teams) and not clinched (Ole Miss and Texas A&M can each also reach
    7), so the plain math alone calls it 'possible' -- exactly like Ole Miss and Texas A&M
    before the override runs. Since Georgia is this pool's own clinched team, BEFORE this fix
    Alabama's entry would name conditional_opponent='Georgia': the team it already played, and
    lost to, in the actual title game.

    BUGGY (pre-fix) result: Alabama comes back {'status': 'possible', 'conditional_opponent':
    'Georgia'} -- exactly the reviewer's verified repro.
    """
    records = {
        "Georgia": _ccg_record(_SEC, 8, 0),
        "Alabama": _ccg_record(_SEC, 7, 0),
        "Ole Miss": _ccg_record(_SEC, 7, 0),
        "Texas A&M": _ccg_record(_SEC, 7, 0),
    }
    ccg_participants = {_SEC: {"Georgia", "Alabama"}}

    result = schedule_standings.compute_conference_championship_status(
        records, ccg_participants=ccg_participants
    )

    assert result["Alabama"]["status"] == "possible", result["Alabama"]
    assert result["Alabama"]["conditional_opponent"] is None, result["Alabama"]
    # Georgia (clinched, per the docstring) already carried no conditional_opponent -- confirm
    # this fix does not regress that.
    assert result["Georgia"]["conditional_opponent"] is None, result["Georgia"]


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL  {name}: {exc}")
    print(f"\n{failures} failure(s)")
    sys.exit(1 if failures else 0)


# =============================================================================
# A title game that is SET (labelled by CFBD, both teams named) but not yet played.
#
# The two tests above pin the opposite case on purpose: a game the STRUCTURAL rule only guessed
# at eliminates nobody before it is played. A game CFBD itself labels "<Conference>
# Championship" is the conference's announced pairing, and everyone else is out from that
# moment: 2026 championship week showed Iowa "possible" all week beside Indiana-UCLA.
# =============================================================================
def _k1_labelled_unplayed_rows(notes="ACC Championship"):
    rows = [dict(r) for r in _k1_unplayed_championship_rows()]
    labelled = 0
    for row in rows:
        if {row.get("team"), row.get("opponent")} == {"Duke", "Virginia"} and row.get("status") == "upcoming":
            row["notes"] = notes
            labelled += 1
    assert labelled == 2, "fixture drift: expected the unplayed Duke-Virginia game as two rows"
    return rows


def test_a_labelled_title_game_eliminates_everyone_else_before_it_is_played():
    payload = build_schedule_payload(_k1_labelled_unplayed_rows(), _k1_teams_meta(), SEASON)
    entries = {e["team"]: e for e in _conf_entries(payload, "ACC")}
    assert _cell(entries["Duke"], CONF_CHAMPIONSHIP_SLOT_ID)["status"] == "upcoming"
    assert _cell(entries["Virginia"], CONF_CHAMPIONSHIP_SLOT_ID)["status"] == "upcoming"
    for bystander in ("TeamC", "TeamD"):
        assert _cell(entries[bystander], CONF_CHAMPIONSHIP_SLOT_ID)["status"] == "eliminated", bystander


def test_a_sponsored_label_settles_the_participants_too():
    payload = build_schedule_payload(
        _k1_labelled_unplayed_rows("Dr Pepper ACC Championship"), _k1_teams_meta(), SEASON)
    entries = {e["team"]: e for e in _conf_entries(payload, "ACC")}
    assert _cell(entries["TeamC"], CONF_CHAMPIONSHIP_SLOT_ID)["status"] == "eliminated"


def test_a_labelled_title_game_with_a_placeholder_side_eliminates_nobody():
    """CFBD can list the game before both teams are known. One real team is not a pairing."""
    rows = _k1_labelled_unplayed_rows()
    for row in rows:
        if row.get("notes") == "ACC Championship":
            if row.get("team") == "Virginia":
                row["team"] = "TBD"
            if row.get("opponent") == "Virginia":
                row["opponent"] = "TBD"
    payload = build_schedule_payload(rows, _k1_teams_meta(), SEASON)
    entries = {e["team"]: e for e in _conf_entries(payload, "ACC")}
    for bystander in ("TeamC", "TeamD", "Virginia"):
        assert _cell(entries[bystander], CONF_CHAMPIONSHIP_SLOT_ID)["status"] != "eliminated", bystander
