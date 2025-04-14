"""
Converts raw match and player JSON into rich, retrieval-optimised text chunks.

Each chunk carries metadata so the retriever can filter by team, date, player,
or chunk type (match_summary | player_performance | tactical | season_profile).
"""

from typing import Any


def _fmt(val: Any) -> str:
    return str(val) if val is not None else "N/A"


# ---------------------------------------------------------------------------
# Match-level chunks
# ---------------------------------------------------------------------------

def _match_header(m: dict) -> str:
    s = m["score"]
    return (
        f"{m['home_team']} {s['home']}-{s['away']} {m['away_team']} "
        f"| {m['competition']} GW{m['matchweek']} | {m['date']}"
    )


def chunk_match_summary(match: dict) -> dict:
    s = m_s = match["score"]
    winner = match["home_team"] if s["home"] > s["away"] else (
        match["away_team"] if s["away"] > s["home"] else "Draw"
    )
    ts_h = match["team_stats"]["home"]
    ts_a = match["team_stats"]["away"]

    key_moments_txt = "\n".join(
        f"  [{km['minute']}'] {km['type'].upper()} — {km['player']} ({km['team']}): {km['description']}"
        for km in match.get("key_moments", [])
    )

    text = f"""MATCH SUMMARY
{_match_header(match)}
Venue: {match['venue']} | Attendance: {match['attendance']:,}
Result: {match['home_team']} {s['home']}-{s['away']} {match['away_team']} | Winner: {winner}

Summary:
{match['match_summary']}

Key Moments:
{key_moments_txt}

Team Stats:
                        {match['home_team']:<25} {match['away_team']}
Possession (%):         {ts_h['possession']:<25} {ts_a['possession']}
Shots (on target):      {ts_h['shots']} ({ts_h['shots_on_target']}){'':<16} {ts_a['shots']} ({ts_a['shots_on_target']})
xG:                     {ts_h['xG']:<25} {ts_a['xG']}
Pass accuracy (%):      {ts_h['pass_accuracy']:<25} {ts_a['pass_accuracy']}
PPDA:                   {ts_h['ppda']:<25} {ts_a['ppda']}
High press sequences:   {ts_h['high_press_sequences']:<25} {ts_a['high_press_sequences']}
"""

    return {
        "text": text,
        "metadata": {
            "chunk_type": "match_summary",
            "match_id": match["match_id"],
            "date": match["date"],
            "competition": match["competition"],
            "matchweek": match["matchweek"],
            "home_team": match["home_team"],
            "away_team": match["away_team"],
            "score": f"{s['home']}-{s['away']}",
            "teams": [match["home_team"], match["away_team"]],
        },
    }


def chunk_tactical_analysis(match: dict) -> dict:
    text = f"""TACTICAL ANALYSIS
{_match_header(match)}

{match['tactical_analysis']}
"""
    return {
        "text": text,
        "metadata": {
            "chunk_type": "tactical",
            "match_id": match["match_id"],
            "date": match["date"],
            "competition": match["competition"],
            "matchweek": match["matchweek"],
            "home_team": match["home_team"],
            "away_team": match["away_team"],
            "teams": [match["home_team"], match["away_team"]],
        },
    }


# ---------------------------------------------------------------------------
# Player-level chunks
# ---------------------------------------------------------------------------

def chunk_player_match_performance(match: dict, perf: dict) -> dict:
    text = f"""PLAYER MATCH PERFORMANCE
Player: {perf['name']} ({perf['team']}) | Position: {perf['position']}
Match: {_match_header(match)}

Minutes played: {perf['minutes']}
Goals: {perf['goals']} | Assists: {perf['assists']}
xG: {perf['xG']} | xA: {perf['xA']} | xT (expected threat): {perf['xT']}
Shots: {perf['shots']} (on target: {perf['shots_on_target']})
Passes: {perf['passes']} | Pass accuracy: {perf['pass_accuracy']}%
Key passes: {perf['key_passes']}
Dribbles: {perf['dribbles_completed']}/{perf['dribbles_attempted']} completed
Touches: {perf['touches']} (in box: {perf['touches_in_box']})
Tackles: {perf['tackles']} | Interceptions: {perf['interceptions']}
Sprint distance: {perf['sprint_distance_km']} km
Match rating: {perf['rating']}/10
"""
    return {
        "text": text,
        "metadata": {
            "chunk_type": "player_performance",
            "match_id": match["match_id"],
            "date": match["date"],
            "competition": match["competition"],
            "matchweek": match["matchweek"],
            "player_id": perf["player_id"],
            "player_name": perf["name"],
            "team": perf["team"],
            "position": perf["position"],
            "home_team": match["home_team"],
            "away_team": match["away_team"],
            "teams": [match["home_team"], match["away_team"]],
        },
    }


def chunk_player_season_profile(player: dict) -> dict:
    ss = player["season_stats"]
    text = f"""PLAYER SEASON PROFILE (2024-25)
Player: {player['name']} ({player['team']}) | Position: {player['position']}
Nationality: {player['nationality']} | Age: {player['age']} | Height: {player['height_cm']} cm
Market value: €{player['market_value_m']}m | Preferred foot: {player['preferred_foot']}

Season Statistics ({ss['appearances']} appearances):
Goals: {ss['goals']} | Assists: {ss['assists']}
xG: {ss['xG']} | xA: {ss['xA']}
Total xT: {ss['xT_total']} | Avg xT per game: {ss['avg_xT_per_game']}
Shots: {ss['shots']} (on target: {ss['shots_on_target']})
Avg pass accuracy: {ss['pass_accuracy_avg']}%
Avg match rating: {ss['avg_rating']}/10

Key strengths: {', '.join(player['strengths'])}

Scouting notes:
{player['scouting_notes']}
"""
    return {
        "text": text,
        "metadata": {
            "chunk_type": "season_profile",
            "player_id": player["player_id"],
            "player_name": player["name"],
            "team": player["team"],
            "position": player["position"],
            "season": "2024-25",
        },
    }


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def build_chunks(matches: list[dict], players: list[dict]) -> list[dict]:
    """Return all chunks (text + metadata) ready for embedding."""
    chunks: list[dict] = []

    for match in matches:
        chunks.append(chunk_match_summary(match))
        chunks.append(chunk_tactical_analysis(match))
        for perf in match.get("player_performances", []):
            chunks.append(chunk_player_match_performance(match, perf))

    for player in players:
        chunks.append(chunk_player_season_profile(player))

    return chunks
