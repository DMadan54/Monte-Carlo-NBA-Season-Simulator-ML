"""ESPN public scoreboard/box-score client producing NBA-stats-style team-game rows.

stats.nba.com and cdn.nba.com refuse many automated and cloud clients, so the
daily tracker reads ESPN's public JSON API. ``tracker.validate_espn`` checks
these rows against stats.nba.com for games where both are available.
"""
from __future__ import annotations

import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

SCOREBOARD = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard'
SUMMARY = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary'
EASTERN = ZoneInfo('America/New_York')
HEADERS = {'User-Agent': 'monte-carlo-nba-tracker/1.0'}

# ESPN abbreviation -> NBA stats team id.
TEAM_IDS = {
    'ATL': 1610612737, 'BOS': 1610612738, 'BKN': 1610612751, 'CHA': 1610612766, 'CHI': 1610612741,
    'CLE': 1610612739, 'DAL': 1610612742, 'DEN': 1610612743, 'DET': 1610612765, 'GS': 1610612744,
    'HOU': 1610612745, 'IND': 1610612754, 'LAC': 1610612746, 'LAL': 1610612747, 'MEM': 1610612763,
    'MIA': 1610612748, 'MIL': 1610612749, 'MIN': 1610612750, 'NO': 1610612740, 'NY': 1610612752,
    'OKC': 1610612760, 'ORL': 1610612753, 'PHI': 1610612755, 'PHX': 1610612756, 'POR': 1610612757,
    'SAC': 1610612758, 'SA': 1610612759, 'TOR': 1610612761, 'UTAH': 1610612762, 'WSH': 1610612764,
}
NBA_ABBREVIATIONS = {
    1610612737: 'ATL', 1610612738: 'BOS', 1610612751: 'BKN', 1610612766: 'CHA', 1610612741: 'CHI',
    1610612739: 'CLE', 1610612742: 'DAL', 1610612743: 'DEN', 1610612765: 'DET', 1610612744: 'GSW',
    1610612745: 'HOU', 1610612754: 'IND', 1610612746: 'LAC', 1610612747: 'LAL', 1610612763: 'MEM',
    1610612748: 'MIA', 1610612749: 'MIL', 1610612750: 'MIN', 1610612740: 'NOP', 1610612752: 'NYK',
    1610612760: 'OKC', 1610612753: 'ORL', 1610612755: 'PHI', 1610612756: 'PHX', 1610612757: 'POR',
    1610612758: 'SAC', 1610612759: 'SAS', 1610612761: 'TOR', 1610612762: 'UTA', 1610612764: 'WAS',
}


def _get(url, params, attempts=4):
    for attempt in range(attempts):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=30)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            if attempt == attempts - 1:
                raise
            time.sleep(2 * (attempt + 1))


def scoreboard(day: date) -> list[dict]:
    """Regular-season games ESPN lists for one US-Eastern calendar day."""
    events = _get(SCOREBOARD, {'dates': day.strftime('%Y%m%d'), 'limit': 50}).get('events', [])
    games = []
    for event in events:
        if event.get('season', {}).get('type') != 2:
            continue
        competition = event['competitions'][0]
        teams = {c['homeAway']: c for c in competition['competitors']}
        start = datetime.fromisoformat(event['date'].replace('Z', '+00:00'))
        games.append(dict(
            espn_id=str(event['id']),
            game_date=start.astimezone(EASTERN).date().isoformat(),
            start_utc=start.isoformat(),
            home_team=TEAM_IDS[teams['home']['team']['abbreviation']],
            away_team=TEAM_IDS[teams['away']['team']['abbreviation']],
            neutral=int(bool(competition.get('neutralSite'))),
            final=competition['status']['type'].get('completed', False)
                  and competition['status']['type'].get('name') == 'STATUS_FINAL',
            home_score=int(teams['home'].get('score') or 0),
            away_score=int(teams['away'].get('score') or 0),
        ))
    return games


def _split(value):
    made, attempted = value.split('-')
    return int(made), int(attempted)


def box_score_rows(game: dict) -> list[dict]:
    """Two NBA-schema team rows for one completed game."""
    summary = _get(SUMMARY, {'event': game['espn_id']})
    rows = []
    teams = summary['boxscore']['teams']
    if len(teams) != 2:
        raise ValueError(f"Box score for {game['espn_id']} does not have two teams")
    scores = {game['home_team']: game['home_score'], game['away_team']: game['away_score']}
    for team in teams:
        team_id = TEAM_IDS[team['team']['abbreviation']]
        stats = {s['name']: s['displayValue'] for s in team['statistics']}
        fgm, fga = _split(stats['fieldGoalsMade-fieldGoalsAttempted'])
        fg3m, fg3a = _split(stats['threePointFieldGoalsMade-threePointFieldGoalsAttempted'])
        ftm, fta = _split(stats['freeThrowsMade-freeThrowsAttempted'])
        home = team_id == game['home_team']
        opponent = game['away_team'] if home else game['home_team']
        # Neutral-site games list both teams as away, matching NBA stats logs.
        separator = ' vs. ' if home and not game['neutral'] else ' @ '
        rows.append(dict(
            GAME_ID=game['espn_id'], TEAM_ID=team_id, TEAM_ABBREVIATION=NBA_ABBREVIATIONS[team_id],
            GAME_DATE=game['game_date'], MATCHUP=NBA_ABBREVIATIONS[team_id] + separator + NBA_ABBREVIATIONS[opponent],
            WL='W' if scores[team_id] > scores[opponent] else 'L', PTS=scores[team_id],
            FGM=fgm, FGA=fga, FG3M=fg3m, FG3A=fg3a, FTM=ftm, FTA=fta,
            OREB=int(stats['offensiveRebounds']), DREB=int(stats['defensiveRebounds']),
            TOV=int(stats.get('totalTurnovers', stats['turnovers'])),
        ))
    if {r['TEAM_ID'] for r in rows} != {game['home_team'], game['away_team']}:
        raise ValueError(f"Box score teams do not match scoreboard for {game['espn_id']}")
    return rows


def season_dates(start: date, end: date):
    return [d.date() for d in pd.date_range(start, end, freq='D')]
