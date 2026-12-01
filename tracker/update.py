"""Daily tracker update: fetch results, log predictions, score them, write the page data.

    python -m tracker.update [--today YYYY-MM-DD] [--offline]

Prediction rows are append-only. A game is logged ``live`` only if its prediction
was written before tip-off; games first predicted after they started (the
pre-tracker part of the season, or a missed daily run) are logged ``backfill``.
Both use only results from earlier dates, but only ``live`` rows are a forward record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from tracker import espn
from tracker.model import elo_probability, game_features, predict_linear, simulate, snapshot

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'tracker' / 'data'
SITE = ROOT / 'site' / 'tracker' / 'data.json'
SEASON, SEASON_START = '2026-27', date(2026, 10, 20)
N_SIMS = 5_000
GAMES_FILE, RESULTS_FILE = DATA / 'espn_games.csv', DATA / 'results_2026-27.csv'
PREDICTIONS_FILE, PROJECTIONS_FILE = DATA / 'predictions.csv', DATA / 'projections.csv'
TEAMS = sorted(espn.NBA_ABBREVIATIONS)


def read_csv(path, **kwargs):
    return pd.read_csv(path, dtype={'espn_id': str, 'GAME_ID': str}, **kwargs) if path.exists() else None


# ------------------------------------------------------------------ fetching
def refresh_games(today: date):
    """Re-read every date not yet known to be complete, plus today."""
    games = read_csv(GAMES_FILE)
    results = read_csv(RESULTS_FILE)
    games = games if games is not None else pd.DataFrame(columns=['espn_id', 'game_date', 'start_utc', 'home_team',
                                         'away_team', 'neutral', 'final', 'home_score', 'away_score'])
    results = results if results is not None else pd.DataFrame(columns=['GAME_ID'])
    complete = set(games.loc[games.final.astype(bool), 'game_date']) - set(games.loc[~games.final.astype(bool), 'game_date'])
    fetched = []
    for day in espn.season_dates(SEASON_START, today):
        if day.isoformat() in complete and day < today - timedelta(days=1):
            continue
        fetched.extend(espn.scoreboard(day))
    if fetched:
        fresh = pd.DataFrame(fetched)
        games = pd.concat([games[~games.espn_id.isin(fresh.espn_id)], fresh], ignore_index=True)
    # A day's scoreboard can list a game twice (postponement); keep the latest read.
    games = games.drop_duplicates('espn_id', keep='last').sort_values(['game_date', 'start_utc', 'espn_id'])
    games['final'] = games.final.astype(bool)
    new = games[games.final & ~games.espn_id.isin(results.GAME_ID)]
    rows = [row for game in new.to_dict('records') for row in espn.box_score_rows(game)]
    if rows:
        results = pd.concat([results, pd.DataFrame(rows)], ignore_index=True)
    results = results[results.GAME_ID.isin(games.loc[games.final, 'espn_id'])]
    games.to_csv(GAMES_FILE, index=False)
    results.sort_values(['GAME_DATE', 'GAME_ID', 'TEAM_ID']).to_csv(RESULTS_FILE, index=False)
    return games, results


def match_schedule(games: pd.DataFrame, schedule: pd.DataFrame) -> pd.Series:
    """Map ESPN games to the published schedule: same date first, then same pairing (rescheduled)."""
    mapping, used = {}, set()
    keyed = schedule.set_index(['GAME_DATE', 'HOME_TEAM', 'AWAY_TEAM']).SCHEDULE_ID.to_dict()
    for game in games.itertuples():
        key = (game.game_date, int(game.home_team), int(game.away_team))
        if key in keyed and keyed[key] not in used:
            mapping[game.espn_id] = keyed[key]; used.add(keyed[key])
    for game in games[~games.espn_id.isin(mapping)].itertuples():
        options = schedule[(schedule.HOME_TEAM == game.home_team) & (schedule.AWAY_TEAM == game.away_team)
                           & ~schedule.SCHEDULE_ID.isin(used)]
        if len(options):
            gap = (pd.to_datetime(options.GAME_DATE) - pd.Timestamp(game.game_date)).abs()
            choice = options.loc[gap.idxmin(), 'SCHEDULE_ID']
            mapping[game.espn_id] = choice; used.add(choice)
    return games.espn_id.map(mapping)


# ------------------------------------------------------------------ predictions
def log_predictions(games, results, model, elo_state, now: datetime):
    log = read_csv(PREDICTIONS_FILE)
    log = log if log is not None else pd.DataFrame(columns=['espn_id'])
    local_today = now.astimezone(espn.EASTERN).date().isoformat()
    # Past-dated games that never finished were postponed; predict them when they are replayed.
    pending = games[~games.espn_id.isin(log.espn_id) & (games.final | (games.game_date >= local_today))]
    new = []
    for day, day_games in pending.groupby('game_date'):
        if pd.Timestamp(day).date() > now.astimezone(espn.EASTERN).date():
            continue  # Only today's and earlier games: tomorrow's features are not final yet.
        snap = snapshot(results, SEASON, elo_state, day, TEAMS)
        frame = day_games.rename(columns={'home_team': 'HOME_TEAM', 'away_team': 'AWAY_TEAM',
                                          'neutral': 'NEUTRAL_GAME'}).assign(GAME_DATE=pd.Timestamp(day),
                                          GAME_ID=day_games.espn_id.to_numpy())
        features = game_features(snap, frame)
        started = pd.to_datetime(features.start_utc, utc=True) <= pd.Timestamp(now)
        new.append(pd.DataFrame(dict(
            espn_id=features.espn_id, game_date=day, home_team=features.HOME_TEAM, away_team=features.AWAY_TEAM,
            p_model=predict_linear(model, features), p_elo=elo_probability(features.ELO_HOME, features.ELO_AWAY,
                                                                          features.NEUTRAL_GAME),
            source=np.where(started | features.final.astype(bool), 'backfill', 'live'),
            logged_at_utc=now.isoformat(timespec='seconds'))))
    if new:
        log = pd.concat([log, *new], ignore_index=True)
        log.to_csv(PREDICTIONS_FILE, index=False, float_format='%.6f')
    return log


def score(y, p):
    y, p = np.asarray(y, dtype=float), np.clip(np.asarray(p, dtype=float), 1e-8, 1 - 1e-8)
    if len(y) == 0:
        return None
    return dict(games=int(len(y)), accuracy=float(((p >= .5) == (y == 1)).mean()),
                log_loss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                brier=float(np.mean((p - y) ** 2)))


def calibration(y, p, bins=10):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    index = np.minimum((p * bins).astype(int), bins - 1)
    return [dict(lo=i / bins, hi=(i + 1) / bins, games=int((index == i).sum()), predicted=float(p[index == i].mean()),
                 observed=float(y[index == i].mean())) for i in range(bins) if (index == i).any()]


# ------------------------------------------------------------------ main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--today', type=date.fromisoformat, help='Override the US-Eastern date (testing only).')
    parser.add_argument('--offline', action='store_true', help='Use cached ESPN data without fetching.')
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    today = args.today or now.astimezone(espn.EASTERN).date()
    if args.today:
        now = datetime.combine(today, datetime.min.time(), espn.EASTERN).replace(hour=10).astimezone(timezone.utc)

    model = json.loads((DATA / 'model.json').read_text(encoding='utf-8'))
    elo_state = {int(k): v for k, v in json.loads((DATA / 'elo_preseason.json').read_text(encoding='utf-8')).items()}
    freeze = json.loads((DATA / 'freeze_metadata.json').read_text(encoding='utf-8'))
    schedule = pd.read_csv(DATA / 'schedule_2026-27.csv')
    preseason = pd.read_csv(DATA / 'preseason_forecast.csv')
    preseason_games = pd.read_csv(DATA / 'preseason_games.csv')

    if args.offline:
        games, results = read_csv(GAMES_FILE), read_csv(RESULTS_FILE)
        games['final'] = games.final.astype(bool)
    else:
        games, results = refresh_games(today)
    games = games[pd.to_datetime(games.game_date).dt.date <= today + timedelta(days=0)].copy()
    games['schedule_id'] = match_schedule(games, schedule)
    log = log_predictions(games, results, model, elo_state, now)

    # ---- game-level scoring
    finals = games[games.final].assign(home_win=lambda g: (g.home_score > g.away_score).astype(int))
    scored = log.merge(finals[['espn_id', 'home_win', 'home_score', 'away_score', 'schedule_id']], on='espn_id')
    scored = scored.sort_values(['game_date', 'espn_id'])
    home_rate = model['training_home_win_rate']
    metrics = {}
    for label, part in [('all', scored), ('live', scored[scored.source == 'live'])]:
        metrics[label] = None if part.empty else dict(
            model=score(part.home_win, part.p_model), elo=score(part.home_win, part.p_elo),
            home_rate=score(part.home_win, np.full(len(part), home_rate)))
    weekly = []
    for week, part in scored.groupby(pd.to_datetime(scored.game_date).dt.to_period('W-SUN')):
        weekly.append(dict(week_start=str(week.start_time.date()), games=int(len(part)),
                           live_games=int((part.source == 'live').sum()),
                           model=score(part.home_win, part.p_model), elo=score(part.home_win, part.p_elo)))

    # ---- standings: published-schedule games only (80 per team)
    played = finals.dropna(subset=['schedule_id'])
    wins = pd.concat([played.loc[played.home_win == 1, 'home_team'],
                      played.loc[played.home_win == 0, 'away_team']]).value_counts()
    appearances = pd.concat([played.home_team, played.away_team]).value_counts()
    pg = preseason_games[preseason_games.SCHEDULE_ID.isin(played.schedule_id)]
    expected_to_date = (pg.groupby('HOME_TEAM').p_model.sum().reindex(TEAMS, fill_value=0)
                        + (1 - pg.p_model).groupby(pg.AWAY_TEAM).sum().reindex(TEAMS, fill_value=0))
    remaining = schedule[~schedule.SCHEDULE_ID.isin(played.schedule_id)].copy()
    remaining['GAME_DATE'] = pd.to_datetime(remaining.GAME_DATE).clip(lower=pd.Timestamp(today))
    snap = snapshot(results, SEASON, elo_state, today, TEAMS)
    rest = game_features(snap, remaining.assign(GAME_ID=remaining.SCHEDULE_ID))
    seed = int(hashlib.sha256(today.isoformat().encode()).hexdigest()[:8], 16)
    current = {t: int(wins.get(t, 0)) for t in TEAMS}
    projection = simulate(predict_linear(model, rest), rest, TEAMS, current, N_SIMS, seed)
    history = read_csv(PROJECTIONS_FILE)
    today_rows = projection.assign(date=today.isoformat())[['date', 'TEAM_ID', 'mean_wins', 'p05', 'p95']]
    history = pd.concat([history[history.date != today.isoformat()] if history is not None else None, today_rows])
    history.to_csv(PROJECTIONS_FILE, index=False, float_format='%.3f')

    all_wins = pd.concat([finals.loc[finals.home_win == 1, 'home_team'], finals.loc[finals.home_win == 0, 'away_team']]).value_counts()
    all_games = pd.concat([finals.home_team, finals.away_team]).value_counts()
    pre = preseason.set_index('TEAM_ID')
    proj = projection.set_index('TEAM_ID')
    teams = []
    for t in TEAMS:
        teams.append(dict(team=espn.NBA_ABBREVIATIONS[t], wins=int(all_wins.get(t, 0)),
            losses=int(all_games.get(t, 0) - all_wins.get(t, 0)), sched_played=int(appearances.get(t, 0)),
            sched_wins=current[t], pre_expected_to_date=round(float(expected_to_date[t]), 2),
            pre_mean=round(float(pre.mean_wins[t]), 2), pre_p05=float(pre.p05[t]), pre_p95=float(pre.p95[t]),
            proj_mean=round(float(proj.mean_wins[t]), 2), proj_p05=float(proj.p05[t]), proj_p95=float(proj.p95[t]),
            elo_now=round(float(snap.ELO_RATING[t]), 1), elo_preseason=round(float(elo_state[t]), 1)))
    errors = np.array([x['sched_wins'] - x['pre_expected_to_date'] for x in teams])
    trend = []
    for day in sorted(played.game_date.unique()):
        upto = played[played.game_date <= day]
        w = pd.concat([upto.loc[upto.home_win == 1, 'home_team'], upto.loc[upto.home_win == 0, 'away_team']]).value_counts()
        g = preseason_games[preseason_games.SCHEDULE_ID.isin(upto.schedule_id)]
        e = (g.groupby('HOME_TEAM').p_model.sum().reindex(TEAMS, fill_value=0)
             + (1 - g.p_model).groupby(g.AWAY_TEAM).sum().reindex(TEAMS, fill_value=0))
        trend.append(dict(date=day, games=int(len(upto)),
                          mae=float(np.mean(np.abs(w.reindex(TEAMS, fill_value=0) - e)))))

    name = lambda t: espn.NBA_ABBREVIATIONS[int(t)]
    recent = [dict(date=r.game_date, away=name(r.away_team), home=name(r.home_team), p_model=round(r.p_model, 4),
                   p_elo=round(r.p_elo, 4), score=f'{int(r.away_score)}-{int(r.home_score)}', home_win=int(r.home_win),
                   source=r.source) for r in scored.iloc[::-1].head(80).itertuples()]
    todays = games[(games.game_date == today.isoformat())]
    upcoming = log[log.espn_id.isin(todays.espn_id)].merge(todays[['espn_id', 'start_utc', 'final', 'home_score', 'away_score']], on='espn_id')
    upcoming = [dict(away=name(r.away_team), home=name(r.home_team), start_utc=r.start_utc, p_model=round(r.p_model, 4),
                     p_elo=round(r.p_elo, 4), source=r.source, logged_at_utc=r.logged_at_utc,
                     final=bool(r.final), score=f'{int(r.away_score)}-{int(r.home_score)}' if r.final else None)
                for r in upcoming.sort_values('start_utc').itertuples()]
    unmatched = int(finals.schedule_id.isna().sum())

    payload = dict(
        updated_at_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), as_of=today.isoformat(),
        season=SEASON, model=dict(name=model['name'], trained_through=model['trained_through'],
                                  training_games=model['training_games'], seasons=model['training_seasons']),
        freeze=dict(created_at_utc=freeze['created_at_utc'], as_of=freeze['forecast_as_of'], mode=freeze['mode'],
                    n_sims=freeze['n_sims'], schedule_note=freeze['schedule_note'],
                    holdout=freeze['reference_holdout']),
        counts=dict(final_games=int(len(finals)), scored=int(len(scored)), live=int((scored.source == 'live').sum()),
                    schedule_games=int(len(schedule)), schedule_played=int(len(played)), not_in_schedule=unmatched,
                    remaining_schedule=int(len(remaining)), projection_sims=N_SIMS),
        game_metrics=metrics, calibration=calibration(scored.home_win, scored.p_model) if len(scored) else [],
        weekly=weekly, recent=recent, today=upcoming, teams=teams,
        standings_to_date=dict(mae=float(np.mean(np.abs(errors))), bias_top5=None, trend=trend),
        source='ESPN public scoreboard and box-score JSON; validated against stats.nba.com (see espn_validation.json)')
    order = sorted(teams, key=lambda x: -x['sched_wins'] / max(x['sched_played'], 1))
    payload['standings_to_date']['bias_top5'] = float(np.mean([x['sched_wins'] - x['pre_expected_to_date'] for x in order[:5]]))
    payload['standings_to_date']['bias_bottom5'] = float(np.mean([x['sched_wins'] - x['pre_expected_to_date'] for x in order[-5:]]))
    validation = DATA / 'espn_validation.json'
    if validation.exists():
        payload['espn_validation'] = json.loads(validation.read_text(encoding='utf-8'))
    SITE.parent.mkdir(parents=True, exist_ok=True)
    SITE.write_text(json.dumps(payload, separators=(',', ':')), encoding='utf-8')
    print(f"{today}: {len(finals)} finals, {len(scored)} scored ({payload['counts']['live']} live), "
          f"model LL {metrics['all']['model']['log_loss'] if metrics['all'] else float('nan'):.4f}")


if __name__ == '__main__':
    main()
