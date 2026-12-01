"""One-off local step: freeze the 2026-27 tracker model and preseason forecast.

Uses only stats.nba.com logs through the end of 2025-26 (cached locally) and
the official schedule published 2026-08-13. Nothing from 2026-27 is read, so
the preseason forecast uses only information available before 2026-10-20,
although it was generated retrospectively on the date recorded in metadata.

    .venv/Scripts/python.exe -m tracker.freeze
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.build_team_features import add_basic_fields, add_rolling_features, compute_elo_ratings
from src.models.player_game_model import game_frame, make_classifier, metrics
from tracker.espn import NBA_ABBREVIATIONS
from tracker.model import elo_probability, export_linear, game_features, predict_linear, simulate, snapshot

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
LIVE = RAW / 'live_preseason' / 'v1_20260922T113549Z_c79af6'
OUT = ROOT / 'tracker' / 'data'
SEASON, SEASON_START = '2026-27', pd.Timestamp('2026-10-20')
SEED, N_SIMS = 2027, 10_000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [RAW / 'team_game_logs_combined.parquet', LIVE / 'team_game_logs_2025-26.parquet',
               LIVE / 'schedule_2026-27.parquet']
    history = pd.concat([pd.read_parquet(p) for p in sources[:2]], ignore_index=True)
    if pd.to_datetime(history.GAME_DATE).max() >= SEASON_START:
        raise ValueError('Training history reaches the 2026-27 season')
    basic = add_basic_fields(history)
    features = add_rolling_features(basic)
    elo_state = {}
    compute_elo_ratings(basic, final_ratings=elo_state)

    games = game_frame(features)
    games = games[games.SEASON_YEAR >= 2018].reset_index(drop=True)  # Same window as team_linear.
    columns = [c for c in games if c.startswith(('DIFF_', 'AVG_'))]

    # Reference check: identical procedure, trained through 2024-25, scored on 2025-26.
    train, held = games[games.SEASON_YEAR <= 2025], games[games.SEASON_YEAR == 2026]
    reference = make_classifier('linear', SEED).fit(train[columns], train.TARGET)
    held_elo = elo_probability(held.AVG_ELO_RATING + held.DIFF_ELO_RATING / 2,
                               held.AVG_ELO_RATING - held.DIFF_ELO_RATING / 2, held.DIFF_NEUTRAL_GAME)
    holdout = dict(season='2025-26', trained_through=str(train.GAME_DATE.max().date()),
                   model=metrics(held.TARGET, reference.predict_proba(held[columns])[:, 1]),
                   elo=metrics(held.TARGET, held_elo),
                   home_rate=metrics(held.TARGET, np.full(len(held), train.TARGET.mean())))

    final = make_classifier('linear', SEED).fit(games[columns], games.TARGET)
    exported = export_linear(final, columns, dict(
        name='team_linear', trained_through=str(games.GAME_DATE.max().date()), training_games=int(len(games)),
        training_seasons='2017-18 to 2025-26', seed=SEED, training_home_win_rate=float(games.TARGET.mean())))
    gap = np.abs(predict_linear(exported, games) - final.predict_proba(games[columns])[:, 1]).max()
    if gap > 1e-9:
        raise AssertionError(f'Exported model disagrees with scikit-learn by {gap}')

    schedule = pd.read_parquet(sources[2])
    schedule = schedule.rename(columns={'GAME_ID': 'SCHEDULE_ID'})[
        ['SCHEDULE_ID', 'GAME_DATE', 'HOME_TEAM', 'AWAY_TEAM', 'NEUTRAL_GAME']]
    schedule['GAME_DATE'] = pd.to_datetime(schedule.GAME_DATE).dt.normalize()
    schedule['GAME_ID'] = schedule.SCHEDULE_ID
    teams = sorted(NBA_ABBREVIATIONS)
    if set(schedule.HOME_TEAM) | set(schedule.AWAY_TEAM) != set(teams):
        raise ValueError('Schedule teams do not match the 30 NBA teams')

    empty = pd.DataFrame(columns=['GAME_ID', 'TEAM_ID', 'TEAM_ABBREVIATION', 'GAME_DATE', 'MATCHUP', 'WL'])
    snap = snapshot(empty, SEASON, elo_state, SEASON_START, teams)
    pre = game_features(snap, schedule)
    pre['p_model'] = predict_linear(exported, pre)
    pre['p_elo'] = elo_probability(pre.ELO_HOME, pre.ELO_AWAY, pre.NEUTRAL_GAME)
    forecast = simulate(pre.p_model, pre, teams, {}, N_SIMS, SEED)
    forecast['team'] = forecast.TEAM_ID.map(NBA_ABBREVIATIONS)
    forecast['preseason_elo'] = forecast.TEAM_ID.map(elo_state)

    schedule[['SCHEDULE_ID', 'GAME_DATE', 'HOME_TEAM', 'AWAY_TEAM', 'NEUTRAL_GAME']].assign(
        GAME_DATE=schedule.GAME_DATE.dt.date).to_csv(OUT / 'schedule_2026-27.csv', index=False)
    pre[['SCHEDULE_ID', 'GAME_DATE', 'HOME_TEAM', 'AWAY_TEAM', 'p_model', 'p_elo']].assign(
        GAME_DATE=pre.GAME_DATE.dt.date).to_csv(OUT / 'preseason_games.csv', index=False, float_format='%.6f')
    forecast.to_csv(OUT / 'preseason_forecast.csv', index=False, float_format='%.4f')
    (OUT / 'model.json').write_text(json.dumps(exported, indent=1), encoding='utf-8')
    (OUT / 'elo_preseason.json').write_text(json.dumps({str(k): v for k, v in sorted(elo_state.items())}, indent=1),
                                            encoding='utf-8')
    metadata = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        forecast_as_of=str(SEASON_START.date()), season=SEASON, n_sims=N_SIMS, seed=SEED,
        mode='Retrospective preseason forecast: inputs limited to data available before 2026-10-20, '
             'but generated after the season had started.',
        schedule_games=int(len(schedule)), schedule_note='Official schedule dated 2026-08-13 names 1,200 games '
             '(80 per team); 30 NBA Cup/TBD games were unassigned and are not simulated.',
        frozen_features='Elo and rest days only; rolling form is unknown before tip-off and imputed.',
        sources={p.name: sha256(p) for p in sources}, reference_holdout=holdout)
    (OUT / 'freeze_metadata.json').write_text(json.dumps(metadata, indent=1), encoding='utf-8')
    print(json.dumps(dict(holdout_model_ll=holdout['model']['log_loss'], holdout_elo_ll=holdout['elo']['log_loss'],
                          export_gap=float(gap)), indent=1))
    print(forecast.sort_values('mean_wins', ascending=False)[['team', 'mean_wins', 'p05', 'p95']].to_string(index=False))


if __name__ == '__main__':
    main()
