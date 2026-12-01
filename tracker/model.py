"""Frozen team-only game model, past-only features, and Monte Carlo standings.

The model is the project's ``team_linear`` baseline (median imputation with
missing indicators, standardisation, L2 logistic regression on home-minus-away
and average team features). It is exported to plain JSON so the cloud job can
predict with NumPy alone, without unpickling a scikit-learn object.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.build_team_features import add_basic_fields, add_rolling_features

# Mirrors src.models.player_game_model.TEAM_COLUMNS (checked by tests/test_tracker.py);
# copied so the cloud job does not need LightGBM just to import a column list.
TEAM_COLUMNS = ['ROLL_WIN_PCT', 'ROLL_POINT_DIFF', 'DAYS_SINCE_LAST_GAME', 'ROLL_EFG', 'ROLL_TOV_PCT',
                'ROLL_ORB_PCT', 'ROLL_FTR', 'ROLL_EFG_OPP', 'ROLL_TOV_PCT_OPP', 'ROLL_ORB_PCT_OPP',
                'ROLL_FTR_OPP', 'ROLL_EFG_DIFF', 'SEASON_POINT_DIFF', 'EMA_POINT_DIFF', 'ELO_RATING']

STAT_COLUMNS = ['PTS', 'FGM', 'FGA', 'FG3M', 'FTM', 'FTA', 'OREB', 'DREB', 'TOV']
ELO_HOME_ADVANTAGE = 100.0


# ---------------------------------------------------------------- model export
def export_linear(pipeline, features: list[str], metadata: dict) -> dict:
    imputer, scaler, logistic = (pipeline.steps[i][1] for i in range(3))
    indicator = getattr(imputer, 'indicator_', None)
    return dict(
        kind='median_impute_indicator_standardise_logistic', features=list(features),
        medians=[float(v) for v in imputer.statistics_],
        indicator_columns=[int(i) for i in (indicator.features_ if indicator is not None else [])],
        scale_mean=[float(v) for v in scaler.mean_], scale_sd=[float(v) for v in scaler.scale_],
        coefficients=[float(v) for v in logistic.coef_[0]], intercept=float(logistic.intercept_[0]),
        **metadata)


def predict_linear(model: dict, frame: pd.DataFrame) -> np.ndarray:
    values = frame[model['features']].to_numpy(dtype=float)
    missing = np.isnan(values)
    filled = np.where(missing, np.asarray(model['medians']), values)
    design = np.hstack([filled, missing[:, model['indicator_columns']].astype(float)])
    design = (design - np.asarray(model['scale_mean'])) / np.asarray(model['scale_sd'])
    logits = design @ np.asarray(model['coefficients']) + model['intercept']
    return 1.0 / (1.0 + np.exp(-logits))


def elo_probability(home_elo, away_elo, neutral):
    advantage = np.where(np.asarray(neutral) == 1, 0.0, ELO_HOME_ADVANTAGE)
    return 1.0 / (1.0 + 10 ** ((np.asarray(away_elo) - np.asarray(home_elo) - advantage) / 400.0))


# ---------------------------------------------------------------- features
def team_features(results: pd.DataFrame, season: str, initial_elo: dict) -> pd.DataFrame:
    """Past-only team-game features for one season, Elo continued from ``initial_elo``."""
    frame = results.copy()
    frame['SEASON'] = season
    return add_rolling_features(add_basic_fields(frame), {int(k): v for k, v in initial_elo.items()})


def snapshot(results: pd.DataFrame, season: str, initial_elo: dict, cutoff, team_ids) -> pd.DataFrame:
    """Each team's feature values as of ``cutoff`` using only games strictly before it.

    Placeholder pairings at the cutoff date let the existing shift(1) feature code
    produce pre-game values; their zero box scores are never read by any feature.
    """
    cutoff = pd.Timestamp(cutoff)
    history = results[pd.to_datetime(results.GAME_DATE) < cutoff].copy()
    teams = sorted(int(t) for t in team_ids)
    if len(teams) % 2:
        raise ValueError('Snapshot needs an even number of teams')
    placeholders = []
    for i in range(0, len(teams), 2):
        for team, opponent, separator in [(teams[i], teams[i + 1], ' vs. '), (teams[i + 1], teams[i], ' @ ')]:
            placeholders.append(dict(GAME_ID=f'snapshot_{i}', TEAM_ID=team, TEAM_ABBREVIATION=str(team),
                                     GAME_DATE=cutoff, MATCHUP=f'{team}{separator}{opponent}', WL='L',
                                     **{c: 0 for c in STAT_COLUMNS}))
    frame = pd.concat([history, pd.DataFrame(placeholders)], ignore_index=True)
    frame['GAME_DATE'] = pd.to_datetime(frame.GAME_DATE)
    features = team_features(frame, season, initial_elo)
    snap = features[features.GAME_ID.astype(str).str.startswith('snapshot_')].set_index('TEAM_ID')
    last = history.assign(GAME_DATE=pd.to_datetime(history.GAME_DATE)).groupby('TEAM_ID').GAME_DATE.max()
    snap['LAST_GAME_DATE'] = last.reindex(snap.index)
    return snap


def game_features(snap: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Model features for scheduled games from a frozen team snapshot.

    Rest days come from the published schedule sequence, which is known in advance.
    """
    games = games.sort_values(['GAME_DATE', 'GAME_ID']).reset_index(drop=True)
    home = snap.loc[games.HOME_TEAM.astype(int)].reset_index(drop=True)
    away = snap.loc[games.AWAY_TEAM.astype(int)].reset_index(drop=True)
    values = {'DIFF_NEUTRAL_GAME': games.NEUTRAL_GAME.to_numpy()}
    for name in TEAM_COLUMNS:
        if name == 'DAYS_SINCE_LAST_GAME':
            continue
        values[f'DIFF_{name}'] = home[name].to_numpy(dtype=float) - away[name].to_numpy(dtype=float)
        values[f'AVG_{name}'] = (home[name].to_numpy(dtype=float) + away[name].to_numpy(dtype=float)) / 2
    last = {t: d for t, d in snap.LAST_GAME_DATE.items()}
    rest_home, rest_away = [], []
    for game in games.itertuples():
        day = pd.Timestamp(game.GAME_DATE)
        rest = [np.nan if pd.isna(last.get(t)) else (day - pd.Timestamp(last[t])).days
                for t in (game.HOME_TEAM, game.AWAY_TEAM)]
        rest_home.append(rest[0]); rest_away.append(rest[1])
        last[game.HOME_TEAM] = last[game.AWAY_TEAM] = day
    values['DIFF_DAYS_SINCE_LAST_GAME'] = np.array(rest_home, dtype=float) - np.array(rest_away, dtype=float)
    values['AVG_DAYS_SINCE_LAST_GAME'] = (np.array(rest_home, dtype=float) + np.array(rest_away, dtype=float)) / 2
    out = pd.DataFrame(values)
    out['ELO_HOME'] = home.ELO_RATING.to_numpy(dtype=float)
    out['ELO_AWAY'] = away.ELO_RATING.to_numpy(dtype=float)
    return pd.concat([games, out], axis=1)


# ---------------------------------------------------------------- simulation
def simulate(probabilities, games: pd.DataFrame, team_ids, current_wins: dict, n_sims: int, seed: int):
    """Win distribution: current wins plus Bernoulli outcomes of remaining games."""
    teams = sorted(int(t) for t in team_ids)
    index = {t: i for i, t in enumerate(teams)}
    home = games.HOME_TEAM.astype(int).map(index).to_numpy()
    away = games.AWAY_TEAM.astype(int).map(index).to_numpy()
    rng = np.random.default_rng(seed)
    wins = np.tile(np.array([current_wins.get(t, 0) for t in teams], dtype=int), (n_sims, 1))
    outcomes = rng.random((n_sims, len(games))) < np.asarray(probabilities)[None, :]
    rows = np.arange(n_sims)[:, None]
    np.add.at(wins, (rows, np.broadcast_to(home, outcomes.shape)), outcomes.astype(int))
    np.add.at(wins, (rows, np.broadcast_to(away, outcomes.shape)), (~outcomes).astype(int))
    if not np.all(wins.sum(axis=1) == sum(current_wins.get(t, 0) for t in teams) + len(games)):
        raise AssertionError('League wins not conserved')
    return pd.DataFrame(dict(TEAM_ID=teams, mean_wins=wins.mean(axis=0),
                             p05=np.quantile(wins, .05, axis=0), p50=np.quantile(wins, .5, axis=0),
                             p95=np.quantile(wins, .95, axis=0)))
