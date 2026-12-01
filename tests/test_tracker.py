import unittest

import numpy as np
import pandas as pd

from src.models.player_game_model import TEAM_COLUMNS as SOURCE_TEAM_COLUMNS, make_classifier
from tracker.model import TEAM_COLUMNS, export_linear, game_features, predict_linear, simulate, snapshot
from tracker.update import match_schedule

TEAMS = [1, 2, 3, 4]


def results_frame():
    rows, day = [], pd.Timestamp('2026-10-20')
    pairs = [(1, 2), (3, 4), (1, 3), (2, 4), (4, 1), (3, 2), (2, 1), (4, 3)]
    for n, (home, away) in enumerate(pairs):
        date = day + pd.Timedelta(days=2 * (n // 2))
        for team, opp, sep, pts in [(home, away, ' vs. ', 110 + n), (away, home, ' @ ', 100 + 2 * n)]:
            rows.append(dict(GAME_ID=f'g{n}', TEAM_ID=team, TEAM_ABBREVIATION=str(team), GAME_DATE=date,
                             MATCHUP=f'{team}{sep}{opp}', WL='W' if pts == max(110 + n, 100 + 2 * n) else 'L',
                             PTS=pts, FGM=40, FGA=85, FG3M=12, FTM=15, FTA=20, OREB=10, DREB=33, TOV=13))
    return pd.DataFrame(rows)


class TrackerTests(unittest.TestCase):
    def test_team_columns_mirror_source(self):
        self.assertEqual(TEAM_COLUMNS, SOURCE_TEAM_COLUMNS)

    def test_snapshot_ignores_same_day_and_future_results(self):
        results = results_frame()
        cutoff = pd.Timestamp('2026-10-24')
        base = snapshot(results, '2026-27', {}, cutoff, TEAMS)
        changed = results.copy()
        later = pd.to_datetime(changed.GAME_DATE) >= cutoff
        changed.loc[later, 'PTS'] = 200
        changed.loc[later, 'WL'] = changed.loc[later, 'WL'].map({'W': 'L', 'L': 'W'})
        after = snapshot(changed, '2026-27', {}, cutoff, TEAMS)
        pd.testing.assert_frame_equal(base[TEAM_COLUMNS], after[TEAM_COLUMNS])
        # An earlier result does move the snapshot.
        earlier = results.copy()
        earlier.loc[0, 'PTS'] = 150
        self.assertFalse(base.ELO_RATING.equals(snapshot(earlier, '2026-27', {}, cutoff, TEAMS).ELO_RATING))

    def test_initial_elo_is_continued(self):
        snap = snapshot(results_frame().iloc[:0], '2026-27', {1: 1600.0}, '2026-10-20', TEAMS)
        self.assertEqual(snap.ELO_RATING[1], 1600.0)
        self.assertEqual(snap.ELO_RATING[2], 1500.0)

    def test_exported_model_matches_scikit_learn(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame(rng.normal(size=(300, 3)), columns=['a', 'b', 'c'])
        frame.loc[::7, 'b'] = np.nan
        y = (frame.a.fillna(0) + rng.normal(size=300) > 0).astype(int)
        fitted = make_classifier('linear').fit(frame, y)
        exported = export_linear(fitted, ['a', 'b', 'c'], {})
        np.testing.assert_allclose(predict_linear(exported, frame), fitted.predict_proba(frame)[:, 1], atol=1e-12)

    def test_rest_days_follow_schedule(self):
        snap = snapshot(results_frame(), '2026-27', {}, '2026-10-28', TEAMS)
        games = pd.DataFrame(dict(GAME_ID=['a', 'b'], GAME_DATE=pd.to_datetime(['2026-10-28', '2026-10-30']),
                                  HOME_TEAM=[1, 1], AWAY_TEAM=[2, 3], NEUTRAL_GAME=[0, 0]))
        features = game_features(snap, games)
        # Team 1 rests 2 days twice; team 3 last played 2026-10-26, so 4 days before the second game.
        self.assertEqual(features.AVG_DAYS_SINCE_LAST_GAME.tolist(), [2.0, 3.0])

    def test_simulation_conserves_wins_and_is_seeded(self):
        games = pd.DataFrame(dict(HOME_TEAM=[1, 3, 2], AWAY_TEAM=[2, 4, 4]))
        first = simulate([.6, .5, .4], games, TEAMS, {1: 3}, 500, 7)
        self.assertAlmostEqual(first.mean_wins.sum(), 3 + 3)
        pd.testing.assert_frame_equal(first, simulate([.6, .5, .4], games, TEAMS, {1: 3}, 500, 7))

    def test_rescheduled_game_matches_original_slot(self):
        schedule = pd.DataFrame(dict(SCHEDULE_ID=['s1', 's2'], GAME_DATE=['2026-11-01', '2026-11-03'],
                                     HOME_TEAM=[1, 3], AWAY_TEAM=[2, 4]))
        games = pd.DataFrame(dict(espn_id=['e1', 'e2', 'e3'], game_date=['2026-11-01', '2026-11-20', '2026-12-10'],
                                  home_team=[1, 3, 2], away_team=[2, 4, 1]))
        self.assertEqual(match_schedule(games, schedule).tolist()[:2], ['s1', 's2'])
        self.assertTrue(pd.isna(match_schedule(games, schedule).iloc[2]))


if __name__ == '__main__':
    unittest.main()
