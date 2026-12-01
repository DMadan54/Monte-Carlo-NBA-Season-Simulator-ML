"""Local check: ESPN-derived team rows versus stats.nba.com LeagueGameLog for 2026-27.

    .venv/Scripts/python.exe -m tracker.validate_espn
"""
import json
from datetime import datetime, timezone

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

from tracker.update import DATA, RESULTS_FILE, SEASON

COLUMNS = ['PTS', 'FGM', 'FGA', 'FG3M', 'FTM', 'FTA', 'OREB', 'DREB', 'TOV']


def main():
    nba = leaguegamelog.LeagueGameLog(season=SEASON, player_or_team_abbreviation='T', timeout=60).get_data_frames()[0]
    nba['GAME_DATE'] = pd.to_datetime(nba.GAME_DATE).dt.date.astype(str)
    espn = pd.read_csv(RESULTS_FILE)
    merged = espn.merge(nba, on=['GAME_DATE', 'TEAM_ID'], suffixes=('_espn', '_nba'), how='outer', indicator=True)
    both = merged[merged._merge == 'both']
    mismatches = {c: int((both[f'{c}_espn'] != both[f'{c}_nba']).sum()) for c in COLUMNS}
    mismatches['WL'] = int((both.WL_espn != both.WL_nba).sum())
    mismatches['IS_HOME'] = int((both.MATCHUP_espn.str.contains('@') != both.MATCHUP_nba.str.contains('@')).sum())
    examples = both.loc[(both[[f'{c}_espn' for c in COLUMNS]].to_numpy() != both[[f'{c}_nba' for c in COLUMNS]].to_numpy()).any(axis=1),
                        ['GAME_DATE', 'TEAM_ID'] + [f'{c}_{s}' for c in COLUMNS for s in ('espn', 'nba')]].head(5)
    report = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                  espn_rows=int(len(espn)), nba_rows=int(len(nba)), matched_rows=int(len(both)),
                  espn_only=int((merged._merge == 'left_only').sum()), nba_only=int((merged._merge == 'right_only').sum()),
                  mismatched_rows_by_column=mismatches, examples=examples.to_dict('records'))
    (DATA / 'espn_validation.json').write_text(json.dumps(report, indent=1, default=str), encoding='utf-8')
    print(json.dumps(report, indent=1, default=str))


if __name__ == '__main__':
    main()
