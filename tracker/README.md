# 2026–27 accuracy tracker

Daily comparison of the project's frozen team-only game model with the real 2026–27 season, published at `site/tracker/`.

## What runs where

| Step | Where | Command |
| --- | --- | --- |
| Freeze model, preseason Elo and preseason forecast (once) | Local, needs `data/raw` caches | `.venv/Scripts/python.exe -m tracker.freeze` |
| Check ESPN rows against stats.nba.com | Local | `.venv/Scripts/python.exe -m tracker.validate_espn` |
| Fetch results, log and score predictions, re-simulate, write `site/tracker/data.json` | GitHub Actions at 13:17, 16:17, 19:17 and 22:17 UTC (`.github/workflows/pages.yml`) | `python -m tracker.update` |

The daily job needs only `tracker/requirements.txt` (NumPy, pandas, requests). The model is stored as JSON coefficients (`data/model.json`) and checked against scikit-learn when frozen.

## Files in `data/`

- `model.json`: `team_linear` logistic model trained on 2017–18 to 2025–26 (stats.nba.com logs).
- `elo_preseason.json`: Elo after the last 2025–26 game; 2026–27 Elo continues from it.
- `preseason_forecast.csv`, `preseason_games.csv`: as-of-2026-10-20 forecast (10,000 trials) and its per-game probabilities. Inputs predate the season, but it was generated on 2026-12-01.
- `schedule_2026-27.csv`: the 1,200 named games in the official 2026-08-13 schedule. 30 unassigned NBA Cup games are excluded.
- `espn_games.csv`, `results_2026-27.csv`: ESPN scoreboard games and NBA-schema team box scores.
- `predictions.csv`: append-only prediction log. `live` rows were written before tip-off; `backfill` rows were written later from earlier results only.
- `projections.csv`: each day's rest-of-season simulation (5,000 trials).
- `espn_validation.json`: row-by-row comparison with stats.nba.com.

## Limitations

The player-aware model is not run here because it needs player logs and local caches. The model knows no injuries or transactions. Standings cover the named schedule only (80 games per team). Week-level accuracy over a few dozen games is mostly noise. GitHub can start scheduled runs hours late; a game first logged after its tip-off is recorded as backfill, so it never counts as live.
