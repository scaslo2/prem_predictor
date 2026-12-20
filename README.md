# Prem Predictor

Predicts Premier League results from historical data, simulates the rest of the
season into a predicted final table, and logs every run with a date so we can
watch trends and grade the model against what actually happened.

**Dashboard:** https://scaslo2.github.io/prem_predictor/ (after GitHub Pages is switched on, see Setup).

## How it works

| Step | What happens | Code |
|---|---|---|
| Data | Results for the current season + 3 previous seasons from football-data.co.uk (openfootball as backup). | `epl/data.py` |
| Base model | Dixon-Coles: every team gets an attack and a defence rating, plus a home advantage. Recent games count more (time decay). Goals are Poisson with a low-score draw correction. | `epl/model.py` |
| Match predictions | Home / draw / away probabilities, expected goals and most likely score for the next 14 days of fixtures. | `epl/model.py` |
| Predicted table | Plays out every remaining fixture 10,000 times. Gives expected points, likely range, and title / top 4 / relegation odds. | `epl/simulate.py` |
| News sentiment (experimental) | Pulls the last 7 days of headlines per team (Google News + BBC), scores tone with VADER, and nudges expected goals a little for games in the next 10 days. **Always runs as a separate variant next to the base model**, so it can't quietly skew the main prediction. | `epl/sentiment.py` |
| Logging | Every run is saved under `data/predictions/runs/<date-time>/` and appended to `match_log.csv` and `table_log.csv`. | `epl/logbook.py` |
| Grading | Each run grades all earlier predictions against actual results (accuracy, log loss, Brier, RPS), base and sentiment side by side. | `epl/evaluate.py` |

### Is sentiment helping or skewing?

Both variants are logged on every run. The scorecard compares them **on the same
games** (the `base (same games as sentiment)` row). If sentiment's log loss isn't lower
after ~100 graded games, turn its `weight` down or off in `config.yaml`. Every
headline and its score is saved in each run folder, so you can see why a team was nudged.

Sentiment can't be backtested on past seasons (there's no archive of old headlines),
so the only honest test is going forward. That's why it's logged from the first run.

## Running it

### From GitHub (nothing to install)
Actions tab → **Predict** → **Run workflow**. It also runs by itself every Tuesday and
Friday at 07:00 UTC. Each run commits its dated log to `data/predictions/` and
refreshes the dashboard.

### Locally
```bash
pip install -r requirements.txt
python -m epl run                     # predict + log + refresh docs/data
python -m epl run --no-sentiment
python -m epl evaluate                # grade past predictions vs results
python -m epl backtest --season 2025  # replay 2025/26 week by week
python -m epl backtest --season 2025 --tune   # grid-search decay & shrinkage
python -m epl backfill                # replay this season weekly to seed the log, then a live run
pytest -q
```
View the dashboard locally: `cd docs && python -m http.server`, then open http://localhost:8000.

## Accuracy so far (walk-forward backtests, refit weekly on past data only)

| Season | Accuracy | Log loss | Baseline log loss (league-average H/D/A rates) |
|---|---|---|---|
| 2024/25 | 53% | 0.977 | 1.083 |
| 2025/26 | 50% | 1.010 | – |

Bookmakers usually land around 53-55% accuracy. Lower log loss is better: it rewards
being confident when right and punishes being confident when wrong.

## Tuning knobs (`config.yaml`)

- `model.xi`: how fast old games fade. Tuned by backtest to 0.003/day (~8 month half-life).
- `model.ridge`: shrinks ratings toward average; matters most for promoted teams.
- `sentiment.weight`: how much news can move expected goals. Starts at 0.05 (about ±5%).

## Next nuances to try

Each plugs in as another `MatchAdjustment` variant so it gets the same side-by-side test:
injuries and suspensions, shots and shots on target (already in the football-data files),
manager changes, rest days and fixture congestion, a better prior for promoted teams
from Championship form, and blending with bookmaker odds.

## Setup (one time)

1. **Settings → Pages → Build and deployment → Source: GitHub Actions.**
2. **Settings → Actions → General → Workflow permissions: Read and write.**
3. Actions → Predict → Run workflow.

The original 2022 plan for this repo is kept in `notes/original_plan_2022.md`.
