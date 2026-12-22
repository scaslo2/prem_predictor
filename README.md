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
| xG variant | Rates teams partly on shot-based xG (chances created and allowed) instead of only goals, so a team on a lucky or unlucky run gets pulled back toward its real level. Backtestable. | `epl/xg.py` |
| Injuries variant | Injuries, suspensions and doubts from the Fantasy Premier League API, weighted by each player's importance (share of team xG + xA, minutes, position, and how often he's in the headlines). Manager changes in headlines are flagged. | `epl/players.py` |
| Styles & shapes (experimental) | Pulls every game's starting formation and team stats (possession, passes, long balls, crosses, tackles, clearances, shots) from ESPN. Each team gets a one-word style tag and its most-used shape from its last 19 games. Matchup effects (does style X do better against style Y, or shape X against shape Y, than team strength alone predicts?) nudge expected goals. **Runs as its own "styles" variant**, like sentiment. | `epl/styles.py` |
| Cohesion (experimental) | Is a side a settled unit or still finding itself? Uses ESPN starting elevens: lineup changes, how often the usual XI has started together, new signings, and shape changes. The more settled side gets a small expected-goals nudge. Built on the xG ratings, with red cards in past games allowed for. **Runs as its own "cohesion" variant.** | `epl/cohesion.py` |
| Logging | Every run is saved under `data/predictions/runs/<date-time>/` and appended to `match_log.csv` and `table_log.csv`. | `epl/logbook.py` |
| Grading | Each run grades all earlier predictions against actual results (accuracy, log loss, Brier, RPS), base and sentiment side by side. | `epl/evaluate.py` |

### Variants

Every run logs each of these side by side, and the scorecard grades each one against
the base model **on the same games**:

| Variant | What changes | Can be backtested? |
|---|---|---|
| `base` | Dixon-Coles on goals | yes |
| `sentiment` | general news mood nudges xG | no (no headline archive) |
| `xg` | ratings blend goals and shot-based xG | yes: `python -m epl backtest --season 2025 --xg-blend 0.5` |
| `availability` | missing players lower a team's xG / raise the opponent's | no (FPL only has current status) |
| `xg+availability` | both | partly |

xG backtest (walk-forward, log loss, lower is better; bookmakers in brackets):

| Season | Base | xG blend 0.5 | Pure xG |
|---|---|---|---|
| 2025/26 | 1.043 | 1.028 | 1.025 (books 1.015) |
| 2026/27 so far (150 games) | 1.040 | 1.036 | 1.051 (books 1.043) |

### Is sentiment helping or skewing?

Both variants are logged on every run. The scorecard compares them **on the same
games** (the `base (same games as sentiment)` row). If sentiment's log loss isn't lower
after ~100 graded games, turn its `weight` down or off in `config.yaml`. Every
headline and its score is saved in each run folder, so you can see why a team was nudged.

Sentiment can't be backtested on past seasons (there's no archive of old headlines),
so the only honest test is going forward. That's why it's logged from the first run.

### Do styles and shapes matter?

`data/styles/effects.json` holds the latest answer. Each match is compared with what the
base model expected *before* kickoff, so "good teams win" is taken out and only the matchup
is left. Effects are shrunk hard toward "no effect" (`k` in `config.yaml`) and re-estimated
every 28 days (`python -m epl styles` to do it now).

First result (Dec 2026, 1,218 games since 2023/24): most matchups sit within normal luck.
A few stand out at about 2-3x the noise level (counter-attacking teams vs pressing teams,
4-2-3-1 vs 4-3-3, 4-3-3 vs a back three), but in a week-by-week test on 870 games the
styles variant only moved log loss from 1.0018 to 1.0010 (accuracy 50% either way). That's
why it runs at half strength (`weight: 0.5`) as a separate variant and gets graded live.

The style tags are rule-based and explainable: each team's averages are compared with the
league, and the tag is the style it stands out for most (Possession, Pressing, Direct,
Counter, Low-block, Wide), or Balanced if nothing stands out. PPDA is approximate: ESPN
doesn't split passes by pitch zone, so it uses opponent passes anywhere per tackle,
interception or foul.

### Does cohesion matter?

Week-by-week replay of 1,290 games, 2023/24 to Dec 2026 (log loss, lower is better):

| Version | Log loss | Accuracy |
|---|---|---|
| Base | 0.987 | 51.8% |
| xG | 0.982 | 52.8% |
| xG + red cards allowed for | 0.982 | 52.3% |
| xG + red cards + cohesion | 0.980 | 52.6% |

The cohesion step is small and within luck: it helped clearly in 2024/25, barely in 2023/24, and
hurt slightly in 2025/26 and 2026/27. The 0.980 is also a little flattering, because `weight` was
set using these same seasons (0.981 when it is learned only from earlier games). Crediting goals
overturned by VAR was tested too and didn't help, so it's left out. Re-run a season with
`python -m epl cohesion --season 2025`.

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
python -m epl styles                  # re-estimate style/shape matchup effects now
python -m epl run --no-styles         # skip the styles variant
python -m epl cohesion --season 2025  # test the cohesion variant on a past season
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
true xG from Understat when it's reachable (shot-based xG is a proxy), rest days and
fixture congestion, a better prior for promoted teams from Championship form, and
blending with bookmaker odds.

## Setup (one time)

1. **Settings → Pages → Build and deployment → Source: GitHub Actions.**
2. **Settings → Actions → General → Workflow permissions: Read and write.**
3. Actions → Predict → Run workflow.

The original 2022 plan for this repo is kept in `notes/original_plan_2022.md`.
