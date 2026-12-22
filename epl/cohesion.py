"""Team cohesion: is a side a settled unit, or still finding itself?

Data: starting elevens, shapes and red cards from ESPN's public match summaries,
cached in data/cohesion/lineups.csv (one row per game), so each run only downloads
games it hasn't seen.

Four signals per team, using only games already played:
* settled      - share of the XI kept from one game to the next (last 5 changes)
* familiarity  - how often each pair in the usual XI has started together in the past year
* newcomers    - share of recent starts by players who hadn't started for the club before this season
* shape_share  - how often the team starts in its most-used formation (last 10 games)

They are averaged into one index, and the gap between the two teams' indexes nudges
expected goals ("cohesion" variant).

The variant also rates teams with red cards allowed for: goals and shots scored against
ten men count for less, and those scored with ten men count for more (`add_red_cards`).
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .data import normalise_team
from .model import MatchAdjustment
from .styles import ESPN, FIRST_SEASON, _get_json

log = logging.getLogger(__name__)

COHESION_DIR = Path(__file__).resolve().parent.parent / "data" / "cohesion"
CACHE = COHESION_DIR / "lineups.csv"
CACHE_COLS = ["event_id", "date", "season", "home", "away", "home_xi", "away_xi",
              "home_shape", "away_shape", "reds"]

SIGNALS = ["settled", "familiarity", "newcomers", "shape_share"]
# Typical spread of each signal between teams (2022/23 and 2023/24), and which way is "cohesive".
SPREAD = {"settled": 0.084, "familiarity": 0.150, "newcomers": 0.137, "shape_share": 0.232}
SIGN = {"settled": 1, "familiarity": 1, "newcomers": -1, "shape_share": 1}

# Scoring rate with a man more / a man fewer, relative to 11 v 11 (measured on 2022/23 and 2023/24).
MAN_UP, MAN_DOWN = 1.6, 0.6
MATCH_MINUTES = 95


# ------------------------------------------------------------------ fetching
def _minute(display) -> int | None:
    m = re.match(r"(\d+)'", display or "")
    return int(m[1]) if m else None


def _season(day: pd.Timestamp) -> int:
    return day.year if day.month >= 7 else day.year - 1


def parse_lineups(event_id: str, summary: dict) -> dict | None:
    """One cache row from an ESPN match summary. None if the lineups aren't there."""
    comp = summary.get("header", {}).get("competitions", [{}])[0]
    side = {c["team"]["id"]: c["homeAway"] for c in comp.get("competitors", [])}
    row = {"event_id": str(event_id), "date": comp.get("date", "")[:10]}
    for c in comp.get("competitors", []):
        row[c["homeAway"]] = normalise_team(c["team"]["displayName"])
    for r in summary.get("rosters") or []:
        s = side.get(r["team"]["id"])
        xi = [p["athlete"]["id"] for p in r.get("roster", []) if p.get("starter")]
        if s is None or len(xi) != 11:
            return None
        row[f"{s}_xi"], row[f"{s}_shape"] = " ".join(xi), r.get("formation")
    if not {"home", "away", "home_xi", "away_xi"} <= set(row):
        return None
    reds = []
    for k in summary.get("keyEvents") or []:
        s = side.get((k.get("team") or {}).get("id"))
        minute = _minute(k.get("clock", {}).get("displayValue"))
        if k["type"]["text"] == "Red Card" and s and minute is not None:
            reds.append(f"{s}:{minute}")
    row["reds"] = " ".join(reds)
    row["season"] = _season(pd.Timestamp(row["date"]))
    return row


def load_lineups(results: pd.DataFrame, refresh: bool = True) -> pd.DataFrame:
    """Lineups for every result since FIRST_SEASON, downloading only what's missing."""
    cache = (pd.read_csv(CACHE, dtype={"event_id": str, "home_xi": str, "away_xi": str})
             if CACHE.exists() else pd.DataFrame(columns=CACHE_COLS))
    if refresh:
        have = set(zip(cache["season"], cache["home"], cache["away"]))
        need = results[results["season"] >= FIRST_SEASON]
        need = need[[k not in have for k in zip(need["season"], need["home"], need["away"])]]
        seen, new = set(cache["event_id"]), []
        for day in sorted(set(need["date"].dt.normalize())):
            try:
                events = _get_json(f"{ESPN}/scoreboard", {"dates": day.strftime("%Y%m%d")}).get("events", [])
            except Exception as exc:
                log.warning("ESPN scoreboard %s failed: %s", day.date(), exc)
                continue
            for ev in events:
                if ev["id"] in seen or ev.get("status", {}).get("type", {}).get("name") != "STATUS_FULL_TIME":
                    continue
                try:
                    row = parse_lineups(ev["id"], _get_json(f"{ESPN}/summary", {"event": ev["id"]}))
                except Exception as exc:
                    log.warning("ESPN lineups %s failed: %s", ev["id"], exc)
                    continue
                if row:
                    new.append(row)
                    seen.add(ev["id"])
        if new:
            cache = pd.concat([cache, pd.DataFrame(new, columns=CACHE_COLS)], ignore_index=True)
            cache = cache.sort_values(["date", "event_id"])
            COHESION_DIR.mkdir(parents=True, exist_ok=True)
            cache.to_csv(CACHE, index=False)
    cache["date"] = pd.to_datetime(cache["date"])
    return cache.reset_index(drop=True)


# ------------------------------------------------------------------ red cards
def _exposure(reds, side: str) -> float:
    """Average multiplier on `side`'s scoring rate over the match, given who was sent off when."""
    cards = sorted((min(int(m), 90), s) for s, m in (c.split(":") for c in str(reds).split())) \
        if isinstance(reds, str) else []
    marks = [0] + [m for m, _ in cards] + [MATCH_MINUTES]
    total = 0.0
    for i in range(len(marks) - 1):
        balance = sum(1 if s != side else -1 for _, s in cards[:i])
        rate = MAN_UP if balance > 0 else MAN_DOWN if balance < 0 else 1.0
        total += rate * (marks[i + 1] - marks[i])
    return total / MATCH_MINUTES


def add_red_cards(results: pd.DataFrame, lineups: pd.DataFrame) -> pd.DataFrame:
    """Add exp_h / exp_a, which DixonColes.fit uses to allow for time spent a man up or down."""
    x = lineups[["season", "home", "away"]].assign(
        exp_h=[_exposure(r, "home") for r in lineups["reds"]],
        exp_a=[_exposure(r, "away") for r in lineups["reds"]])
    out = results.merge(x, on=["season", "home", "away"], how="left")
    return out.fillna({"exp_h": 1.0, "exp_a": 1.0})


# ------------------------------------------------------------------ signals
def team_games(lineups: pd.DataFrame) -> dict[str, list[tuple]]:
    """team -> [(date, season, starting XI, shape), ...] in date order."""
    out: dict[str, list[tuple]] = {}
    for r in lineups.sort_values(["date", "event_id"]).itertuples():
        out.setdefault(r.home, []).append((r.date, r.season, frozenset(r.home_xi.split()), r.home_shape))
        out.setdefault(r.away, []).append((r.date, r.season, frozenset(r.away_xi.split()), r.away_shape))
    return out


def team_signals(games: list[tuple], as_of: pd.Timestamp, season: int) -> dict:
    """The four signals from one team's games before `as_of`. NaN where there isn't enough history."""
    none = dict.fromkeys(SIGNALS, np.nan)
    h = [g for g in games if g[0] < as_of and (as_of - g[0]).days <= 500]
    if len(h) < 6 or (as_of - h[-6][0]).days > 200:
        return none
    last6 = h[-6:]
    settled = np.mean([len(a[2] & b[2]) / 11 for a, b in zip(last6, last6[1:])])
    slots = Counter(p for g in h[-5:] for p in g[2])
    shapes = Counter(g[3] for g in h[-10:])
    out = {**none, "settled": settled, "shape_share": shapes.most_common(1)[0][1] / len(h[-10:])}
    # A promoted side's Championship games aren't in the data, so these two stay unknown for it.
    if any(g[1] == season - 1 for g in h):
        old = {p for g in h if g[1] < season for p in g[2]}
        out["newcomers"] = 1 - sum(n for p, n in slots.items() if p in old) / 55
        year = [g for g in h if (as_of - g[0]).days <= 365]
        together = Counter(pair for g in year for pair in combinations(sorted(g[2]), 2))
        usual = sorted(p for p, _ in sorted(slots.items(), key=lambda kv: (-kv[1], kv[0]))[:11])
        out["familiarity"] = np.mean([together[pair] / len(year) for pair in combinations(usual, 2)])
    return out


def index_gap(home: dict, away: dict) -> float:
    """Home minus away cohesion, in typical team-to-team spreads. A signal either side lacks counts as level."""
    gaps = [SIGN[s] * (home[s] - away[s]) / SPREAD[s] for s in SIGNALS]
    return float(np.mean([0.0 if np.isnan(g) else g for g in gaps]))


def team_cohesion(lineups: pd.DataFrame, teams: list[str], as_of: pd.Timestamp, season: int) -> pd.DataFrame:
    """Every team's signals now, plus an index against the league average (positive = more settled)."""
    games = team_games(lineups)
    df = pd.DataFrame([{"team": t, **team_signals(games.get(t, []), as_of, season)} for t in teams])
    z = pd.DataFrame({s: SIGN[s] * (df[s] - df[s].mean()) / SPREAD[s] for s in SIGNALS})
    df["index"] = z.fillna(0).mean(axis=1)
    return df.sort_values("index", ascending=False).reset_index(drop=True)


class CohesionAdjustment(MatchAdjustment):
    """Nudges expected goals toward the more settled side."""

    name = "cohesion"

    def __init__(self, cohesion: pd.DataFrame, weight: float = 0.05, apply_to: set | None = None):
        self.signals = cohesion.set_index("team")[SIGNALS].to_dict("index")
        self.weight, self.apply_to = weight, apply_to

    def multipliers(self, fixture) -> tuple[float, float]:
        if self.apply_to is not None and (fixture.home, fixture.away) not in self.apply_to:
            return 1.0, 1.0
        if fixture.home not in self.signals or fixture.away not in self.signals:
            return 1.0, 1.0
        nudge = self.weight * index_gap(self.signals[fixture.home], self.signals[fixture.away])
        return float(np.exp(nudge)), float(np.exp(-nudge))


# ------------------------------------------------------------------ validation
def backtest(results: pd.DataFrame, lineups: pd.DataFrame, season: int, xi: float, ridge: float,
             xg_blend: float, weight: float) -> dict:
    """Weekly walk-forward replay of one season, adding one piece at a time on the same games."""
    from .evaluate import metrics, outcome
    from .model import DixonColes
    from .xg import blend, fit_xg_model
    hist = add_red_cards(results[results["season"].between(season - 3, season)], lineups)
    test = hist[hist["season"] == season].sort_values("date")
    games = team_games(lineups)
    week = (test["date"] - test["date"].min()).dt.days // 7
    preds: dict[str, list] = {"base": [], "xg": [], "xg+red_cards": [], "cohesion": []}
    for _, g in test.groupby(week):
        cut = test["date"].min() + pd.Timedelta(days=7 * int(week[g.index[0]]))
        train, as_of = hist[hist["date"] < cut], cut - pd.Timedelta(days=1)
        plain = train.drop(columns=["exp_h", "exp_a"])
        base = DixonColes(xi=xi, ridge=ridge).fit(plain, as_of=as_of)
        xg = blend(base, fit_xg_model(plain, as_of, xi, ridge), xg_blend)
        red = blend(DixonColes(xi=xi, ridge=ridge).fit(train, as_of=as_of),
                    fit_xg_model(train, as_of, xi, ridge), xg_blend)
        fx = g[["date", "home", "away"]]
        teams = sorted(set(g["home"]) | set(g["away"]))
        adj = CohesionAdjustment(pd.DataFrame(
            [{"team": t, **team_signals(games.get(t, []), cut, season)} for t in teams]), weight)
        for name, model, a in (("base", base, None), ("xg", xg, None), ("xg+red_cards", red, None),
                               ("cohesion", red, adj)):
            preds[name].append(model.predict(fx, adjust=a))
    actual = outcome(test["hg"], test["ag"])
    return {"season": season, **{
        k: metrics(pd.concat(v)[["p_home", "p_draw", "p_away"]].to_numpy(), actual) for k, v in preds.items()}}
