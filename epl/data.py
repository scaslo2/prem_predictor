"""Load Premier League results and fixtures.

Primary source: football-data.co.uk (results updated a couple of times a week,
plus shots and bookmaker odds we can use as a benchmark).
Fallback source: openfootball on GitHub (results + dated schedule).

Everything is normalised to one schema:
    date, season, home, away, hg, ag   (+ optional extra columns)
Team names are normalised to football-data.co.uk's short names.
"""
from __future__ import annotations

import io
import logging
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

FD_RESULTS_URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
FD_FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard"
OF_URL = "https://raw.githubusercontent.com/openfootball/football.json/master/{season}/en.1.json"

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TIMEOUT = 30

# openfootball / long names -> football-data.co.uk short names
TEAM_ALIASES = {
    "AFC Bournemouth": "Bournemouth",
    "Brighton & Hove Albion": "Brighton",
    "Manchester City": "Man City",
    "Manchester United": "Man United",
    "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest",
    "Tottenham Hotspur": "Tottenham",
    "West Ham United": "West Ham",
    "Wolverhampton Wanderers": "Wolves",
    "Leicester City": "Leicester",
    "Leeds United": "Leeds",
    "Luton Town": "Luton",
    "Sheffield United": "Sheffield United",
    "Ipswich Town": "Ipswich",
    "Norwich City": "Norwich",
    "West Bromwich Albion": "West Brom",
    "Cardiff City": "Cardiff",
    "Swansea City": "Swansea",
    "Stoke City": "Stoke",
    "Huddersfield Town": "Huddersfield",
    "Hull City": "Hull",
    "Coventry City": "Coventry",
    "Sunderland": "Sunderland",
}


def normalise_team(name: str) -> str:
    n = name.strip()
    for suffix in (" FC", " AFC"):
        if n.endswith(suffix):
            n = n[: -len(suffix)]
    return TEAM_ALIASES.get(n, TEAM_ALIASES.get(name.strip(), n))


def season_code(start_year: int) -> str:
    """2026 -> '2627' (football-data style)."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(start_year: int) -> str:
    """2026 -> '2026-27' (openfootball style)."""
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def current_season_start(today: date | None = None) -> int:
    today = today or date.today()
    # Seasons start in August; June/July belong to the upcoming season.
    return today.year if today.month >= 6 else today.year - 1


def _read_csv(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), encoding="latin-1")
    # football-data files can start with a UTF-8 byte-order mark, which latin-1 shows as "ï»¿".
    df.columns = [c.replace("\ufeff", "").replace("ï»¿", "").strip() for c in df.columns]
    return df


def _get(url: str) -> bytes:
    r = requests.get(url, timeout=TIMEOUT, headers={"User-Agent": "prem-predictor/1.0"})
    r.raise_for_status()
    return r.content


# ---------------------------------------------------------------- football-data
def _parse_fd_results(raw: bytes, season: int) -> pd.DataFrame:
    df = _read_csv(raw)
    df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["Date"], dayfirst=True),
            "season": season,
            "home": df["HomeTeam"].map(normalise_team),
            "away": df["AwayTeam"].map(normalise_team),
            "hg": df["FTHG"].astype(int),
            "ag": df["FTAG"].astype(int),
        }
    )
    # Keep useful extras if present (shots, shots on target, closing-ish odds).
    extras = {"HS": "hs", "AS": "as_", "HST": "hst", "AST": "ast",
              "B365H": "odds_h", "B365D": "odds_d", "B365A": "odds_a",
              "AvgH": "avg_odds_h", "AvgD": "avg_odds_d", "AvgA": "avg_odds_a"}
    for src, dst in extras.items():
        if src in df.columns:
            out[dst] = pd.to_numeric(df[src], errors="coerce").values
    return out.reset_index(drop=True)


def fetch_fd_season(season: int) -> pd.DataFrame:
    return _parse_fd_results(_get(FD_RESULTS_URL.format(code=season_code(season))), season)


def fetch_fd_fixtures() -> pd.DataFrame:
    df = _read_csv(_get(FD_FIXTURES_URL))
    df = df[df["Div"] == "E0"]
    return pd.DataFrame(
        {
            "date": pd.to_datetime(df["Date"], dayfirst=True),
            "home": df["HomeTeam"].map(normalise_team),
            "away": df["AwayTeam"].map(normalise_team),
        }
    ).reset_index(drop=True)


def fetch_espn_fixtures(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    import json
    events = []
    for day in pd.date_range(start.normalize(), end.normalize()):   # ESPN takes one day at a time
        events += json.loads(_get(f"{ESPN_SCOREBOARD_URL}?dates={day:%Y%m%d}")).get("events", [])
    rows = []
    for ev in events:
        if ev.get("status", {}).get("type", {}).get("name") != "STATUS_SCHEDULED":
            continue   # played, postponed ...
        side = {c["homeAway"]: normalise_team(c["team"]["displayName"])
                for c in ev["competitions"][0]["competitors"]}
        rows.append({"date": pd.Timestamp(ev["date"][:10]), "home": side["home"], "away": side["away"]})
    return pd.DataFrame(rows, columns=["date", "home", "away"])


# ---------------------------------------------------------------- openfootball
def _parse_openfootball(payload: dict, season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    played, schedule = [], []
    for m in payload.get("matches", []):
        score = m.get("score")
        ft = score.get("ft") if isinstance(score, dict) else None
        row = {"date": pd.Timestamp(m["date"]), "home": normalise_team(m["team1"]),
               "away": normalise_team(m["team2"])}
        if ft:
            played.append({**row, "season": season, "hg": int(ft[0]), "ag": int(ft[1])})
        else:
            schedule.append(row)
    cols_r = ["date", "season", "home", "away", "hg", "ag"]
    return pd.DataFrame(played, columns=cols_r), pd.DataFrame(schedule, columns=["date", "home", "away"])


def fetch_of_season(season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    import json
    return _parse_openfootball(json.loads(_get(OF_URL.format(season=season_label(season)))), season)


# ---------------------------------------------------------------- public API
def load_results(n_history: int = 3, today: date | None = None,
                 sources: list[str] | None = None) -> pd.DataFrame:
    """All results for the current season plus `n_history` previous seasons."""
    sources = sources or ["football-data", "openfootball"]
    cur = current_season_start(today)
    frames = []
    for season in range(cur - n_history, cur + 1):
        df = None
        for src in sources:
            try:
                df = fetch_fd_season(season) if src == "football-data" else fetch_of_season(season)[0]
                log.info("season %s: %d results from %s", season, len(df), src)
                break
            except Exception as exc:  # network, 404 early in season, etc.
                log.warning("season %s from %s failed: %s", season, src, exc)
        if df is not None and len(df):
            frames.append(df)
    if not frames:
        raise RuntimeError("Could not load any results from any source")
    res = pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)
    return res


def _current(results: pd.DataFrame) -> pd.DataFrame:
    """Rows of the most recent season present in the results."""
    return results[results["season"] == results["season"].max()]


def current_teams(results: pd.DataFrame, today: date | None = None) -> list[str]:
    s = _current(results)
    return sorted(set(s["home"]) | set(s["away"]))


def remaining_fixtures(results: pd.DataFrame, today: date | None = None) -> pd.DataFrame:
    """Every home/away pairing of the current season not yet played.

    Derived from results alone (each team hosts every other team once), so we
    never depend on a full published fixture list for the table simulation.
    """
    s = _current(results)
    teams = current_teams(results, today)
    played = set(zip(s["home"], s["away"]))
    rows = [(h, a) for h in teams for a in teams if h != a and (h, a) not in played]
    return pd.DataFrame(rows, columns=["home", "away"])


def upcoming_fixtures(results: pd.DataFrame, days: int = 14, today: date | None = None,
                      sources: list[str] | None = None) -> pd.DataFrame:
    """Dated fixtures in the next `days` days that haven't been played."""
    sources = sources or ["football-data", "openfootball"]
    today_ts = pd.Timestamp(today or date.today())
    remaining = remaining_fixtures(results, today)
    remaining_pairs = set(zip(remaining["home"], remaining["away"]))
    end = today_ts + pd.Timedelta(days=days)
    fetch = {"football-data": fetch_fd_fixtures,
             "espn": lambda: fetch_espn_fixtures(today_ts, end),
             "openfootball": lambda: fetch_of_season(current_season_start(today))[1]}
    # football-data only lists the next round, and right after a round it still shows the old one.
    # ESPN has the whole calendar, so it fills that gap.
    order = [s for s in sources if s != "openfootball"] + ["espn"] + [s for s in sources if s == "openfootball"]
    for src in order:
        try:
            fx = fetch[src]()
        except Exception as exc:
            log.warning("fixtures from %s failed: %s", src, exc)
            continue
        if fx.empty:
            continue
        due = [d >= today_ts.normalize() and d <= end and (h, a) in remaining_pairs
               for d, h, a in zip(fx["date"], fx["home"], fx["away"])]
        fx = fx.loc[due]
        if len(fx):
            log.info("%d upcoming fixtures from %s", len(fx), src)
            return fx.sort_values("date").drop_duplicates(["home", "away"]).reset_index(drop=True)
    return pd.DataFrame(columns=["date", "home", "away"])


def current_table(results: pd.DataFrame, today: date | None = None) -> pd.DataFrame:
    s = _current(results)
    teams = current_teams(results, today)
    t = pd.DataFrame(0, index=teams, columns=["played", "w", "d", "l", "gf", "ga", "pts"])
    for r in s.itertuples():
        for team, gf, ga in ((r.home, r.hg, r.ag), (r.away, r.ag, r.hg)):
            t.loc[team, "played"] += 1
            t.loc[team, "gf"] += gf
            t.loc[team, "ga"] += ga
            res = "w" if gf > ga else "d" if gf == ga else "l"
            t.loc[team, res] += 1
            t.loc[team, "pts"] += {"w": 3, "d": 1, "l": 0}[res]
    t["gd"] = t["gf"] - t["ga"]
    t = t.sort_values(["pts", "gd", "gf"], ascending=False)
    t.index.name = "team"
    return t.reset_index()
