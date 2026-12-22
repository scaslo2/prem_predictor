import json

import pandas as pd

from epl import data

RESULTS = pd.DataFrame({"date": pd.to_datetime(["2026-12-19", "2026-12-20"]), "season": 2026,
                        "home": ["Leeds", "Aston Villa"], "away": ["Aston Villa", "Fulham"],
                        "hg": [1, 2], "ag": [0, 1]})
OLD_ROUND = pd.DataFrame({"date": pd.to_datetime(["2026-12-19"]), "home": ["Leeds"], "away": ["Aston Villa"]})
TODAY = pd.Timestamp("2026-12-22").date()


def test_espn_fills_in_when_football_data_still_lists_the_old_round(monkeypatch):
    def ev(home, away, status):
        return {"date": "2026-12-26T12:30Z", "status": {"type": {"name": status}}, "competitions": [{"competitors": [
            {"homeAway": "home", "team": {"displayName": home}}, {"homeAway": "away", "team": {"displayName": away}}]}]}
    payload = {"events": [ev("Aston Villa", "Leeds United", "STATUS_SCHEDULED"),
                          ev("Fulham", "Leeds United", "STATUS_POSTPONED")]}
    monkeypatch.setattr(data, "fetch_fd_fixtures", lambda: OLD_ROUND)
    monkeypatch.setattr(data, "_get", lambda url: json.dumps(payload).encode())
    fx = data.upcoming_fixtures(RESULTS, today=TODAY)
    assert list(zip(fx["home"], fx["away"])) == [("Aston Villa", "Leeds")]


def test_no_upcoming_games_gives_an_empty_table(monkeypatch):
    monkeypatch.setattr(data, "fetch_fd_fixtures", lambda: OLD_ROUND)
    monkeypatch.setattr(data, "fetch_espn_fixtures", lambda a, b: OLD_ROUND)
    monkeypatch.setattr(data, "fetch_of_season", lambda s: (OLD_ROUND, OLD_ROUND.iloc[:0]))
    fx = data.upcoming_fixtures(RESULTS, today=TODAY)
    assert fx.empty and list(fx.columns) == ["date", "home", "away"]
