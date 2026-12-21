import numpy as np
import pandas as pd

from epl import cohesion as c
from epl.model import DixonColes


def _summary(red_for="2"):
    def side(tid, start):
        return {"team": {"id": tid}, "formation": "4-2-3-1",
                "roster": [{"starter": i < 11, "athlete": {"id": str(start + i)}} for i in range(15)]}
    return {"header": {"competitions": [{"date": "2026-12-21T20:00Z", "competitors": [
                {"homeAway": "home", "team": {"id": "1", "displayName": "Chelsea"}},
                {"homeAway": "away", "team": {"id": "2", "displayName": "Aston Villa"}}]}]},
            "rosters": [side("1", 100), side("2", 200)],
            "keyEvents": [{"type": {"text": "Red Card"}, "team": {"id": red_for}, "clock": {"displayValue": "45'+2'"}},
                          {"type": {"text": "Yellow Card"}, "team": {"id": "1"}, "clock": {"displayValue": "50'"}}]}


def _games(xis, start="2026-08-15", season=2026, shape="4-3-3"):
    return [(pd.Timestamp(start) + pd.Timedelta(days=7 * i), season, frozenset(x), shape) for i, x in enumerate(xis)]


def test_parse_lineups():
    row = c.parse_lineups("9", _summary())
    assert row["home"] == "Chelsea" and row["season"] == 2026
    assert len(row["home_xi"].split()) == 11
    assert row["reds"] == "away:45"
    s = _summary()
    s["rosters"][0]["roster"] = []
    assert c.parse_lineups("9", s) is None


def test_red_card_exposure():
    assert c._exposure("", "home") == 1.0
    assert c._exposure(np.nan, "home") == 1.0
    assert c._exposure("away:45", "home") > 1 > c._exposure("away:45", "away")
    # A later red card matters less, and one each cancels out from then on.
    assert c._exposure("away:80", "home") < c._exposure("away:45", "home")
    assert c._exposure("away:45 home:45", "home") == 1.0


def test_red_cards_soften_ratings():
    rng = np.random.default_rng(0)
    teams = ["A", "B", "C", "D"]
    rows = [(pd.Timestamp("2026-01-01") + pd.Timedelta(days=i), h, a, rng.poisson(1.5), rng.poisson(1.2))
            for i, (h, a) in enumerate([(h, a) for h in teams for a in teams if h != a] * 4)]
    r = pd.DataFrame(rows, columns=["date", "home", "away", "hg", "ag"])
    plain = DixonColes().fit(r)
    same = DixonColes().fit(r.assign(exp_h=1.0, exp_a=1.0))
    helped = DixonColes().fit(r.assign(exp_h=np.where(r["home"] == "A", 1.5, 1.0), exp_a=1.0))
    assert np.isclose(plain.attack["A"], same.attack["A"])
    assert helped.attack["A"] < plain.attack["A"]


def test_signals_and_adjustment():
    core = [str(i) for i in range(11)]
    last = _games([core] * 10, start="2026-02-01", season=2025)
    settled = last + _games([core] * 8)
    new = [str(i) for i in range(50, 90)]
    changing = last + _games([new[3 * i:3 * i + 11] for i in range(8)])
    promoted = _games([core] * 8)
    now = pd.Timestamp("2026-10-20")
    s, x, p = (c.team_signals(g, now, 2026) for g in (settled, changing, promoted))
    assert s["settled"] == 1 and s["newcomers"] == 0 and np.isclose(s["familiarity"], 1)
    assert x["settled"] < 1 and x["newcomers"] == 1 and x["familiarity"] < s["familiarity"]
    assert np.isnan(p["familiarity"]) and p["settled"] == 1
    assert all(np.isnan(v) for v in c.team_signals(settled[:2], now, 2026).values())

    df = pd.DataFrame([{"team": "S", **s}, {"team": "X", **x}])
    fx = pd.DataFrame({"home": ["S"], "away": ["X"]})
    mh, ma = c.CohesionAdjustment(df, 0.05).multipliers(next(fx.itertuples()))
    assert mh > 1 > ma and np.isclose(mh * ma, 1)
    assert c.CohesionAdjustment(df, 0.05, apply_to=set()).multipliers(next(fx.itertuples())) == (1.0, 1.0)


def test_signals_ignore_later_games():
    core = [str(i) for i in range(11)]
    g = _games([core] * 8)
    now = g[-1][0]
    later = [(now + pd.Timedelta(days=1), 2026, frozenset("abcdefghijk"), "3-4-3")]
    a, b = c.team_signals(g, now, 2026), c.team_signals(g + later, now, 2026)
    assert a == b or all(np.isnan(a[k]) and np.isnan(b[k]) or a[k] == b[k] for k in a)


def test_load_lineups_only_fetches_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "COHESION_DIR", tmp_path)
    monkeypatch.setattr(c, "CACHE", tmp_path / "lineups.csv")
    calls = []

    def fake(url, params=None):
        calls.append(url)
        if url.endswith("scoreboard"):
            return {"events": [{"id": "9", "status": {"type": {"name": "STATUS_FULL_TIME"}}}]}
        return _summary()
    monkeypatch.setattr(c, "_get_json", fake)
    results = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2026-12-21"]), "season": [2019, 2026],
                            "home": ["Chelsea", "Chelsea"], "away": ["Aston Villa", "Aston Villa"],
                            "hg": [1, 0], "ag": [0, 2]})
    first = c.load_lineups(results)
    assert len(first) == 1 and len(calls) == 2
    again = c.load_lineups(results)
    assert len(again) == 1 and len(calls) == 2
    fair = c.add_red_cards(results, again)
    assert fair["exp_h"].tolist()[0] == 1.0 and fair["exp_h"].tolist()[1] > 1
