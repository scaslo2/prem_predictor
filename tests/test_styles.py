import numpy as np
import pandas as pd

from epl import styles


def test_shape_families():
    assert styles.shape_family("4-2-3-1") == "4-2-3-1"
    assert styles.shape_family("4-4-1-1") == "4-2-3-1"
    assert styles.shape_family("4-1-4-1") == "4-3-3"
    assert styles.shape_family("3-4-2-1") == "Back three"
    assert styles.shape_family("5-4-1") == "Back three"
    assert styles.shape_family(None) == "Unknown"


def _summary():
    stats = lambda poss, passes: [{"name": "possessionPct", "displayValue": str(poss)},
                                  {"name": "totalPasses", "displayValue": str(passes)},
                                  {"name": "accuratePasses", "displayValue": str(int(passes * .8))}]
    return {
        "rosters": [{"team": {"id": "1"}, "formation": "4-3-3"}, {"team": {"id": "2"}, "formation": "3-4-2-1"}],
        "boxscore": {"teams": [{"team": {"id": "1", "displayName": "Manchester City"}, "statistics": stats(62, 600)},
                               {"team": {"id": "2", "displayName": "Nottingham Forest"}, "statistics": stats(38, 300)}]},
        "header": {"competitions": [{"date": "2026-12-13T15:00Z", "competitors": [
            {"team": {"id": "1"}, "score": "2", "homeAway": "home"},
            {"team": {"id": "2"}, "score": "1", "homeAway": "away"}]}]},
    }


def test_parse_summary():
    rows = styles.parse_summary("99", _summary())
    assert len(rows) == 2
    city = next(r for r in rows if r["team"] == "Man City")
    assert city["opp"] == "Nott'm Forest" and city["is_home"] and city["formation"] == "4-3-3"
    assert city["gf"] == 2 and city["ga"] == 1 and city["possession"] == 62
    assert styles.parse_summary("1", {}) == []


def _fake_matches(n_games=24):
    rng = np.random.default_rng(1)
    rows, day = [], pd.Timestamp("2025-08-16")
    # Team A: possession side; Team B: long-ball side.
    for i in range(n_games):
        for team, opp, poss, passes, longb, form in (("A", "B", 65, 650, 40, "4-3-3"), ("B", "A", 35, 300, 75, "5-4-1")):
            rows.append({"event_id": str(i), "date": day, "team": team, "opp": opp, "is_home": team == "A",
                         "formation": form, "gf": 1, "ga": 1, "possession": poss + rng.normal(0, 2),
                         "passes": passes, "acc_passes": passes * (0.88 if team == "A" else 0.7), "long_balls": longb,
                         "crosses": 15, "shots": 12, "sot": 4, "tackles": 8 if team == "A" else 15, "interceptions": 6,
                         "clearances": 15 if team == "A" else 35, "fouls": 10, "corners": 5})
        day += pd.Timedelta(days=7)
    return pd.DataFrame(rows)


def test_profiles_tag_styles_and_usual_shape():
    m = _fake_matches()
    # Real league spread (from data/styles/effects.json) so tags are judged against a full league.
    norms = pd.DataFrame({"possession": [50.2, 6.7], "pass_acc": [0.815, 0.04], "long_share": [0.121, 0.032],
                          "ppda": [12.75, 1.53], "crosses": [18.0, 2.7], "clearances": [24.1, 5.1],
                          "shots": [13.3, 2.3], "shots_per_100_passes": [3.0, 0.4]}, index=["mean", "std"])
    prof = styles.team_profiles(m, pd.Timestamp("2027-01-01"), norms=norms).set_index("team")
    assert prof.loc["A", "shape"] == "4-3-3" and prof.loc["B", "shape"] == "5-4-1"
    assert prof.loc["A", "style"] == "Possession"
    assert prof.loc["B", "style"] in ("Direct", "Low-block")


def test_style_adjustment_multipliers():
    prof = pd.DataFrame([{"team": "A", "style": "Possession", "shape_family": "4-3-3"},
                         {"team": "B", "style": "Direct", "shape_family": "Back three"}])
    eff = {"style": {("Possession", "Direct"): 1.1}, "shape": {("Back three", "4-3-3"): 0.9}}
    adj = styles.StyleAdjustment(eff, prof, weight=1.0)
    fx = pd.DataFrame([{"home": "A", "away": "B"}, {"home": "A", "away": "Z"}])
    rows = list(fx.itertuples(index=False))
    mh, ma = adj.multipliers(rows[0])
    assert abs(mh - 1.1) < 1e-9 and abs(ma - 0.9) < 1e-9
    assert adj.multipliers(rows[1]) == (1.0, 1.0)      # unknown team -> no nudge
    half = styles.StyleAdjustment(eff, prof, weight=0.5).multipliers(rows[0])[0]
    assert abs(half - 1.1 ** 0.5) < 1e-9


def test_fit_effects_shrinks_toward_one():
    rows = pd.DataFrame({"style": ["X"] * 4, "opp_style": ["Y"] * 4, "goals": [3, 3, 3, 3], "xg_base": [1.0] * 4})
    eff = styles.fit_effects(rows, "style", "opp_style", k=40)
    assert 1.0 < eff[("X", "Y")] < 1.25    # 12 goals vs 4 expected is pulled hard toward 1
