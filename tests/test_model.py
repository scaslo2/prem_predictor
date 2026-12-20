import numpy as np
import pandas as pd

from epl import data, evaluate, sentiment, simulate
from epl.model import DixonColes


def synthetic_results(seed=0, seasons=(2024, 2025)):
    rng = np.random.default_rng(seed)
    teams = [f"T{i:02d}" for i in range(10)]
    strength = np.linspace(0.5, -0.5, len(teams))
    rows, day = [], pd.Timestamp("2024-08-10")
    for season in seasons:
        for h in range(len(teams)):
            for a in range(len(teams)):
                if h == a:
                    continue
                lh = np.exp(0.25 + strength[h] - strength[a] * 0.8)
                la = np.exp(strength[a] - strength[h] * 0.8)
                rows.append({"date": day, "season": season, "home": teams[h], "away": teams[a],
                             "hg": rng.poisson(lh), "ag": rng.poisson(la)})
                day += pd.Timedelta(days=1)
    return pd.DataFrame(rows), teams


def test_fit_recovers_ordering_and_probs_sum_to_one():
    res, teams = synthetic_results()
    m = DixonColes().fit(res)
    order = m.ratings()["team"].tolist()
    assert order[0] in teams[:3] and order[-1] in teams[-3:]
    assert 0 < m.home_adv < 0.6
    p = m.predict(pd.DataFrame({"home": ["T00"], "away": ["T09"]}))
    assert abs(p[["p_home", "p_draw", "p_away"]].sum(axis=1).iloc[0] - 1) < 1e-9
    assert p["p_home"].iloc[0] > 0.6


def test_unknown_team_is_treated_as_weak():
    res, _ = synthetic_results()
    m = DixonColes().fit(res)
    p = m.predict(pd.DataFrame({"home": ["T00"], "away": ["Promoted FC"]}))
    assert p["p_home"].iloc[0] > p["p_away"].iloc[0]


def test_simulation_table_is_consistent():
    res, teams = synthetic_results()
    # Pretend the 2025 season is half played.
    cur = res[res["season"] == 2025]
    played = cur.iloc[: len(cur) // 2]
    hist = pd.concat([res[res["season"] == 2024], played])
    today = played["date"].max().date()
    table = data.current_table(hist, today)
    remaining = data.remaining_fixtures(hist, today)
    assert len(remaining) + len(played) == len(teams) * (len(teams) - 1)
    m = DixonColes().fit(hist)
    out = simulate.simulate_season(m, table, remaining, n_sims=500)
    assert np.isclose(out["p_title"].sum(), 1)
    assert np.isclose(out["p_releg"].sum(), 3)
    assert (out["exp_pts"] >= out["current_pts"]).all()


def test_metrics_perfect_and_uniform():
    actual = np.array(["H", "D", "A"])
    perfect = evaluate.metrics(np.eye(3), actual)
    assert perfect["accuracy"] == 1 and perfect["brier"] < 1e-9
    uni = evaluate.metrics(np.full((3, 3), 1 / 3), actual)
    assert np.isclose(uni["log_loss"], np.log(3))


def test_sentiment_scoring_and_adjustment():
    heads = pd.DataFrame([
        {"query_team": "Arsenal", "title": "Arsenal in superb form, unbeaten run continues", "summary": "",
         "source": "t", "published": None, "link": None},
        {"query_team": "Chelsea", "title": "Chelsea crisis deepens as manager sacked after injury blow", "summary": "",
         "source": "t", "published": None, "link": None},
    ] * 6)
    teams = ["Arsenal", "Chelsea", "Fulham"]
    scored = sentiment.score_headlines(heads, teams)
    st = sentiment.team_sentiment(scored, teams).set_index("team")
    assert st.loc["Arsenal", "z"] > 0 > st.loc["Chelsea", "z"]
    adj = sentiment.SentimentAdjustment(st.reset_index(), weight=0.1)
    f = pd.DataFrame({"home": ["Arsenal"], "away": ["Chelsea"]}).iloc[0]
    mh, ma = adj.multipliers(f)
    assert mh > 1 > ma
    off = sentiment.SentimentAdjustment(st.reset_index(), weight=0.1, apply_to=set())
    assert off.multipliers(f) == (1.0, 1.0)


def test_team_name_normalisation():
    assert data.normalise_team("Manchester United FC") == "Man United"
    assert data.normalise_team("AFC Bournemouth") == "Bournemouth"
    assert data.normalise_team("Sunderland AFC") == "Sunderland"
    assert data.normalise_team("Nottingham Forest FC") == "Nott'm Forest"
    assert data.season_code(2026) == "2627"


def test_bbc_rows_without_query_team_and_bom_header():
    heads = pd.DataFrame([
        {"query_team": None, "title": "Arsenal boost as captain returns", "summary": "",
         "source": "bbc", "published": None, "link": None},
        {"query_team": None, "title": "General football news", "summary": "", "source": "bbc",
         "published": None, "link": None},
    ])
    scored = sentiment.score_headlines(heads, ["Arsenal", "Chelsea"])
    assert list(scored["team"]) == ["Arsenal"]
    raw = "\ufeffDiv,Date,HomeTeam,AwayTeam\nE0,26/12/2026,Arsenal,Chelsea\n".encode("utf-8")
    assert "Div" in data._read_csv(raw).columns
