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


def test_xg_blend_moves_toward_chances():
    from epl import xg
    res, teams = synthetic_results()
    # T00 converts few chances (lots of shots, few goals): xG should rate it higher than goals do.
    res = res.assign(hs=12, as_=12, hst=4, ast=4)
    res.loc[res["home"] == "T05", "hst"] = 9
    a, b = xg.fit_shot_values(res)
    assert a > 0
    goals_model = DixonColes().fit(res)
    xg_model = xg.fit_xg_model(res, res["date"].max(), 0.003, 0.05)
    blended = xg.blend(goals_model, xg_model, 0.5)
    assert blended.attack["T05"] > goals_model.attack["T05"]
    assert xg.blend(goals_model, xg_model, 0.0).attack == goals_model.attack
    luck = xg.team_luck(res)
    assert set(luck.columns) >= {"team", "gf", "xgf", "luck"}


def test_availability_weights_missing_players():
    from epl import players
    payload = {
        "teams": [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Man Utd"}],
        "elements": [
            {"web_name": "Star", "first_name": "A", "second_name": "Star", "team": 1, "element_type": 4,
             "status": "i", "chance_of_playing_next_round": 0, "news": "Knee injury", "minutes": 900,
             "starts": 10, "goals_scored": 8, "assists": 2, "expected_goals": "7.0", "expected_assists": "2.0",
             "expected_goal_involvements": "9.0"},
            {"web_name": "Squad", "first_name": "B", "second_name": "Squad", "team": 1, "element_type": 3,
             "status": "a", "chance_of_playing_next_round": None, "news": "", "minutes": 900, "starts": 10,
             "goals_scored": 1, "assists": 1, "expected_goals": "1.0", "expected_assists": "0.0",
             "expected_goal_involvements": "1.0"},
            {"web_name": "Keeper", "first_name": "C", "second_name": "Keeper", "team": 2, "element_type": 1,
             "status": "d", "chance_of_playing_next_round": 25, "news": "Doubt", "minutes": 900, "starts": 10,
             "goals_scored": 0, "assists": 0, "expected_goals": "0", "expected_assists": "0",
             "expected_goal_involvements": "0"},
            {"web_name": "Gone", "first_name": "D", "second_name": "Gone", "team": 2, "element_type": 4,
             "status": "u", "chance_of_playing_next_round": 0, "news": "Left", "minutes": 0, "starts": 0,
             "goals_scored": 0, "assists": 0, "expected_goals": "0", "expected_assists": "0",
             "expected_goal_involvements": "0"},
        ],
    }
    p = players.parse_players(payload)
    assert set(p["team"]) == {"Arsenal", "Man United"}
    imp = players.player_importance(p)
    assert "Gone" not in set(imp["player"])
    star = imp.set_index("player").loc["Star"]
    assert star["prob_out"] == 1 and abs(star["attack_share"] - 0.9) < 1e-9
    avail = players.team_availability(imp).set_index("team")
    assert avail.loc["Arsenal", "att_mult"] < 0.75   # 90% of xGI missing, clipped at 0.7
    assert avail.loc["Man United", "def_mult"] > 1.0
    adj = players.AvailabilityAdjustment(avail.reset_index())
    f = pd.DataFrame({"home": ["Arsenal"], "away": ["Man United"]}).iloc[0]
    mh, ma = adj.multipliers(f)
    assert mh < 1      # Arsenal lose their striker
    assert ma >= 1     # and concede a bit more


def test_manager_change_detection():
    from epl import players
    heads = pd.DataFrame({"title": ["Chelsea sack manager after poor run", "Fulham appoint new head coach",
                                    "Arsenal win again"]})
    mg = players.manager_changes(heads, ["Chelsea", "Fulham", "Arsenal"])
    assert set(mg["team"]) == {"Chelsea", "Fulham"}


def test_headlines_credit_the_right_player():
    import re
    from epl import players
    from epl.sentiment import team_terms

    def named(title, web, full, team):
        club = re.compile("|".join(re.escape(t) for t in team_terms(team)), re.I)
        return players._names_player(title, web, full, club)

    # Same name, different person
    assert not named("David Moyes: 500 Everton league games", "David", "Jonathan David", "Brighton")
    assert not named("Brighton face David Moyes test", "David", "Jonathan David", "Brighton")
    assert not named("Fulham denied as Kevin Danso scores", "Kevin", "Kevin Santos", "Fulham")
    assert not named("Thomas-Asante fires Coventry clear", "Thomas", "Bobby Thomas", "Coventry")
    assert not named("Tottenham sign Andy Robertson", "Robertson", "Sam Robertson", "Tottenham")
    # Club isn't mentioned
    assert not named("Barnes tears Brentford apart", "Barnes", "Harvey Barnes", "Newcastle")
    # Really him
    assert named("Highlights: Barnes inspires Newcastle to big win", "Barnes", "Harvey Barnes", "Newcastle")
    assert named("Harvey Barnes Stars For Newcastle", "Barnes", "Harvey Barnes", "Newcastle")
    assert named("Aston Villa's Alysson sinks Chelsea", "Alysson", "Alysson Edward", "Aston Villa")
    assert named("Will Haaland start for Man City?", "Haaland", "Erling Haaland", "Man City")


def test_one_headline_cannot_outrank_stats():
    from epl import players
    base = {"team": "Arsenal", "position": "MID", "status": "a", "chance_next": None, "minutes": 900}
    p = pd.DataFrame([{**base, "player": "Creator", "full_name": "A Creator", "xgi": 6.0},
                      {**base, "player": "Squaddie", "full_name": "B Squaddie", "xgi": 2.0}])
    heads = pd.DataFrame({"title": ["Arsenal get Squaddie goal review"]})
    imp = players.player_importance(p, heads).set_index("player")
    assert imp.loc["Squaddie", "mentions"] == 1
    assert imp.loc["Creator", "importance"] > imp.loc["Squaddie", "importance"]
