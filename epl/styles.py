"""Playing styles and formations.

Data: ESPN's public match summaries (site.api.espn.com) give, for every Premier
League game, each team's starting formation plus team stats (possession, passes,
long balls, crosses, tackles, interceptions, clearances, shots ...). They are
cached in data/styles/espn_matches.csv (two rows per game, one per team), so each
run only downloads games it hasn't seen.

From that we build, for every team:
* shape  - the formation it started in most over its last `window` games
* style  - a one-word playing-style tag from how its stats compare with the league
           (Possession, Pressing, Direct, Counter, Low-block, Wide, Balanced)

and we measure whether some styles / shapes do better against others *after
allowing for how good each team is* (see `matchup_effects`), which feeds the
"styles" model variant through `StyleAdjustment`.
"""
from __future__ import annotations

import logging
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .data import normalise_team
from .model import MatchAdjustment

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
STYLE_DIR = ROOT / "data" / "styles"
CACHE = STYLE_DIR / "espn_matches.csv"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1"
TIMEOUT = 30

# ESPN stat name -> our column
STAT_COLS = {
    "possessionPct": "possession", "totalPasses": "passes", "accuratePasses": "acc_passes",
    "totalLongBalls": "long_balls", "totalCrosses": "crosses", "totalShots": "shots",
    "shotsOnTarget": "sot", "totalTackles": "tackles", "interceptions": "interceptions",
    "totalClearance": "clearances", "foulsCommitted": "fouls", "wonCorners": "corners",
}
CACHE_COLS = ["event_id", "date", "team", "opp", "is_home", "formation", "gf", "ga", *STAT_COLS.values()]

FIRST_SEASON = 2022   # ESPN style history starts here (2022/23)
STYLES = ["Possession", "Pressing", "Direct", "Counter", "Low-block", "Wide", "Balanced"]


# ------------------------------------------------------------------ fetching
def _get_json(url: str, params: dict | None = None) -> dict:
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=TIMEOUT,
                             headers={"User-Agent": "prem-predictor/1.0"})
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    return {}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def parse_summary(event_id: str, summary: dict) -> list[dict]:
    """Two rows (home, away) from one ESPN match summary. Empty if not usable."""
    rosters = {r["team"]["id"]: r for r in summary.get("rosters", [])}
    teams = summary.get("boxscore", {}).get("teams", [])
    comp = summary.get("header", {}).get("competitions", [{}])[0]
    score = {c["team"]["id"]: c.get("score") for c in comp.get("competitors", [])}
    side = {c["team"]["id"]: c.get("homeAway") for c in comp.get("competitors", [])}
    if len(teams) != 2 or len(score) != 2:
        return []
    rows = []
    for t, o in ((teams[0], teams[1]), (teams[1], teams[0])):
        tid, oid = t["team"]["id"], o["team"]["id"]
        stats = {s["name"]: s.get("displayValue") for s in t.get("statistics", [])}
        row = {
            "event_id": str(event_id),
            "date": comp.get("date", "")[:10],
            "team": normalise_team(t["team"]["displayName"]),
            "opp": normalise_team(o["team"]["displayName"]),
            "is_home": side.get(tid) == "home",
            "formation": rosters.get(tid, {}).get("formation"),
            "gf": _num(score.get(tid)), "ga": _num(score.get(oid)),
        }
        for k, col in STAT_COLS.items():
            row[col] = _num(stats.get(k))
        rows.append(row)
    return rows


def fetch_day(day: pd.Timestamp, seen: set[str]) -> list[dict]:
    sb = _get_json(f"{ESPN}/scoreboard", {"dates": day.strftime("%Y%m%d")})
    rows = []
    for ev in sb.get("events", []):
        if ev["id"] in seen or ev.get("status", {}).get("type", {}).get("name") != "STATUS_FULL_TIME":
            continue
        try:
            rows += parse_summary(ev["id"], _get_json(f"{ESPN}/summary", {"event": ev["id"]}))
        except Exception as exc:
            log.warning("ESPN summary %s failed: %s", ev["id"], exc)
        seen.add(ev["id"])
    return rows


def load_matches(results: pd.DataFrame, refresh: bool = True) -> pd.DataFrame:
    """Per-team match rows for every result we have, using the cache where possible."""
    cache = pd.read_csv(CACHE, dtype={"event_id": str}) if CACHE.exists() else pd.DataFrame(columns=CACHE_COLS)
    if refresh:
        have = set(zip(pd.to_datetime(cache["date"]).dt.normalize(), cache["team"], cache["opp"])) if len(cache) else set()
        missing = results[[(d.normalize(), h, a) not in have for d, h, a in
                           zip(results["date"], results["home"], results["away"])]]
        days = sorted(set(missing["date"].dt.normalize()))
        if days:
            log.info("styles: fetching %d match days from ESPN", len(days))
        seen = set(cache["event_id"])
        new = []
        for i, d in enumerate(days):
            try:
                new += fetch_day(d, seen)
            except Exception as exc:
                log.warning("ESPN scoreboard %s failed: %s", d.date(), exc)
            if i % 25 == 24:
                log.info("styles: %d/%d days", i + 1, len(days))
        if new:
            cache = pd.concat([cache, pd.DataFrame(new, columns=CACHE_COLS)], ignore_index=True)
            cache = cache.drop_duplicates(["event_id", "team"]).sort_values(["date", "event_id"])
            STYLE_DIR.mkdir(parents=True, exist_ok=True)
            cache.to_csv(CACHE, index=False)
    cache["date"] = pd.to_datetime(cache["date"])
    return cache.reset_index(drop=True)


# ------------------------------------------------------------------ shapes
def shape_family(formation) -> str:
    """Group the many formation spellings into families with enough games to compare."""
    f = str(formation or "").strip()
    if not f or f == "nan":
        return "Unknown"
    if f.startswith(("3", "5")):
        return "Back three"
    if f in ("4-3-3", "4-1-4-1", "4-3-2-1", "4-1-2-3"):
        return "4-3-3"
    if f in ("4-4-2", "4-1-3-2", "4-3-1-2", "4-1-2-1-2", "4-2-2-2", "4-4-2 Diamond"):
        return "4-4-2"
    if f.startswith("4"):
        return "4-2-3-1"   # 4-2-3-1, 4-4-1-1, 4-2-1-3 ...
    return "Other"


# ------------------------------------------------------------------ style profiles
def _features(m: pd.DataFrame) -> pd.DataFrame:
    """Per team-match style features (needs the opponent's passes for the pressing measure)."""
    opp = m[["event_id", "team", "passes"]].rename(columns={"team": "opp", "passes": "opp_passes"})
    f = m.merge(opp, on=["event_id", "opp"], how="left")
    f["pass_acc"] = f["acc_passes"] / f["passes"]
    f["long_share"] = f["long_balls"] / f["passes"]
    # Passes allowed per defensive action: a rough PPDA (lower = presses harder).
    f["ppda"] = f["opp_passes"] / (f["tackles"] + f["interceptions"] + f["fouls"]).clip(lower=1)
    f["shots_per_100_passes"] = 100 * f["shots"] / f["passes"].clip(lower=1)
    return f


FEATURES = ["possession", "pass_acc", "long_share", "ppda", "crosses", "clearances", "shots",
            "shots_per_100_passes"]


def _style_scores(z: pd.DataFrame) -> pd.DataFrame:
    """How strongly each team shows each style (in league standard deviations)."""
    s = pd.DataFrame({
        "Possession": (z["possession"] + z["pass_acc"] - z["long_share"]) / 3,
        "Pressing": -z["ppda"],
        "Direct": (z["long_share"] - z["pass_acc"]) / 2,
        "Counter": (z["shots_per_100_passes"] - z["possession"]) / 2,
        "Low-block": (z["clearances"] - z["possession"] - z["shots"]) / 3,
        "Wide": z["crosses"],
    }, index=z.index)
    # Keep the tags honest: a low-possession style needs below-average possession, and vice versa.
    low = z["possession"] < 0
    for c in ("Direct", "Counter", "Low-block"):
        s[c] = s[c].where(low, -np.inf)
    s["Possession"] = s["Possession"].where(~low, -np.inf)
    return s


def tag_styles(prof: pd.DataFrame, norms: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
    z = (prof[FEATURES] - norms.loc["mean", FEATURES]) / norms.loc["std", FEATURES]
    sc = _style_scores(z)
    prof = prof.copy()
    prof["style"] = sc.idxmax(axis=1).where(sc.max(axis=1) >= threshold, "Balanced")
    prof["style_strength"] = sc.max(axis=1)
    for c in sc.columns:
        prof[f"score_{c}"] = sc[c]
    return prof


def league_norms(matches: pd.DataFrame, window: int = 19) -> pd.DataFrame:
    """Spread of team-level (rolling-average) style features across the league."""
    f = _features(matches).sort_values("date")
    roll = f.groupby("team")[FEATURES].transform(lambda s: s.rolling(window, min_periods=window).mean())
    return roll.dropna().agg(["mean", "std"])


def team_profiles(matches: pd.DataFrame, as_of: pd.Timestamp, teams: list[str] | None = None,
                  window: int = 19, norms: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each team's style tag and most-used shape from its last `window` games before `as_of`."""
    f = _features(matches[matches["date"] < as_of]).sort_values("date")
    norms = norms if norms is not None else league_norms(matches)
    rows = []
    for team, g in f.groupby("team"):
        if teams is not None and team not in teams:
            continue
        g = g.tail(window)
        forms = Counter(g["formation"].dropna())
        top, n_top = forms.most_common(1)[0] if forms else (None, 0)
        rows.append({"team": team, "games": len(g), "shape": top,
                     "shape_share": n_top / max(1, len(g)), "shape_family": shape_family(top),
                     "shapes": ", ".join(f"{k} ({v})" for k, v in forms.most_common(3)),
                     **g[FEATURES].mean().to_dict()})
    prof = pd.DataFrame(rows)
    if prof.empty:
        return prof
    return tag_styles(prof, norms).sort_values("team").reset_index(drop=True)


def rolling_tags(matches: pd.DataFrame, window: int = 19, norms: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each team's style tag and usual shape as they stood *before* every game (no peeking)."""
    f = _features(matches).sort_values(["date", "event_id"])
    norms = norms if norms is not None else league_norms(matches, window)
    g = f.groupby("team")
    prior = g[FEATURES].transform(lambda s: s.shift(1).rolling(window, min_periods=10).mean())
    prof = pd.concat([f[["event_id", "date", "team", "opp", "is_home", "formation", "gf", "ga"]], prior], axis=1).dropna(subset=FEATURES)
    prof = tag_styles(prof, norms)

    def usual(s):
        out, hist = [], []
        for v in s:
            c = Counter(hist[-window:])
            out.append(c.most_common(1)[0][0] if c else None)
            if isinstance(v, str):
                hist.append(v)
        return pd.Series(out, index=s.index)
    usual_shape = g["formation"].apply(usual).reset_index(level=0, drop=True)
    prof["usual_shape"] = usual_shape.reindex(prof.index)
    prof["family"] = prof["formation"].map(shape_family)
    prof["usual_family"] = prof["usual_shape"].map(shape_family)
    return prof.reset_index(drop=True)


# ------------------------------------------------------------------ matchups
def matchup_rows(tags: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """One row per (team attacking, opponent defending) with the base model's expectation.

    preds: base-model predictions made before each game (date, home, away, xg_home,
    xg_away, p_home, p_draw, p_away, hg, ag), e.g. from a walk-forward backtest or the live log.
    """
    t = tags[["date", "team", "opp", "style", "usual_family", "family", "usual_shape", "formation"]]
    p = preds[["date", "home", "away", "xg_home", "xg_away", "p_home", "p_draw", "p_away", "hg", "ag"]]
    j = p.merge(t.add_prefix("h_"), left_on=["home", "away"], right_on=["h_team", "h_opp"])
    j = j[(j["date"] - j["h_date"]).abs() <= pd.Timedelta(days=3)]
    j = j.merge(t.add_prefix("a_"), left_on=["away", "home"], right_on=["a_team", "a_opp"])
    j = j[(j["date"] - j["a_date"]).abs() <= pd.Timedelta(days=3)].drop_duplicates(["date", "home", "away"])
    out = []
    for side, o, gf, ga, xg, pw, pl in (("h", "a", "hg", "ag", "xg_home", "p_home", "p_away"),
                                        ("a", "h", "ag", "hg", "xg_away", "p_away", "p_home")):
        out.append(pd.DataFrame({
            "date": j["date"], "team": j[f"{side}_team"], "opp": j[f"{o}_team"], "is_home": side == "h",
            "style": j[f"{side}_style"], "opp_style": j[f"{o}_style"],
            "family": j[f"{side}_usual_family"], "opp_family": j[f"{o}_usual_family"],
            "played_family": j[f"{side}_family"], "opp_played_family": j[f"{o}_family"],
            "goals": j[gf], "conceded": j[ga], "xg_base": j[xg],
            "points": np.where(j[gf] > j[ga], 3, np.where(j[gf] == j[ga], 1, 0)),
            "exp_points": 3 * j[pw] + j["p_draw"],
        }))
    return pd.concat(out, ignore_index=True)


def fit_effects(rows: pd.DataFrame, a: str, b: str, k: float = 40.0, offset: pd.Series | None = None) -> dict:
    """Goal multiplier for (attacker category a, defender category b), shrunk toward 1.

    multiplier = (goals + k) / (base-model expected goals + k): a cell needs a lot of
    evidence (k expected goals' worth) before it moves far from "no effect".
    """
    x = rows["xg_base"] * (offset if offset is not None else 1.0)
    g = rows.assign(x=x).groupby([a, b]).agg(goals=("goals", "sum"), x=("x", "sum"))
    mult = ((g["goals"] + k) / (g["x"] + k)).clip(0.8, 1.25)
    return {key: float(v) for key, v in mult.items()}


def fit_all(rows: pd.DataFrame, k: float = 40.0) -> dict:
    style = fit_effects(rows, "style", "opp_style", k)
    s_off = pd.Series([style.get(key, 1.0) for key in zip(rows["style"], rows["opp_style"])], index=rows.index)
    shape = fit_effects(rows, "family", "opp_family", k, offset=s_off)
    return {"style": style, "shape": shape, "k": k, "n_games": int(len(rows) // 2)}


def matchup_summary(rows: pd.DataFrame, a: str, b: str, min_games: int = 15) -> pd.DataFrame:
    """For the dashboard: how category a did against category b vs what team strength alone predicted."""
    g = rows.groupby([a, b]).agg(games=("goals", "size"), goals=("goals", "sum"), xg_base=("xg_base", "sum"),
                                 pts=("points", "mean"), exp_pts=("exp_points", "mean")).reset_index()
    g["goal_ratio"] = g["goals"] / g["xg_base"]
    g["pts_edge"] = g["pts"] - g["exp_pts"]
    # Rough noise level of a points-per-game difference over n games (sd of points ~1.3).
    g["noise"] = 1.3 / np.sqrt(g["games"])
    g = g.rename(columns={a: "for", b: "against"})
    return g[g["games"] >= min_games].sort_values("pts_edge", ascending=False).reset_index(drop=True)


class StyleAdjustment(MatchAdjustment):
    """Nudges expected goals by the style and shape matchup effects."""

    name = "styles"

    def __init__(self, effects: dict, profiles: pd.DataFrame, weight: float = 1.0):
        self.effects, self.weight = effects, weight
        self.prof = profiles.set_index("team") if len(profiles) else pd.DataFrame()

    def _mult(self, att: str, dfn: str) -> float:
        if att not in self.prof.index or dfn not in self.prof.index:
            return 1.0
        a, d = self.prof.loc[att], self.prof.loc[dfn]
        m = self.effects["style"].get((a["style"], d["style"]), 1.0) * \
            self.effects["shape"].get((a["shape_family"], d["shape_family"]), 1.0)
        return float(m ** self.weight)

    def multipliers(self, fixture) -> tuple[float, float]:
        return self._mult(fixture.home, fixture.away), self._mult(fixture.away, fixture.home)


# ------------------------------------------------------------------ rebuild + validation
EFFECTS_FILE = STYLE_DIR / "effects.json"


def _probs(model, xh, xa):
    m = model.score_matrix(xh, xa)
    return np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()


def validate(rows: pd.DataFrame, preds: pd.DataFrame, seasons, k: float, weight: float) -> dict:
    """Walk-forward test: for each week, matchup effects use only games before it.

    Returns log loss / accuracy for base and base+styles on exactly the same games.
    """
    from .evaluate import metrics, outcome
    from .model import DixonColes
    dc = DixonColes(rho=-0.05)   # same low-score correction for both, so the comparison is fair
    h = rows[rows["is_home"]][["date", "team", "opp", "style", "opp_style", "family", "opp_family"]]
    g = preds.merge(h.rename(columns={"team": "home", "opp": "away"}), on=["date", "home", "away"])
    out = {"base": [], "styles": [], "actual": []}
    for season in seasons:
        test = g[g["season"] == season]
        if test.empty:
            continue
        wk = (test["date"] - test["date"].min()).dt.days // 7
        for _, t in test.groupby(wk):
            eff = fit_all(rows[rows["date"] < t["date"].min()], k)
            for r in t.itertuples():
                mh = eff["style"].get((r.style, r.opp_style), 1) * eff["shape"].get((r.family, r.opp_family), 1)
                ma = eff["style"].get((r.opp_style, r.style), 1) * eff["shape"].get((r.opp_family, r.family), 1)
                out["base"].append(_probs(dc, r.xg_home, r.xg_away))
                out["styles"].append(_probs(dc, r.xg_home * mh ** weight, r.xg_away * ma ** weight))
            out["actual"] += list(outcome(t["hg"], t["ag"]))
    act = np.array(out["actual"])
    return {"seasons": list(seasons),
            "base": metrics(np.array(out["base"]), act),
            "styles": metrics(np.array(out["styles"]), act)}


def rebuild(results: pd.DataFrame, matches: pd.DataFrame, cfg: dict, today: pd.Timestamp) -> dict:
    """Re-estimate matchup effects from walk-forward base-model predictions. Slow (a few minutes)."""
    from .evaluate import backtest
    first = int(matches["date"].min().year) + 1          # need a season of style history first
    last = int(results["season"].max())
    preds = []
    for s in range(first, last + 1):
        try:
            _, p = backtest(results, s, xi=cfg["model"]["xi"], ridge=cfg["model"]["ridge"])
            preds.append(p.assign(season=s))
        except ValueError:
            pass
    preds = pd.concat(preds, ignore_index=True)
    sc = cfg["styles"]
    norms = league_norms(matches, sc["window"])
    rows = matchup_rows(rolling_tags(matches, sc["window"], norms), preds)
    eff = fit_all(rows, sc["k"])
    val = validate(rows, preds, [s for s in range(first + 1, last + 1)], sc["k"], sc["weight"])
    summary = {
        "built": str(today.date()), "n_games": eff["n_games"], "k": sc["k"], "weight": sc["weight"],
        "validation": val,
        "style_matchups": json_records(matchup_summary(rows, "style", "opp_style", sc["min_games"])),
        "shape_matchups": json_records(matchup_summary(rows, "played_family", "opp_played_family", sc["min_games"])),
        "style": [[a, b, v] for (a, b), v in eff["style"].items()],
        "shape": [[a, b, v] for (a, b), v in eff["shape"].items()],
        "norms": norms.to_dict(),
    }
    STYLE_DIR.mkdir(parents=True, exist_ok=True)
    EFFECTS_FILE.write_text(__import__("json").dumps(summary, indent=1))
    return summary


def json_records(df: pd.DataFrame) -> list:
    import json
    return json.loads(df.to_json(orient="records", double_precision=4))


def load_effects() -> dict | None:
    if not EFFECTS_FILE.exists():
        return None
    import json
    s = json.loads(EFFECTS_FILE.read_text())
    s["effects"] = {"style": {(a, b): v for a, b, v in s["style"]}, "shape": {(a, b): v for a, b, v in s["shape"]}}
    s["norms_df"] = pd.DataFrame(s["norms"])
    return s
