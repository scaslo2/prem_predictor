"""Score predictions against what actually happened.

Two ways:
* `score_log`  - grade the live, dated predictions in match_log.csv (base vs sentiment).
* `backtest`   - replay a past season week by week, refitting only on data available
                 at the time, and grade every prediction. Used to tune the model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import DixonColes

OUTCOMES = ["H", "D", "A"]


def outcome(hg, ag) -> np.ndarray:
    return np.where(hg > ag, "H", np.where(hg == ag, "D", "A"))


def metrics(p: np.ndarray, actual: np.ndarray) -> dict:
    """p: (n, 3) probabilities in H/D/A order. actual: array of 'H'/'D'/'A'."""
    if len(p) == 0:
        return {"n": 0}
    y = np.zeros_like(p)
    y[np.arange(len(p)), [OUTCOMES.index(a) for a in actual]] = 1
    p = np.clip(p, 1e-12, 1)
    cum_p, cum_y = np.cumsum(p, 1)[:, :2], np.cumsum(y, 1)[:, :2]
    return {
        "n": int(len(p)),
        "accuracy": float((p.argmax(1) == y.argmax(1)).mean()),
        "log_loss": float(-(y * np.log(p)).sum(1).mean()),
        "brier": float(((p - y) ** 2).sum(1).mean()),
        # Ranked probability score: rewards being "close" (draw when it was a narrow win).
        "rps": float(((cum_p - cum_y) ** 2).sum(1).mean() / 2),
    }


def odds_probs(df: pd.DataFrame, prefix: str = "avg_odds_") -> np.ndarray | None:
    cols = [f"{prefix}h", f"{prefix}d", f"{prefix}a"]
    if not all(c in df.columns for c in cols) or df[cols].isna().any().any():
        return None
    inv = 1 / df[cols].to_numpy(float)
    return inv / inv.sum(1, keepdims=True)  # strip the bookmaker margin


# ----------------------------------------------------------------- live log
def score_log(match_log: pd.DataFrame, results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use each variant's LAST prediction made before the match day."""
    if match_log.empty:
        return pd.DataFrame(), pd.DataFrame()
    ml = match_log.copy()
    ml["date"] = pd.to_datetime(ml["date"])
    ml["run_day"] = pd.to_datetime(ml["run_at"]).dt.tz_localize(None).dt.normalize()
    ml = ml[ml["run_day"] <= ml["date"]]
    ml = ml.sort_values("run_at").groupby(["variant", "home", "away", "date"], as_index=False).last()
    res = results[["date", "home", "away", "hg", "ag"]].rename(columns={"date": "played_on"})
    j = ml.merge(res, on=["home", "away"])
    j = j[(j["played_on"] - j["date"]).abs() <= pd.Timedelta(days=21)]
    if j.empty:
        return pd.DataFrame(), j
    j["actual"] = outcome(j["hg"], j["ag"])
    P = ["p_home", "p_draw", "p_away"]
    rows = []
    for variant, g in j.groupby("variant"):
        rows.append({"variant": variant, **metrics(g[P].to_numpy(), g["actual"].to_numpy())})
    # Fair A/B: each variant next to the base model graded on exactly the same games.
    key = lambda d: list(map(tuple, d[["home", "away", "date"]].to_numpy()))
    base = j[j["variant"] == "base"]
    for variant in sorted(set(j["variant"]) - {"base"}):
        keys = set(key(j[j["variant"] == variant]))
        b = base[[k in keys for k in key(base)]]
        if len(b):
            rows.append({"variant": f"base (same games as {variant})", **metrics(b[P].to_numpy(), b["actual"].to_numpy())})
    return pd.DataFrame(rows), j


# ----------------------------------------------------------------- backtest
def backtest(results: pd.DataFrame, season: int, xi: float = 0.003, ridge: float = 0.05,
             step_days: int = 7, min_history_seasons: int = 3,
             xg_blend: float = 0.0) -> tuple[dict, pd.DataFrame]:
    """Walk-forward replay. xg_blend > 0 tests the xG variant (see epl/xg.py)."""
    from .xg import blend, fit_xg_model
    hist = results[results["season"].between(season - min_history_seasons, season)]
    test = hist[hist["season"] == season].sort_values("date")
    if test.empty:
        raise ValueError(f"no results for season {season}")
    start, end = test["date"].min(), test["date"].max()
    preds = []
    cut = start
    while cut <= end:
        window = test[(test["date"] >= cut) & (test["date"] < cut + pd.Timedelta(days=step_days))]
        if len(window):
            train = hist[hist["date"] < cut]
            as_of = cut - pd.Timedelta(days=1)
            model = DixonColes(xi=xi, ridge=ridge).fit(train, as_of=as_of)
            if xg_blend > 0:
                model = blend(model, fit_xg_model(train, as_of, xi, ridge), xg_blend)
            p = model.predict(window[["date", "home", "away"]])
            preds.append(p.assign(hg=window["hg"].to_numpy(), ag=window["ag"].to_numpy(),
                                  **{c: window[c].to_numpy() for c in window.columns if "odds" in c}))
        cut += pd.Timedelta(days=step_days)
    allp = pd.concat(preds, ignore_index=True)
    actual = outcome(allp["hg"], allp["ag"])
    summary = {"season": season, "xi": xi, "ridge": ridge, "xg_blend": xg_blend,
               "model": metrics(allp[["p_home", "p_draw", "p_away"]].to_numpy(), actual)}
    # Baselines: league-average frequencies, and the betting market if odds exist.
    freq = pd.Series(outcome(hist[hist["season"] < season]["hg"], hist[hist["season"] < season]["ag"])).value_counts(normalize=True)
    base_p = np.tile([freq.get(o, 0) for o in OUTCOMES], (len(allp), 1))
    summary["baseline_home_draw_away_rates"] = metrics(base_p, actual)
    bk = odds_probs(allp)
    if bk is not None:
        summary["bookmakers"] = metrics(bk, actual)
    return summary, allp


def tune(results: pd.DataFrame, season: int, xis=(0.0005, 0.001, 0.0019, 0.003, 0.005),
         ridges=(0.0, 0.05, 0.2)) -> pd.DataFrame:
    rows = []
    for xi in xis:
        for ridge in ridges:
            s, _ = backtest(results, season, xi=xi, ridge=ridge)
            rows.append({"xi": xi, "ridge": ridge, **s["model"]})
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)
