"""Expected-goals (xG) variant: rate teams on the chances they create and allow,
not just the goals that went in.

Why: goals are noisy. A team scoring far more than its chances deserve is usually
riding luck (hot finishing, a keeper's errors) and tends to come back down. Rating
teams partly on xG pulls those over- and underperformers back toward their
underlying level.

Source: shot-based xG built from football-data.co.uk's shots and shots-on-target
columns, which go back many seasons so the variant can be backtested. The two
coefficients (goal value of a shot on target and of a shot off target) are fitted
from the history every run.

The xG model is a Dixon-Coles fit on xG instead of goals. The variant blends the
two models' ratings: blend=0 is the base model, blend=1 is pure xG.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .model import DixonColes


def fit_shot_values(results: pd.DataFrame) -> tuple[float, float]:
    """Least squares (no intercept): goals ~ a * shots_on_target + b * shots_off_target."""
    df = results.dropna(subset=["hs", "as_", "hst", "ast"])
    if df.empty:
        return 0.30, 0.03
    sot = np.concatenate([df["hst"], df["ast"]]).astype(float)
    off = np.concatenate([df["hs"] - df["hst"], df["as_"] - df["ast"]]).astype(float).clip(min=0)
    goals = np.concatenate([df["hg"], df["ag"]]).astype(float)
    X = np.column_stack([sot, off])
    coef, *_ = np.linalg.lstsq(X, goals, rcond=None)
    a, b = (float(max(c, 0.0)) for c in coef)
    return a, b


def add_shot_xg(results: pd.DataFrame, values: tuple[float, float] | None = None) -> pd.DataFrame:
    a, b = values or fit_shot_values(results)
    df = results.copy()
    if not {"hs", "as_", "hst", "ast"} <= set(df.columns):
        df["xg_h"] = np.nan
        df["xg_a"] = np.nan
        return df
    df["xg_h"] = a * df["hst"] + b * (df["hs"] - df["hst"]).clip(lower=0)
    df["xg_a"] = a * df["ast"] + b * (df["as_"] - df["ast"]).clip(lower=0)
    return df


def team_luck(results: pd.DataFrame) -> pd.DataFrame:
    """Current-season goals vs xG for and against. Positive 'luck' = results flatter the team."""
    df = add_shot_xg(results)
    cur = df[df["season"] == df["season"].max()].dropna(subset=["xg_h"])
    rows = []
    for team in sorted(set(cur["home"]) | set(cur["away"])):
        h, a = cur[cur["home"] == team], cur[cur["away"] == team]
        gf, ga = h["hg"].sum() + a["ag"].sum(), h["ag"].sum() + a["hg"].sum()
        xgf, xga = h["xg_h"].sum() + a["xg_a"].sum(), h["xg_a"].sum() + a["xg_h"].sum()
        rows.append({"team": team, "played": len(h) + len(a), "gf": int(gf), "xgf": round(xgf, 1),
                     "ga": int(ga), "xga": round(xga, 1),
                     "luck": round((gf - xgf) - (ga - xga), 1)})
    return pd.DataFrame(rows).sort_values("luck", ascending=False).reset_index(drop=True)


def fit_xg_model(results: pd.DataFrame, as_of, xi: float, ridge: float) -> DixonColes | None:
    df = add_shot_xg(results).dropna(subset=["xg_h", "xg_a"])
    if df.empty:
        return None
    df = df.assign(hg=df["xg_h"], ag=df["xg_a"])
    return DixonColes(xi=xi, ridge=ridge, fit_rho=False).fit(df, as_of=as_of)


def blend(goal_model: DixonColes, xg_model: DixonColes | None, weight: float) -> DixonColes:
    """Geometric blend of expected goals == linear blend of the log-scale ratings."""
    out = copy.deepcopy(goal_model)
    if xg_model is None or weight <= 0:
        return out
    for t in out.teams:
        if t in xg_model.attack:
            out.attack[t] = (1 - weight) * goal_model.attack[t] + weight * xg_model.attack[t]
            out.defence[t] = (1 - weight) * goal_model.defence[t] + weight * xg_model.defence[t]
    out.home_adv = (1 - weight) * goal_model.home_adv + weight * xg_model.home_adv
    return out
