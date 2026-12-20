"""Monte Carlo the rest of the season to get a predicted final table."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import DixonColes, MatchAdjustment


def simulate_season(model: DixonColes, table: pd.DataFrame, remaining: pd.DataFrame,
                    n_sims: int = 10000, seed: int = 42,
                    adjust: MatchAdjustment | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = list(table["team"])
    idx = {t: i for i, t in enumerate(teams)}
    n_t = len(teams)

    pts = np.tile(table["pts"].to_numpy(float), (n_sims, 1))
    gf = np.tile(table["gf"].to_numpy(float), (n_sims, 1))
    ga = np.tile(table["ga"].to_numpy(float), (n_sims, 1))

    preds = model.predict(remaining, adjust=adjust) if len(remaining) else pd.DataFrame()
    size = model.max_goals + 1
    for f in preds.itertuples(index=False):
        m = model.score_matrix(f.xg_home, f.xg_away).ravel()
        draws = rng.choice(m.size, size=n_sims, p=m)
        hg, ag = draws // size, draws % size
        h, a = idx[f.home], idx[f.away]
        gf[:, h] += hg; ga[:, h] += ag
        gf[:, a] += ag; ga[:, a] += hg
        pts[:, h] += np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
        pts[:, a] += np.where(ag > hg, 3, np.where(hg == ag, 1, 0))

    gd = gf - ga
    # Sort key: points, then goal difference, then goals for, then a random tiebreak.
    key = pts * 1e6 + (gd + 500) * 1e3 + gf + rng.random(pts.shape) * 0.1
    order = np.argsort(-key, axis=1)
    pos = np.empty_like(order)
    rows = np.arange(n_sims)[:, None]
    pos[rows, order] = np.arange(1, n_t + 1)

    out = pd.DataFrame({
        "team": teams,
        "current_pts": table["pts"].to_numpy(),
        "played": table["played"].to_numpy(),
        "exp_pts": pts.mean(0).round(1),
        "pts_p10": np.percentile(pts, 10, axis=0),
        "pts_p90": np.percentile(pts, 90, axis=0),
        "exp_gd": gd.mean(0).round(1),
        "avg_pos": pos.mean(0).round(2),
        "p_title": (pos == 1).mean(0),
        "p_top4": (pos <= 4).mean(0),
        "p_top5": (pos <= 5).mean(0),
        "p_releg": (pos > n_t - 3).mean(0),
    })
    for k in range(1, n_t + 1):
        out[f"pos_{k}"] = (pos == k).mean(0)
    out = out.sort_values(["exp_pts", "exp_gd"], ascending=False).reset_index(drop=True)
    out.insert(0, "pred_pos", np.arange(1, n_t + 1))
    return out
