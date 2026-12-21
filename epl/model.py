"""Dixon-Coles model: each team gets an attack and a defence rating.

Expected goals:
    home_xg = exp(home_adv + attack[home] + defence[away])
    away_xg = exp(attack[away] + defence[home])
Goals are Poisson, with the Dixon-Coles correction for low-scoring draws
(0-0, 1-1 are a bit more common than plain Poisson says), and older matches
are down-weighted with exponential time decay.

This is the "base" model. Extra signals (news sentiment now; injuries, xG,
manager changes later) plug in as multipliers on home_xg / away_xg via
`MatchAdjustment`, so each nuance can be switched on and off and compared.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


def _tau(x, y, lh, la, rho):
    """Dixon-Coles low-score correction (vectorised)."""
    t = np.ones_like(lh, dtype=float)
    t = np.where((x == 0) & (y == 0), 1 - lh * la * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lh * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + la * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return t


@dataclass
class DixonColes:
    xi: float = 0.003           # time decay per day
    ridge: float = 0.05         # L2 shrinkage toward an average team
    max_goals: int = 10
    fit_rho: bool = True        # False when fitting on non-integer xG
    teams: list[str] = field(default_factory=list)
    attack: dict = field(default_factory=dict)
    defence: dict = field(default_factory=dict)
    home_adv: float = 0.0
    rho: float = 0.0
    fitted_on: pd.Timestamp | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, results: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "DixonColes":
        as_of = pd.Timestamp(as_of) if as_of is not None else results["date"].max()
        df = results[results["date"] < as_of + pd.Timedelta(days=1)]
        teams = sorted(set(df["home"]) | set(df["away"]))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        h = df["home"].map(idx).to_numpy()
        a = df["away"].map(idx).to_numpy()
        x = df["hg"].to_numpy()
        y = df["ag"].to_numpy()
        age = (as_of - df["date"]).dt.days.to_numpy().clip(min=0)
        w = np.exp(-self.xi * age)
        # Optional: how much a side's scoring rate was changed by red cards in that game
        # (1 = eleven v eleven throughout). See epl/cohesion.py.
        eh = df["exp_h"].fillna(1.0).to_numpy(float) if "exp_h" in df else 1.0
        ea = df["exp_a"].fillna(1.0).to_numpy(float) if "exp_a" in df else 1.0

        def unpack(p):
            att = p[:n] - p[:n].mean()          # identifiability: mean attack = 0
            dfn = p[n:2 * n]
            return att, dfn, p[2 * n], p[2 * n + 1]

        def nll(p):
            att, dfn, home, rho = unpack(p)
            lh = np.exp(home + att[h] + dfn[a]) * eh
            la = np.exp(att[a] + dfn[h]) * ea
            tau = np.clip(_tau(x, y, lh, la, rho), 1e-10, None)
            ll = (np.log(tau) + x * np.log(lh) - lh + y * np.log(la) - la)
            return -(w * ll).sum() + self.ridge * (np.sum(att ** 2) + np.sum(dfn ** 2))

        p0 = np.concatenate([np.zeros(n), np.zeros(n), [0.25, -0.05]])
        rho_bounds = (-0.3, 0.3) if self.fit_rho else (0.0, 0.0)
        if not self.fit_rho:
            p0[-1] = 0.0
        bounds = [(None, None)] * (2 * n) + [(-1, 1), rho_bounds]
        opt = minimize(nll, p0, method="L-BFGS-B", bounds=bounds)
        att, dfn, home, rho = unpack(opt.x)
        self.teams = teams
        self.attack = dict(zip(teams, att))
        self.defence = dict(zip(teams, dfn))
        self.home_adv, self.rho = float(home), float(rho)
        self.fitted_on = as_of
        return self

    # -------------------------------------------------------------- predict
    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        # Unknown team (e.g. newly promoted with no PL history): treat as a weak side.
        weak_att, weak_def = self._weak_team()
        ah, dh = self.attack.get(home, weak_att), self.defence.get(home, weak_def)
        aa, da = self.attack.get(away, weak_att), self.defence.get(away, weak_def)
        return float(np.exp(self.home_adv + ah + da)), float(np.exp(aa + dh))

    def _weak_team(self):
        # 25th percentile attack, 75th percentile defence (i.e. leaky) of known teams.
        return (float(np.percentile(list(self.attack.values()), 25)),
                float(np.percentile(list(self.defence.values()), 75)))

    def score_matrix(self, lh: float, la: float) -> np.ndarray:
        g = np.arange(self.max_goals + 1)
        m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
        X, Y = np.meshgrid(g, g, indexing="ij")
        m *= _tau(X, Y, np.full_like(m, lh), np.full_like(m, la), self.rho)
        return m / m.sum()

    def predict(self, fixtures: pd.DataFrame, adjust: "MatchAdjustment | None" = None) -> pd.DataFrame:
        rows = []
        for f in fixtures.itertuples(index=False):
            lh, la = self.expected_goals(f.home, f.away)
            if adjust is not None:
                mh, ma = adjust.multipliers(f)
                lh, la = lh * mh, la * ma
            m = self.score_matrix(lh, la)
            hi, ai = np.unravel_index(m.argmax(), m.shape)
            rows.append({
                **f._asdict(),
                "xg_home": round(lh, 3), "xg_away": round(la, 3),
                "p_home": float(np.tril(m, -1).sum()),
                "p_draw": float(np.trace(m)),
                "p_away": float(np.triu(m, 1).sum()),
                "likely_score": f"{hi}-{ai}",
            })
        out = pd.DataFrame(rows)
        if len(out):
            out["pick"] = out[["p_home", "p_draw", "p_away"]].idxmax(axis=1).str[2:].str.upper().str[0]
        return out

    def ratings(self) -> pd.DataFrame:
        r = pd.DataFrame({"team": self.teams,
                          "attack": [self.attack[t] for t in self.teams],
                          "defence": [self.defence[t] for t in self.teams]})
        # Positive = better. Net strength ~ log goal-difference ratio vs an average team.
        r["strength"] = r["attack"] - r["defence"]
        return r.sort_values("strength", ascending=False).reset_index(drop=True)


class MatchAdjustment:
    """Interface for extra layers (sentiment, injuries, ...).

    `multipliers(fixture)` returns (home_xg_multiplier, away_xg_multiplier).
    """

    name = "none"

    def multipliers(self, fixture) -> tuple[float, float]:
        return 1.0, 1.0
