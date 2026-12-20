"""Player importance and availability (injuries, suspensions, doubts).

Source: the official Fantasy Premier League API, which carries every player's
minutes, goals, assists, xG and xA, plus the club's injury/suspension status and
"chance of playing" for the next round.

How it works
1. Importance per player, from stats:
   - attacking share = the player's share of his team's expected goal involvements (xG + xA)
   - defensive share = minutes share weighted by position (keeper > defender > midfielder > forward)
2. News blends in: how often a player is named in recent headlines (media prominence)
   nudges importance, and the tone of those headlines is logged as his "news tone".
3. Availability: injured/suspended = out, "doubtful 25%" = 75% likely out, etc.
4. Team effect for the next fixtures:
       team xG      *= 1 - attack_weight  * sum(prob_out * attacking share)
       opponent xG  *= 1 + defence_weight * sum(prob_out * defensive share)
   The weights are < 1 because a replacement still plays (he's worse, not absent).

Known limits: FPL status only covers the next round, and a long-term absentee is
partly baked into the team's recent ratings already, so his effect is likely a bit
double counted. That's what the side-by-side grading is for.
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd
import requests

from .data import normalise_team
from .model import MatchAdjustment

log = logging.getLogger(__name__)

FPL_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_TEAM_ALIASES = {"Man Utd": "Man United", "Spurs": "Tottenham", "Coventry City": "Coventry",
                    "Hull City": "Hull", "Ipswich Town": "Ipswich", "Leicester City": "Leicester",
                    "Luton Town": "Luton", "Sheffield Utd": "Sheffield United"}
POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
DEF_POSITION_WEIGHT = {"GK": 1.0, "DEF": 0.6, "MID": 0.25, "FWD": 0.05}

MANAGER_CHANGE = re.compile(
    r"\b(sack|sacked|sacks|sacking|appointed|appoints|new (head coach|manager|boss)|"
    r"parts? company|parted ways|interim (head coach|manager|boss)|resigns?|steps? down)\b", re.I)


def fetch_fpl() -> dict:
    r = requests.get(FPL_URL, timeout=30, headers={"User-Agent": "prem-predictor/1.0"})
    r.raise_for_status()
    return r.json()


def parse_players(payload: dict) -> pd.DataFrame:
    teams = {t["id"]: FPL_TEAM_ALIASES.get(t["name"], normalise_team(t["name"])) for t in payload["teams"]}
    rows = []
    for e in payload["elements"]:
        rows.append({
            "player": e["web_name"],
            "full_name": f'{e["first_name"]} {e["second_name"]}',
            "team": teams.get(e["team"]),
            "position": POSITIONS.get(e["element_type"], "MID"),
            "status": e["status"],
            "chance_next": e.get("chance_of_playing_next_round"),
            "news": e.get("news") or "",
            "minutes": e.get("minutes", 0),
            "starts": e.get("starts", 0),
            "goals": e.get("goals_scored", 0),
            "assists": e.get("assists", 0),
            "xg": float(e.get("expected_goals") or 0),
            "xa": float(e.get("expected_assists") or 0),
            "xgi": float(e.get("expected_goal_involvements") or 0),
        })
    return pd.DataFrame(rows)


def prob_out(status: str, chance) -> float:
    """FPL status codes: a=available, d=doubtful, i=injured, s=suspended, n=not available, u=left club."""
    if status in ("i", "s", "n"):
        return 1.0
    if status == "d":
        return 1.0 - (chance / 100 if chance is not None and not pd.isna(chance) else 0.5)
    return 0.0


def player_importance(players: pd.DataFrame, headlines: pd.DataFrame | None = None,
                      media_weight: float = 0.2) -> pd.DataFrame:
    p = players[(players["status"] != "u") & players["team"].notna()].copy()
    team_minutes = p.groupby("team")["minutes"].transform("max").replace(0, np.nan)  # ~ games played * 90
    p["minutes_share"] = (p["minutes"] / team_minutes).fillna(0).clip(0, 1)
    team_xgi = p.groupby("team")["xgi"].transform("sum").replace(0, np.nan)
    p["attack_share"] = (p["xgi"] / team_xgi).fillna(0)
    dw = p["minutes_share"] * p["position"].map(DEF_POSITION_WEIGHT)
    # Normalise to "one of 11": a full-time keeper ~ 0.25, full-time centre-back ~ 0.15.
    p["defence_share"] = (dw / p.assign(dw=dw).groupby("team")["dw"].transform("sum").replace(0, np.nan)).fillna(0)

    # News: how often each player is named, and the tone of those headlines.
    p["mentions"], p["news_tone"] = 0, np.nan
    if headlines is not None and len(headlines):
        from .sentiment import _analyzer
        an = _analyzer()
        titles = headlines["title"].dropna().drop_duplicates().tolist()
        scores = [an.polarity_scores(t)["compound"] for t in titles]
        for i, r in p[p["minutes"] > 0].iterrows():
            name = r["player"]
            if len(name) < 4:
                continue
            pat = re.compile(rf"\b{re.escape(name)}\b", re.I)
            hits = [s for t, s in zip(titles, scores) if pat.search(t)]
            if hits:
                p.at[i, "mentions"] = len(hits)
                p.at[i, "news_tone"] = float(np.mean(hits))
    team_mentions = p.groupby("team")["mentions"].transform("sum").replace(0, np.nan)
    p["media_share"] = (p["mentions"] / team_mentions).fillna(0)

    # Importance mostly from stats; media prominence can raise it a little.
    p["importance"] = (1 - media_weight) * (0.7 * p["attack_share"] + 0.3 * p["defence_share"]) \
        + media_weight * p["media_share"]
    p["prob_out"] = [prob_out(s, c) for s, c in zip(p["status"], p["chance_next"])]
    return p.sort_values(["team", "importance"], ascending=[True, False]).reset_index(drop=True)


def team_availability(imp: pd.DataFrame, attack_weight: float = 0.5, defence_weight: float = 0.3,
                      media_weight: float = 0.2) -> pd.DataFrame:
    """Per-team multipliers from who is missing."""
    p = imp.copy()
    boost = 1 + media_weight * (p["media_share"] - p.groupby("team")["media_share"].transform("mean"))
    p["att_loss"] = p["prob_out"] * p["attack_share"] * boost
    p["def_loss"] = p["prob_out"] * p["defence_share"] * boost
    g = p.groupby("team")
    out = pd.DataFrame({
        "att_mult": (1 - attack_weight * g["att_loss"].sum()).clip(0.7, 1.0),
        "def_mult": (1 + defence_weight * g["def_loss"].sum()).clip(1.0, 1.3),
        "players_out": g.apply(lambda d: ", ".join(
            f'{r.player} ({r.prob_out:.0%})' for r in d[(d["prob_out"] > 0) & (d["importance"] > 0.01)]
            .sort_values("importance", ascending=False)
            .head(5).itertuples()), include_groups=False),
    }).reset_index()
    return out


def manager_changes(headlines: pd.DataFrame, teams: list[str]) -> pd.DataFrame:
    """Teams with a manager change in the headlines. Logged; effect is off by default."""
    from .sentiment import team_terms
    rows = []
    if headlines is None or headlines.empty:
        return pd.DataFrame(columns=["team", "headline"])
    for t in headlines["title"].dropna().drop_duplicates():
        if not MANAGER_CHANGE.search(t):
            continue
        for team in teams:
            if any(re.search(rf"\b{re.escape(s)}\b", t, re.I) for s in team_terms(team)):
                rows.append({"team": team, "headline": t})
    return pd.DataFrame(rows, columns=["team", "headline"]).drop_duplicates()


class AvailabilityAdjustment(MatchAdjustment):
    name = "availability"

    def __init__(self, team_avail: pd.DataFrame, apply_to: set[tuple[str, str]] | None = None,
                 manager_flags: set[str] | None = None, manager_effect: float = 0.0):
        self.att = dict(zip(team_avail["team"], team_avail["att_mult"]))
        self.dfn = dict(zip(team_avail["team"], team_avail["def_mult"]))
        self.apply_to = apply_to
        self.flags = manager_flags or set()
        self.manager_effect = manager_effect

    def multipliers(self, f) -> tuple[float, float]:
        if self.apply_to is not None and (f.home, f.away) not in self.apply_to:
            return 1.0, 1.0
        mh = self.att.get(f.home, 1.0) * self.dfn.get(f.away, 1.0)
        ma = self.att.get(f.away, 1.0) * self.dfn.get(f.home, 1.0)
        if f.home in self.flags:
            mh *= 1 + self.manager_effect
        if f.away in self.flags:
            ma *= 1 + self.manager_effect
        return float(mh), float(ma)
