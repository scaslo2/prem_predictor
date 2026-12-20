"""News sentiment layer (experimental, always run side by side with the base model).

1. Pull recent headlines per team from Google News RSS and the BBC Premier League feed.
2. Score each headline with VADER (plus a few football-specific words).
3. Turn each team's average into a z-score vs the rest of the league, shrunk toward 0
   when a team has few articles.
4. Nudge expected goals: home_xg *= exp(w * (z_home - z_away) / 2), away the mirror image.

Every headline and its score is saved with each run, so you can audit why a team moved.
Known weakness: a headline like "Arsenal thrash Chelsea" gets one score for both
teams. We halve the weight of headlines that name another Premier League team.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import quote_plus

import numpy as np
import pandas as pd

from .model import MatchAdjustment

log = logging.getLogger(__name__)

GOOGLE_NEWS = "https://news.google.com/rss/search?q={q}+when:{days}d&hl=en-GB&gl=GB&ceid=GB:en"
BBC_PL = "https://feeds.bbci.co.uk/sport/football/premier-league/rss.xml"

# Search phrases / name variants used to match headlines to teams.
TEAM_QUERIES = {
    "Man City": ["Manchester City", "Man City"],
    "Man United": ["Manchester United", "Man United", "Man Utd"],
    "Nott'm Forest": ["Nottingham Forest", "Forest"],
    "Tottenham": ["Tottenham", "Spurs"],
    "Wolves": ["Wolves", "Wolverhampton"],
    "Brighton": ["Brighton"],
    "Newcastle": ["Newcastle"],
    "West Ham": ["West Ham"],
    "Leeds": ["Leeds"],
    "Bournemouth": ["Bournemouth"],
}

FOOTBALL_LEXICON = {
    "injury": -1.5, "injured": -1.5, "injuries": -1.5, "ruled out": -2.0, "sidelined": -1.5,
    "sacked": -2.0, "sack": -1.5, "crisis": -2.0, "suspended": -1.2, "suspension": -1.2,
    "relegation": -1.0, "thrashed": -1.5, "hammered": -1.2, "slump": -1.8, "winless": -1.8,
    "boost": 1.8, "fit": 0.8, "returns": 1.0, "return": 0.8, "unbeaten": 1.8, "thrash": 1.2,
    "dominant": 1.5, "in-form": 1.8, "streak": 0.8, "comeback": 1.2,
}


def team_terms(team: str) -> list[str]:
    return TEAM_QUERIES.get(team, [team])


def _analyzer():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    a = SentimentIntensityAnalyzer()
    a.lexicon.update({k: v for k, v in FOOTBALL_LEXICON.items() if " " not in k})
    return a


def _clean(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text or "").replace("&nbsp;", " ").strip()


def fetch_headlines(teams: list[str], lookback_days: int = 7, max_per_team: int = 30) -> pd.DataFrame:
    import feedparser
    rows = []
    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)

    def published(e):
        t = e.get("published_parsed") or e.get("updated_parsed")
        return datetime(*t[:6], tzinfo=timezone.utc) if t else None

    for team in teams:
        q = quote_plus(f'"{team_terms(team)[0]}" Premier League')
        try:
            feed = feedparser.parse(GOOGLE_NEWS.format(q=q, days=lookback_days))
        except Exception as exc:
            log.warning("news fetch failed for %s: %s", team, exc)
            continue
        for e in feed.entries[:max_per_team]:
            p = published(e)
            if p and p < cutoff:
                continue
            rows.append({"query_team": team, "title": _clean(e.get("title", "")),
                         "summary": "", "source": "google-news",
                         "published": p.isoformat() if p else None, "link": e.get("link")})
    try:
        feed = feedparser.parse(BBC_PL)
        for e in feed.entries:
            p = published(e)
            if p and p < cutoff:
                continue
            rows.append({"query_team": None, "title": _clean(e.get("title", "")),
                         "summary": _clean(e.get("summary", "")), "source": "bbc",
                         "published": p.isoformat() if p else None, "link": e.get("link")})
    except Exception as exc:
        log.warning("BBC feed failed: %s", exc)
    return pd.DataFrame(rows, columns=["query_team", "title", "summary", "source", "published", "link"])


def score_headlines(headlines: pd.DataFrame, teams: list[str]) -> pd.DataFrame:
    """One row per (headline, team it mentions) with a VADER score and a weight."""
    if headlines.empty:
        return pd.DataFrame(columns=["team", "title", "compound", "weight", "source", "published", "link"])
    an = _analyzer()
    patterns = {t: re.compile(r"\b(" + "|".join(re.escape(s) for s in team_terms(t)) + r")\b", re.I)
                for t in teams}
    rows, seen = [], set()
    for h in headlines.itertuples(index=False):
        text = f"{h.title}. {h.summary}".strip(". ")
        low = text.lower()
        compound = an.polarity_scores(text)["compound"]
        for phrase, val in FOOTBALL_LEXICON.items():  # multi-word phrases VADER can't see
            if " " in phrase and phrase in low:
                compound = float(np.clip(compound + val / 4, -1, 1))
        mentioned = [t for t, p in patterns.items() if p.search(h.title)]
        qt = h.query_team if isinstance(h.query_team, str) else None  # BBC rows have no query team
        if not mentioned and qt in patterns:
            mentioned = [qt] if patterns[qt].search(text) else []
        for team in mentioned:
            key = (team, h.title)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"team": team, "title": h.title, "compound": compound,
                         "weight": 0.5 if len(mentioned) > 1 else 1.0,
                         "source": h.source, "published": h.published, "link": h.link})
    return pd.DataFrame(rows)


def team_sentiment(scored: pd.DataFrame, teams: list[str], prior_n: float = 5.0) -> pd.DataFrame:
    base = pd.DataFrame({"team": teams})
    if scored.empty:
        base[["n_articles", "mean_compound", "z"]] = 0.0
        return base
    g = scored.assign(wc=scored["compound"] * scored["weight"]).groupby("team")
    agg = pd.DataFrame({"n_articles": g.size(), "mean_compound": g["wc"].sum() / g["weight"].sum()})
    df = base.merge(agg, left_on="team", right_index=True, how="left").fillna({"n_articles": 0, "mean_compound": 0.0})
    mu, sd = df["mean_compound"].mean(), df["mean_compound"].std() or 1.0
    shrink = df["n_articles"] / (df["n_articles"] + prior_n)
    df["z"] = ((df["mean_compound"] - mu) / sd * shrink).clip(-3, 3)
    return df.sort_values("z", ascending=False).reset_index(drop=True)


class SentimentAdjustment(MatchAdjustment):
    name = "sentiment"

    def __init__(self, sentiment: pd.DataFrame, weight: float, apply_to: set[tuple[str, str]] | None = None):
        self.z = dict(zip(sentiment["team"], sentiment["z"]))
        self.weight = weight
        self.apply_to = apply_to

    def multipliers(self, f) -> tuple[float, float]:
        if self.apply_to is not None and (f.home, f.away) not in self.apply_to:
            return 1.0, 1.0
        d = self.z.get(f.home, 0.0) - self.z.get(f.away, 0.0)
        return float(np.exp(self.weight * d / 2)), float(np.exp(-self.weight * d / 2))
