"""Command line entry point.

    python -m epl run                 # fit, predict upcoming games + final table, log it, refresh dashboard
    python -m epl run --no-sentiment  # skip the news layer
    python -m epl evaluate            # score past logged predictions vs actual results
    python -m epl backtest --season 2025 [--tune]
    python -m epl backfill            # replay this season weekly to seed the log, then a live run
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from . import data, evaluate, logbook, simulate
from .model import DixonColes

ROOT = Path(__file__).resolve().parent.parent
DOCS_DATA = ROOT / "docs" / "data"
log = logging.getLogger("epl")


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def _records(df: pd.DataFrame | None) -> list:
    if df is None or df.empty:
        return []
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%Y-%m-%d")
    return json.loads(d.to_json(orient="records", double_precision=4))


def cmd_run(args, cfg):
    backfill = bool(args.today)
    today = date.fromisoformat(args.today) if backfill else date.today()
    srcs = cfg["data"]["sources"]
    if backfill:
        # Replay "as if we ran on that date": only results before it, no news (no archive).
        run_id, run_at = f"{today}T1200Z-backfill", f"{today}T12:00:00+00:00"
        args.no_sentiment = True
    else:
        now = datetime.now(timezone.utc)
        run_id, run_at = logbook.new_run_id(now), now.isoformat(timespec="seconds")

    all_results = data.load_results(cfg["data"]["history_seasons"], today, srcs)
    results = all_results[all_results["date"] < pd.Timestamp(today)]
    table = data.current_table(results, today)
    remaining = data.remaining_fixtures(results, today)
    if backfill:
        later = all_results[(all_results["date"] >= pd.Timestamp(today)) &
                            (all_results["date"] < pd.Timestamp(today) + pd.Timedelta(days=args.days))]
        upcoming = later[["date", "home", "away"]].reset_index(drop=True)
    else:
        upcoming = data.upcoming_fixtures(results, days=args.days, today=today, sources=srcs)
    log.info("%d results, %d remaining fixtures, %d upcoming in next %d days",
             len(results), len(remaining), len(upcoming), args.days)

    m = cfg["model"]
    model = DixonColes(xi=m["xi"], ridge=m["ridge"], max_goals=m["max_goals"]).fit(results, as_of=pd.Timestamp(today))
    sim = cfg["simulation"]

    matches = {"base": model.predict(upcoming)}
    tables = {"base": simulate.simulate_season(model, table, remaining, sim["n_sims"], sim["seed"])}
    frames = {"results_used": results, "current_table": table, "ratings": model.ratings()}

    def add_variant(name, mdl, adjust=None):
        matches[name] = mdl.predict(upcoming, adjust=adjust)
        tables[name] = simulate.simulate_season(mdl, table, remaining, sim["n_sims"], sim["seed"], adjust=adjust)

    teams = list(table["team"])
    near = upcoming[upcoming["date"] <= pd.Timestamp(today) + pd.Timedelta(days=cfg["sentiment"]["horizon_days"])] \
        if len(upcoming) else upcoming
    near_pairs = set(zip(near["home"], near["away"]))
    extras = {}

    # --- News sentiment (general tone of headlines)
    s_cfg = cfg["sentiment"]
    heads = None
    if s_cfg["enabled"] and not args.no_sentiment:
        from . import sentiment
        try:
            heads = sentiment.fetch_headlines(teams, s_cfg["lookback_days"], s_cfg["max_articles_per_team"])
            scored = sentiment.score_headlines(heads, teams)
            sent_teams = sentiment.team_sentiment(scored, teams)
            add_variant("sentiment", model, sentiment.SentimentAdjustment(sent_teams, s_cfg["weight"], apply_to=near_pairs))
            frames.update({"headlines": scored, "sentiment_teams": sent_teams})
            extras["sentiment"] = sent_teams
            log.info("sentiment: %d scored headlines", len(scored))
        except Exception as exc:
            log.warning("sentiment layer skipped: %s", exc)

    # --- xG: rate teams on chances, not just goals (catches lucky / unlucky runs)
    x_cfg = cfg.get("xg", {})
    xg_model = None
    if x_cfg.get("enabled", True):
        from . import xg
        try:
            xg_fit = xg.fit_xg_model(results, pd.Timestamp(today), m["xi"], m["ridge"])
            if xg_fit is not None:
                xg_model = xg.blend(model, xg_fit, x_cfg.get("blend", 0.5))
                add_variant("xg", xg_model)
                luck = xg.team_luck(results)
                frames["xg_luck"] = luck
                extras["luck"] = luck
        except Exception as exc:
            log.warning("xg variant skipped: %s", exc)

    # --- Player availability: injuries, suspensions, doubts weighted by importance
    a_cfg = cfg.get("availability", {})
    if a_cfg.get("enabled", True) and not backfill:
        from . import players
        try:
            imp = players.player_importance(players.parse_players(players.fetch_fpl()), heads,
                                            a_cfg.get("media_weight", 0.2))
            avail = players.team_availability(imp, a_cfg.get("attack_weight", 0.5),
                                              a_cfg.get("defence_weight", 0.3), a_cfg.get("media_weight", 0.2))
            mgr = players.manager_changes(heads, teams)
            adj = players.AvailabilityAdjustment(avail, apply_to=near_pairs, manager_flags=set(mgr["team"]),
                                                 manager_effect=a_cfg.get("manager_change_effect", 0.0))
            add_variant("availability", model, adj)
            if xg_model is not None:
                add_variant("xg+availability", xg_model, adj)
            frames.update({"players": imp, "team_availability": avail, "manager_changes": mgr})
            extras["availability"] = avail
            extras["key_players"] = imp[imp["minutes"] > 0].groupby("team").head(5)[
                ["team", "player", "position", "minutes_share", "attack_share", "importance", "mentions",
                 "news_tone", "prob_out", "news"]]
            extras["manager_changes"] = mgr
        except Exception as exc:
            log.warning("availability variant skipped: %s", exc)

    meta = {"run_id": run_id, "run_at": run_at, "as_of": str(today), "backfill": backfill, "config": cfg,
            "n_results": len(results), "home_adv": model.home_adv, "rho": model.rho,
            "variants": list(matches)}
    run_dir = logbook.write_run(run_id, run_at, meta, frames, matches, tables)
    for k, v in matches.items():
        frames[f"matches_{k}"] = v
        v.to_csv(run_dir / f"matches_{k}.csv", index=False)
    for k, v in tables.items():
        v.to_csv(run_dir / f"table_{k}.csv", index=False)

    scorecard, graded = evaluate.score_log(logbook.read_match_log(), results)
    if len(scorecard) and not backfill:
        scorecard.assign(as_of=str(today)).to_csv(logbook.PRED_DIR / "scorecard.csv", index=False)

    export_dashboard(meta, matches, tables, table, model, extras, scorecard, graded)
    print(f"Run {run_id} saved to {run_dir.relative_to(ROOT)}")
    print("\nUpcoming games (base model):")
    cols = ["date", "home", "away", "p_home", "p_draw", "p_away", "likely_score"]
    print(matches["base"][cols].to_string(index=False) if len(matches["base"]) else "  none found")
    print("\nPredicted final table (base model):")
    print(tables["base"][["pred_pos", "team", "current_pts", "exp_pts", "p_title", "p_top4", "p_releg"]].to_string(index=False))


def export_dashboard(meta, matches, tables, table, model, extras, scorecard, graded):
    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    latest = {
        "meta": {k: meta[k] for k in ("run_id", "run_at", "as_of", "n_results", "variants")},
        "matches": {k: _records(v) for k, v in matches.items()},
        "tables": {k: _records(v.drop(columns=[c for c in v.columns if c.startswith("pos_")])) for k, v in tables.items()},
        "current_table": _records(table),
        "ratings": _records(model.ratings()),
        **{k: _records(v) for k, v in extras.items()},
        "scorecard": _records(scorecard),
        "recent_graded": _records(graded.sort_values("played_on", ascending=False).head(60)) if len(graded) else [],
    }
    (DOCS_DATA / "latest.json").write_text(json.dumps(latest))
    tl = logbook.read_table_log()
    hist = _records(tl[["run_id", "run_at", "variant", "team", "pred_pos", "exp_pts", "p_title", "p_top4", "p_releg"]]) if len(tl) else []
    (DOCS_DATA / "history.json").write_text(json.dumps(hist))


def cmd_backfill(args, cfg):
    """Seed the log with weekly replays of this season so trends and the scorecard start full."""
    results = data.load_results(cfg["data"]["history_seasons"], date.today(), cfg["data"]["sources"])
    cur = results[results["season"] == results["season"].max()]
    start = date.fromisoformat(args.start) if args.start else (cur["date"].min() + pd.Timedelta(days=14)).date()
    d = start
    while d < date.today():
        log.info("backfill run as of %s", d)
        cmd_run(argparse.Namespace(today=str(d), days=args.every, no_sentiment=True), cfg)
        d += pd.Timedelta(days=args.every).to_pytimedelta()
    # Finish with a real run so the dashboard shows today.
    cmd_run(argparse.Namespace(today=None, days=14, no_sentiment=args.no_sentiment), cfg)


def cmd_evaluate(args, cfg):
    today = date.fromisoformat(args.today) if args.today else date.today()
    results = data.load_results(cfg["data"]["history_seasons"], today, cfg["data"]["sources"])
    scorecard, graded = evaluate.score_log(logbook.read_match_log(), results)
    if scorecard.empty:
        print("No logged predictions have been played yet.")
        return
    print(scorecard.to_string(index=False))


def cmd_backtest(args, cfg):
    season = args.season
    results = data.load_results(cfg["data"]["history_seasons"] + 1, today=date(season + 1, 7, 1),
                                sources=cfg["data"]["sources"])
    if args.tune:
        grid = evaluate.tune(results, season)
        print(grid.to_string(index=False))
        out = logbook.PRED_DIR / f"tuning_{season}.csv"
        grid.to_csv(out, index=False)
        print(f"\nBest: xi={grid.iloc[0]['xi']} ridge={grid.iloc[0]['ridge']}  (saved {out.relative_to(ROOT)})")
        return
    m = cfg["model"]
    summary, preds = evaluate.backtest(results, season, xi=m["xi"], ridge=m["ridge"], xg_blend=args.xg_blend)
    print(json.dumps(summary, indent=2))
    out = logbook.PRED_DIR / f"backtest_{season}_xg{args.xg_blend}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="epl")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--no-sentiment", action="store_true")
    r.add_argument("--days", type=int, default=14, help="how far ahead to list upcoming games")
    r.add_argument("--today", help="backfill: replay a run as if it were YYYY-MM-DD (base model only)")
    e = sub.add_parser("evaluate")
    e.add_argument("--today")
    b = sub.add_parser("backtest")
    b.add_argument("--season", type=int, required=True, help="start year, e.g. 2025 for 2025/26")
    b.add_argument("--tune", action="store_true", help="grid search decay/ridge on this season")
    b.add_argument("--xg-blend", type=float, default=0.0, help="test the xG variant (0-1)")
    bf = sub.add_parser("backfill", help="replay this season week by week to seed the log")
    bf.add_argument("--every", type=int, default=7)
    bf.add_argument("--start", help="first replay date YYYY-MM-DD (default: 2 weeks into the season)")
    bf.add_argument("--no-sentiment", action="store_true")
    args = p.parse_args(argv)
    cfg = load_config()
    {"run": cmd_run, "evaluate": cmd_evaluate, "backtest": cmd_backtest, "backfill": cmd_backfill}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
