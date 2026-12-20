"""Dated, append-only prediction log.

data/predictions/
    runs/<run_id>/          everything from one run (inputs, ratings, headlines, outputs)
    match_log.csv           one row per (run, variant, fixture)
    table_log.csv           one row per (run, variant, team)
    scorecard.csv           how each variant's past predictions did vs actual results
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "data" / "predictions"
RUNS_DIR = PRED_DIR / "runs"
MATCH_LOG = PRED_DIR / "match_log.csv"
TABLE_LOG = PRED_DIR / "table_log.csv"


def new_run_id(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H%MZ")


def _append(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)


def write_run(run_id: str, run_at: str, meta: dict, frames: dict[str, pd.DataFrame],
              matches: dict[str, pd.DataFrame], tables: dict[str, pd.DataFrame]) -> Path:
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        if df is not None:
            df.to_csv(run_dir / f"{name}.csv", index=False)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    m_rows, t_rows = [], []
    for variant, df in matches.items():
        if df is not None and len(df):
            d = df.copy()
            d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
            m_rows.append(d.assign(run_id=run_id, run_at=run_at, variant=variant))
    for variant, df in tables.items():
        if df is not None and len(df):
            cols = ["team", "pred_pos", "exp_pts", "exp_gd", "avg_pos", "p_title", "p_top4", "p_releg",
                    "current_pts", "played"]
            t_rows.append(df[cols].assign(run_id=run_id, run_at=run_at, variant=variant))
    if m_rows:
        _append(MATCH_LOG, pd.concat(m_rows, ignore_index=True))
    if t_rows:
        _append(TABLE_LOG, pd.concat(t_rows, ignore_index=True))
    return run_dir


def read_match_log() -> pd.DataFrame:
    return pd.read_csv(MATCH_LOG) if MATCH_LOG.exists() else pd.DataFrame()


def read_table_log() -> pd.DataFrame:
    return pd.read_csv(TABLE_LOG) if TABLE_LOG.exists() else pd.DataFrame()
