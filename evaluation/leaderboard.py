"""
leaderboard.py
Builds and exports the sorted AI Model Arena leaderboard.
Only SUCCESS models receive a numeric rank (sorted by mean_rmse ascending).
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd


def build_leaderboard_rows(competitors_data: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return sorted leaderboard rows from competitor result records."""
    successful = []
    others = []

    for key, rec in competitors_data.items():
        if rec.get("status") == "SUCCESS" and rec.get("mean_rmse") is not None:
            successful.append(rec)
        else:
            others.append(rec)

    successful.sort(key=lambda r: float(r["mean_rmse"]))

    rows: List[Dict[str, Any]] = []
    for idx, rec in enumerate(successful, start=1):
        meta = rec.get("metadata") or {}
        rows.append(
            {
                "rank": idx,
                "ai_key": rec["ai_key"],
                "ai_name": rec["ai_name"],
                "model_name": meta.get("model_name", rec["ai_name"]),
                "algorithm": meta.get("algorithm", "—"),
                "mean_rmse": rec["mean_rmse"],
                "std_rmse": rec["std_rmse"],
                "train_time_sec": rec["train_time_sec"],
                "predict_time_sec": rec["predict_time_sec"],
                "status": rec["status"],
            }
        )

    for rec in others:
        meta = rec.get("metadata") or {}
        rows.append(
            {
                "rank": None,
                "ai_key": rec["ai_key"],
                "ai_name": rec["ai_name"],
                "model_name": meta.get("model_name", "—"),
                "algorithm": meta.get("algorithm", "—"),
                "mean_rmse": None,
                "std_rmse": None,
                "train_time_sec": rec.get("train_time_sec"),
                "predict_time_sec": rec.get("predict_time_sec"),
                "status": rec.get("status", "NOT RUN"),
            }
        )

    return rows


def save_leaderboard_csv(rows: List[Dict[str, Any]], output_path: Path) -> None:
    """Save leaderboard rows to outputs/results/leaderboard.csv."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)

