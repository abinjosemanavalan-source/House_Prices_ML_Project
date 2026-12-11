"""
evaluator.py
Central evaluation engine for the AI Model Arena.
Runs sequential 5-fold CV, persists partial results after each competitor,
tracks source hashes, and generates Kaggle submissions.
"""

from __future__ import annotations
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone

from evaluation.cross_validation import (
    CV_N_SPLITS,
    CV_RANDOM_STATE,
    CV_SHUFFLE,
    get_cv_splits,
    load_training_data,
)
from evaluation.leaderboard import build_leaderboard_rows, save_leaderboard_csv
from evaluation.metrics import compute_log_rmse
from evaluation.model_registry import (
    CompetitorSpec,
    discover_competitors,
    load_competitor_module,
    normalize_metadata,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class ArenaEvaluator:
    """Centralized, leakage-free evaluation engine for all AI competitors."""

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self.project_root = (
            Path(project_root)
            if project_root is not None
            else Path(__file__).resolve().parent.parent
        )
        self.raw_dir = self.project_root / "data" / "raw"
        self.ai_models_dir = self.project_root / "ai_models"
        self.results_dir = self.project_root / "outputs" / "results"
        self.submissions_dir = self.project_root / "outputs" / "submissions"
        self.results_json_path = self.results_dir / "arena_results.json"
        self.leaderboard_csv_path = self.results_dir / "leaderboard.csv"
        self._deadline_seconds = 600

        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.submissions_dir.mkdir(parents=True, exist_ok=True)

    def _empty_record(self, spec: CompetitorSpec) -> Dict[str, Any]:
        status = "NOT RUN" if spec.provided else "NOT PROVIDED"
        return {
            "ai_key": spec.key,
            "ai_name": spec.display_name,
            "status": status,
            "source_hash": spec.source_hash,
            "mean_rmse": None,
            "std_rmse": None,
            "fold_rmses": [],
            "completed_fold_rmses": [],
            "train_time_sec": None,
            "predict_time_sec": None,
            "evaluation_time_sec": None,
            "metadata": None,
            "error": spec.error if not spec.provided else None,
            "evaluated_at": None,
        }

    def load_or_init_state(self) -> Dict[str, Any]:
        """Load saved arena_results.json and reconcile with current ai_models/ on disk."""
        specs = discover_competitors(self.ai_models_dir)
        saved: Dict[str, Any] = {}
        if self.results_json_path.exists():
            try:
                saved = json.loads(self.results_json_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                saved = {}

        saved_comps = saved.get("competitors", {})
        reconciled: Dict[str, Dict[str, Any]] = {}

        for spec in specs:
            if not spec.provided:
                reconciled[spec.key] = self._empty_record(spec)
                continue

            prev = saved_comps.get(spec.key)
            if (
                prev
                and prev.get("source_hash") == spec.source_hash
                and prev.get("status") in ("SUCCESS", "FAILED")
            ):
                reconciled[spec.key] = prev
            else:
                reconciled[spec.key] = self._empty_record(spec)

        state = {
            "competition": "House Prices - Advanced Regression Techniques",
            "cv_config": {
                "n_splits": CV_N_SPLITS,
                "shuffle": CV_SHUFFLE,
                "random_state": CV_RANDOM_STATE,
                "metric": "RMSE on log1p(SalePrice)",
            },
            "last_evaluation_time": saved.get("last_evaluation_time"),
            "total_evaluation_time_sec": saved.get("total_evaluation_time_sec", 0.0),
            "competitors": reconciled,
        }
        return state

    def save_state(self, state: Dict[str, Any]) -> None:
        """Persist arena_results.json and leaderboard.csv."""
        self.results_json_path.write_text(
            json.dumps(state, indent=2), encoding="utf-8"
        )
        lb_rows = build_leaderboard_rows(state["competitors"])
        save_leaderboard_csv(lb_rows, self.leaderboard_csv_path)

    def evaluate_competitor(
        self,
        ai_key: str,
        state: Optional[Dict[str, Any]] = None,
        X: Optional[pd.DataFrame] = None,
        y_log: Optional[pd.Series] = None,
        splits: Optional[List[Any]] = None,
        on_status: Optional[Callable[[str, str], None]] = None,
    ) -> Dict[str, Any]:
        """Evaluate a single competitor using shared 5-fold CV and save state immediately."""
        if state is None:
            state = self.load_or_init_state()

        specs = {s.key: s for s in discover_competitors(self.ai_models_dir)}
        if ai_key not in specs:
            raise KeyError(f"Unknown competitor key: '{ai_key}'")

        spec = specs[ai_key]
        if not spec.provided:
            rec = self._empty_record(spec)
            state["competitors"][ai_key] = rec
            self.save_state(state)
            return rec

        if X is None or y_log is None:
            X, y_log = load_training_data(self.raw_dir)
        if splits is None:
            splits = get_cv_splits(len(X))

        if on_status:
            on_status(ai_key, "RUNNING")
        state["competitors"][ai_key]["status"] = "RUNNING"
        state["competitors"][ai_key]["error"] = None
        self.save_state(state)

        rec = self._empty_record(spec)
        evaluation_started = time.perf_counter()
        try:
            module = load_competitor_module(spec)
            raw_meta = module.get_metadata()
            if not isinstance(raw_meta, dict):
                raise TypeError("get_metadata() must return a dict.")
            meta = normalize_metadata(raw_meta, spec.display_name)
            rec["metadata"] = meta

            base_estimator = module.build_model()
            if not (hasattr(base_estimator, "fit") and hasattr(base_estimator, "predict")):
                raise TypeError("build_model() must return an estimator with fit() and predict().")

            fold_rmses: List[float] = []
            total_train_time = 0.0
            total_predict_time = 0.0

            for train_idx, val_idx in splits:
                if time.perf_counter() - evaluation_started > self._deadline_seconds:
                    raise TimeoutError(f"Model evaluation exceeded {self._deadline_seconds} seconds.")
                X_tr = X.iloc[train_idx].copy()
                y_tr = y_log.iloc[train_idx].copy()
                X_va = X.iloc[val_idx].copy()
                y_va = y_log.iloc[val_idx].values

                est = clone(base_estimator)

                t0 = time.perf_counter()
                est.fit(X_tr, y_tr)
                total_train_time += time.perf_counter() - t0
                if time.perf_counter() - evaluation_started > self._deadline_seconds:
                    raise TimeoutError(f"Model evaluation exceeded {self._deadline_seconds} seconds.")

                t1 = time.perf_counter()
                preds_log = est.predict(X_va)
                total_predict_time += time.perf_counter() - t1

                fold_rmse = compute_log_rmse(y_va, preds_log)
                fold_rmses.append(round(fold_rmse, 6))
                rec["completed_fold_rmses"] = list(fold_rmses)
                rec["train_time_sec"] = round(total_train_time, 3)
                rec["predict_time_sec"] = round(total_predict_time, 3)
                state["competitors"][ai_key] = rec
                self.save_state(state)

            rec["status"] = "SUCCESS"
            rec["fold_rmses"] = fold_rmses
            rec["completed_fold_rmses"] = list(fold_rmses)
            rec["mean_rmse"] = round(float(np.mean(fold_rmses)), 6)
            rec["std_rmse"] = round(float(np.std(fold_rmses)), 6)
            rec["train_time_sec"] = round(total_train_time, 3)
            rec["predict_time_sec"] = round(total_predict_time, 3)
            rec["evaluation_time_sec"] = round(time.perf_counter() - evaluation_started, 3)
            rec["error"] = None
            rec["evaluated_at"] = _utc_now_iso()

        except Exception as exc:
            rec["status"] = "FAILED"
            rec["evaluation_time_sec"] = round(time.perf_counter() - evaluation_started, 3)
            rec["fold_rmses"] = list(rec.get("completed_fold_rmses", []))
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["evaluated_at"] = _utc_now_iso()

        state["competitors"][ai_key] = rec
        state["last_evaluation_time"] = _utc_now_iso()
        state["total_evaluation_time_sec"] = round(
            sum(
                c.get("evaluation_time_sec") or 0.0
                for c in state["competitors"].values()
            ),
            3,
        )
        self.save_state(state)
        if on_status:
            on_status(ai_key, rec["status"])
        return rec

    def evaluate_all(
        self,
        on_status: Optional[Callable[[str, str], None]] = None,
    ) -> Dict[str, Any]:
        """Sequentially evaluate all six competitors and save partial results after each."""
        state = self.load_or_init_state()
        X, y_log = load_training_data(self.raw_dir)
        splits = get_cv_splits(len(X))

        for ai_key in list(state["competitors"].keys()):
            self.evaluate_competitor(
                ai_key=ai_key,
                state=state,
                X=X,
                y_log=y_log,
                splits=splits,
                on_status=on_status,
            )

        return state

    def generate_submission(self, ai_key: str) -> Dict[str, Any]:
        """Fit a SUCCESS competitor on all training data and generate Kaggle submission CSV."""
        state = self.load_or_init_state()
        if ai_key not in state["competitors"]:
            raise KeyError(f"Unknown competitor: '{ai_key}'")

        rec = state["competitors"][ai_key]
        if rec.get("status") != "SUCCESS":
            raise ValueError(
                f"Cannot generate submission for '{ai_key}' (status is {rec.get('status')})."
            )

        specs = {s.key: s for s in discover_competitors(self.ai_models_dir)}
        module = load_competitor_module(specs[ai_key])
        estimator = module.build_model()

        X_train, y_log = load_training_data(self.raw_dir)
        test_df = pd.read_csv(self.raw_dir / "test.csv")
        sample_sub = pd.read_csv(self.raw_dir / "sample_submission.csv")

        estimator.fit(X_train, y_log)
        preds_log = np.asarray(estimator.predict(test_df.copy()), dtype=float).ravel()

        if preds_log.shape[0] != len(test_df):
            raise ValueError(
                f"Expected {len(test_df)} predictions, got {preds_log.shape[0]}."
            )
        if not np.all(np.isfinite(preds_log)):
            raise ValueError("Submission predictions contain NaN or Inf values.")

        preds_price = np.expm1(preds_log)
        if not np.all(np.isfinite(preds_price)) or np.any(preds_price <= 0):
            raise ValueError("Converted SalePrice predictions must be finite and positive.")

        sub_df = pd.DataFrame(
            {
                sample_sub.columns[0]: test_df["Id"].values,
                sample_sub.columns[1]: preds_price,
            }
        )
        if list(sub_df.columns) != list(sample_sub.columns):
            raise ValueError("Submission columns do not match sample_submission.csv.")
        if not sub_df["Id"].equals(sample_sub["Id"]):
            raise ValueError("Submission Id ordering does not match sample_submission.csv.")

        out_path = self.submissions_dir / f"{ai_key}_submission.csv"
        sub_df.to_csv(out_path, index=False)

        return {
            "ai_key": ai_key,
            "ai_name": rec["ai_name"],
            "filename": out_path.name,
            "path": str(out_path),
            "rows": int(len(sub_df)),
            "min_price": round(float(preds_price.min()), 2),
            "median_price": round(float(np.median(preds_price)), 2),
            "max_price": round(float(preds_price.max()), 2),
        }

