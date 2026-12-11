from pathlib import Path
import sys
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest

from evaluation.cross_validation import get_cv_splits, load_training_data
from evaluation.evaluator import ArenaEvaluator
from evaluation.metrics import compute_log_rmse


def test_dataset_loading_and_target_separation():
    X, y_log = load_training_data(PROJECT_ROOT / "data" / "raw")
    assert X.shape == (1460, 80)
    assert "SalePrice" not in X.columns
    assert len(y_log) == 1460
    assert y_log.name == "log_SalePrice"
    assert np.all(np.isfinite(y_log))


def test_missing_competitor_is_not_scored_as_success(tmp_path):
    (tmp_path / "ai_models").mkdir()
    evaluator = ArenaEvaluator(project_root=tmp_path)
    state = evaluator.load_or_init_state()
    assert state["competitors"]["antigravity"]["status"] == "NOT PROVIDED"
    assert state["competitors"]["github_copilot"]["status"] == "NOT PROVIDED"
    assert state["competitors"]["chatgpt"]["status"] == "NOT PROVIDED"


def test_common_cv_splits_are_deterministic():
    s1 = get_cv_splits(1460)
    s2 = get_cv_splits(1460)
    assert len(s1) == 5
    for (tr1, va1), (tr2, va2) in zip(s1, s2):
        assert np.array_equal(tr1, tr2)
        assert np.array_equal(va1, va2)
        assert len(set(tr1).intersection(set(va1))) == 0
        assert set(tr1).union(set(va1)) == set(range(1460))


def test_compute_log_rmse():
    y_true = np.array([12.0, 12.5, 11.5])
    y_pred = np.array([12.0, 12.5, 11.5])
    assert compute_log_rmse(y_true, y_pred) == 0.0

    with pytest.raises(ValueError, match="non-finite"):
        compute_log_rmse(y_true, np.array([12.0, np.nan, 11.5]))


def test_evaluator_result_persistence_and_hash_invalidation(tmp_path):
    (tmp_path / "data" / "raw").mkdir(parents=True)
    for fn in ("train.csv", "test.csv", "sample_submission.csv"):
        shutil.copy(PROJECT_ROOT / "data" / "raw" / fn, tmp_path / "data" / "raw" / fn)

    model_path = tmp_path / "ai_models" / "chatgpt" / "model.py"
    model_path.parent.mkdir(parents=True)
    model_path.write_text(
        """
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

class MeanRegressor(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self
    def predict(self, X):
        return np.full(len(X), self.mean_, dtype=float)

def build_model():
    return MeanRegressor()

def get_metadata():
    return {"ai_name": "ChatGPT", "model_name": "DummyMean", "algorithm": "Mean"}
""",
        encoding="utf-8",
    )

    ev = ArenaEvaluator(project_root=tmp_path)
    rec = ev.evaluate_competitor("chatgpt")
    assert rec["status"] == "SUCCESS"
    assert len(rec["fold_rmses"]) == 5
    assert (tmp_path / "outputs" / "results" / "arena_results.json").exists()
    assert (tmp_path / "outputs" / "results" / "leaderboard.csv").exists()
    saved = ev.load_or_init_state()["competitors"]["chatgpt"]
    assert saved["status"] == "SUCCESS"
    assert len(saved["completed_fold_rmses"]) == 5

    sub_info = ev.generate_submission("chatgpt")
    sub_df = pd.read_csv(sub_info["path"])
    sample = pd.read_csv(tmp_path / "data" / "raw" / "sample_submission.csv")
    assert list(sub_df.columns) == list(sample.columns)
    assert len(sub_df) == 1459
    assert sub_df["Id"].equals(sample["Id"])
    assert np.all(np.isfinite(sub_df["SalePrice"]))
    assert np.all(sub_df["SalePrice"] > 0)

    model_path.write_text(model_path.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    reloaded = ev.load_or_init_state()
    assert reloaded["competitors"]["chatgpt"]["status"] == "NOT RUN"
