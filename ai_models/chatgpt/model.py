
"""
AI MODEL ARENA
Competitor: ChatGPT
Competition: House Prices - Advanced Regression Techniques

Model: ChatGPT HousePrice v1
Prediction target: log1p(SalePrice)

The evaluator is responsible for cross-validation and scoring.
This file does not perform its own train/validation split.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# COMPETITOR IDENTITY
# ============================================================

AI_NAME = "ChatGPT"
MODEL_NAME = "ChatGPT HousePrice v1"


# ============================================================
# FEATURE ENGINEERING
# ============================================================

class HouseFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Creates additional house-related features.

    Compatible with sklearn cloning and joblib serialization.
    Does not use SalePrice or external information.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        def add_sum_feature(name, columns):
            available = [c for c in columns if c in X.columns]

            if available:
                values = X[available].apply(
                    pd.to_numeric, errors="coerce"
                )
                X[name] = values.sum(axis=1, min_count=1)

        # Total living area
        add_sum_feature(
            "TotalSF",
            ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]
        )

        # Total bathrooms, including half bathrooms
        bathroom_columns = [
            "FullBath",
            "HalfBath",
            "BsmtFullBath",
            "BsmtHalfBath",
        ]

        if any(c in X.columns for c in bathroom_columns):
            bath_data = X[
                [c for c in bathroom_columns if c in X.columns]
            ].apply(pd.to_numeric, errors="coerce")

            for c in ["HalfBath", "BsmtHalfBath"]:
                if c in bath_data.columns:
                    bath_data[c] = bath_data[c] * 0.5

            X["TotalBathrooms"] = bath_data.sum(
                axis=1, min_count=1
            )

        # Outdoor living area
        add_sum_feature(
            "TotalPorchSF",
            [
                "OpenPorchSF",
                "EnclosedPorch",
                "3SsnPorch",
                "ScreenPorch",
                "WoodDeckSF",
            ],
        )

        # House age at sale
        if {"YrSold", "YearBuilt"}.issubset(X.columns):
            X["HouseAge"] = (
                pd.to_numeric(X["YrSold"], errors="coerce")
                - pd.to_numeric(X["YearBuilt"], errors="coerce")
            )

        # Years since remodeling
        if {"YrSold", "YearRemodAdd"}.issubset(X.columns):
            X["RemodelAge"] = (
                pd.to_numeric(X["YrSold"], errors="coerce")
                - pd.to_numeric(X["YearRemodAdd"], errors="coerce")
            )

        # Garage age
        if {"YrSold", "GarageYrBlt"}.issubset(X.columns):
            X["GarageAge"] = (
                pd.to_numeric(X["YrSold"], errors="coerce")
                - pd.to_numeric(X["GarageYrBlt"], errors="coerce")
            )

        # Quality and size interaction
        if {"OverallQual", "TotalSF"}.issubset(X.columns):
            X["QualityArea"] = (
                pd.to_numeric(X["OverallQual"], errors="coerce")
                * pd.to_numeric(X["TotalSF"], errors="coerce")
            )

        return X


# ============================================================
# PREPROCESSING
# ============================================================

def create_one_hot_encoder():
    """Support both newer and older scikit-learn versions."""

    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=2,
            sparse_output=False,
        )
    except TypeError:
        try:
            return OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=2,
                sparse=False,
            )
        except TypeError:
            return OneHotEncoder(
                handle_unknown="ignore",
                sparse=False,
            )


def build_preprocessor():

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                    keep_empty_features=True,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="__MISSING__",
                    keep_empty_features=True,
                ),
            ),
            ("encoder", create_one_hot_encoder()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                make_column_selector(dtype_include=np.number),
            ),
            (
                "categorical",
                categorical_pipeline,
                make_column_selector(
                    dtype_include=["object", "category", "bool"]
                ),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor


# ============================================================
# MODEL ENSEMBLE
# ============================================================

def build_model():
    """
    Returns a complete sklearn-compatible estimator.

    Input:
        Raw pandas DataFrame without SalePrice.

    Target:
        y_log = np.log1p(SalePrice)

    Output:
        Predictions in log-transformed SalePrice space.
    """

    ridge = Ridge(
        alpha=15.0,
        solver="lsqr",
    )

    extra_trees = ExtraTreesRegressor(
        n_estimators=400,
        max_features=0.9,
        min_samples_leaf=2,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )

    histogram_gradient_boosting = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.04,
        max_iter=250,
        max_leaf_nodes=15,
        min_samples_leaf=12,
        l2_regularization=2.0,
        random_state=42,
    )

    ensemble = VotingRegressor(
        estimators=[
            ("ridge", ridge),
            ("extra_trees", extra_trees),
            ("hist_gradient", histogram_gradient_boosting),
        ],
        weights=[1.0, 1.5, 1.0],
        n_jobs=1,
    )

    model = Pipeline(
        steps=[
            ("feature_engineering", HouseFeatureEngineer()),
            ("preprocessing", build_preprocessor()),
            ("ensemble", ensemble),
        ]
    )

    return model


# ============================================================
# MODEL METADATA
# ============================================================

def get_metadata():
    return {
        "ai_name": AI_NAME,
        "model_name": MODEL_NAME,
        "competition": "House Prices - Advanced Regression Techniques",
        "task": "Regression",
        "target": "SalePrice",
        "target_transform": "log1p",
        "prediction_space": "log_transformed",
        "algorithm": "Weighted Voting Ensemble",
        "base_models": [
            "Ridge Regression",
            "Extra Trees Regressor",
            "HistGradientBoosting Regressor",
        ],
        "feature_engineering": [
            "TotalSF",
            "TotalBathrooms",
            "TotalPorchSF",
            "HouseAge",
            "RemodelAge",
            "GarageAge",
            "QualityArea",
        ],
        "preprocessing": [
            "Median numerical imputation",
            "Missing-value indicators",
            "Categorical missing-value imputation",
            "One-hot encoding",
            "Numerical standardization",
        ],
        "random_state": 42,
        "gpu_required": False,
        "external_downloads_required": False,
        "cross_validation": "Handled by external evaluator",
        "evaluation_metric": "RMSE on log-transformed SalePrice",
    }
