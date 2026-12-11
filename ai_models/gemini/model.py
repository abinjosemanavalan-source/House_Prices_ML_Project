"""
AI Model Arena - House Prices: Advanced Regression Techniques
Competitor: Gemini
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    StackingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

AI_NAME = "Gemini"
RANDOM_STATE = 42


class AmesFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Leakage-free, scikit-learn compatible feature engineering transformer
    tailored for the Ames Housing dataset.
    """

    # Quality strings that follow an explicit monotonic order
    QUALITY_MAP = {
        "None": 0,
        "Po": 1,
        "Fa": 2,
        "TA": 3,
        "Gd": 4,
        "Ex": 5,
    }

    ORDINAL_COLS = [
        "ExterQual",
        "ExterCond",
        "BsmtQual",
        "BsmtCond",
        "HeatingQC",
        "KitchenQual",
        "FireplaceQu",
        "GarageQual",
        "GarageCond",
        "PoolQC",
    ]

    # Categorical columns where NaN structurally means "feature does not exist"
    STRUCTURAL_NONE_CAT_COLS = [
        "Alley",
        "BsmtQual",
        "BsmtCond",
        "BsmtExposure",
        "BsmtFinType1",
        "BsmtFinType2",
        "FireplaceQu",
        "GarageType",
        "GarageFinish",
        "GarageQual",
        "GarageCond",
        "PoolQC",
        "Fence",
        "MiscFeature",
        "MasVnrType",
    ]

    # Numerical columns where NaN structurally means 0 (no basement/garage/masonry)
    STRUCTURAL_ZERO_NUM_COLS = [
        "BsmtFinSF1",
        "BsmtFinSF2",
        "BsmtUnfSF",
        "TotalBsmtSF",
        "BsmtFullBath",
        "BsmtHalfBath",
        "GarageCars",
        "GarageArea",
        "MasVnrArea",
    ]

    def __init__(self) -> None:
        pass

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "AmesFeatureEngineer":
        df = X.copy()

        # Learn neighborhood-level median LotFrontage strictly on training fold
        if "LotFrontage" in df.columns and "Neighborhood" in df.columns:
            self.lot_frontage_by_neighborhood_ = (
                df.groupby("Neighborhood")["LotFrontage"].median().to_dict()
            )
            self.global_lot_frontage_median_ = float(df["LotFrontage"].median())
        else:
            self.lot_frontage_by_neighborhood_ = {}
            self.global_lot_frontage_median_ = 69.0

        # Learn training fold fallback medians for numerical columns
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.num_medians_ = df[num_cols].median().to_dict()

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Drop Id identifier if present so it never acts as a spurious signal
        if "Id" in df.columns:
            df = df.drop(columns=["Id"])

        # Treat MSSubClass as categorical (dwelling type code, not continuous quantity)
        if "MSSubClass" in df.columns:
            df["MSSubClass"] = df["MSSubClass"].astype(str)

        # 1. Structural missing value handling (categorical -> "None")
        for col in self.STRUCTURAL_NONE_CAT_COLS:
            if col in df.columns:
                df[col] = df[col].fillna("None").astype(str)

        # 2. Structural missing value handling (numerical -> 0.0)
        for col in self.STRUCTURAL_ZERO_NUM_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        # 3. Group-aware LotFrontage imputation using training fold statistics
        if "LotFrontage" in df.columns:
            if "Neighborhood" in df.columns:
                mapped_medians = df["Neighborhood"].map(self.lot_frontage_by_neighborhood_)
                df["LotFrontage"] = (
                    df["LotFrontage"]
                    .fillna(mapped_medians)
                    .fillna(self.global_lot_frontage_median_)
                )
            else:
                df["LotFrontage"] = df["LotFrontage"].fillna(self.global_lot_frontage_median_)

        # 4. GarageYrBlt: missing means no garage; anchor to YearBuilt to prevent extreme outliers
        if "GarageYrBlt" in df.columns:
            fallback_year = df["YearBuilt"] if "YearBuilt" in df.columns else self.num_medians_.get("GarageYrBlt", 1980.0)
            df["GarageYrBlt"] = df["GarageYrBlt"].fillna(fallback_year)

        # 5. Ordinal encoding for quality/condition attributes
        for col in self.ORDINAL_COLS:
            if col in df.columns:
                df[col] = (
                    df[col]
                    .fillna("None")
                    .astype(str)
                    .map(self.QUALITY_MAP)
                    .fillna(0)
                    .astype(float)
                )

        # Map additional domain-specific ordinals
        if "BsmtExposure" in df.columns:
            exp_map = {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4}
            df["BsmtExposure"] = df["BsmtExposure"].map(exp_map).fillna(0).astype(float)

        if "Functional" in df.columns:
            func_map = {
                "Sal": 1,
                "Sev": 2,
                "Maj2": 3,
                "Maj1": 4,
                "Mod": 5,
                "Min2": 6,
                "Min1": 7,
                "Typ": 8,
            }
            df["Functional"] = df["Functional"].fillna("Typ").map(func_map).fillna(8).astype(float)

        if "GarageFinish" in df.columns:
            fin_map = {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3}
            df["GarageFinish"] = df["GarageFinish"].map(fin_map).fillna(0).astype(float)

        # 6. Domain Feature Engineering
        total_bsmt = df["TotalBsmtSF"] if "TotalBsmtSF" in df.columns else 0.0
        first_flr = df["1stFlrSF"] if "1stFlrSF" in df.columns else 0.0
        second_flr = df["2ndFlrSF"] if "2ndFlrSF" in df.columns else 0.0
        gr_liv = df["GrLivArea"] if "GrLivArea" in df.columns else (first_flr + second_flr)

        df["TotalSF"] = total_bsmt + first_flr + second_flr
        df["TotalFinishedSF"] = (
            (df["BsmtFinSF1"] if "BsmtFinSF1" in df.columns else 0.0)
            + (df["BsmtFinSF2"] if "BsmtFinSF2" in df.columns else 0.0)
            + gr_liv
        )

        # Weighted total bathrooms
        df["TotalBath"] = (
            (df["FullBath"] if "FullBath" in df.columns else 0.0)
            + 0.5 * (df["HalfBath"] if "HalfBath" in df.columns else 0.0)
            + (df["BsmtFullBath"] if "BsmtFullBath" in df.columns else 0.0)
            + 0.5 * (df["BsmtHalfBath"] if "BsmtHalfBath" in df.columns else 0.0)
        )

        # Total porch and deck square footage
        porch_cols = ["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch", "WoodDeckSF"]
        existing_porch_cols = [c for c in porch_cols if c in df.columns]
        df["TotalPorchSF"] = df[existing_porch_cols].sum(axis=1) if existing_porch_cols else 0.0

        # Temporal age features
        if "YrSold" in df.columns and "YearBuilt" in df.columns:
            df["HouseAge"] = np.maximum(0.0, df["YrSold"] - df["YearBuilt"])
        if "YrSold" in df.columns and "YearRemodAdd" in df.columns:
            df["RemodAge"] = np.maximum(0.0, df["YrSold"] - df["YearRemodAdd"])
            if "YearBuilt" in df.columns:
                df["IsRemodeled"] = (df["YearRemodAdd"] > df["YearBuilt"]).astype(float)

        # Key interaction terms
        if "OverallQual" in df.columns:
            df["Qual_x_TotalSF"] = df["OverallQual"] * df["TotalSF"]
            df["Qual_x_GrLivArea"] = df["OverallQual"] * gr_liv
            if "OverallCond" in df.columns:
                df["OverallGrade"] = df["OverallQual"] * df["OverallCond"]

        # Structural presence indicators
        if "PoolArea" in df.columns:
            df["HasPool"] = (df["PoolArea"] > 0).astype(float)
        if "2ndFlrSF" in df.columns:
            df["Has2ndFloor"] = (df["2ndFlrSF"] > 0).astype(float)
        if "GarageArea" in df.columns:
            df["HasGarage"] = (df["GarageArea"] > 0).astype(float)
        if "TotalBsmtSF" in df.columns:
            df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(float)
        if "Fireplaces" in df.columns:
            df["HasFireplace"] = (df["Fireplaces"] > 0).astype(float)

        # Cyclical encoding for sale month
        if "MoSold" in df.columns:
            df["MoSold_sin"] = np.sin(2.0 * np.pi * df["MoSold"] / 12.0)
            df["MoSold_cos"] = np.cos(2.0 * np.pi * df["MoSold"] / 12.0)

        # Keep the feature transformer robust if a test or fold contains
        # extreme values or divisions not seen during fit().
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            df[col] = np.nan_to_num(
                values,
                nan=0.0,
                posinf=1e6,
                neginf=-1e6,
            )
            df[col] = np.clip(df[col], -1e6, 1e6)

        return df


def _build_preprocessor() -> ColumnTransformer:
    """
    Constructs the column-wise preprocessing pipeline for numerical and categorical features.
    """
    from sklearn.compose import make_column_selector

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    min_frequency=2,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_pipeline, make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
    )


def build_model() -> Pipeline:
    """
    Return a complete scikit-learn compatible estimator or pipeline.

    Input:
        Raw training features as a pandas DataFrame.

    Output:
        Predicted log-transformed SalePrice.
    """
    # Diverse Level-0 base models combining regularized linear estimators
    # and tree-based gradient boosted / randomized ensembles.
    ridge = RidgeCV(alphas=np.logspace(-1, 3, 40))

    lasso = LassoCV(
        alphas=np.logspace(-4, -1, 30),
        max_iter=10000,
        random_state=RANDOM_STATE,
    )

    elastic_net = ElasticNetCV(
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95],
        alphas=np.logspace(-4, -1, 25),
        max_iter=10000,
        random_state=RANDOM_STATE,
    )

    hgb = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.03,
        max_iter=450,
        max_leaf_nodes=23,
        min_samples_leaf=15,
        l2_regularization=1.5,
        max_features=0.7,
        random_state=RANDOM_STATE,
    )

    extra_trees = ExtraTreesRegressor(
        n_estimators=300,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features=0.6,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    # Level-1 meta-learner blends out-of-fold predictions with L2 regularization
    meta_learner = RidgeCV(alphas=np.logspace(-2, 2, 30))

    stacking_regressor = StackingRegressor(
        estimators=[
            ("ridge", ridge),
            ("lasso", lasso),
            ("elastic_net", elastic_net),
            ("hgb", hgb),
            ("extra_trees", extra_trees),
        ],
        final_estimator=meta_learner,
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )

    model_pipeline = Pipeline(
        steps=[
            ("feature_engineering", AmesFeatureEngineer()),
            ("preprocessing", _build_preprocessor()),
            ("regressor", stacking_regressor),
        ]
    )

    return model_pipeline


def get_metadata() -> dict:
    """
    Return competitor and model metadata for the AI Model Arena leaderboard.
    """
    return {
        "ai_name": AI_NAME,
        "model_name": "Domain-Engineered Multi-Family Stacking Regressor (RidgeCV + LassoCV + ElasticNetCV + HistGradientBoosting + ExtraTrees)",
        "algorithm": "Stacking ensemble with RidgeCV, LassoCV, ElasticNetCV, HistGradientBoosting, and ExtraTrees",
        "description": (
            "Leakage-free pipeline combining structural missing-value semantics, "
            "fold-scoped neighborhood LotFrontage imputation, ordinal quality mapping, "
            "interaction features (TotalSF, TotalBath, Qual_x_TotalSF), RobustScaler "
            "preprocessing, and a 5-model StackingRegressor."
        ),
        "features_used": ["Raw 80-column Ames house feature set"],
        "feature_engineering": [
            "Structural missing-value handling",
            "Fold-learned Neighborhood LotFrontage imputation",
            "Ordinal quality and finish encoding",
            "TotalSF, TotalFinishedSF, TotalBath, and porch area",
            "House/remodel age and presence indicators",
            "Quality-area and quality-condition interactions",
            "Cyclical month encoding",
        ],
        "preprocessing": [
            "Median numerical imputation",
            "Robust scaling",
            "Most-frequent categorical imputation",
            "One-hot encoding",
        ],
        "random_state": RANDOM_STATE,
    }