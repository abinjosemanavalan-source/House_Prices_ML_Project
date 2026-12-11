"""
House Prices – Advanced Regression Techniques
Independent solution: feature engineering + stacked ensemble.

Usage:
    python house_prices_solution.py

Inputs:
    data/raw/train.csv
    data/raw/test.csv
    data/raw/sample_submission.csv

Outputs:
    data/submission.csv
    reports/model_scores.csv
    reports/feature_importance.csv
"""

import os
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.preprocessing import RobustScaler, OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

# ---------- Optional model libraries ----------
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from catboost import CatBoostRegressor
    HAS_CAT = True
except ImportError:
    HAS_CAT = False

# ---------- Config ----------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 10
TARGET = "SalePrice"

np.random.seed(SEED)


# =============================================================
# 1. DATA LOADING
# =============================================================
def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    print(f"Train: {train.shape} | Test: {test.shape}")
    return train, test


# =============================================================
# 2. OUTLIER REMOVAL (standard House Prices cleanup)
# =============================================================
def remove_outliers(train: pd.DataFrame) -> pd.DataFrame:
    """Remove the two famous GrLivArea outliers."""
    mask = ~((train["GrLivArea"] > 4000) & (train[TARGET] < 300_000))
    removed = (~mask).sum()
    print(f"Removed {removed} outlier(s).")
    return train[mask].reset_index(drop=True)


# =============================================================
# 3. FEATURE ENGINEERING
# =============================================================
NONE_AS_CATEGORY = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
    "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish",
    "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature",
    "MasVnrType",
]

ORDINAL_MAPS = {
    # 5-level quality
    "ExterQual":   {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0},
    "ExterCond":   {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0},
    "BsmtQual":    {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0},
    "BsmtCond":    {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0},
    "HeatingQC":   {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0},
    "KitchenQual": {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0},
    "FireplaceQu": {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0},
    "GarageQual":  {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0},
    "GarageCond":  {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0},
    "PoolQC":      {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0},
    # Other
    "BsmtExposure": {"Gd": 4, "Av": 3, "Mn": 2, "No": 1, "None": 0},
    "BsmtFinType1": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0},
    "BsmtFinType2": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0},
    "GarageFinish": {"Fin": 3, "RFn": 2, "Unf": 1, "None": 0},
    "Functional":   {"Typ": 7, "Min1": 6, "Min2": 5, "Mod": 4,
                     "Maj1": 3, "Maj2": 2, "Sev": 1, "Sal": 0},
    "Fence":        {"GdPrv": 4, "MnPrv": 3, "GdWo": 2, "MnWw": 1, "None": 0},
    "CentralAir":   {"Y": 1, "N": 0},
    "PavedDrive":   {"Y": 2, "P": 1, "N": 0},
    "Street":       {"Pave": 1, "Grvl": 0},
    "Alley":        {"Pave": 2, "Grvl": 1, "None": 0},
    "LandSlope":    {"Gtl": 2, "Mod": 1, "Sev": 0},
    "LotShape":     {"Reg": 3, "IR1": 2, "IR2": 1, "IR3": 0},
    "Utilities":    {"AllPub": 3, "NoSewr": 2, "NoSeWa": 1, "ELO": 0},
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- 3.1 Fill NA-with-meaning for categoricals ---
    for col in NONE_AS_CATEGORY:
        if col in df.columns:
            df[col] = df[col].fillna("None")

    # --- 3.2 Fill numeric NAs sensibly ---
    if "LotFrontage" in df.columns and "Neighborhood" in df.columns:
        df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"] \
                              .transform(lambda s: s.fillna(s.median()))
    if "MasVnrArea" in df.columns:
        df["MasVnrArea"] = df["MasVnrArea"].fillna(0)
    if "GarageYrBlt" in df.columns and "YearBuilt" in df.columns:
        df["GarageYrBlt"] = df["GarageYrBlt"].fillna(df["YearBuilt"])

    # --- 3.3 Apply ordinal maps ---
    for col, mapping in ORDINAL_MAPS.items():
        if col in df.columns:
            df[col] = df[col].astype(str).map(mapping).fillna(0).astype(int)

    # --- 3.4 Combined-area features ---
    df["TotalSF"]         = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalFinSF"]      = df["GrLivArea"] + df["TotalBsmtSF"]
    df["TotalBath"]       = (df["FullBath"] + 0.5 * df["HalfBath"]
                             + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"])
    df["TotalPorchSF"]    = (df["OpenPorchSF"] + df["EnclosedPorch"]
                             + df["3SsnPorch"] + df["ScreenPorch"]
                             + df["WoodDeckSF"])
    df["TotalQualScore"]  = df["OverallQual"] + df["OverallCond"]
    df["QualxSF"]         = df["OverallQual"] * df["GrLivArea"]

    # --- 3.5 Time-based features ---
    df["Age"]             = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"]        = df["YrSold"] - df["YearRemodAdd"]
    df["IsRemodeled"]     = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
    df["IsNew"]           = (df["YrSold"] == df["YearBuilt"]).astype(int)
    df["GarageAge"]       = df["YrSold"] - df["GarageYrBlt"]

    # --- 3.6 Boolean presence features ---
    df["HasPool"]         = (df["PoolArea"] > 0).astype(int)
    df["Has2ndFloor"]     = (df["2ndFlrSF"] > 0).astype(int)
    df["HasGarage"]       = (df["GarageArea"] > 0).astype(int)
    df["HasBsmt"]         = (df["TotalBsmtSF"] > 0).astype(int)
    df["HasFireplace"]    = (df["Fireplaces"] > 0).astype(int)

    # --- 3.7 Basement finishing score ---
    df["BsmtFinScore"]    = (df["BsmtFinSF1"] * df["BsmtFinType1"]
                             + df["BsmtFinSF2"] * df["BsmtFinType2"])

    # --- 3.8 Ratios ---
    df["LotToLiving"]     = df["GrLivArea"] / (df["LotArea"] + 1)
    df["SF_per_Qual"]     = df["GrLivArea"] / (df["OverallQual"] + 1)
    df["PorchRatio"]      = df["TotalPorchSF"] / (df["TotalSF"] + 1)

    # --- 3.9 Simple interactions with top signals ---
    df["OverallQual_x_TotalSF"] = df["OverallQual"] * df["TotalSF"]
    df["GrLivArea_sq"]          = df["GrLivArea"] ** 2

    # --- 3.10 Fill any remaining numeric NAs with 0 ---
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(0)

    # --- 3.11 Fill remaining object NAs with "None" ---
    obj_cols = df.select_dtypes(include=["object"]).columns
    for c in obj_cols:
        df[c] = df[c].fillna("None")

    return df


# =============================================================
# 4. PREPROCESSING BUILDERS
# =============================================================
def build_tree_preprocessor(cat_cols, num_cols):
    """Ordinal-encode categoricals, passthrough numerics."""
    return ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1), cat_cols),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop",
    )


def build_linear_preprocessor(cat_cols, num_cols):
    """One-hot categoricals, scale numerics."""
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                  min_frequency=5), cat_cols),
            ("num", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", RobustScaler()),
            ]), num_cols),
        ],
        remainder="drop",
    )


# =============================================================
# 5. MODEL REGISTRY
# =============================================================
def get_models(cat_cols, num_cols):
    models = {}

    if HAS_LGB:
        models["lgbm"] = (
            "tree",
            lgb.LGBMRegressor(
                n_estimators=3000,
                learning_rate=0.03,
                num_leaves=24,
                max_depth=-1,
                min_child_samples=20,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=0.3,
                reg_lambda=0.5,
                random_state=SEED,
                n_jobs=-1,
                verbose=-1,
            ),
        )

    if HAS_XGB:
        models["xgb"] = (
            "tree",
            xgb.XGBRegressor(
                n_estimators=3000,
                learning_rate=0.03,
                max_depth=4,
                min_child_weight=3,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=0.3,
                reg_lambda=1.0,
                gamma=0.0,
                random_state=SEED,
                n_jobs=-1,
                tree_method="hist",
                early_stopping_rounds=100,
                eval_metric="rmse",
            ),
        )

    if HAS_CAT:
        models["cat"] = (
            "tree",
            CatBoostRegressor(
                iterations=3000,
                learning_rate=0.03,
                depth=5,
                l2_leaf_reg=3.0,
                random_seed=SEED,
                verbose=False,
                early_stopping_rounds=150,
                loss_function="RMSE",
            ),
        )

    models["ridge"] = (
        "linear",
        Ridge(alpha=15.0, random_state=SEED),
    )
    models["lasso"] = (
        "linear",
        Lasso(alpha=0.0005, max_iter=50000, random_state=SEED),
    )
    models["enet"] = (
        "linear",
        ElasticNet(alpha=0.0008, l1_ratio=0.5, max_iter=50000, random_state=SEED),
    )

    return models


# =============================================================
# 6. TRAIN WITH OOF PREDICTIONS
# =============================================================
def train_models(X_train, y_train, X_test, cat_cols, num_cols):
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    models = get_models(cat_cols, num_cols)

    oof = {}
    test_preds = {}
    scores = {}

    for name, (kind, est) in models.items():
        print(f"\n>>> Training {name}  [{kind}]")
        oof_pred = np.zeros(len(X_train))
        test_pred_folds = np.zeros(len(X_test))
        fold_scores = []

        for fold, (tr_idx, va_idx) in enumerate(kf.split(X_train)):
            X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
            y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]

            if kind == "tree":
                pre = build_tree_preprocessor(cat_cols, num_cols)
            else:
                pre = build_linear_preprocessor(cat_cols, num_cols)

            X_tr_p = pre.fit_transform(X_tr)
            X_va_p = pre.transform(X_va)
            X_te_p = pre.transform(X_test)

            # Clone to avoid state bleed
            import sklearn.base
            model = sklearn.base.clone(est)

            if name == "xgb":
                model.fit(X_tr_p, y_tr,
                          eval_set=[(X_va_p, y_va)], verbose=False)
                va_pred = model.predict(X_va_p)
                te_pred = model.predict(X_te_p)
            elif name == "cat":
                model.fit(X_tr_p, y_tr, eval_set=(X_va_p, y_va))
                va_pred = model.predict(X_va_p)
                te_pred = model.predict(X_te_p)
            else:
                model.fit(X_tr_p, y_tr)
                va_pred = model.predict(X_va_p)
                te_pred = model.predict(X_te_p)

            oof_pred[va_idx] = va_pred
            test_pred_folds += te_pred / N_FOLDS
            fold_scores.append(np.sqrt(mean_squared_error(y_va, va_pred)))

        oof[name] = oof_pred
        test_preds[name] = test_pred_folds
        scores[name] = float(np.mean(fold_scores))
        print(f"    CV RMSE (log): {scores[name]:.5f}")

    return oof, test_preds, scores


# =============================================================
# 7. STACKING (Ridge meta-learner on OOF preds)
# =============================================================
def stack_models(oof, test_preds, y_train):
    print("\n>>> Stacking with Ridge meta-learner")
    names = sorted(oof.keys())

    X_meta = np.column_stack([oof[n] for n in names])
    X_meta_test = np.column_stack([test_preds[n] for n in names])

    meta = Ridge(alpha=1.0, positive=True)
    meta.fit(X_meta, y_train)

    oof_stack = meta.predict(X_meta)
    stack_rmse = float(np.sqrt(mean_squared_error(y_train, oof_stack)))

    print(f"    Weights: {dict(zip(names, np.round(meta.coef_, 3)))}")
    print(f"    Stack CV RMSE (log): {stack_rmse:.5f}")

    return meta, names, stack_rmse


# =============================================================
# 8. FEATURE IMPORTANCE (from LGBM)
# =============================================================
def save_feature_importance(X_train, y_train, cat_cols, num_cols):
    if not HAS_LGB:
        return
    pre = build_tree_preprocessor(cat_cols, num_cols)
    Xt = pre.fit_transform(X_train)
    feat_names = list(cat_cols) + list(num_cols)
    m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05,
                          num_leaves=24, random_state=SEED,
                          n_jobs=-1, verbose=-1)
    m.fit(Xt, y_train)
    imp = pd.DataFrame({"feature": feat_names,
                        "importance": m.feature_importances_}) \
            .sort_values("importance", ascending=False)
    imp.to_csv(REPORT_DIR / "feature_importance.csv", index=False)
    print(f"\nSaved feature importance -> {REPORT_DIR/'feature_importance.csv'}")
    print("Top 15 features:")
    print(imp.head(15).to_string(index=False))


# =============================================================
# 9. MAIN
# =============================================================
def main():
    train, test = load_data()
    train = remove_outliers(train)

    y = np.log1p(train[TARGET].values)
    y_series = pd.Series(y)

    test_ids = test["Id"].values
    train_ids = train["Id"].values

    train_fe = engineer_features(train.drop(columns=[TARGET]))
    test_fe = engineer_features(test)

    # Align columns
    common_cols = [c for c in train_fe.columns if c in test_fe.columns and c != "Id"]
    X_train = train_fe[common_cols].copy()
    X_test = test_fe[common_cols].copy()

    cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    num_cols = [c for c in X_train.columns if c not in cat_cols]
    print(f"\nCategorical: {len(cat_cols)} | Numeric: {len(num_cols)}")

    # --- Train base models ---
    oof, test_preds, scores = train_models(X_train, y_series, X_test,
                                           cat_cols, num_cols)

    # --- Save individual scores ---
    scores_df = pd.DataFrame([
        {"model": k, "cv_rmse_log": v} for k, v in scores.items()
    ])
    scores_df.to_csv(REPORT_DIR / "model_scores.csv", index=False)
    print("\nBase-model CV scores:")
    print(scores_df.to_string(index=False))

    # --- Stack ---
    meta, names, stack_rmse = stack_models(oof, test_preds, y_series)

    # --- Final predictions on original scale ---
    X_meta_test = np.column_stack([test_preds[n] for n in names])
    final_log = meta.predict(X_meta_test)
    final_pred = np.expm1(final_log).clip(min=0)

    submission = pd.DataFrame({"Id": test_ids, TARGET: final_pred})
    sub_path = OUT_DIR / "submission.csv"
    submission.to_csv(sub_path, index=False)
    print(f"\n✅ Submission written to {sub_path}")
    print(submission.head())

    # Sanity checks
    print(f"\nPrediction stats: min={final_pred.min():,.0f} "
          f"max={final_pred.max():,.0f} mean={final_pred.mean():,.0f}")
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    assert list(submission.columns) == list(sample.columns), "Column mismatch!"
    assert len(submission) == len(sample), "Row count mismatch!"
    assert submission["Id"].equals(sample["Id"]), "Id order mismatch!"
    print("✅ Schema validation passed against sample_submission.csv")


if __name__ == "__main__":
    main()