"""
05_feature_engineering_research.py
Researches potential engineered features in-memory (without modifying raw CSVs),
evaluates their correlations with SalePrice and log1p(SalePrice), and documents
data leakage prevention rules in outputs/reports/feature_analysis_report.md.
"""

from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


FEATURE_EXPLANATIONS = {
    "TotalSF": "Combines basement + 1st + 2nd floor area into total livable/usable square footage. Buyers price the whole home size, not isolated floors.",
    "TotalBathrooms": "Counts all bathrooms above and below grade, weighting half baths at 0.5. Captures overall convenience better than 4 separate sparse counts.",
    "HouseAge": "Years since construction at sale (`YrSold - YearBuilt`). Newer homes generally command higher prices; age is directly interpretable by linear models.",
    "RemodelAge": "Years since last remodel (`YrSold - YearRemodAdd`). Distinguishes an older home that was recently renovated from one that was never updated.",
    "TotalPorchSF": "Sums all four porch/deck area columns (`OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch`), reducing sparsity.",
    "HasGarage": "Binary indicator (1 if `GarageArea > 0` else 0). Separates the baseline premium of having a garage from garage size.",
    "HasBasement": "Binary indicator (1 if `TotalBsmtSF > 0` else 0). Lets linear models assign a step-change for having any basement.",
    "HasPool": "Binary indicator (1 if `PoolArea > 0` else 0). Pools are rare in Ames; a binary flag avoids overfitting to tiny pool-area variations.",
    "HasFireplace": "Binary indicator (1 if `Fireplaces > 0` else 0). Captures the presence of a fireplace cleanly.",
}


def main() -> None:
    train = pd.read_csv(RAW_DIR / "train.csv")
    test = pd.read_csv(RAW_DIR / "test.csv")

    # Compute engineered features strictly in-memory on a copy of train
    df = pd.DataFrame(index=train.index)
    df["TotalSF"] = train["TotalBsmtSF"] + train["1stFlrSF"] + train["2ndFlrSF"]
    df["TotalBathrooms"] = (
        train["FullBath"]
        + 0.5 * train["HalfBath"]
        + train["BsmtFullBath"]
        + 0.5 * train["BsmtHalfBath"]
    )
    df["HouseAge"] = train["YrSold"] - train["YearBuilt"]
    df["RemodelAge"] = train["YrSold"] - train["YearRemodAdd"]
    df["TotalPorchSF"] = (
        train["OpenPorchSF"]
        + train["EnclosedPorch"]
        + train["3SsnPorch"]
        + train["ScreenPorch"]
    )
    df["HasGarage"] = (train["GarageArea"] > 0).astype(int)
    df["HasBasement"] = (train["TotalBsmtSF"] > 0).astype(int)
    df["HasPool"] = (train["PoolArea"] > 0).astype(int)
    df["HasFireplace"] = (train["Fireplaces"] > 0).astype(int)

    y = train["SalePrice"]
    y_log = np.log1p(y)

    rows = []
    for col in df.columns:
        s = df[col]
        r_raw = float(s.corr(y))
        r_log = float(s.corr(y_log))
        rows.append(
            {
                "feature": col,
                "corr_saleprice": round(r_raw, 4),
                "corr_log_saleprice": round(r_log, 4),
                "min": round(float(s.min()), 2),
                "median": round(float(s.median()), 2),
                "mean": round(float(s.mean()), 2),
                "max": round(float(s.max()), 2),
            }
        )

    # Check edge cases
    neg_remodel_train = int((df["RemodelAge"] < 0).sum())
    neg_house_age_train = int((df["HouseAge"] < 0).sum())
    test_missing_for_eng = {
        c: int(test[c].isna().sum())
        for c in ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath", "GarageArea"]
        if test[c].isna().sum() > 0
    }

    lines = [
        "# Feature Engineering & Data Leakage Prevention Report",
        "",
        "> **Note:** All engineered features below were computed **in-memory** for research only. The original Kaggle CSV files in `data/raw/` remain completely unmodified.",
        "",
        "## 1. Engineered Feature Evaluation (`train.csv`, n = 1,460)",
        "| Engineered Feature | Corr w/ `SalePrice` | Corr w/ `log1p(SalePrice)` | Min | Median | Mean | Max |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['feature']}` | {r['corr_saleprice']:.4f} | {r['corr_log_saleprice']:.4f} | {r['min']} | {r['median']} | {r['mean']} | {r['max']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Why Each Engineered Feature Helps",
        ]
    )
    for feat, why in FEATURE_EXPLANATIONS.items():
        lines.append(f"- **`{feat}`**: {why}")

    lines.extend(
        [
            "",
            "## 3. Edge Cases Discovered During Research",
            f"- **`RemodelAge < 0`**: Found **{neg_remodel_train}** record(s) in `train.csv` where `YearRemodAdd > YrSold` (likely data entry or post-sale assessment update). Consider clipping `RemodelAge` at 0 if desired.",
            f"- **`HouseAge < 0`**: Found **{neg_house_age_train}** record(s) in `train.csv`.",
            f"- **Missing values in `test.csv` for engineered components**: `{test_missing_for_eng}`. When building the preprocessing pipeline, missing values in `TotalBsmtSF`, `BsmtFullBath`, `BsmtHalfBath`, and `GarageArea` must be imputed **before** computing `TotalSF`, `TotalBathrooms`, `HasGarage`, and `HasBasement`.",
            "",
            "## 4. Data Leakage Prevention Checklist (Mandatory for Model Training)",
            "1. **Never use `SalePrice` as an input feature** (and never include `Id` as a predictive feature).",
            "2. **Never look for target info in `test.csv`** — `test.csv` intentionally has no `SalePrice` column.",
            "3. **Keep `train.csv` and `test.csv` strictly separate** — do not concatenate them to fit imputers, scalers, encoders, or feature selectors.",
            "4. **Fit preprocessing ONLY inside Cross-Validation folds** using `sklearn.pipeline.Pipeline` and `ColumnTransformer` (e.g., median imputation, `StandardScaler`, `OneHotEncoder` must be `.fit()` on `X_train_fold` and `.transform()` on `X_val_fold` and `X_test`).",
            "5. **Apply `log1p` to `SalePrice` carefully** — use `TransformedTargetRegressor` or transform `y_train` inside CV and invert with `np.expm1` for evaluation/submission.",
            "6. **Validate outlier removal with CV** — never drop rows without verifying that CV score improves and without understanding why they are anomalous.",
        ]
    )

    (REPORTS_DIR / "feature_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("Feature engineering research complete. Saved feature_analysis_report.md.")
    for r in rows:
        print(f"  {r['feature']:16s} | corr(SalePrice)={r['corr_saleprice']:+.4f} | corr(log)={r['corr_log_saleprice']:+.4f}")


if __name__ == "__main__":
    main()

