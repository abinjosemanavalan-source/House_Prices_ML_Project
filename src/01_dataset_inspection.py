"""
01_dataset_inspection.py
Loads the raw Kaggle House Prices CSV files (read-only), validates dimensions,
inspects data types, duplicates, missing values, numerical/categorical columns,
and writes dataset_overview.md, numerical_features_report.csv, and
categorical_features_report.csv.
"""

from pathlib import Path
import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


IMPORTANT_COLUMN_EXPLANATIONS = {
    "Id": "Unique identifier for each house listing (not a predictive feature).",
    "MSSubClass": "Type of dwelling involved in the sale (coded as integer, e.g., 20 = 1-story 1946+, 60 = 2-story 1946+).",
    "MSZoning": "General zoning classification of the property (e.g., RL = Residential Low Density, RM = Residential Medium Density).",
    "LotFrontage": "Linear feet of street connected to property.",
    "LotArea": "Total lot size in square feet.",
    "Neighborhood": "Physical location within Ames city limits (strong proxy for school districts, amenities, and prestige).",
    "OverallQual": "Rates the overall material and finish quality of the house on a 1 (Very Poor) to 10 (Very Excellent) scale.",
    "OverallCond": "Rates the overall condition of the house on a 1 to 10 scale.",
    "YearBuilt": "Original construction year.",
    "YearRemodAdd": "Remodel date (same as YearBuilt if no remodeling or additions).",
    "ExterQual": "Evaluates the quality of the material on the exterior (Ex, Gd, TA, Fa, Po).",
    "Foundation": "Type of foundation (e.g., PConc = Poured Concrete, CBlock = Cinder Block, BrkTil = Brick & Tile).",
    "TotalBsmtSF": "Total square feet of basement area.",
    "1stFlrSF": "First floor square feet.",
    "2ndFlrSF": "Second floor square feet.",
    "GrLivArea": "Above grade (ground) living area square feet.",
    "FullBath": "Full bathrooms above grade.",
    "HalfBath": "Half bathrooms above grade.",
    "BedroomAbvGr": "Bedrooms above grade (does not include basement bedrooms).",
    "KitchenQual": "Kitchen quality (Ex = Excellent, Gd = Good, TA = Typical/Average, Fa = Fair).",
    "TotRmsAbvGrd": "Total rooms above grade (does not include bathrooms).",
    "Fireplaces": "Number of fireplaces.",
    "GarageType": "Garage location (e.g., Attchd = Attached, Detchd = Detached, BuiltIn).",
    "GarageCars": "Size of garage in car capacity.",
    "GarageArea": "Size of garage in square feet.",
    "YrSold": "Year the house was sold.",
    "SaleType": "Type of sale (e.g., WD = Warranty Deed, New = Home just constructed and sold).",
    "SaleCondition": "Condition of sale (e.g., Normal, Abnorml, Partial = Home was not completed when last assessed).",
    "SalePrice": "Target variable: the property's sale price in US dollars (only in train.csv).",
}


def df_to_markdown(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines)


def main() -> None:
    train_path = RAW_DIR / "train.csv"
    test_path = RAW_DIR / "test.csv"
    sub_path = RAW_DIR / "sample_submission.csv"

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    sub = pd.read_csv(sub_path)

    # Validation checks
    assert train.shape == (1460, 81), f"Unexpected train shape: {train.shape}"
    assert test.shape == (1459, 80), f"Unexpected test shape: {test.shape}"
    assert sub.shape == (1459, 2), f"Unexpected sample_submission shape: {sub.shape}"
    assert "SalePrice" in train.columns, "SalePrice missing from train.csv"
    assert "SalePrice" not in test.columns, "SalePrice unexpectedly present in test.csv"

    # Separate numerical and categorical columns in train
    num_cols = train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = train.select_dtypes(exclude=[np.number]).columns.tolist()

    # Duplicates
    train_dups = int(train.duplicated().sum())
    test_dups = int(test.duplicated().sum())
    train_id_dups = int(train["Id"].duplicated().sum())
    test_id_dups = int(test["Id"].duplicated().sum())

    # Numerical features report (from train.csv)
    num_records = []
    for col in num_cols:
        s = train[col]
        num_records.append(
            {
                "feature": col,
                "dtype": str(s.dtype),
                "non_null_count": int(s.notna().sum()),
                "missing_count": int(s.isna().sum()),
                "missing_pct": round(float(s.isna().mean() * 100), 2),
                "unique_count": int(s.nunique(dropna=True)),
                "mean": round(float(s.mean()), 4),
                "std": round(float(s.std()), 4),
                "min": round(float(s.min()), 4),
                "q25": round(float(s.quantile(0.25)), 4),
                "median": round(float(s.median()), 4),
                "q75": round(float(s.quantile(0.75)), 4),
                "max": round(float(s.max()), 4),
                "skewness": round(float(s.skew()), 4),
            }
        )
    num_report_df = pd.DataFrame(num_records)
    num_report_df.to_csv(REPORTS_DIR / "numerical_features_report.csv", index=False)

    # Categorical features report (from train.csv)
    cat_records = []
    for col in cat_cols:
        s = train[col]
        mode_vals = s.mode(dropna=True)
        top_val = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else "N/A"
        top_freq = int((s == top_val).sum()) if top_val != "N/A" else 0
        unique_vals = [str(v) for v in s.dropna().unique().tolist()]
        cat_records.append(
            {
                "feature": col,
                "dtype": str(s.dtype),
                "non_null_count": int(s.notna().sum()),
                "missing_count": int(s.isna().sum()),
                "missing_pct": round(float(s.isna().mean() * 100), 2),
                "unique_count": int(s.nunique(dropna=True)),
                "top_category": top_val,
                "top_frequency": top_freq,
                "unique_values": ", ".join(unique_vals),
            }
        )
    cat_report_df = pd.DataFrame(cat_records)
    cat_report_df.to_csv(REPORTS_DIR / "categorical_features_report.csv", index=False)

    # Build dataset_overview.md
    train_missing_cols = int((train.isna().sum() > 0).sum())
    test_missing_cols = int((test.isna().sum() > 0).sum())

    preview_cols = ["Id", "MSSubClass", "MSZoning", "LotArea", "Neighborhood", "OverallQual", "YearBuilt", "GrLivArea", "SalePrice"]
    first_10_preview = df_to_markdown(train[preview_cols].head(10))
    last_10_preview = df_to_markdown(train[preview_cols].tail(10))

    dtype_counts = train.dtypes.astype(str).value_counts()

    lines = [
        "# Dataset Overview Report",
        "",
        "## 1. File Dimensions & Validation",
        f"- **train.csv**: `{train.shape[0]}` rows x `{train.shape[1]}` columns (includes target `SalePrice`)",
        f"- **test.csv**: `{test.shape[0]}` rows x `{test.shape[1]}` columns (excludes `SalePrice`)",
        f"- **sample_submission.csv**: `{sub.shape[0]}` rows x `{sub.shape[1]}` columns (`Id`, `SalePrice`)",
        f"- **Target Verification**: `SalePrice` exists in `train.csv` (`{'SalePrice' in train.columns}`) and NOT in `test.csv` (`{'SalePrice' not in test.columns}`).",
        "",
        "## 2. Duplicate Check",
        f"- Full duplicate rows in `train.csv`: **{train_dups}**",
        f"- Full duplicate rows in `test.csv`: **{test_dups}**",
        f"- Duplicate `Id` values in `train.csv`: **{train_id_dups}**",
        f"- Duplicate `Id` values in `test.csv`: **{test_id_dups}**",
        "",
        "## 3. Column Types Summary (`train.csv`)",
        f"- **Numerical columns**: `{len(num_cols)}` (including `Id` and `SalePrice`; `{len(num_cols) - 2}` numerical input features)",
        f"- **Categorical / text columns**: `{len(cat_cols)}`",
        f"- **Columns with missing values**: `{train_missing_cols}` in `train.csv`, `{test_missing_cols}` in `test.csv`",
        "",
        "### Data Type Breakdown (`train.csv`)",
    ]
    for dt, cnt in dtype_counts.items():
        lines.append(f"- `{dt}`: {cnt} columns")

    lines.extend(
        [
            "",
            "## 4. First 10 Records (`train.csv` — Selected Key Columns)",
            first_10_preview,
            "",
            "## 5. Last 10 Records (`train.csv` — Selected Key Columns)",
            last_10_preview,
            "",
            "## 6. Beginner-Friendly Guide to Important Columns",
            "| Column | Meaning |",
            "|---|---|",
        ]
    )
    for col, desc in IMPORTANT_COLUMN_EXPLANATIONS.items():
        lines.append(f"| `{col}` | {desc} |")

    lines.extend(
        [
            "",
            "## 7. Note on Ordinal/Discrete Numeric Codes",
            "- `MSSubClass` is stored as an integer (`20`, `60`, `120`, etc.), but those numbers are **category codes** for dwelling types, not continuous measurements. Treating it as categorical (or one-hot encoding it) is usually better than treating `60` as '3 times 20'.",
            "- `OverallQual` and `OverallCond` are ordinal integers (1–10) where order matters.",
            "- `MoSold` (month sold, 1–12) is cyclical.",
        ]
    )

    (REPORTS_DIR / "dataset_overview.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Validation passed: train={train.shape}, test={test.shape}, sub={sub.shape}")
    print(f"Numerical cols: {len(num_cols)}, Categorical cols: {len(cat_cols)}")
    print(f"Train missing cols: {train_missing_cols}, Test missing cols: {test_missing_cols}")
    print("Saved dataset_overview.md, numerical_features_report.csv, categorical_features_report.csv")


if __name__ == "__main__":
    main()
