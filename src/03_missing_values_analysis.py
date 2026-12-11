"""
03_missing_values_analysis.py
Analyzes missing values in train.csv and test.csv, distinguishes true missing
values from structural 'Not Applicable' (NA = None) values, saves
outputs/reports/missing_values_report.csv, and generates bar chart and heatmap.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")

# Domain knowledge from data_description.txt
NA_MEANS_ABSENT = {
    "PoolQC": ("Structural NA (No Pool)", "Fill with 'None'"),
    "MiscFeature": ("Structural NA (No Misc Feature)", "Fill with 'None'"),
    "Alley": ("Structural NA (No Alley Access)", "Fill with 'None'"),
    "Fence": ("Structural NA (No Fence)", "Fill with 'None'"),
    "FireplaceQu": ("Structural NA (No Fireplace)", "Fill with 'None'"),
    "GarageType": ("Structural NA (No Garage)", "Fill with 'None'"),
    "GarageFinish": ("Structural NA (No Garage)", "Fill with 'None'"),
    "GarageQual": ("Structural NA (No Garage)", "Fill with 'None'"),
    "GarageCond": ("Structural NA (No Garage)", "Fill with 'None'"),
    "GarageYrBlt": ("Structural NA (No Garage)", "Fill with 0 or indicator + median inside CV"),
    "BsmtQual": ("Structural NA (No Basement)", "Fill with 'None'"),
    "BsmtCond": ("Structural NA (No Basement)", "Fill with 'None'"),
    "BsmtExposure": ("Structural NA (No Basement / No Exposure)", "Fill with 'None' (check 1-off discrepancy)"),
    "BsmtFinType1": ("Structural NA (No Basement)", "Fill with 'None'"),
    "BsmtFinType2": ("Structural NA (No Basement)", "Fill with 'None' (check 1-off discrepancy)"),
    "MasVnrType": ("Structural NA (No Masonry Veneer)", "Fill with 'None'"),
}


def classify_missing(col: str) -> tuple[str, str]:
    if col in NA_MEANS_ABSENT:
        return NA_MEANS_ABSENT[col]
    if col == "LotFrontage":
        return ("True Missing (Unavailable)", "Impute median by Neighborhood inside CV pipeline")
    if col == "Electrical":
        return ("True Missing (Unavailable)", "Impute mode ('SBrkr') inside CV pipeline")
    if col == "MasVnrArea":
        return ("Likely No Veneer / Missing", "Fill 0 when MasVnrType=='None', else median inside CV")
    return ("True Missing (Test/Rare)", "Impute median (numeric) or mode (categorical) inside CV pipeline")


def main() -> None:
    train = pd.read_csv(RAW_DIR / "train.csv")
    test = pd.read_csv(RAW_DIR / "test.csv")

    all_features = [c for c in train.columns if c != "SalePrice"]
    records = []
    for col in all_features:
        tr_miss = int(train[col].isna().sum())
        te_miss = int(test[col].isna().sum())
        if tr_miss > 0 or te_miss > 0:
            meaning, strategy = classify_missing(col)
            records.append(
                {
                    "feature": col,
                    "dtype": str(train[col].dtype),
                    "train_missing_count": tr_miss,
                    "train_missing_pct": round(tr_miss / len(train) * 100, 2),
                    "test_missing_count": te_miss,
                    "test_missing_pct": round(te_miss / len(test) * 100, 2),
                    "missing_type": meaning,
                    "recommended_strategy": strategy,
                }
            )

    miss_df = pd.DataFrame(records).sort_values(
        by=["train_missing_count", "test_missing_count"], ascending=False
    )
    miss_df.to_csv(REPORTS_DIR / "missing_values_report.csv", index=False)

    # 1. Bar chart of missing values in train.csv (all 19 features with missing values)
    train_miss = miss_df[miss_df["train_missing_count"] > 0].sort_values(
        "train_missing_pct", ascending=True
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = [
        "#2b6cb0" if "Structural NA" in t else "#dd6b20"
        for t in train_miss["missing_type"]
    ]
    bars = ax.barh(train_miss["feature"], train_miss["train_missing_pct"], color=colors)
    ax.set_title("Missing Values in train.csv (Blue = Feature Not Present, Orange = Info Unavailable)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Missing Percentage (%)")
    for bar, cnt in zip(bars, train_miss["train_missing_count"]):
        ax.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt} ({bar.get_width():.1f}%)",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, 112)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "05_missing_values_barchart.png", dpi=150)
    plt.close(fig)

    # 2. Missing value heatmap for features with missing values in train.csv
    cols_with_miss = train_miss["feature"].tolist()[::-1]
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        train[cols_with_miss].isna().T,
        cbar=False,
        cmap="YlOrRd",
        yticklabels=cols_with_miss,
        xticklabels=False,
        ax=ax,
    )
    ax.set_title("Missing Values Heatmap Across 1,460 Training Houses", fontsize=13, fontweight="bold")
    ax.set_xlabel("House Index (0 to 1,459)")
    ax.set_ylabel("Features with Missing Values")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "06_missing_values_heatmap.png", dpi=150)
    plt.close(fig)

    print(f"Features with missing values: train={(miss_df['train_missing_count'] > 0).sum()}, test={(miss_df['test_missing_count'] > 0).sum()}, combined={len(miss_df)}")
    print("Saved missing_values_report.csv, 05_missing_values_barchart.png, 06_missing_values_heatmap.png")


if __name__ == "__main__":
    main()

