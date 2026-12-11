"""
04_eda_and_visualizations.py
Performs Exploratory Data Analysis (EDA) on numerical and categorical features,
creates all 10 required visualizations under outputs/graphs/, and writes
correlation_report.csv and eda_summary.md under outputs/reports/.
"""

from pathlib import Path
import numpy as np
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

NUMERICAL_FOCUS = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "GarageArea",
    "TotalBsmtSF",
    "1stFlrSF",
    "FullBath",
    "YearBuilt",
    "YearRemodAdd",
    "LotArea",
    "TotRmsAbvGrd",
]

CATEGORICAL_FOCUS = [
    "Neighborhood",
    "HouseStyle",
    "BldgType",
    "KitchenQual",
    "ExterQual",
    "GarageType",
    "Foundation",
    "CentralAir",
    "SaleCondition",
]


def main() -> None:
    train = pd.read_csv(RAW_DIR / "train.csv")
    y_log = np.log1p(train["SalePrice"])

    # Correlation report for all numeric features (excluding Id)
    num_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c not in ("Id", "SalePrice")]
    corr_rows = []
    for col in num_cols:
        valid = train[[col, "SalePrice"]].dropna()
        r_raw = float(valid[col].corr(valid["SalePrice"]))
        r_log = float(valid[col].corr(np.log1p(valid["SalePrice"])))
        corr_rows.append(
            {
                "feature": col,
                "pearson_corr_saleprice": round(r_raw, 4),
                "abs_corr_saleprice": round(abs(r_raw), 4),
                "pearson_corr_log_saleprice": round(r_log, 4),
            }
        )
    corr_df = pd.DataFrame(corr_rows).sort_values(by="abs_corr_saleprice", ascending=False)
    corr_df.to_csv(REPORTS_DIR / "correlation_report.csv", index=False)

    # 1. SalePrice vs OverallQual
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=train, x="OverallQual", y="SalePrice", ax=ax, palette="Blues")
    ax.set_title("SalePrice vs OverallQual (1 = Very Poor, 10 = Very Excellent)", fontsize=13, fontweight="bold")
    ax.set_xlabel("OverallQual")
    ax.set_ylabel("SalePrice ($)")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "07_saleprice_vs_overallqual.png", dpi=150)
    plt.close(fig)

    # 2. SalePrice vs GrLivArea
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=train, x="GrLivArea", y="SalePrice", alpha=0.6, color="#2b6cb0", ax=ax)
    sns.regplot(data=train, x="GrLivArea", y="SalePrice", scatter=False, color="#e53e3e", ax=ax)
    ax.set_title("SalePrice vs GrLivArea (Above-Grade Living Area sq ft)", fontsize=13, fontweight="bold")
    ax.set_xlabel("GrLivArea (sq ft)")
    ax.set_ylabel("SalePrice ($)")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "08_saleprice_vs_grlivarea.png", dpi=150)
    plt.close(fig)

    # 3. SalePrice vs GarageCars
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=train, x="GarageCars", y="SalePrice", ax=ax, palette="Greens")
    ax.set_title("SalePrice vs GarageCars (Garage Capacity in Cars)", fontsize=13, fontweight="bold")
    ax.set_xlabel("GarageCars")
    ax.set_ylabel("SalePrice ($)")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "09_saleprice_vs_garagecars.png", dpi=150)
    plt.close(fig)

    # 4. SalePrice vs TotalBsmtSF
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=train, x="TotalBsmtSF", y="SalePrice", alpha=0.6, color="#319795", ax=ax)
    ax.set_title("SalePrice vs TotalBsmtSF (Total Basement Area sq ft)", fontsize=13, fontweight="bold")
    ax.set_xlabel("TotalBsmtSF (sq ft)")
    ax.set_ylabel("SalePrice ($)")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "10_saleprice_vs_totalbsmtsf.png", dpi=150)
    plt.close(fig)

    # 5. SalePrice by Neighborhood (sorted by median price)
    nb_order = train.groupby("Neighborhood")["SalePrice"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.boxplot(data=train, y="Neighborhood", x="SalePrice", order=nb_order, ax=ax, palette="viridis")
    ax.set_title("SalePrice by Neighborhood (Sorted by Median Price)", fontsize=13, fontweight="bold")
    ax.set_xlabel("SalePrice ($)")
    ax.set_ylabel("Neighborhood")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "11_saleprice_by_neighborhood.png", dpi=150)
    plt.close(fig)

    # 6. SalePrice by HouseStyle
    hs_order = train.groupby("HouseStyle")["SalePrice"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=train, x="HouseStyle", y="SalePrice", order=hs_order, ax=ax, palette="Set2")
    ax.set_title("SalePrice by HouseStyle", fontsize=13, fontweight="bold")
    ax.set_xlabel("HouseStyle")
    ax.set_ylabel("SalePrice ($)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "12_saleprice_by_housestyle.png", dpi=150)
    plt.close(fig)

    # 7. SalePrice by KitchenQual
    kq_order = ["Fa", "TA", "Gd", "Ex"]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=train, x="KitchenQual", y="SalePrice", order=kq_order, ax=ax, palette="Oranges")
    ax.set_title("SalePrice by KitchenQual (Fa=Fair, TA=Typical, Gd=Good, Ex=Excellent)", fontsize=12, fontweight="bold")
    ax.set_xlabel("KitchenQual")
    ax.set_ylabel("SalePrice ($)")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "13_saleprice_by_kitchenqual.png", dpi=150)
    plt.close(fig)

    # 8. Correlation Heatmap (SalePrice + 11 numerical focus features)
    heat_cols = ["SalePrice"] + NUMERICAL_FOCUS
    corr_mat = train[heat_cols].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Correlation Heatmap: SalePrice & Key Numerical Features", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "14_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 9. Pairplot for selected important numerical features
    pair_cols = ["SalePrice", "OverallQual", "GrLivArea", "TotalBsmtSF", "GarageCars", "YearBuilt"]
    pair_grid = sns.pairplot(train[pair_cols], diag_kind="kde", plot_kws={"alpha": 0.45, "s": 18})
    pair_grid.fig.suptitle("Pairplot of Selected Important Numerical Features", y=1.02, fontsize=14, fontweight="bold")
    pair_grid.savefig(GRAPHS_DIR / "15_selected_features_pairplot.png", dpi=120, bbox_inches="tight")
    plt.close(pair_grid.fig)

    # 10. SalePrice Outlier Analysis
    outliers_grliv = train[(train["GrLivArea"] > 4000) & (train["SalePrice"] < 300000)]
    q1, q3 = train["SalePrice"].quantile(0.25), train["SalePrice"].quantile(0.75)
    iqr = q3 - q1
    upper_iqr_fence = q3 + 1.5 * iqr
    n_iqr_outliers = int((train["SalePrice"] > upper_iqr_fence).sum())

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.scatterplot(data=train, x="GrLivArea", y="SalePrice", alpha=0.55, color="#4299e1", ax=axes[0], label="Normal points")
    if len(outliers_grliv) > 0:
        sns.scatterplot(
            data=outliers_grliv,
            x="GrLivArea",
            y="SalePrice",
            color="#e53e3e",
            s=90,
            ax=axes[0],
            label="Large area, low price outliers",
        )
        for _, row in outliers_grliv.iterrows():
            axes[0].annotate(
                f"Id={int(row['Id'])}",
                (row["GrLivArea"], row["SalePrice"]),
                textcoords="offset points",
                xytext=(-25, 10),
                fontsize=8.5,
                color="#9b2c2c",
            )
    axes[0].set_title("GrLivArea vs SalePrice (Highlighting Influential Outliers)", fontsize=11, fontweight="bold")

    sns.scatterplot(data=train, x="TotalBsmtSF", y="SalePrice", alpha=0.55, color="#38a169", ax=axes[1])
    axes[1].axvline(4000, color="#e53e3e", linestyle="--", alpha=0.7, label="TotalBsmtSF > 4,000")
    axes[1].set_title("TotalBsmtSF vs SalePrice (Extreme Basement Size Check)", fontsize=11, fontweight="bold")
    axes[1].legend()

    fig.suptitle("SalePrice Outlier Analysis", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "16_saleprice_outlier_analysis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Compute summary stats for eda_summary.md
    top_corr = corr_df.head(11)
    nb_stats = train.groupby("Neighborhood")["SalePrice"].agg(["count", "median", "mean"]).sort_values("median", ascending=False)
    cheapest_nb = nb_stats.tail(3)
    richest_nb = nb_stats.head(3)

    cat_summary_lines = []
    for col in CATEGORICAL_FOCUS:
        grp = train.groupby(col)["SalePrice"].median().sort_values(ascending=False)
        top_cat, top_med = grp.index[0], grp.iloc[0]
        bot_cat, bot_med = grp.index[-1], grp.iloc[-1]
        cat_summary_lines.append(
            f"- **`{col}`** ({train[col].nunique(dropna=True)} categories): Highest median `${top_med:,.0f}` (`{top_cat}`), lowest median `${bot_med:,.0f}` (`{bot_cat}`)."
        )

    outlier_lines = []
    for _, row in outliers_grliv.iterrows():
        outlier_lines.append(
            f"  - `Id={int(row['Id'])}`: `GrLivArea={int(row['GrLivArea'])}`, `SalePrice=${int(row['SalePrice']):,}`, `SaleCondition={row['SaleCondition']}`, `OverallQual={int(row['OverallQual'])}`"
        )

    summary_lines = [
        "# Exploratory Data Analysis (EDA) Summary",
        "",
        "> **Important Principle:** Correlation and visual patterns show *association*, **not causation**. A feature like `GarageCars` correlates strongly with `SalePrice` partly because larger garages are usually built on larger, newer, higher-quality homes.",
        "",
        "## 1. Top Numerical Correlations with `SalePrice`",
        "| Feature | Correlation with `SalePrice` | Correlation with `log1p(SalePrice)` |",
        "|---|---|---|",
    ]
    for _, r in top_corr.iterrows():
        summary_lines.append(
            f"| `{r['feature']}` | {r['pearson_corr_saleprice']:.4f} | {r['pearson_corr_log_saleprice']:.4f} |"
        )

    summary_lines.extend(
        [
            "",
            "## 2. Categorical Feature Patterns",
            *cat_summary_lines,
            "",
            f"- **Top 3 Priciest Neighborhoods (by median)**: "
            + ", ".join([f"`{idx}` (${row['median']:,.0f})" for idx, row in richest_nb.iterrows()]),
            f"- **Bottom 3 Neighborhoods (by median)**: "
            + ", ".join([f"`{idx}` (${row['median']:,.0f})" for idx, row in cheapest_nb.iterrows()]),
            "",
            "## 3. What Each Visualization Reveals",
            "1. **SalePrice vs OverallQual (`07_saleprice_vs_overallqual.png`)**: Median price rises steeply and non-linearly from quality 1–4 up to 9–10, making `OverallQual` the single strongest predictor (`r = 0.79`).",
            "2. **SalePrice vs GrLivArea (`08_saleprice_vs_grlivarea.png`)**: Strong positive linear trend (`r = 0.71`), with variance widening at larger living areas and two prominent outliers above 4,000 sq ft.",
            "3. **SalePrice vs GarageCars (`09_saleprice_vs_garagecars.png`)**: Clear step-up in median price from 0 to 1, 2, and 3 cars. Note that 4-car garages are rare and do not exceed 3-car medians.",
            "4. **SalePrice vs TotalBsmtSF (`10_saleprice_vs_totalbsmtsf.png`)**: Positive relationship (`r = 0.61`), with a cluster at `TotalBsmtSF = 0` representing houses with no basement.",
            "5. **SalePrice by Neighborhood (`11_saleprice_by_neighborhood.png`)**: Huge location spread across Ames neighborhoods (medians range from under \\$100k to over \\$300k).",
            "6. **SalePrice by HouseStyle (`12_saleprice_by_housestyle.png`)**: `2Story` and `2.5Fin` tend to command higher prices than `1.5Unf` or `SFoyer`.",
            "7. **SalePrice by KitchenQual (`13_saleprice_by_kitchenqual.png`)**: Clear ordinal progression from `Fa` < `TA` < `Gd` < `Ex`.",
            "8. **Correlation Heatmap (`14_correlation_heatmap.png`)**: Highlights both strong target predictors and **multicollinearity** among inputs (e.g., `GarageCars` & `GarageArea`, `TotalBsmtSF` & `1stFlrSF`, `GrLivArea` & `TotRmsAbvGrd`).",
            "9. **Selected Features Pairplot (`15_selected_features_pairplot.png`)**: Confirms non-linear curves (especially `OverallQual` and `YearBuilt`) and right-skewed area distributions.",
            "10. **SalePrice Outlier Analysis (`16_saleprice_outlier_analysis.png`)**: Identifies **" + str(n_iqr_outliers) + f"** statistical high-price houses above the IQR upper fence (`${upper_iqr_fence:,.0f}`)—many are legitimate luxury homes—plus **{len(outliers_grliv)}** extreme `GrLivArea > 4,000` & `SalePrice < $300,000` points:",
            *outlier_lines,
            "",
            "### Outlier Decision Note",
            "- Do **not** blindly drop high-price luxury homes, because `test.csv` can also contain expensive homes.",
            "- The 2 `GrLivArea > 4,000` low-price partial sales (`Id=524`, `Id=1299`) are well-known influential points in the Ames dataset; any decision to exclude or cap them must be validated using Cross-Validation (CV) rather than assumed.",
        ]
    )

    (REPORTS_DIR / "eda_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"EDA done: saved 10 graphs, correlation_report.csv ({len(corr_df)} features), and eda_summary.md")


if __name__ == "__main__":
    main()

