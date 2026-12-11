"""
02_target_analysis.py
Analyzes the target variable SalePrice in detail, generates 4 distribution graphs,
and writes outputs/reports/target_analysis_report.md.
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


def main() -> None:
    train = pd.read_csv(RAW_DIR / "train.csv")
    y = train["SalePrice"]
    y_log = np.log1p(y)

    stats = {
        "count": int(y.count()),
        "missing": int(y.isna().sum()),
        "mean": float(y.mean()),
        "median": float(y.median()),
        "min": float(y.min()),
        "max": float(y.max()),
        "std": float(y.std()),
        "q25": float(y.quantile(0.25)),
        "q50": float(y.quantile(0.50)),
        "q75": float(y.quantile(0.75)),
        "iqr": float(y.quantile(0.75) - y.quantile(0.25)),
        "p95": float(y.quantile(0.95)),
        "p99": float(y.quantile(0.99)),
        "skewness": float(y.skew()),
        "kurtosis": float(y.kurtosis()),
        "log_mean": float(y_log.mean()),
        "log_std": float(y_log.std()),
        "log_skewness": float(y_log.skew()),
        "log_kurtosis": float(y_log.kurtosis()),
    }

    # 1. SalePrice Histogram
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(y, bins=40, color="#2b6cb0", edgecolor="white", alpha=0.85)
    ax.axvline(stats["mean"], color="#e53e3e", linestyle="--", linewidth=2, label=f"Mean: ${stats['mean']:,.0f}")
    ax.axvline(stats["median"], color="#38a169", linestyle="-", linewidth=2, label=f"Median: ${stats['median']:,.0f}")
    ax.set_title("Distribution of SalePrice (Histogram)", fontsize=14, fontweight="bold")
    ax.set_xlabel("SalePrice ($)")
    ax.set_ylabel("Number of Houses")
    ax.legend()
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "01_saleprice_histogram.png", dpi=150)
    plt.close(fig)

    # 2. SalePrice Boxplot
    fig, ax = plt.subplots(figsize=(9, 3.8))
    sns.boxplot(x=y, ax=ax, color="#4299e1")
    ax.set_title("SalePrice Boxplot (Showing Quartiles & High-Value Outliers)", fontsize=13, fontweight="bold")
    ax.set_xlabel("SalePrice ($)")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "02_saleprice_boxplot.png", dpi=150)
    plt.close(fig)

    # 3. SalePrice Distribution with KDE
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(y, bins=40, kde=True, ax=ax, color="#3182ce", edgecolor="white")
    ax.axvline(stats["mean"], color="#e53e3e", linestyle="--", linewidth=1.8, label=f"Mean: ${stats['mean']:,.0f}")
    ax.axvline(stats["median"], color="#38a169", linestyle="-", linewidth=1.8, label=f"Median: ${stats['median']:,.0f}")
    ax.set_title(f"SalePrice Distribution with KDE (Skewness = {stats['skewness']:.2f})", fontsize=13, fontweight="bold")
    ax.set_xlabel("SalePrice ($)")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "03_saleprice_kde.png", dpi=150)
    plt.close(fig)

    # 4. Log-Transformed SalePrice Distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.histplot(y, bins=40, kde=True, ax=axes[0], color="#e53e3e", edgecolor="white")
    axes[0].set_title(f"Original SalePrice (Skew = {stats['skewness']:.2f})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("SalePrice ($)")

    sns.histplot(y_log, bins=40, kde=True, ax=axes[1], color="#2f855a", edgecolor="white")
    axes[1].set_title(f"Log-Transformed log1p(SalePrice) (Skew = {stats['log_skewness']:.2f})", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("log1p(SalePrice)")

    fig.suptitle("Effect of Logarithmic Transformation on SalePrice", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "04_saleprice_log_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Write target_analysis_report.md
    report = f"""# Target Variable Analysis Report: `SalePrice`

## 1. Summary Statistics (`train.csv`, n = {stats['count']})
| Metric | Value |
|---|---|
| Missing Values | {stats['missing']} |
| Mean | ${stats['mean']:,.2f} |
| Median (Q2 / 50th percentile) | ${stats['median']:,.2f} |
| Minimum | ${stats['min']:,.2f} |
| Maximum | ${stats['max']:,.2f} |
| Standard Deviation | ${stats['std']:,.2f} |
| 25th Percentile (Q1) | ${stats['q25']:,.2f} |
| 75th Percentile (Q3) | ${stats['q75']:,.2f} |
| Interquartile Range (IQR = Q3 - Q1) | ${stats['iqr']:,.2f} |
| 95th Percentile | ${stats['p95']:,.2f} |
| 99th Percentile | ${stats['p99']:,.2f} |
| Skewness (Original) | {stats['skewness']:.4f} |
| Kurtosis (Original) | {stats['kurtosis']:.4f} |
| Skewness after `log1p(SalePrice)` | {stats['log_skewness']:.4f} |
| Kurtosis after `log1p(SalePrice)` | {stats['log_kurtosis']:.4f} |

## 2. Distribution Findings
- **Right-Skewed (Positive Skew)**: Because the Mean (${stats['mean']:,.0f}) is noticeably higher than the Median (${stats['median']:,.0f}) and skewness is **{stats['skewness']:.2f}** (well above 0), most houses sell in the \\$130k–\\$214k range, while a smaller tail of luxury homes extends up to \\${stats['max']:,.0f}.
- **Log Transformation Effect**: Applying `np.log1p(SalePrice)` brings skewness down from **{stats['skewness']:.2f}** to **{stats['log_skewness']:.2f}**, making the distribution nearly symmetric (bell-shaped).

## 3. Why Regression Models Use RMSE and Log Transformation
1. **What is RMSE (Root Mean Squared Error)?**
   - Regression predicts a continuous number (house price) instead of a category (like Survived 0/1 in Titanic).
   - RMSE measures the average prediction error in the same units as the target: it squares each error (`actual - predicted`), averages them, and takes the square root. Squaring penalizes large errors heavily.
2. **Why Kaggle Evaluates This Competition on RMSE of Log Prices (RMSLE)**:
   - A \\$30,000 error on a \\$100,000 house (30% off) is much worse than a \\$30,000 error on a \\$600,000 house (5% off).
   - Taking `log(SalePrice)` turns **relative/percentage errors** into additive errors, so expensive and inexpensive houses are weighted fairly.
   - Linear models and many gradient-based regressors also perform better and have more constant error variance (homoscedasticity) when the target is roughly normally distributed.
   - Remember: if we train a model on `log1p(SalePrice)`, we must convert predictions back to dollars with `np.expm1(preds)` before submitting!

## 4. Generated Visualizations
- `outputs/graphs/01_saleprice_histogram.png`
- `outputs/graphs/02_saleprice_boxplot.png`
- `outputs/graphs/03_saleprice_kde.png`
- `outputs/graphs/04_saleprice_log_distribution.png`
"""
    (REPORTS_DIR / "target_analysis_report.md").write_text(report, encoding="utf-8")
    print(
        f"Target analysis done: mean=${stats['mean']:,.0f}, median=${stats['median']:,.0f}, "
        f"skew={stats['skewness']:.4f}, log_skew={stats['log_skewness']:.4f}"
    )


if __name__ == "__main__":
    main()

