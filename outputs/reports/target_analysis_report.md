# Target Variable Analysis Report: `SalePrice`

## 1. Summary Statistics (`train.csv`, n = 1460)
| Metric | Value |
|---|---|
| Missing Values | 0 |
| Mean | $180,921.20 |
| Median (Q2 / 50th percentile) | $163,000.00 |
| Minimum | $34,900.00 |
| Maximum | $755,000.00 |
| Standard Deviation | $79,442.50 |
| 25th Percentile (Q1) | $129,975.00 |
| 75th Percentile (Q3) | $214,000.00 |
| Interquartile Range (IQR = Q3 - Q1) | $84,025.00 |
| 95th Percentile | $326,100.00 |
| 99th Percentile | $442,567.01 |
| Skewness (Original) | 1.8829 |
| Kurtosis (Original) | 6.5363 |
| Skewness after `log1p(SalePrice)` | 0.1213 |
| Kurtosis after `log1p(SalePrice)` | 0.8095 |

## 2. Distribution Findings
- **Right-Skewed (Positive Skew)**: Because the Mean ($180,921) is noticeably higher than the Median ($163,000) and skewness is **1.88** (well above 0), most houses sell in the \$130k–\$214k range, while a smaller tail of luxury homes extends up to \$755,000.
- **Log Transformation Effect**: Applying `np.log1p(SalePrice)` brings skewness down from **1.88** to **0.12**, making the distribution nearly symmetric (bell-shaped).

## 3. Why Regression Models Use RMSE and Log Transformation
1. **What is RMSE (Root Mean Squared Error)?**
   - Regression predicts a continuous number (house price) instead of a category (like Survived 0/1 in Titanic).
   - RMSE measures the average prediction error in the same units as the target: it squares each error (`actual - predicted`), averages them, and takes the square root. Squaring penalizes large errors heavily.
2. **Why Kaggle Evaluates This Competition on RMSE of Log Prices (RMSLE)**:
   - A \$30,000 error on a \$100,000 house (30% off) is much worse than a \$30,000 error on a \$600,000 house (5% off).
   - Taking `log(SalePrice)` turns **relative/percentage errors** into additive errors, so expensive and inexpensive houses are weighted fairly.
   - Linear models and many gradient-based regressors also perform better and have more constant error variance (homoscedasticity) when the target is roughly normally distributed.
   - Remember: if we train a model on `log1p(SalePrice)`, we must convert predictions back to dollars with `np.expm1(preds)` before submitting!

## 4. Generated Visualizations
- `outputs/graphs/01_saleprice_histogram.png`
- `outputs/graphs/02_saleprice_boxplot.png`
- `outputs/graphs/03_saleprice_kde.png`
- `outputs/graphs/04_saleprice_log_distribution.png`
