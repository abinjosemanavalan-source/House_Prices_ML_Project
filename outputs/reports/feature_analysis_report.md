# Feature Engineering & Data Leakage Prevention Report

> **Note:** All engineered features below were computed **in-memory** for research only. The original Kaggle CSV files in `data/raw/` remain completely unmodified.

## 1. Engineered Feature Evaluation (`train.csv`, n = 1,460)
| Engineered Feature | Corr w/ `SalePrice` | Corr w/ `log1p(SalePrice)` | Min | Median | Mean | Max |
|---|---|---|---|---|---|---|
| `TotalSF` | 0.7823 | 0.7773 | 334.0 | 2474.0 | 2567.05 | 11752.0 |
| `TotalBathrooms` | 0.6317 | 0.6730 | 1.0 | 2.0 | 2.21 | 6.0 |
| `HouseAge` | -0.5234 | -0.5873 | 0.0 | 35.0 | 36.55 | 136.0 |
| `RemodelAge` | -0.5091 | -0.5681 | -1.0 | 14.0 | 22.95 | 60.0 |
| `TotalPorchSF` | 0.1957 | 0.1952 | 0.0 | 48.0 | 87.08 | 1027.0 |
| `HasGarage` | 0.2368 | 0.3230 | 0.0 | 1.0 | 0.94 | 1.0 |
| `HasBasement` | 0.1528 | 0.1996 | 0.0 | 1.0 | 0.97 | 1.0 |
| `HasPool` | 0.0937 | 0.0698 | 0.0 | 0.0 | 0.0 | 1.0 |
| `HasFireplace` | 0.4719 | 0.5100 | 0.0 | 1.0 | 0.53 | 1.0 |

## 2. Why Each Engineered Feature Helps
- **`TotalSF`**: Combines basement + 1st + 2nd floor area into total livable/usable square footage. Buyers price the whole home size, not isolated floors.
- **`TotalBathrooms`**: Counts all bathrooms above and below grade, weighting half baths at 0.5. Captures overall convenience better than 4 separate sparse counts.
- **`HouseAge`**: Years since construction at sale (`YrSold - YearBuilt`). Newer homes generally command higher prices; age is directly interpretable by linear models.
- **`RemodelAge`**: Years since last remodel (`YrSold - YearRemodAdd`). Distinguishes an older home that was recently renovated from one that was never updated.
- **`TotalPorchSF`**: Sums all four porch/deck area columns (`OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch`), reducing sparsity.
- **`HasGarage`**: Binary indicator (1 if `GarageArea > 0` else 0). Separates the baseline premium of having a garage from garage size.
- **`HasBasement`**: Binary indicator (1 if `TotalBsmtSF > 0` else 0). Lets linear models assign a step-change for having any basement.
- **`HasPool`**: Binary indicator (1 if `PoolArea > 0` else 0). Pools are rare in Ames; a binary flag avoids overfitting to tiny pool-area variations.
- **`HasFireplace`**: Binary indicator (1 if `Fireplaces > 0` else 0). Captures the presence of a fireplace cleanly.

## 3. Edge Cases Discovered During Research
- **`RemodelAge < 0`**: Found **1** record(s) in `train.csv` where `YearRemodAdd > YrSold` (likely data entry or post-sale assessment update). Consider clipping `RemodelAge` at 0 if desired.
- **`HouseAge < 0`**: Found **0** record(s) in `train.csv`.
- **Missing values in `test.csv` for engineered components**: `{'TotalBsmtSF': 1, 'BsmtFullBath': 2, 'BsmtHalfBath': 2, 'GarageArea': 1}`. When building the preprocessing pipeline, missing values in `TotalBsmtSF`, `BsmtFullBath`, `BsmtHalfBath`, and `GarageArea` must be imputed **before** computing `TotalSF`, `TotalBathrooms`, `HasGarage`, and `HasBasement`.

## 4. Data Leakage Prevention Checklist (Mandatory for Model Training)
1. **Never use `SalePrice` as an input feature** (and never include `Id` as a predictive feature).
2. **Never look for target info in `test.csv`** — `test.csv` intentionally has no `SalePrice` column.
3. **Keep `train.csv` and `test.csv` strictly separate** — do not concatenate them to fit imputers, scalers, encoders, or feature selectors.
4. **Fit preprocessing ONLY inside Cross-Validation folds** using `sklearn.pipeline.Pipeline` and `ColumnTransformer` (e.g., median imputation, `StandardScaler`, `OneHotEncoder` must be `.fit()` on `X_train_fold` and `.transform()` on `X_val_fold` and `X_test`).
5. **Apply `log1p` to `SalePrice` carefully** — use `TransformedTargetRegressor` or transform `y_train` inside CV and invert with `np.expm1` for evaluation/submission.
6. **Validate outlier removal with CV** — never drop rows without verifying that CV score improves and without understanding why they are anomalous.