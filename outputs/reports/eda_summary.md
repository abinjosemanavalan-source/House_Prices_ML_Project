# Exploratory Data Analysis (EDA) Summary

> **Important Principle:** Correlation and visual patterns show *association*, **not causation**. A feature like `GarageCars` correlates strongly with `SalePrice` partly because larger garages are usually built on larger, newer, higher-quality homes.

## 1. Top Numerical Correlations with `SalePrice`
| Feature | Correlation with `SalePrice` | Correlation with `log1p(SalePrice)` |
|---|---|---|
| `OverallQual` | 0.7910 | 0.8172 |
| `GrLivArea` | 0.7086 | 0.7009 |
| `GarageCars` | 0.6404 | 0.6806 |
| `GarageArea` | 0.6234 | 0.6509 |
| `TotalBsmtSF` | 0.6136 | 0.6121 |
| `1stFlrSF` | 0.6059 | 0.5970 |
| `FullBath` | 0.5607 | 0.5948 |
| `TotRmsAbvGrd` | 0.5337 | 0.5344 |
| `YearBuilt` | 0.5229 | 0.5866 |
| `YearRemodAdd` | 0.5071 | 0.5656 |
| `GarageYrBlt` | 0.4864 | 0.5411 |

## 2. Categorical Feature Patterns
- **`Neighborhood`** (25 categories): Highest median `$315,000` (`NridgHt`), lowest median `$88,000` (`MeadowV`).
- **`HouseStyle`** (8 categories): Highest median `$194,000` (`2.5Fin`), lowest median `$111,250` (`1.5Unf`).
- **`BldgType`** (5 categories): Highest median `$172,200` (`TwnhsE`), lowest median `$127,500` (`2fmCon`).
- **`KitchenQual`** (4 categories): Highest median `$316,750` (`Ex`), lowest median `$115,000` (`Fa`).
- **`ExterQual`** (4 categories): Highest median `$364,606` (`Ex`), lowest median `$82,250` (`Fa`).
- **`GarageType`** (6 categories): Highest median `$227,500` (`BuiltIn`), lowest median `$108,000` (`CarPort`).
- **`Foundation`** (6 categories): Highest median `$205,000` (`PConc`), lowest median `$104,150` (`Slab`).
- **`CentralAir`** (2 categories): Highest median `$168,000` (`Y`), lowest median `$98,000` (`N`).
- **`SaleCondition`** (6 categories): Highest median `$244,600` (`Partial`), lowest median `$104,000` (`AdjLand`).

- **Top 3 Priciest Neighborhoods (by median)**: `NridgHt` ($315,000), `NoRidge` ($301,500), `StoneBr` ($278,000)
- **Bottom 3 Neighborhoods (by median)**: `BrDale` ($106,000), `IDOTRR` ($103,000), `MeadowV` ($88,000)

## 3. What Each Visualization Reveals
1. **SalePrice vs OverallQual (`07_saleprice_vs_overallqual.png`)**: Median price rises steeply and non-linearly from quality 1–4 up to 9–10, making `OverallQual` the single strongest predictor (`r = 0.79`).
2. **SalePrice vs GrLivArea (`08_saleprice_vs_grlivarea.png`)**: Strong positive linear trend (`r = 0.71`), with variance widening at larger living areas and two prominent outliers above 4,000 sq ft.
3. **SalePrice vs GarageCars (`09_saleprice_vs_garagecars.png`)**: Clear step-up in median price from 0 to 1, 2, and 3 cars. Note that 4-car garages are rare and do not exceed 3-car medians.
4. **SalePrice vs TotalBsmtSF (`10_saleprice_vs_totalbsmtsf.png`)**: Positive relationship (`r = 0.61`), with a cluster at `TotalBsmtSF = 0` representing houses with no basement.
5. **SalePrice by Neighborhood (`11_saleprice_by_neighborhood.png`)**: Huge location spread across Ames neighborhoods (medians range from under \$100k to over \$300k).
6. **SalePrice by HouseStyle (`12_saleprice_by_housestyle.png`)**: `2Story` and `2.5Fin` tend to command higher prices than `1.5Unf` or `SFoyer`.
7. **SalePrice by KitchenQual (`13_saleprice_by_kitchenqual.png`)**: Clear ordinal progression from `Fa` < `TA` < `Gd` < `Ex`.
8. **Correlation Heatmap (`14_correlation_heatmap.png`)**: Highlights both strong target predictors and **multicollinearity** among inputs (e.g., `GarageCars` & `GarageArea`, `TotalBsmtSF` & `1stFlrSF`, `GrLivArea` & `TotRmsAbvGrd`).
9. **Selected Features Pairplot (`15_selected_features_pairplot.png`)**: Confirms non-linear curves (especially `OverallQual` and `YearBuilt`) and right-skewed area distributions.
10. **SalePrice Outlier Analysis (`16_saleprice_outlier_analysis.png`)**: Identifies **61** statistical high-price houses above the IQR upper fence (`$340,038`)—many are legitimate luxury homes—plus **2** extreme `GrLivArea > 4,000` & `SalePrice < $300,000` points:
  - `Id=524`: `GrLivArea=4676`, `SalePrice=$184,750`, `SaleCondition=Partial`, `OverallQual=10`
  - `Id=1299`: `GrLivArea=5642`, `SalePrice=$160,000`, `SaleCondition=Partial`, `OverallQual=10`

### Outlier Decision Note
- Do **not** blindly drop high-price luxury homes, because `test.csv` can also contain expensive homes.
- The 2 `GrLivArea > 4,000` low-price partial sales (`Id=524`, `Id=1299`) are well-known influential points in the Ames dataset; any decision to exclude or cap them must be validated using Cross-Validation (CV) rather than assumed.