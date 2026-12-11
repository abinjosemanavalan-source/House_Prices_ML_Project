# Claude Model Implementation

- **Model Name:** Claude Hybrid Blend
- **Algorithm:** Weighted Blend (`Lasso`, `ElasticNet`, `SVR`, `GradientBoostingRegressor`, `HistGradientBoostingRegressor`) with `OutlierFilteredRegressor`
- **Target:** `log1p(SalePrice)`
- **Interface:** `build_model()`, `get_metadata()`
- **Arena evaluation:** Uses the shared 5-fold `KFold(shuffle=True, random_state=42)` setup. Feature engineering and preprocessing remain in this implementation.

