# Gemini Model Implementation

- **Model Name:** Domain-Engineered Multi-Family Stacking Regressor
- **Algorithm:** `StackingRegressor` (`RidgeCV`, `LassoCV`, `ElasticNetCV`, `HistGradientBoostingRegressor`, `ExtraTreesRegressor` -> `RidgeCV` meta-learner)
- **Target:** `log1p(SalePrice)`
- **Interface:** `build_model()`, `get_metadata()`
- **Arena evaluation:** Uses the shared 5-fold `KFold(shuffle=True, random_state=42)` setup. Feature engineering and preprocessing remain in this implementation.

