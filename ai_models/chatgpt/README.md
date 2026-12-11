# ChatGPT Model Implementation

- **Model Name:** ChatGPT HousePrice v1
- **Algorithm:** Weighted Voting Ensemble (`Ridge`, `ExtraTreesRegressor`, `HistGradientBoostingRegressor`)
- **Target:** `log1p(SalePrice)`
- **Interface:** `build_model()`, `get_metadata()`
- **Arena evaluation:** Uses the shared 5-fold `KFold(shuffle=True, random_state=42)` setup. Feature engineering and preprocessing remain in this implementation.

