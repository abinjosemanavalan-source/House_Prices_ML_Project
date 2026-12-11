# Dataset Overview Report

## 1. File Dimensions & Validation
- **train.csv**: `1460` rows x `81` columns (includes target `SalePrice`)
- **test.csv**: `1459` rows x `80` columns (excludes `SalePrice`)
- **sample_submission.csv**: `1459` rows x `2` columns (`Id`, `SalePrice`)
- **Target Verification**: `SalePrice` exists in `train.csv` (`True`) and NOT in `test.csv` (`True`).

## 2. Duplicate Check
- Full duplicate rows in `train.csv`: **0**
- Full duplicate rows in `test.csv`: **0**
- Duplicate `Id` values in `train.csv`: **0**
- Duplicate `Id` values in `test.csv`: **0**

## 3. Column Types Summary (`train.csv`)
- **Numerical columns**: `38` (including `Id` and `SalePrice`; `36` numerical input features)
- **Categorical / text columns**: `43`
- **Columns with missing values**: `19` in `train.csv`, `33` in `test.csv`

### Data Type Breakdown (`train.csv`)
- `str`: 43 columns
- `int64`: 35 columns
- `float64`: 3 columns

## 4. First 10 Records (`train.csv` — Selected Key Columns)
| Id | MSSubClass | MSZoning | LotArea | Neighborhood | OverallQual | YearBuilt | GrLivArea | SalePrice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 60 | RL | 8450 | CollgCr | 7 | 2003 | 1710 | 208500 |
| 2 | 20 | RL | 9600 | Veenker | 6 | 1976 | 1262 | 181500 |
| 3 | 60 | RL | 11250 | CollgCr | 7 | 2001 | 1786 | 223500 |
| 4 | 70 | RL | 9550 | Crawfor | 7 | 1915 | 1717 | 140000 |
| 5 | 60 | RL | 14260 | NoRidge | 8 | 2000 | 2198 | 250000 |
| 6 | 50 | RL | 14115 | Mitchel | 5 | 1993 | 1362 | 143000 |
| 7 | 20 | RL | 10084 | Somerst | 8 | 2004 | 1694 | 307000 |
| 8 | 60 | RL | 10382 | NWAmes | 7 | 1973 | 2090 | 200000 |
| 9 | 50 | RM | 6120 | OldTown | 7 | 1931 | 1774 | 129900 |
| 10 | 190 | RL | 7420 | BrkSide | 5 | 1939 | 1077 | 118000 |

## 5. Last 10 Records (`train.csv` — Selected Key Columns)
| Id | MSSubClass | MSZoning | LotArea | Neighborhood | OverallQual | YearBuilt | GrLivArea | SalePrice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1451 | 90 | RL | 9000 | NAmes | 5 | 1974 | 1792 | 136000 |
| 1452 | 20 | RL | 9262 | Somerst | 8 | 2008 | 1578 | 287090 |
| 1453 | 180 | RM | 3675 | Edwards | 5 | 2005 | 1072 | 145000 |
| 1454 | 20 | RL | 17217 | Mitchel | 5 | 2006 | 1140 | 84500 |
| 1455 | 20 | FV | 7500 | Somerst | 7 | 2004 | 1221 | 185000 |
| 1456 | 60 | RL | 7917 | Gilbert | 6 | 1999 | 1647 | 175000 |
| 1457 | 20 | RL | 13175 | NWAmes | 6 | 1978 | 2073 | 210000 |
| 1458 | 70 | RL | 9042 | Crawfor | 7 | 1941 | 2340 | 266500 |
| 1459 | 20 | RL | 9717 | NAmes | 5 | 1950 | 1078 | 142125 |
| 1460 | 20 | RL | 9937 | Edwards | 5 | 1965 | 1256 | 147500 |

## 6. Beginner-Friendly Guide to Important Columns
| Column | Meaning |
|---|---|
| `Id` | Unique identifier for each house listing (not a predictive feature). |
| `MSSubClass` | Type of dwelling involved in the sale (coded as integer, e.g., 20 = 1-story 1946+, 60 = 2-story 1946+). |
| `MSZoning` | General zoning classification of the property (e.g., RL = Residential Low Density, RM = Residential Medium Density). |
| `LotFrontage` | Linear feet of street connected to property. |
| `LotArea` | Total lot size in square feet. |
| `Neighborhood` | Physical location within Ames city limits (strong proxy for school districts, amenities, and prestige). |
| `OverallQual` | Rates the overall material and finish quality of the house on a 1 (Very Poor) to 10 (Very Excellent) scale. |
| `OverallCond` | Rates the overall condition of the house on a 1 to 10 scale. |
| `YearBuilt` | Original construction year. |
| `YearRemodAdd` | Remodel date (same as YearBuilt if no remodeling or additions). |
| `ExterQual` | Evaluates the quality of the material on the exterior (Ex, Gd, TA, Fa, Po). |
| `Foundation` | Type of foundation (e.g., PConc = Poured Concrete, CBlock = Cinder Block, BrkTil = Brick & Tile). |
| `TotalBsmtSF` | Total square feet of basement area. |
| `1stFlrSF` | First floor square feet. |
| `2ndFlrSF` | Second floor square feet. |
| `GrLivArea` | Above grade (ground) living area square feet. |
| `FullBath` | Full bathrooms above grade. |
| `HalfBath` | Half bathrooms above grade. |
| `BedroomAbvGr` | Bedrooms above grade (does not include basement bedrooms). |
| `KitchenQual` | Kitchen quality (Ex = Excellent, Gd = Good, TA = Typical/Average, Fa = Fair). |
| `TotRmsAbvGrd` | Total rooms above grade (does not include bathrooms). |
| `Fireplaces` | Number of fireplaces. |
| `GarageType` | Garage location (e.g., Attchd = Attached, Detchd = Detached, BuiltIn). |
| `GarageCars` | Size of garage in car capacity. |
| `GarageArea` | Size of garage in square feet. |
| `YrSold` | Year the house was sold. |
| `SaleType` | Type of sale (e.g., WD = Warranty Deed, New = Home just constructed and sold). |
| `SaleCondition` | Condition of sale (e.g., Normal, Abnorml, Partial = Home was not completed when last assessed). |
| `SalePrice` | Target variable: the property's sale price in US dollars (only in train.csv). |

## 7. Note on Ordinal/Discrete Numeric Codes
- `MSSubClass` is stored as an integer (`20`, `60`, `120`, etc.), but those numbers are **category codes** for dwelling types, not continuous measurements. Treating it as categorical (or one-hot encoding it) is usually better than treating `60` as '3 times 20'.
- `OverallQual` and `OverallCond` are ordinal integers (1–10) where order matters.
- `MoSold` (month sold, 1–12) is cyclical.