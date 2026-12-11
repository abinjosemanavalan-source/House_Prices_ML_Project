"""Local sanity-check CV for the Claude model (the official evaluator is separate).

Collects out-of-fold predictions for every ensemble member so blend weights can
be compared on the same folds.  Usage:  python local_cv.py
"""
import os, sys, time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
train = pd.read_csv(os.path.join(ROOT, "data", "raw", "train.csv"))
X = train.drop(columns=["SalePrice"])
y = np.log1p(train["SalePrice"]).to_numpy()
kf = KFold(n_splits=5, shuffle=True, random_state=42)


def oof(est):
    p = np.zeros(len(y))
    for tr, va in kf.split(X):
        p[va] = clone(est).fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
    return p


def rmse(p, mask=None):
    m = np.ones(len(y), bool) if mask is None else mask
    return float(np.sqrt(np.mean((p[m] - y[m]) ** 2)))


if __name__ == "__main__":
    out = {}
    all_bases = M.build_base_models()
    bases = {n: all_bases[n] for n in M.DEFAULT_WEIGHTS}
    for name, est in bases.items():
        t = time.time()
        wrapped = M.OutlierFilteredRegressor(
            estimator=Pipeline([("features", M.HouseFeatureEngineer()), ("m", est)]))
        out[name] = oof(wrapped)
        print(f"{name:13s} CV RMSE = {rmse(out[name]):.5f}  ({time.time()-t:.0f}s)", flush=True)
    np.save(os.path.join(os.path.dirname(__file__), "_oof.npy"), np.column_stack([out[n] for n in bases]))
    w = np.array([M.DEFAULT_WEIGHTS[n] for n in bases]); w = w / w.sum()
    blend = np.column_stack([out[n] for n in bases]) @ w
    print(f"{'BLEND':13s} CV RMSE = {rmse(blend):.5f}")
