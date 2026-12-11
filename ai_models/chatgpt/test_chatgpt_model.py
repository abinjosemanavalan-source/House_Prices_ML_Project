import numpy as np
import pandas as pd

from ai_models.ChatGPT.model import build_model, get_metadata

train = pd.read_csv("data/raw/train.csv")

X = train.drop(columns=["SalePrice"])
y = np.log1p(train["SalePrice"])

model = build_model()

print("Competitor:", get_metadata()["ai_name"])
print("Model:", get_metadata()["model_name"])

model.fit(X, y)

predictions = model.predict(X)

print("\nModel fitted successfully!")
print("Prediction count:", len(predictions))
print("Prediction range:", predictions.min(), predictions.max())
print("Predictions finite:", np.isfinite(predictions).all())