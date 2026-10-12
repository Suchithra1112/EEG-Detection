
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
path = root / "data" / "processed" / "bonn" / "bonn_features.csv"

df = pd.read_csv(path)
df = df[df["group"].isin(["C", "E"])].copy()

features = [
    col for col in df.columns
    if col not in ["filename", "group"]
]

X = df[features].to_numpy(dtype=float)

print("Recordings per group:")
print(df["group"].value_counts().sort_index())

print("\nMissing values per feature:")
print(df[features].isna().sum())

print("\nNon-finite values per feature:")
print(pd.Series(
    (~np.isfinite(X)).sum(axis=0),
    index=features
))

print("\nFeature means by group:")
print(df.groupby("group")[features].mean().T.round(4))

print("\nFeature standard deviations by group:")
print(df.groupby("group")[features].std().T.round(4))

print("\nExact duplicate feature rows:", df.duplicated(
    subset=features, keep=False
).sum())

print("\nFeature check completed.")
