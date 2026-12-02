"""Convert the UCI Wine file (wine.data: class first, then 13 features, no header) into a CSV for RUN-ICON++.

Writes wine.csv (the 13 features in file order, header row) and wine_labels.csv (the class, not used by RUN-ICON++).
Usage:  python wine_to_csv.py wine.data
"""
import sys
import pandas as pd

cols = ["class", "Alcohol", "Malic_acid", "Ash", "Alcalinity_of_ash", "Magnesium", "Total_phenols", "Flavanoids",
        "Nonflavanoid_phenols", "Proanthocyanins", "Color_intensity", "Hue", "OD280/OD315_of_diluted_wines", "Proline"]
df = pd.read_csv(sys.argv[1], header=None, names=cols)
labels = df.pop("class")
df.to_csv("wine.csv", index=False)
labels.to_csv("wine_labels.csv", index=False, header=["label"])
print(f"wine.csv: {df.shape[0]} rows x {df.shape[1]} features | NaN: {int(df.isna().sum().sum())}")
