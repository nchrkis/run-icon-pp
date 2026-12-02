"""Convert the UCI Seeds file (whitespace-separated, 7 features + class) into a CSV for RUN-ICON++.
Usage:  python seeds_to_csv.py seeds_dataset.txt"""
import sys
import pandas as pd

cols = ["area", "perimeter", "compactness", "kernel_length", "kernel_width", "asymmetry", "groove_length", "class"]
df = pd.read_csv(sys.argv[1], sep=r"\s+", header=None, names=cols)
labels = df.pop("class")
df.to_csv("seeds.csv", index=False)
labels.to_csv("seeds_labels.csv", index=False, header=["label"])
print(f"seeds.csv: {df.shape[0]} rows x {df.shape[1]} features | NaN: {int(df.isna().sum().sum())}")
print(f"seeds_labels.csv: {labels.nunique()} classes, sizes {labels.value_counts().sort_index().to_dict()}")
