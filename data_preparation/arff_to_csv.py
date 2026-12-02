"""Convert a small ARFF file (the two-dimensional benchmarks) into a CSV for RUN-ICON++.

Writes <stem>.csv (numeric feature columns, header row) and <stem>_labels.csv (the class column, not used by RUN-ICON++).
Usage:  python arff_to_csv.py 2d-3c-no123.arff class
        (ARFF file, name of the label attribute)
"""
import sys, re
import pandas as pd

src, label_col = sys.argv[1], sys.argv[2]
names, rows, in_data = [], [], False
for line in open(src, encoding="utf-8", errors="replace"):
    s = line.strip()
    if not s or s.startswith("%"):
        continue
    if in_data:
        rows.append(next(iter(__import__("csv").reader([s]))))
    elif s.lower().startswith("@attribute"):
        m = re.match(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)", s, re.I)
        names.append(m.group(1).strip("'\""))
    elif s.lower().startswith("@data"):
        in_data = True

df = pd.DataFrame(rows, columns=names)
labels = df.pop(label_col)
df = df.apply(pd.to_numeric)

stem = src.rsplit(".", 1)[0]
df.to_csv(f"{stem}.csv", index=False)
labels.to_csv(f"{stem}_labels.csv", index=False, header=["label"])

const = [c for c in df.columns if df[c].nunique() == 1]
print(f"{stem}.csv: {df.shape[0]} rows x {df.shape[1]} features | NaN: {int(df.isna().sum().sum())} | constant columns: {const or 'none'}")
print(f"{stem}_labels.csv: {labels.nunique()} classes, sizes {labels.value_counts().sort_index().to_dict()}")
