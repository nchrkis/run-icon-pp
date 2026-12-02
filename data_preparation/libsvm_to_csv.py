"""Convert LIBSVM-format files (label idx:val ...), such as USPS, into a CSV for RUN-ICON++.
Usage: python libsvm_to_csv.py <out_stem> <n_features> file1 [file2 ...]
Writes <out_stem>.csv (features, header row, constant columns dropped) and <out_stem>_labels.csv."""
import sys, bz2, numpy as np, pandas as pd
stem, n_feat, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
rows, labels = [], []
for fn in files:
    opener = bz2.open if fn.endswith(".bz2") else open
    with opener(fn, "rt") as f:
        for line in f:
            parts = line.split()
            if not parts: continue
            x = np.zeros(n_feat)
            for tok in parts[1:]:
                i, v = tok.split(":"); x[int(i) - 1] = float(v)
            rows.append(x); labels.append(int(float(parts[0])))
X = pd.DataFrame(np.array(rows), columns=[f"p{i}" for i in range(n_feat)])
const = [c for c in X.columns if X[c].nunique() == 1]
X = X.drop(columns=const)
X.to_csv(f"{stem}.csv", index=False)
pd.Series(labels, name="label").to_csv(f"{stem}_labels.csv", index=False)
print(f"{stem}.csv: {X.shape[0]} rows x {X.shape[1]} features (dropped {len(const)} constant columns) | value range [{X.values.min():.2f}, {X.values.max():.2f}]")
print(f"{stem}_labels.csv: classes {sorted(set(labels))}, sizes {np.bincount(labels)[1:].tolist()}")
