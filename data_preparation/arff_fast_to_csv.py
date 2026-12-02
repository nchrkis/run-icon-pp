"""Fast ARFF -> CSV converter for large files such as the OpenML BNG data sets (reads the data section with pandas).

Writes  <stem>.csv         all numeric feature columns, header row (the input of RUN-ICON++)
        <stem>_labels.csv  the label column, header "label" (not used by RUN-ICON++)
Nominal feature columns other than the label are not converted; the script stops and lists them.

Usage:  python arff_fast_to_csv.py BNG_satimage.arff class bng_satimage
        (ARFF file, name of the label attribute, output stem)
"""
import sys, re, time
import pandas as pd

src, label_col, stem = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = time.time()

names, kinds, data_line = [], [], None
with open(src, encoding="utf-8", errors="replace") as f:
    for i, line in enumerate(f):
        s = line.strip()
        if s.lower().startswith("@attribute"):
            m = re.match(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.*)$", s, re.I)
            names.append(m.group(1).strip("'\"").replace("\\%2F", "/").replace("%2F", "/")); kinds.append(m.group(2).strip())
        elif s.lower().startswith("@data"):
            data_line = i; break
assert data_line is not None and names, "no @data section found"
assert label_col in names, f"label attribute {label_col!r} not among {names}"
nominal = [n for n, k in zip(names, kinds) if k.startswith("{") and n != label_col]
assert not nominal, f"nominal feature columns need special handling: {nominal}"

df = pd.read_csv(src, skiprows=data_line + 1, header=None, names=names, comment="%", na_values=["?"],
                 skipinitialspace=True, quotechar="'", low_memory=False)
labels = df.pop(label_col).astype(str).str.strip("'\"")
df = df.apply(pd.to_numeric, errors="coerce")
df.to_csv(f"{stem}.csv", index=False)
labels.to_csv(f"{stem}_labels.csv", index=False, header=["label"])

const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
print(f"{stem}.csv: {df.shape[0]:,} rows x {df.shape[1]} features | NaN cells: {int(df.isna().sum().sum())} | constant columns: {const or 'none'}")
print(f"{stem}_labels.csv: {labels.nunique()} classes, sizes {labels.value_counts().sort_index().to_dict()}")
print(f"done in {time.time() - t0:.1f} sec")
