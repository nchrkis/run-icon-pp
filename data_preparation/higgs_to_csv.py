"""Add a header row to the UCI HIGGS file, as RUN-ICON++ reads CSV files with a header.

The UCI file (HIGGS.csv.gz, inside higgs.zip) has 11,000,000 rows: the label (signal or background) and 28 features,
no header. This writes HIGGS.csv with the header label,f1,...,f28 and the rows unchanged. RUN-ICON++ is then run with
--drop-cols label, so that only the 28 features are clustered.
Usage:  python higgs_to_csv.py HIGGS.csv.gz
"""
import sys, gzip

src = sys.argv[1]
opener = gzip.open if src.lower().endswith(".gz") else open
n = 0
with opener(src, "rt") as fin, open("HIGGS.csv", "w", newline="") as fout:
    fout.write("label," + ",".join(f"f{i}" for i in range(1, 29)) + "\n")
    for line in fin:
        fout.write(line); n += 1
print(f"HIGGS.csv: {n:,} rows")
