"""Streaming sampler for big CSV files: one pass over the file in chunks, keeping a seeded uniform random sample of M rows
and the min and max of every column over the WHOLE file. The file never has to fit in memory.

The sample (bottom-k, or order, sampling). Every row of the file receives a key, a random 64-bit integer: the raw output
of NumPy's PCG64 generator seeded with --seed, one draw per row in file order. The sample consists of the M rows with
the smallest keys (ties, which practically never occur, go to the earlier row of the file), kept in file order. Since the
keys are independent and identically distributed, it is a uniform random sample without replacement. The key of a row
depends only on the seed and on the position of the row, not on M or on the chunk size, so that
  - samples of different sizes from the same seed are nested: the sample of M' < M rows is the part of the sample of
    M rows with the smallest keys;
  - the sample does not depend on the chunk size.
During the pass, a row enters the pool if its key is below the M-th smallest key at the last reduction of the pool, and
the pool is reduced to the M rows with the smallest keys whenever it holds more than 1.25 M rows: memory about
(1.25 M + one chunk) rows.

Reads   a CSV file with a header row. Columns that hold no numbers are left out, and so are rows with a missing or
        non-numeric value; both are counted and reported. A row that is left out still uses its key.
Writes  <out>            the sample, as a CSV with the same header (runicon_engine.py reads it as it is)
        <out>_stats.csv  one row per column: min and max over the whole file, and the number of rows read

Usage:  python runicon_sampler.py data.csv [--rows 10000] [--seed 123] [--chunk 200000] [--out pool.csv] [--drop-cols a,b]
  data.csv     the CSV file to sample, with a header row
  --rows       sample size M (default 10,000; all rows if the file has fewer)
  --seed       random seed of the sample (default 123)
  --chunk      rows read at a time (default 200,000; memory about chunk x columns x 8 bytes)
  --out        name of the sample file (default <file>_pool<M>.csv); the stats file is <out>_stats.csv
  --drop-cols  columns to leave out, separated by commas (e.g. an ID or a label column)
  e.g.  python runicon_sampler.py big.csv --rows 10000 --out pool.csv   (writes pool.csv and pool_stats.csv)
Module use: from runicon_sampler import bottom_k   (runicon_plus.py)
"""
import os, time, argparse
import numpy as np
import pandas as pd

BLOCK = 65536          # rows moved at a time when the pool is reduced


def _numeric_columns(df, drop_cols, verbose):
    """First chunk: the columns that hold at least one number; -> (kept names, columns left out)."""
    num = df.apply(pd.to_numeric, errors="coerce")
    text = [c for c in df.columns if not np.isfinite(num[c].to_numpy(float)).any()]
    if text and verbose: print(f"non-numeric columns left out: {text}")
    return [c for c in df.columns if c not in text], list(drop_cols) + text


def _progress(f, size, seen, t0):
    now = time.time()
    frac = f.tell() / size if size else 0.0
    msg = f"[{time.strftime('%H:%M:%S')}] pass over the file: {seen:,} rows read"
    if 0 < frac < 1:
        msg += f", {frac:.0%} of the file, {(now - t0) / 60:.1f} min so far, about {(now - t0) * (1 - frac) / frac / 60:.1f} min left"
    print(msg, flush=True)


def smallest_keys(keys, pos, m):
    """Indices of the m smallest keys, ties broken by the smaller position (row number in the file), in increasing
    order of index; and the largest key among them. keys: uint64, pos: int64, both of the same length."""
    if len(keys) <= m:
        return np.arange(len(keys)), (keys.max() if len(keys) else None)
    kth = keys[np.argpartition(keys, m - 1)[:m]].max()
    below = np.flatnonzero(keys < kth)
    at = np.flatnonzero(keys == kth)
    if len(below) + len(at) > m:                                     # ties at the boundary: the earlier rows first
        at = at[np.argsort(pos[at], kind="stable")[: m - len(below)]]
    return np.sort(np.concatenate([below, at])), kth


def bottom_k(path, rows, seed=123, chunk=200000, drop_cols=(), verbose=True, log_every=15.0):
    """One pass over the CSV file. Returns (pool, names, lo, hi, seen, info): the sample, the rows with the `rows`
    smallest keys in file order (all rows if the file is smaller), the column names, the min and max of every column
    over the whole file, the number of rows kept, and info = {'dropped_rows': rows with a missing or non-numeric value,
    'dropped_cols': columns left out, 'positions': the row numbers of the sample in the file (data rows, from 0),
    'sampler': 'bottom-k'}. drop_cols: column names to leave out (e.g. a label column). A progress line is printed every
    log_every seconds."""
    if rows < 1: raise ValueError("rows must be at least 1")
    bitgen = np.random.default_rng(seed).bit_generator              # PCG64: one raw 64-bit draw per row of the file
    t0 = last = time.time()
    size = os.path.getsize(path)
    extra = max(rows // 4, 1)                                         # the pool is reduced when it holds more than rows + extra
    names = lo = hi = None
    pool = keys = pos = None                                          # pool[:n], keys[:n], pos[:n], in file order
    n = seen = dropped = read = 0
    thr = None                                                        # keys below thr enter the pool (None: all enter)
    dropped_cols = list(drop_cols)

    def reduce_pool():
        nonlocal n, thr
        sel, thr = smallest_keys(keys[:n], pos[:n], rows)
        for a in range(0, len(sel), BLOCK):                           # sel[j] >= j: move forward in place, block by block
            s = sel[a:a + BLOCK]
            pool[a:a + len(s)] = pool[s]; keys[a:a + len(s)] = keys[s]; pos[a:a + len(s)] = pos[s]
        n = len(sel)

    with open(path, "rb") as f:                                      # f.tell() = bytes read so far, for the progress line
        for df in pd.read_csv(f, chunksize=chunk, na_values=["?"], low_memory=False):
            df = df.drop(columns=list(drop_cols), errors="ignore")
            k = bitgen.random_raw(len(df))                            # the keys of all rows of the chunk, in file order
            p = np.arange(read, read + len(df), dtype=np.int64)
            read += len(df)
            if names is None:
                names, dropped_cols = _numeric_columns(df, drop_cols, verbose)
            X = df[names].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
            ok = np.isfinite(X).all(1)
            dropped += int((~ok).sum())
            X, k, p = X[ok], k[ok], p[ok]
            if len(X):
                lo = X.min(0) if lo is None else np.minimum(lo, X.min(0))
                hi = X.max(0) if hi is None else np.maximum(hi, X.max(0))
                seen += len(X)
                if thr is not None:                                   # only rows below the current threshold can enter
                    m = k < thr
                    X, k, p = X[m], k[m], p[m]
            if len(X):
                if pool is None or n + len(X) > len(pool):            # grown as it fills, so a large `rows` costs
                    cap = max(n + len(X), min(2 * (len(pool) if pool is not None else 0), rows + extra + chunk))
                    grown = (np.empty((cap, X.shape[1])), np.empty(cap, np.uint64), np.empty(cap, np.int64))   # nothing on a small file
                    if pool is not None:
                        grown[0][:n] = pool[:n]; grown[1][:n] = keys[:n]; grown[2][:n] = pos[:n]
                    pool, keys, pos = grown
                pool[n:n + len(X)] = X; keys[n:n + len(X)] = k; pos[n:n + len(X)] = p
                n += len(X)
                if n > rows + extra:
                    reduce_pool()
            now = time.time()
            if verbose and now - last >= log_every:
                last = now
                _progress(f, size, seen, t0)
    if pool is None: raise ValueError("no usable numeric rows found")
    if n > rows:
        reduce_pool()
    if seen < rows and verbose: print(f"file has only {seen} rows: pool = all rows")
    if dropped and verbose: print(f"{dropped:,} rows with a missing or non-numeric value were left out")
    return (pool[:n], names, lo, hi, seen,
            dict(dropped_rows=dropped, dropped_cols=dropped_cols, positions=pos[:n].copy(), sampler="bottom-k"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", metavar="data.csv", help="CSV file with a header row")
    ap.add_argument("--rows", type=int, default=10000, help="sample size M (default 10000)")
    ap.add_argument("--seed", type=int, default=123, help="random seed (default 123)")
    ap.add_argument("--chunk", type=int, default=200000, help="rows read at a time (memory: chunk x columns x 8 bytes)")
    ap.add_argument("--out", default=None, help="output CSV (default <file>_pool<M>.csv)")
    ap.add_argument("--drop-cols", default="", help="comma-separated columns to leave out (e.g. a label column)")
    a = ap.parse_args()
    stem = os.path.splitext(os.path.basename(a.file))[0]          # the whole name without the extension (names may contain dots)
    out = a.out or f"{stem}_pool{a.rows}.csv"
    t0 = time.time()
    drop = [c for c in a.drop_cols.split(",") if c]
    pool, names, lo, hi, seen, info = bottom_k(a.file, a.rows, a.seed, a.chunk, drop_cols=drop)
    pd.DataFrame(pool, columns=names).to_csv(out, index=False)
    stats = out.replace(".csv", "") + "_stats.csv"
    pd.DataFrame({"feature": names, "min": lo, "max": hi, "rows_in_file": seen,
                  "rows_dropped": info["dropped_rows"]}).to_csv(stats, index=False)
    print(f"{out}: {len(pool):,} of {seen:,} rows x {len(names)} features | seed {a.seed} | {time.time() - t0:.1f} sec")
    print(f"{stats}: min/max of every column over the whole file")


if __name__ == "__main__":
    main()
