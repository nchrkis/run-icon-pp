"""Writes all synthetic data of the paper, exactly as used there (same seeds, number formats and blocks).

  python make_synthetic.py                     the 22 generated data sets of 10^6 data points (about 70 MB each)
  python make_synthetic.py --big               also the three files larger than memory (34, 47 and 94 GB)
  python make_synthetic.py --only NAME         one data set, e.g. mixture_K5_delta4_r1_d10_rep0 or synthetic_big_data
  python make_synthetic.py --list              the names of all data sets
  --out FOLDER                                 output folder (default: generated)

The construction of each data set is described in README.md (this folder) and in the functions below:
generate() and write_generated() for the 22 data sets, write_big_mixture() for the 34 GB file and write_blobs() for the
47 and 94 GB files. The 47 and 94 GB files are exact only with the scikit-learn version of requirements.txt.
"""
import os, io, json, time, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import norm


# ------------------------------------------------------------------ Gaussian mixtures and data without clusters
def centres(rng, K, d, delta):
    """K random centres in d dimensions, scaled so that the closest two are delta apart."""
    C = rng.normal(size=(K, d))
    D = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(-1)); D[np.diag_indices(K)] = np.inf
    return C * (delta / D.min())


def weights(K, ratio):
    """Equal weights (ratio 1), or weights decreasing geometrically so that the largest is `ratio` times the smallest."""
    if ratio == 1:
        return np.full(K, 1.0 / K)
    w = ratio ** (-np.arange(K) / (K - 1))
    return w / w.sum()


def generate(kind, n, d, seed, K=1, delta=4.0, ratio=1.0, delta_inner=4.0):
    """-> n x d data points (float32) of one of the four kinds."""
    rng = np.random.default_rng(seed)
    if kind == "mixture":
        C = centres(rng, K, d, delta); w = weights(K, ratio)
        y = rng.choice(K, size=n, p=w)
        X = C[y] + rng.normal(size=(n, d))
    elif kind == "nested":
        C = centres(rng, K, d, delta)                                          # K outer groups
        U = rng.normal(size=(K, d)); U /= np.linalg.norm(U, axis=1, keepdims=True)
        sub = np.concatenate([C + U * delta_inner / 2, C - U * delta_inner / 2])   # 2K components
        y = rng.integers(0, 2 * K, size=n)
        X = sub[y] + rng.normal(size=(n, d))
    elif kind == "gauss":
        X = rng.normal(size=(n, d)) * np.linspace(1.0, 3.0, d)
    elif kind == "uniform":
        X = rng.random(size=(n, d))
    else:
        raise ValueError(kind)
    return X.astype(np.float32)


def conditions():
    """The 22 generated data sets of the paper, with their names."""
    out = []
    for K in (3, 5, 10):
        for delta in (6.0, 4.0, 2.5):
            for ratio in (1.0, 10.0):
                out.append(dict(kind="mixture", K=K, delta=delta, ratio=ratio))
    for K in (3, 5):
        out.append(dict(kind="nested", K=K, delta=12.0, delta_inner=5.0, ratio=1.0))
    out.append(dict(kind="gauss", K=1, delta=0.0, ratio=1.0))
    out.append(dict(kind="uniform", K=1, delta=0.0, ratio=1.0))
    for c in out:
        if c["kind"] == "mixture":
            c["name"] = f"mixture_K{c['K']}_delta{c['delta']:g}_r{c['ratio']:g}_d10_rep0"
        elif c["kind"] == "nested":
            c["name"] = f"nested_K{c['K']}_delta{c['delta']:g}_r{c['ratio']:g}_d10_in{c['delta_inner']:g}_rep0"
        else:
            c["name"] = f"{c['kind']}_d10_rep0"
    return out


def seed_of(name):
    """The seed of a generated data set, derived from its name (as in the paper)."""
    return sum(map(ord, name[:-len("_rep0")])) * 31


def write_generated(c, folder):
    X = generate(c["kind"], 1_000_000, 10, seed_of(c["name"]), K=c["K"], delta=c["delta"], ratio=c["ratio"],
                 delta_inner=c.get("delta_inner", 4.0))
    path = os.path.join(folder, c["name"] + ".csv")
    with open(path, "w", newline="") as f:
        f.write(",".join(f"c{j}" for j in range(X.shape[1])) + "\n")
        for s in range(0, len(X), 200_000):
            np.savetxt(f, X[s:s + 200_000], fmt="%.6g", delimiter=",")
    print(f"{path}: 1,000,000 x 10, seed {seed_of(c['name'])}")


# ------------------------------------------------------------------ the 34 GB file: a mixture written block by block
def mixture_block(args):
    """Block i of the mixture: the centres and weights come from `seed` as in generate(); the labels and noise of the
    block come from a generator seeded with (seed, i). -> (i, the block as CSV text, its label counts)."""
    i, n_block, d, seed, K, delta, ratio, fmt = args
    rng = np.random.default_rng(seed)
    C = centres(rng, K, d, delta); w = weights(K, ratio)
    r = np.random.default_rng([seed, i])
    y = r.choice(K, size=n_block, p=w)
    X = (C[y] + r.normal(size=(n_block, d))).astype(np.float32)
    buf = io.StringIO(); np.savetxt(buf, X, fmt=fmt, delimiter=",")
    return i, buf.getvalue(), np.bincount(y, minlength=K)


def write_big_mixture(path, n=500_000_000, d=10, seed=6, K=6, delta=4.0, ratio=1.0, chunk=250_000, fmt="%.4g", workers=None):
    """Writes the mixture in blocks of `chunk` data points, in order, with `workers` processes, and
    <path without .csv>_info.json with the centres, the weights and the label counts."""
    rng = np.random.default_rng(seed)
    C = centres(rng, K, d, delta); w = weights(K, ratio)
    blocks = [(i, min(chunk, n - i * chunk), d, seed, K, delta, ratio, fmt) for i in range((n + chunk - 1) // chunk)]
    counts = np.zeros(K, np.int64); t0 = time.time()
    workers = workers or min(8, os.cpu_count() or 1)
    with open(path, "w", newline="") as f, ProcessPoolExecutor(max_workers=workers) as ex:
        f.write(",".join(f"c{j}" for j in range(d)) + "\n")
        pending, nxt = {}, 0                                       # at most 2 x workers blocks in memory
        for k in range(len(blocks)):
            while nxt < len(blocks) and len(pending) < 2 * workers:
                pending[nxt] = ex.submit(mixture_block, blocks[nxt]); nxt += 1
            _, text, c = pending.pop(k).result()
            f.write(text); counts += c
            if (k + 1) % 200 == 0 or k + 1 == len(blocks):
                print(f"  {min((k + 1) * chunk, n):,} of {n:,} data points written, {(time.time() - t0) / 60:.1f} min")
    D = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(-1)); D[np.diag_indices(K)] = np.inf
    info = dict(kind="mixture", n=n, d=d, seed=seed, K=K, delta=delta, ratio=ratio, chunk=chunk, fmt=fmt, closest_pair=float(D.min()),
                closest_pair_overlap=float(norm.cdf(-delta / 2)), weights=w.tolist(), label_counts=counts.tolist(), centres=C.tolist(),
                file_gb=round(os.path.getsize(path) / 1e9, 2), minutes=round((time.time() - t0) / 60, 1))
    json.dump(info, open(os.path.splitext(path)[0] + "_info.json", "w"), indent=1)
    print(f"{path}: {info['file_gb']} GB, {n:,} x {d}, K = {K}, label counts {info['label_counts']}")


# ------------------------------------------------------------------ the 47 and 94 GB files: make_blobs in 500 dimensions
def write_blobs(path, n):
    """Five clusters of equal size in 500 dimensions (make_blobs, standard deviation 1.5), in blocks of 100,000 data
    points; the centres (seed 42) are also written to true_centers.txt in the same folder."""
    import pandas as pd
    from sklearn.datasets import make_blobs
    np.random.seed(42)
    fixed_centers = np.random.uniform(-10, 10, size=(5, 500))
    np.savetxt(os.path.join(os.path.dirname(path) or ".", "true_centers.txt"), fixed_centers, fmt="%.3f", delimiter=",")
    for i in range(0, n, 100_000):
        X, _ = make_blobs(n_samples=100_000, n_features=500, centers=fixed_centers, cluster_std=1.5, random_state=42 + i)
        pd.DataFrame(X).to_csv(path, index=False, mode="w" if i == 0 else "a", header=(i == 0))
        if (i + 100_000) % 1_000_000 == 0:
            print(f"  {i + 100_000:,} of {n:,} data points written")
    print(f"{path}: {os.path.getsize(path) / 1e9:.1f} GB, {n:,} x 500")


BIG = {"synthetic_big_mixture_K6": lambda path: write_big_mixture(path),             # 34 GB
       "synthetic_big_data": lambda path: write_blobs(path, 5_000_000),             # 47 GB
       "synthetic_big_data_1e7": lambda path: write_blobs(path, 10_000_000)}        # 94 GB


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="generated", help="output folder (default: generated)")
    ap.add_argument("--big", action="store_true", help="also write the three files larger than memory (175 GB in all)")
    ap.add_argument("--only", default=None, help="write only this data set")
    ap.add_argument("--list", action="store_true", help="list the names of all data sets and stop")
    a = ap.parse_args()
    small = conditions()
    if a.list:
        print("\n".join([c["name"] for c in small] + list(BIG)))
        raise SystemExit
    names = [c["name"] for c in small] + list(BIG)
    if a.only and a.only not in names:
        ap.error(f"unknown data set {a.only}; see --list")
    os.makedirs(a.out, exist_ok=True)
    for c in small:
        if a.only in (None, c["name"]):
            write_generated(c, a.out)
    for name, write in BIG.items():
        if a.only == name or (a.only is None and a.big):
            write(os.path.join(a.out, name + ".csv"))
