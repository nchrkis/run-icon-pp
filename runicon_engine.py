"""RUN-ICON for one K, on the CPU or on an NVIDIA GPU.

RUN-ICON, the original algorithm (N. Christakis and D. Drikakis, Mathematics 2023, 11, 3063):
  A CSV data file is read (rows with empty values are dropped) and every column is normalised to 0-1 with its min and max.
  For the chosen number of clusters K, k-means++ is run N = 100 times. The runs are compared by their Generalized Centre
  Coordinate (the sum of the K centroid coordinates); runs that agree within the tolerance count as the same solution.
  The count of the most common (dominant) solution is the value of the pass, and the pass is repeated TOT_N = 10 times.
  The mean over the passes is the confidence (CDI): a high mean means Increased CONfidence (ICON), and a small difference
  between the highest and the lowest pass means Reduced UNcertainty (RUN).

Devices (--device); everything except the 100 k-means++ runs of a pass is the same code for both:
  cpu   the original code: the 100 runs one after the other with scipy's kmeans2 (k-means++ start), in 64-bit.
  cuda  the 100 runs at once on an NVIDIA GPU (PyTorch), with the same random numbers as the CPU code: the k-means++
        seeding draws one random integer for the first centre, then one uniform number per further centre, from ONE
        generator seeded with 123, in the same order as scipy; the Lloyd steps are those of kmeans2 (every point to its
        nearest centre, every centre to the mean of its points, an empty cluster keeps its centre), in 64-bit
        arithmetic. It is designed to give the same per-pass counts as the CPU code; since the rounding errors differ,
        agreement is checked empirically, not guaranteed. (run_job also accepts precision='fp32', GPU only and not
        used by RUN-ICON++; 32-bit runs can differ where a point is almost equidistant from two centres, so that a
        count can differ by a run.)
  auto  cuda if PyTorch sees an NVIDIA GPU, otherwise cpu (the default). PyTorch is needed only for cuda.

Changes from the original code, none of which changes the results:
  - K, the file and the tolerance come from the command line (the original code sets K inside the file);
  - one random generator with the fixed seed 123 makes every run reproducible;
  - each k-means run stops as soon as its labels repeat, instead of always doing 100 iterations (same result, faster);
  - a constant column becomes all zeros instead of causing a division by zero;
  - an extra line reports the passes used and the pooled confidence with its interval.

Usage:  python runicon_engine.py K data.csv [tol] [n_sub] [stop] [stats.csv] [--device auto|cpu|cuda]
  K          number of clusters to examine (recommended from 3 upwards)
  data.csv   the data: a CSV file with a header row; every column is a feature, rows with empty values are dropped
  tol        tolerance for matching solutions: 0.01 for more than 1,000 rows, otherwise 0.1 (default 0.01)
  n_sub      run on a random subset of n_sub rows (default 0 = all rows, the original; runicon_plus.py does not use
             this, it uses the one-pass sample of runicon_sampler.py)
  stop       early stopping: stop after 3 to 10 passes, as soon as the Wilson interval of the confidence
             is within +/- stop points (default 0 = always 10 passes, the original)
  stats.csv  whole-file min and max written by runicon_sampler.py, so that a sample of a big file is scaled as the whole
             file (default: each column's own min and max, the original)
  --device   auto (default), cpu or cuda (see above)
  The optional arguments are read in this order: to give n_sub, also give tol; to give stats.csv, give tol, n_sub and stop.
  It prints the value of every pass, the pooled confidence, the "Mean value" (the confidence) and the time, and writes
  most_common_centroid.txt (normalised) and denormalized_most_common_centroid.txt (original units), the centres of the
  most common solution of the last pass, in the current folder.
  e.g. the original RUN-ICON at K = 4:              python runicon_engine.py 4 data.csv 0.01 0 0 --device cpu
       the same on the GPU, with the same results:  python runicon_engine.py 4 data.csv 0.01 0 0 --device cuda
Module use: from runicon_engine import run_job   (runicon_plus.py)
"""
import time, math, argparse
import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.stats import norm
from scipy._lib._util import rng_integers          # the call scipy's k-means++ uses for the first centre
try:
    import torch                                    # needed only for --device cuda
except ImportError:
    torch = None

TOT_N, N_RUNS, CAP, MIN_PASSES = 10, 100, 100, 3
Z = float(norm.ppf(1 - 0.025 / TOT_N))              # Wilson interval: 95% overall over up to 10 checks
if torch is not None:
    torch.backends.cuda.matmul.allow_tf32 = False   # true fp32 / fp64 arithmetic, no TensorFloat-32 shortcuts
    torch.backends.cudnn.allow_tf32 = False

def wilson(x, n):
    """Wilson interval for x successes in n runs: (centre, half-width), in %."""
    p = x / n
    c = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return 100 * c, 100 * h

# ---------------------------------------------------------------- CPU: the original code (scipy)
def kmeans_converged(X, K, rng, cap=CAP):
    """Same result as kmeans2(X, K, iter=cap, minit='++', rng=rng), with an exact early exit: once the labels repeat, the
    remaining Lloyd steps would return the same centres. Only the k-means++ start draws from rng."""
    code, label = kmeans2(X, K, iter=1, minit='++', rng=rng)
    for _ in range(cap - 1):
        code, new = kmeans2(X, code, iter=1, minit='matrix')
        if np.array_equal(new, label):
            break
        label = new
    return code, label

def one_pass_cpu(X, K, rng):
    """The 100 k-means++ runs of one pass, one after the other -> centres (100, K, d)."""
    return np.stack([kmeans_converged(X, K, rng)[0] for _ in range(N_RUNS)])

# ---------------------------------------------------------------- GPU: the same runs, 100 at once (PyTorch)
def draws(rng, n, K, R):
    """The random numbers of R consecutive k-means++ seedings, in scipy's order."""
    first = np.empty(R, dtype=np.int64); u = np.zeros((R, max(K - 1, 1)))
    for r in range(R):
        first[r] = rng_integers(rng, n)
        for i in range(K - 1):
            u[r, i] = rng.uniform()
    return first, u

def seed_kpp(X64, xx64, first, u, K):
    """k-means++ seeding of R runs at once, in fp64, as scipy's _kpp: centre i is the first point whose cumulative
    share of the squared distance to the nearest chosen centre reaches the run's uniform number."""
    R = first.shape[0]; n, d = X64.shape
    C = torch.empty((R, K, d), dtype=torch.float64, device=X64.device)
    C[:, 0] = X64[first]
    def d2(c):                                      # (R, n): squared distance of every point to one centre per run
        return (xx64[None, :] - 2.0 * (c @ X64.T) + (c * c).sum(1, keepdim=True)).clamp_min_(0.0)
    mind2 = d2(C[:, 0])
    for i in range(1, K):
        cumprobs = torch.cumsum(mind2 / mind2.sum(1, keepdim=True), 1)
        idx = torch.searchsorted(cumprobs, u[:, i - 1:i].contiguous()).squeeze(1).clamp_(max=n - 1)
        C[:, i] = X64[idx]
        if i < K - 1:
            mind2 = torch.minimum(mind2, d2(C[:, i]))
    return C

def lloyd(X, C):
    """Lloyd steps for R runs at once, as kmeans2(iter=100), each run stopping when its labels repeat.
    X: (n, d); C: (R, K, d) starting centres. Returns the final centres (R, K, d)."""
    R, K, d = C.shape; n = X.shape[0]; dev = X.device
    def assign(Cb):                                 # (r, n) index of the nearest centre
        r = Cb.shape[0]; flat = Cb.reshape(r * K, d)
        D = (flat * flat).sum(1)[None, :] - 2.0 * (X @ flat.T)          # |c|^2 - 2 x.c ; |x|^2 is the same for all c
        return D.view(n, r, K).argmin(2).T.contiguous()
    def update(L, Cb):                              # centre = mean of its points; an empty cluster keeps its centre
        r = Cb.shape[0]
        col = L.T + (torch.arange(r, device=dev) * K)[None, :]           # (n, r): column of each point's cluster
        oh = torch.zeros((n, r * K), dtype=X.dtype, device=dev).scatter_(1, col, 1.0)
        S = oh.T @ X                                                     # (r*K, d) sums, deterministic (no atomics)
        cnt = oh.sum(0)[:, None]
        return torch.where(cnt > 0, S / cnt.clamp_min(1.0), Cb.reshape(r * K, d)).view(r, K, d)
    final = torch.empty_like(C)
    act = torch.arange(R, device=dev)
    L_prev = assign(C); C = update(L_prev, C)
    for _ in range(1, CAP):
        L = assign(C); Cn = update(L, C)
        conv = (L == L_prev).all(1)
        if bool(conv.any()):                        # finished runs leave the batch
            final[act[conv]] = Cn[conv]
            keep = ~conv
            act, C, L_prev = act[keep], Cn[keep], L[keep]
            if act.numel() == 0:
                return final
        else:
            C, L_prev = Cn, L
    final[act] = C                                  # 100 steps reached
    return final

def one_pass_gpu(X64, xx64, Xp, K, rng, group):
    """The 100 k-means++ runs of one pass, `group` at a time on the GPU -> centres (100, K, d)."""
    first, u = draws(rng, X64.shape[0], K, N_RUNS)
    ft = torch.as_tensor(first, device=X64.device); ut = torch.as_tensor(u, device=X64.device)
    out = []
    for g in range(0, N_RUNS, group):
        C0 = seed_kpp(X64, xx64, ft[g:g + group], ut[g:g + group], K)
        out.append(lloyd(Xp, C0.to(Xp.dtype)))
    return torch.cat(out).to(torch.float64).cpu().numpy()

# ---------------------------------------------------------------- shared: counting, stopping, one K
def dominant(centr, tol):
    """The original count: greedy groups of runs whose centroid sums agree within tol -> (largest count, its run)."""
    s = centr.sum(1)
    M = (np.abs(s[:, None, :] - s[None, :, :]) < tol).all(2)
    claimed = np.zeros(len(s), bool); counts = np.zeros(len(s), np.int64)
    for i in range(len(s)):
        m = M[i] & ~claimed
        counts[i] = m.sum(); claimed |= m
        if counts.sum() >= N_RUNS:
            break
    i = int(counts.argmax())
    return int(counts[i]), i

def pick_device(device):
    """'auto' | 'cpu' | 'cuda' | 'cuda:N' -> 'cpu' or the CUDA device name."""
    has_gpu = torch is not None and torch.cuda.is_available()
    if device in (None, "auto"):
        return "cuda" if has_gpu else "cpu"
    if device.startswith("cuda") and not has_gpu:
        raise SystemExit("--device cuda: no NVIDIA GPU found (the CUDA build of PyTorch and an NVIDIA GPU are needed)")
    return device

def run_job(Xs, K, tol, stop_hw=3.0, seed=123, device=None, precision="fp64", n_sub=0, log=None, resume=None, force_group=None):
    """RUN-ICON(++) for one K on scaled rows Xs (numpy n x d). device: 'auto', 'cpu', 'cuda' or 'cuda:N'; precision:
    'fp64' (the default, RUN-ICON++) or 'fp32' (GPU only; not used by RUN-ICON++). Returns dict: conf (mean per-pass count, %), centre and half (Wilson interval, rounded
    to 0.1), passes, secs, counts (per pass), dom (dominant centres of the last pass, scaled units), rng_state (the state
    of the generator after the last pass), group (runs per group on the GPU, None on the CPU) and gpu_peak_mb (peak
    memory allocated on the GPU during the call, MiB; None on the CPU). force_group: runs per group on the GPU instead of
    the number chosen from the free memory (for testing that the group size does not change the results).
    resume: the result of an earlier call for the same K and data that stopped early; the remaining passes up to ten are
    then computed from where it stopped, with the same generator, so that the passes are those of an uninterrupted
    computation of ten passes; early stopping is not applied again."""
    t0 = time.time()
    dev = pick_device(device)
    rng = np.random.default_rng(seed)
    if 0 < n_sub < len(Xs):                         # random subset of rows (the same generator call on both devices)
        Xs = Xs[rng.choice(len(Xs), n_sub, replace=False)]
    if resume is not None:
        rng.bit_generator.state = resume["rng_state"]
        stop_hw = 0.0
    if dev == "cpu":
        X = np.ascontiguousarray(Xs, dtype=np.float64)
        one_pass = lambda: one_pass_cpu(X, K, rng)
    else:
        X64 = torch.as_tensor(np.ascontiguousarray(Xs, dtype=np.float64), device=dev)
        torch.cuda.reset_peak_memory_stats(torch.device(dev))    # the peak from here on, the rows included
        xx64 = (X64 * X64).sum(1)
        Xp = X64 if precision == "fp64" else X64.float()
        budget = 0.5 * torch.cuda.mem_get_info(torch.device(dev))[0]
        group = max(1, min(N_RUNS, int(budget // (3 * X64.shape[0] * K * Xp.element_size() + 1))))
        if force_group:
            group = max(1, min(N_RUNS, int(force_group)))
        one_pass = lambda: one_pass_gpu(X64, xx64, Xp, K, rng, group)
    if dev == "cpu":
        group = None
    counts = list(resume["counts"]) if resume is not None else []
    dom = resume.get("dom") if resume is not None else None
    secs0 = float(resume.get("secs", 0.0)) if resume is not None else 0.0
    while len(counts) < TOT_N:
        centr = one_pass()
        m, i = dominant(centr, tol)
        counts.append(m); dom = centr[i]
        if log: log(m)
        if stop_hw and len(counts) >= MIN_PASSES:  # early stopping
            if wilson(sum(counts), N_RUNS * len(counts))[1] <= stop_hw:
                break
    c, h = wilson(sum(counts), N_RUNS * len(counts))
    return dict(conf=sum(counts) / len(counts), half=round(h, 1), centre=round(c, 1), passes=len(counts),
                secs=round(secs0 + time.time() - t0, 1), counts=counts, dom=dom, rng_state=rng.bit_generator.state,
                group=group, gpu_peak_mb=(round(torch.cuda.max_memory_allocated(torch.device(dev)) / 2**20, 1)
                                          if dev != "cpu" else None))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("K", type=int, help="number of clusters to examine (recommended from 3 upwards)")
    ap.add_argument("file", metavar="data.csv", help="CSV file with a header row; every column is a feature")
    ap.add_argument("tol", nargs="?", type=float, default=1e-2,
                    help="tolerance for matching solutions (default 0.01; 0.1 for 1,000 rows or fewer)")
    ap.add_argument("n_sub", nargs="?", type=int, default=0,
                    help="random subset of n_sub rows (default 0 = all rows)")
    ap.add_argument("stop_hw", nargs="?", metavar="stop", type=float, default=0.0,
                    help="early stopping: stop once the confidence interval is within +/- stop points (default 0 = always 10 passes)")
    ap.add_argument("stats", nargs="?", metavar="stats.csv", default=None,
                    help="whole-file min and max from runicon_sampler.py (default: each column's own min and max)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="auto: the GPU if one is found, else the CPU (default); cpu: the original code; cuda: the GPU")
    a = ap.parse_args()
    t0 = time.time()
    df = pd.read_csv(a.file).dropna()
    feature = df.to_numpy()
    if a.stats:
        st = pd.read_csv(a.stats).set_index("feature").loc[list(df.columns)]
        x_min, x_max = st["min"].to_numpy(float), st["max"].to_numpy(float)
        print(f"Scaling with the whole-file min/max from {a.stats} ({int(st['rows_in_file'].iloc[0]):,} rows)")
    else:
        x_min, x_max = feature.min(axis=0), feature.max(axis=0)
    x_span = np.where(x_max > x_min, x_max - x_min, 1.0)
    X = (feature - x_min) / x_span
    dev = pick_device(a.device)
    prec = "fp64"
    print(f"device: {'CPU (the original code)' if dev == 'cpu' else torch.cuda.get_device_name(0)} | precision {prec}")
    if 0 < a.n_sub < len(X):
        print(f"running on a random subset of {a.n_sub} of {len(X)} rows")
    r = run_job(X, a.K, a.tol, a.stop_hw, device=dev, precision=prec, n_sub=a.n_sub, log=print)
    if a.stop_hw and r["passes"] < TOT_N:
        print(f"early stopping: stopped after {r['passes']} passes (CI half-width {r['half']:.1f} <= {a.stop_hw})")
    np.savetxt("most_common_centroid.txt", r["dom"], fmt="%f", delimiter=",", comments="")
    print("Centroid with the highest occurrence frequency saved to most_common_centroid.txt.")
    np.savetxt("denormalized_most_common_centroid.txt", x_min + r["dom"] * x_span, fmt="%.3f", delimiter=",", comments="")
    print("Denormalized centroids saved to denormalized_most_common_centroid.txt.")
    print(f"Passes used: {r['passes']} | pooled CDI = {r['centre']:.1f}% +/- {r['half']:.1f}")
    print("Mean value = ", r["conf"])
    print(f"For {a.K} clusters. Elapsed time: {time.time() - t0:.4f} seconds.")

if __name__ == "__main__":
    main()
