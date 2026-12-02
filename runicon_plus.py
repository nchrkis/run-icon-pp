"""RUN-ICON++: RUN-ICON's selection of the number of clusters K for a CSV file of any size.

WHAT IT COMPUTES. RUN-ICON (Christakis and Drikakis, Mathematics 2023, 11, 3063) runs k-means++ 100 times per pass and
ten passes for every candidate K, counts in every pass the runs that reach the same solution (the dominant group), and
selects the K with the highest mean recurrence among the candidates whose per-pass counts vary by at most 30% (U <= 30%).
RUN-ICON++ computes the same quantities and applies the same rule:
  - on all rows, when they fit on the GPU (at most M_mem rows, below);
  - otherwise on a uniform random sample of M_mem rows, the largest the GPU holds. RUN-ICON on the sample, RUN-ICON(M),
    is not the same quantity as RUN-ICON on all rows, RUN-ICON(N): a recurrence tends to rise with the number of rows.
    RUN-ICON(M) can therefore select another K than RUN-ICON(N).
  Like RUN-ICON, the answer is the K at which k-means++ has its most reproducible solution. It does not test whether the
  clusters are real: a recurring solution is not by itself evidence of clusters.

HOW (three techniques):
  1. One pass over the file (runicon_sampler.bottom_k). The file is read once in chunks. Columns that hold no numbers
     and rows with a missing or non-numeric value are left out and counted. Every row receives a seeded random key,
     and the pass keeps the (at most) M_mem rows with the smallest keys, a uniform random sample (bottom-k sampling);
     samples of different sizes from the same seed are nested, so that a smaller M_mem gives a part of the same
     sample. The pass also records the minimum and maximum of every column over all rows, so that the sample is
     scaled as RUN-ICON would scale the whole file. Memory: about 1.25 times the sample, and one chunk; the file never
     has to fit in memory. The pass is saved in --workdir and reused when the same file is run again.
  2. The GPU engine (runicon_engine.run_job). The 100 k-means++ runs of a pass are computed at once on an NVIDIA GPU,
     with the same random numbers as SciPy's k-means++, in 64-bit arithmetic; the engine reproduced the per-pass
     counts of the reference implementation on every input compared. Without a GPU the same engine runs on the CPU
     with SciPy, several candidates in parallel (--lanes).
  3. Early stopping (--stop, on by default). From the third pass on, the passes of a candidate end as soon as the Wilson
     interval of its pooled recurrence is within +/- h* points (default 3). Only candidates near 0% or 100% end early;
     the others receive RUN-ICON's ten passes. Before the decision, every candidate that stopped early and could
     decide it, that is, every such candidate with U <= 30% whose recurrence is at least that of the selected one minus
     h*, is completed to ten passes (from where it stopped, with the same generator), and the decision is taken again,
     until no such candidate is left. U over fewer passes is never larger than over ten, so a candidate that is not
     eligible after it stopped would not be eligible with ten passes either. --stop 0 turns the rule off.
  Decision: RUN-ICON's rule on the candidates computed. When several eligible candidates have the same recurrence
  (mostly 100% in every pass), the smaller K is returned and the candidates at 100% are listed; when no candidate has
  U <= 30%, no K is returned. The margin over the next eligible candidate is reported.

M_mem. One GPU holds the whole sample; the engine needs b(d, K) = max(16d, 8d + 16K + 8) + 8 bytes per row at its
  peak (measured), so M_mem = floor(0.9 x free memory of the GPU / b(d, Kmax)), with 10% headroom. On the CPU engine,
  M_mem = half of the available RAM / (16d + 8). M_mem is rounded down to two significant digits, so that small
  changes in the free memory give the same sample; it still depends on the hardware and on its load. It is printed and
  saved, and --max-rows N fixes it (e.g. to reproduce a run on another machine).

Usage:  python runicon_plus.py data.csv [options]
  data.csv        a CSV file with a header row, of any size; every kept column is a feature
  --kmin, --kmax  the candidates K (default 3 to 10)
  --max-rows      M_max, the rows kept by the pass: auto (default, M_mem) or a number; a file with fewer rows is
                  processed in full
  --seed          seed of the sample (default 123)
  --kmeans-seed   seed of the k-means++ runs (default 123)
  --tol           RUN-ICON's tolerance for matching solutions: auto (0.1 for a file of at most 1,000 rows, else 0.01)
                  or a number
  --stop          early stopping h* in points (default 3; 0 = always ten passes)
  --drop-cols     columns to leave out, separated by commas (an ID or a label column)
  --chunk         rows read at a time during the pass (default 200,000; 50,000 to 100,000 for hundreds of columns)
  --device        auto (default: the GPU if one is found, else the CPU), cpu or cuda
  --gpus          GPUs to use, e.g. 0 or 0,1 (default: all; one candidate per GPU at a time, largest K first)
  --lanes         CPU engine: candidates computed in parallel (default: the number of cores, at most the candidates)
  --workdir       folder for the sample, the results and the centres (default runicon_work)
  e.g.  python runicon_plus.py data.csv --kmin 3 --kmax 12
        python runicon_plus.py big.csv --kmin 3 --kmax 20 --chunk 100000 --gpus 0,1
Output: one line per candidate as it finishes (per-pass counts, mean recurrence, U, passes, time) and the answer on the
  last line. In --workdir: results_<name>.csv (one row per candidate; a rerun of the same command skips the candidates
  in it), summary_<name>.json (settings, the pass, the decision), centres_<name>/K<k>.csv (the centres of the dominant
  solution of the last pass of every candidate, in the original units) and pool_<name>.npz (the pass).
"""
import os, sys, time, json, math, argparse, queue, threading, subprocess
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")       # torch's GPU numbers = nvidia-smi's
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from runicon_sampler import bottom_k
from runicon_engine import run_job, torch, TOT_N            # torch is None when PyTorch is not installed (CPU only)

U_MAX = 30.0          # RUN-ICON's uncertainty threshold, %
PASS_KEYS = ("file", "size", "mtime", "sampler", "seed", "max_rows", "chunk", "drop_cols")   # settings that define the pass
RUN_KEYS = ("tol", "stop", "kmeans_seed", "engine")                                     # settings that define the runs


def now():
    return time.strftime("%H:%M:%S")


def dur(sec):
    return f"{sec:.0f} s" if sec < 90 else (f"{sec / 60:.1f} min" if sec < 5400 else f"{sec / 3600:.1f} h")


def peak_mb():
    """Peak resident memory of this process in MB (needs psutil; None without it)."""
    try:
        import psutil
        m = psutil.Process().memory_info()
        return round(getattr(m, "peak_wset", m.rss) / 2**20, 1)
    except Exception:
        return None


def cap_gpu_budget():
    """Under Windows (WDDM), torch reports more free device memory than is physically free when other programs use the
    GPU. The engine sizes its groups of runs by that figure, so it is capped at the free memory reported by nvidia-smi
    minus 300 MiB. Without nvidia-smi nothing changes. The group size does not change the results."""
    if torch is None or not torch.cuda.is_available():
        return
    orig = torch.cuda.mem_get_info

    def capped(device=None):
        free, total = orig(device)
        try:
            idx = torch.device(device).index if device is not None else torch.cuda.current_device()
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(idx or 0)],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            if out.isdigit():
                free = max(0, min(free, (int(out) - 300) * 2**20))
        except Exception:
            pass
        return free, total
    torch.cuda.mem_get_info = capped


def resolve_engine(device, gpus):
    """-> ('cpu' | 'cuda', description, manifest tag 'cpu' | 'fp64', CUDA devices)"""
    if device in ("auto", "cuda"):
        if torch is not None and torch.cuda.is_available():
            ids = list(range(torch.cuda.device_count())) if gpus in (None, "", "all") else [int(g) for g in gpus.split(",")]
            devs = [f"cuda:{i}" for i in ids]
            names = ", ".join(f"{d} {torch.cuda.get_device_name(i)}" for d, i in zip(devs, ids))
            return "cuda", f"{len(devs)} GPU(s) ({names}), 64-bit", "fp64", devs
        if device == "cuda":
            sys.exit("--device cuda: no CUDA device found (the CUDA build of PyTorch and an NVIDIA GPU are needed)")
    return "cpu", "CPU (SciPy, 64-bit)", "cpu", []


def bytes_per_row(d, kmax):
    """Peak memory of the GPU engine per row of the sample, in 64-bit arithmetic: the rows and their squared norms
    (8d + 8 bytes) and the working arrays of one run (16K + 8), or a transient copy when the norms are computed
    (16d + 8); fitted to measured peaks (within 0.3% at 10^6 rows)."""
    return max(16 * d, 8 * d + 16 * kmax + 8) + 8


def two_digits(m):
    """m rounded down to two significant digits (e.g. 8,864,836 -> 8,800,000)."""
    if m < 100:
        return int(m)
    e = 10 ** (int(math.floor(math.log10(m))) - 1)
    return int(m // e * e)


def m_mem(engine, devices, d, kmax):
    """The largest sample the engine holds, rounded down to two significant digits: on the GPU, 90% of the free memory
    of the GPU with the least free memory divided by bytes_per_row; on the CPU, half of the available RAM divided by
    16d + 8 bytes."""
    return two_digits(_m_mem(engine, devices, d, kmax))


def _m_mem(engine, devices, d, kmax):
    if engine == "cuda":
        free = min(torch.cuda.mem_get_info(torch.device(dev))[0] for dev in devices)
        return int(0.9 * free // bytes_per_row(d, kmax))
    try:
        import psutil
        avail = psutil.virtual_memory().available
    except Exception:
        avail = 8 * 2**30
    return int(0.5 * avail // (16 * d + 8))


def numeric_columns(path, drop):
    """Number of columns the pass will keep (as runicon_sampler.bottom_k decides on its first chunk)."""
    df = pd.read_csv(path, nrows=2000, na_values=["?"], low_memory=False).drop(columns=drop, errors="ignore")
    num = df.apply(pd.to_numeric, errors="coerce")
    return int(sum(np.isfinite(num[c].to_numpy(float)).any() for c in df.columns))


def u_of(counts):
    """RUN-ICON's uncertainty U: the range of the per-pass counts as a share of the largest count, in %."""
    return 100.0 * (max(counts) - min(counts)) / max(counts) if max(counts) else 0.0


def candidate_row(K, r, where, completed=False):
    c = r["counts"]
    return dict(K=K, counts=" ".join(map(str, c)), mean=r["conf"], U=u_of(c), passes=r["passes"], centre=r["centre"],
                half=r["half"], secs=r["secs"], device=where, group=r.get("group"), gpu_peak_mb=r.get("gpu_peak_mb"),
                completed=bool(completed))


def decide(rows):
    """RUN-ICON's rule on the candidates computed. rows: dicts with K, mean, U (one per candidate).
    -> dict(k, mean, U, runner_up (K, mean, U) or None, margin, eligible, at_100, highest (when no K))"""
    at_100 = sorted(r["K"] for r in rows if r["mean"] >= 100.0)
    elig = sorted((r for r in rows if r["U"] <= U_MAX), key=lambda r: (-r["mean"], r["K"]))     # highest mean, then smaller K
    if not elig:
        top = max(rows, key=lambda r: (r["mean"], -r["K"]))
        return dict(k=None, eligible=[], at_100=at_100, highest=dict(K=top["K"], mean=top["mean"], U=top["U"]))
    best, runner = elig[0], (elig[1] if len(elig) > 1 else None)
    return dict(k=best["K"], mean=best["mean"], U=best["U"], eligible=[r["K"] for r in elig], at_100=at_100,
                runner_up=(dict(K=runner["K"], mean=runner["mean"], U=runner["U"]) if runner else None),
                margin=(round(best["mean"] - runner["mean"], 1) if runner else None))


def _cpu_candidate(args):
    """One candidate on the CPU in a worker process: the scaled sample is read from the .npy file of the work folder.
    resume: None, or an earlier result of the candidate that stopped early (completed to ten passes)."""
    sample_path, K, tol, stop, seed, resume = args
    X = np.load(sample_path, mmap_mode="r")
    return K, run_job(np.asarray(X), K, tol, stop, seed=seed, device="cpu", resume=resume)


def to_complete(rows, stop):
    """The candidates that stopped early and could decide: U <= 30% and a recurrence of at least that of the selected
    candidate minus stop (h*). rows: dicts with K, mean, U, passes. -> (list of K, decision)"""
    dec = decide(rows)
    if not stop or dec["k"] is None:
        return [], dec
    return [r["K"] for r in rows if r["passes"] < TOT_N and r["U"] <= U_MAX and r["mean"] >= dec["mean"] - stop], dec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", metavar="data.csv", help="CSV file with a header row, of any size")
    ap.add_argument("--kmin", type=int, default=3, help="smallest candidate K (default 3)")
    ap.add_argument("--kmax", type=int, default=10, help="largest candidate K (default 10)")
    ap.add_argument("--max-rows", default="auto", help="M_max, rows kept by the pass: auto (M_mem, default) or a number")
    ap.add_argument("--seed", type=int, default=123, help="seed of the sample (default 123)")
    ap.add_argument("--kmeans-seed", type=int, default=123, help="seed of the k-means++ runs (default 123)")
    ap.add_argument("--tol", default="auto", help="tolerance for matching solutions: auto (0.1 for at most 1,000 rows, else 0.01) or a number")
    ap.add_argument("--stop", type=float, default=3.0, help="early stopping h* in points (default 3; 0 = always ten passes)")
    ap.add_argument("--drop-cols", default="", help="comma-separated columns to leave out (e.g. an ID or a label column)")
    ap.add_argument("--chunk", type=int, default=200_000, help="rows read at a time during the pass (default 200000)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="auto: the GPU if one is found, else the CPU (default)")
    ap.add_argument("--gpus", default="all", help="GPUs to use, e.g. 0 or 0,1 (default: all)")
    ap.add_argument("--lanes", type=int, default=None, help="CPU engine: candidates in parallel (default: the number of cores)")
    ap.add_argument("--workdir", default="runicon_work", help="folder for the sample and the results (default runicon_work)")
    a = ap.parse_args()
    if a.kmax < a.kmin or a.kmin < 2:
        ap.error("--kmin must be at least 2 and --kmax at least --kmin")
    if a.max_rows != "auto" and not (a.max_rows.isdigit() and int(a.max_rows) > 0):
        ap.error("--max-rows must be auto or a positive number")

    engine, engine_txt, engine_tag, devices = resolve_engine(a.device, a.gpus)
    if engine == "cuda":
        cap_gpu_budget()
    os.makedirs(a.workdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.file))[0]
    ks = list(range(a.kmin, a.kmax + 1))
    drop = [c for c in a.drop_cols.split(",") if c]
    T0 = time.time()
    d0 = numeric_columns(a.file, drop)
    mmem = m_mem(engine, devices, d0, a.kmax)
    a.max_rows = mmem if a.max_rows == "auto" else int(a.max_rows)

    # 1. one pass over the file, saved with a manifest of the settings that define it; reused by a rerun
    manifest = dict(file=os.path.abspath(a.file), size=os.path.getsize(a.file), mtime=os.path.getmtime(a.file), sampler="bottom-k", seed=a.seed,
                    max_rows=a.max_rows, chunk=a.chunk, drop_cols=drop)
    man_path, pool_path = os.path.join(a.workdir, f"manifest_{stem}.json"), os.path.join(a.workdir, f"pool_{stem}.npz")
    old = json.load(open(man_path)) if os.path.exists(man_path) else None
    if old is not None:
        diff = [k for k in PASS_KEYS if old.get(k) != manifest[k]]
        if diff:
            sys.exit(f"{a.workdir} holds a pass over the file with other settings ({', '.join(diff)}); use another --workdir")
    print(f"[{now()}] RUN-ICON++ on {a.file}: K = {a.kmin}..{a.kmax}, M_max = {a.max_rows:,} (M_mem = {mmem:,} for {d0} columns), sample seed {a.seed}, "
          f"k-means++ seed {a.kmeans_seed} | engine: {engine_txt}", flush=True)
    pass_peak = None                                                    # peak memory of the process after the pass, MB
    if old is not None and os.path.exists(pool_path):
        z = np.load(pool_path, allow_pickle=True)
        pool, names, lo, hi, seen = z["pool"], list(z["names"]), z["lo"], z["hi"], int(z["seen"])
        info = dict(dropped_rows=int(z["dropped_rows"]), dropped_cols=list(z["dropped_cols"]))
        print(f"pass over the file reused from {pool_path}: {seen:,} rows x {len(names)} columns, sample of {len(pool):,} rows")
    else:
        pool, names, lo, hi, seen, info = bottom_k(a.file, a.max_rows, a.seed, a.chunk, drop_cols=drop)
        np.savez(pool_path + ".tmp.npz", pool=pool, names=np.array(names, dtype=object), lo=lo, hi=hi, seen=seen,
                 dropped_rows=info["dropped_rows"], dropped_cols=np.array(info["dropped_cols"], dtype=object),
                 positions=info["positions"])                       # the row numbers of the sample in the file
        info = dict(dropped_rows=info["dropped_rows"], dropped_cols=info["dropped_cols"])
        os.replace(pool_path + ".tmp.npz", pool_path)
        pass_peak = peak_mb()
        print(f"[{now()}] pass over the file: {seen:,} rows x {len(names)} columns read in {dur(time.time() - T0)}; "
              f"sample of {len(pool):,} rows" + (f"; peak memory {pass_peak} MB" if pass_peak else ""), flush=True)
    t_pass = time.time() - T0
    whole = len(pool) >= seen                                           # the file fits the sample: RUN-ICON on all rows
    tol = float(a.tol) if a.tol != "auto" else (0.1 if seen <= 1000 else 0.01)
    span = np.where(hi > lo, hi - lo, 1.0)
    X = (pool - lo) / span; del pool                                    # scaled with the whole-file range
    runs = dict(tol=tol, stop=a.stop, kmeans_seed=a.kmeans_seed, engine=engine_tag)
    if old is not None:
        diff = [k for k in RUN_KEYS if k in old and old[k] != runs[k]]
        if diff:
            sys.exit(f"{a.workdir} holds results with other settings ({', '.join(diff)}: {[old[k] for k in diff]}); use another --workdir")
    json.dump(dict(manifest, **runs), open(man_path, "w"), indent=1)

    # resume: candidates already in the results file are skipped; the generator state of every candidate that
    # stopped early is kept in state_<name>.json, so that it can be completed to ten passes from where it stopped
    res_csv = os.path.join(a.workdir, f"results_{stem}.csv")
    st_path = os.path.join(a.workdir, f"state_{stem}.json")
    if os.path.exists(res_csv) and "completed" not in pd.read_csv(res_csv, nrows=1).columns:
        sys.exit(f"{res_csv} was written by an earlier version of this script; use another --workdir")
    done = set(pd.read_csv(res_csv)["K"]) if os.path.exists(res_csv) else set()
    states ={int(k): v for k, v in json.load(open(st_path)).items()} if os.path.exists(st_path) else {}
    jobs = [K for K in sorted(ks, reverse=True) if K not in done]      # largest K first: the longest candidates
    cdir = os.path.join(a.workdir, f"centres_{stem}"); os.makedirs(cdir, exist_ok=True)
    lanes = max(1, min(a.lanes or os.cpu_count() or 1, max(1, len(jobs))))
    lock = threading.Lock(); counter = [0]; t1 = time.time()
    print(f"[{now()}] RUN-ICON on {'all' if whole else 'the sample of'} {len(X):,} rows{'' if whole else f' of {seen:,}'}: "
          f"{len(jobs)} candidate(s)" + (f" ({len(ks) - len(jobs)} already in {res_csv})" if len(ks) > len(jobs) else "")
          + f" | tolerance {tol} | early stopping " + (f"at h* = {a.stop:g} points" if a.stop else "off") + " | "
          + (f"one candidate per GPU at a time ({len(devices)})" if engine == "cuda" else f"{lanes} candidate(s) at a time on the CPU"), flush=True)

    def finished(K, r, where, completed, total):
        row = candidate_row(K, r, where, completed)
        with lock:
            pd.DataFrame([row]).to_csv(res_csv, mode="a", header=not os.path.exists(res_csv), index=False)
            pd.DataFrame(lo + r["dom"] * span, columns=names).to_csv(os.path.join(cdir, f"K{K}.csv"), index=False)
            if r["passes"] < TOT_N:
                states[K] = dict(counts=list(r["counts"]), secs=r["secs"], rng_state=r["rng_state"])
            else:
                states.pop(K, None)
            json.dump({str(k): v for k, v in states.items()}, open(st_path, "w"))
            counter[0] += 1
            print(f"  [{now()}] K = {K:>2}: {row['counts']} | mean {row['mean']:.1f}%, U {row['U']:.1f}%, {row['passes']} passes"
                  + (" (completed to ten passes)" if completed else (" (stopped early)" if row["passes"] < TOT_N else ""))
                  + f", {dur(row['secs'])} on {where} | {counter[0]}/{total} done", flush=True)

    def run_all(todo, resume):
        """Compute the candidates in todo (largest K first); resume: K -> earlier result to complete, or empty."""
        counter[0] = 0
        n = len(todo)
        if engine == "cuda":
            q = queue.Queue(); [q.put(K) for K in todo]

            def worker(dev):
                while True:
                    try:
                        K = q.get_nowait()
                    except queue.Empty:
                        return
                    with torch.cuda.device(dev):
                        torch.cuda.empty_cache()                        # cached blocks would hide free memory from nvidia-smi
                    r = run_job(X, K, tol, a.stop, seed=a.kmeans_seed, device=dev, precision="fp64", resume=resume.get(K))
                    finished(K, r, dev, K in resume, n)
            th = [threading.Thread(target=worker, args=(dev,)) for dev in devices]
            [t.start() for t in th]; [t.join() for t in th]
        elif lanes == 1 or n == 1:
            for K in todo:
                finished(K, run_job(X, K, tol, a.stop, seed=a.kmeans_seed, device="cpu", resume=resume.get(K)), "CPU", K in resume, n)
        elif n:
            sample_path = os.path.join(a.workdir, f"sample_{stem}.npy"); np.save(sample_path, X)
            for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[v] = "1"                                     # one thread per lane in the worker processes
            with ProcessPoolExecutor(max_workers=min(lanes, n)) as ex:
                for K, r in ex.map(_cpu_candidate, [(sample_path, K, tol, a.stop, a.kmeans_seed, resume.get(K)) for K in todo]):
                    finished(K, r, "CPU", K in resume, n)
            os.remove(sample_path)

    def current_rows():
        d = pd.read_csv(res_csv).drop_duplicates("K", keep="last").set_index("K").sort_index()
        return d, [dict(K=int(K), mean=float(r["mean"]), U=float(r["U"]), passes=int(r["passes"])) for K, r in d.iterrows()
                   if a.kmin <= K <= a.kmax]

    run_all(jobs, {})
    # completion step of early stopping: the candidates that stopped early and could decide are completed to ten passes
    completed_ks = []
    d, rows = current_rows()
    need, dec = to_complete(rows, a.stop)
    while need:
        print(f"[{now()}] completing to ten passes, before the decision: K = {', '.join(map(str, need))}", flush=True)
        resume = {}
        for K in need:
            if K in states:
                resume[K] = dict(states[K], dom=None)
            else:                                                       # no saved state: recompute the candidate
                resume[K] = dict(counts=[], secs=0.0, rng_state=np.random.default_rng(a.kmeans_seed).bit_generator.state)
        run_all(sorted(need, reverse=True), resume)
        completed_ks += need
        d, rows = current_rows()
        need, dec = to_complete(rows, a.stop)
    t_runs = time.time() - t1

    # decision: RUN-ICON's rule on all candidates in the results file
    rows = [dict(K=r["K"], mean=r["mean"], U=r["U"]) for r in rows]
    dec = decide(rows)
    print(f"\n  candidates: " + ", ".join(f"K={r['K']} {r['mean']:.1f}% (U {r['U']:.0f}%)" for r in rows))
    notes = []
    if not whole:
        notes.append(f"computed on a sample of {len(X):,} of {seen:,} rows{', the largest the engine holds' if a.max_rows == mmem else ''} (RUN-ICON(M), an "
                     f"approximation of RUN-ICON on all rows)")
    if dec["k"] is None:
        h = dec["highest"]
        answer = f"no K selected: no candidate with U <= {U_MAX:.0f}% (highest recurrence K = {h['K']} at {h['mean']:.1f}%, U {h['U']:.1f}%)"
    else:
        r2 = dec["runner_up"]
        answer = f"K = {dec['k']} | recurrence {dec['mean']:.1f}%, U {dec['U']:.1f}%"
        if r2:
            answer += f" | next eligible K = {r2['K']} at {r2['mean']:.1f}% (margin {dec['margin']:.1f} points)"
        if len(dec["at_100"]) > 1:
            notes.append(f"K = {', '.join(map(str, dec['at_100']))} all reached 100% in every pass; the recurrence cannot separate "
                         f"them and the smaller K is returned (this also happens on data without clusters)")
    if completed_ks:
        notes.append(f"early stopping: K = {', '.join(map(str, sorted(completed_ks)))} completed to ten passes before the decision")
    notes.append("the answer is the K at which k-means++ has its most reproducible solution; it does not test whether the clusters are real")
    for n in notes:
        print(f"  note: {n}")
    summary = dict(manifest, **runs, kmin=a.kmin, kmax=a.kmax, m_mem=mmem, completed_to_ten_passes=sorted(completed_ks), rows=int(seen), cols=len(names), sample_rows=int(len(X)), whole_file=bool(whole),
                   dropped=info, pass_secs=round(t_pass, 1), runs_secs=round(t_runs, 1), gpu_or_cpu_secs_summed=float(d["secs"].sum()),
                   pass_peak_mb=pass_peak, peak_mb=peak_mb(), devices=devices or ["cpu"], candidates=[dict(K=int(K), **{c: (r[c].item() if hasattr(r[c], "item") else r[c]) for c in d.columns}) for K, r in d.iterrows()],
                   decision=dec, answer=answer)
    json.dump(summary, open(os.path.join(a.workdir, f"summary_{stem}.json"), "w"), indent=1, default=str)
    print(f"\n[{now()}] {answer} | {seen:,} rows x {len(names)} columns, {'all rows' if whole else f'sample of {len(X):,}'} | "
          f"total {dur(time.time() - T0)} (pass {dur(t_pass)}, candidates {dur(t_runs)}) | results in {res_csv}", flush=True)


if __name__ == "__main__":
    main()
