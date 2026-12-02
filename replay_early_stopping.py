"""Replays early stopping on the logged passes of runs with ten passes (no new computation), as in the paper.

Run RUN-ICON++ with --stop 0, so that every candidate receives ten passes; its results file
(<workdir>/results_<name>.csv) logs the per-pass counts and the time of every candidate. The passes of a candidate are
computed one after the other from one generator, and early stopping only ends this sequence, so the first p passes of
a candidate that stops early are the first p of its ten logged passes. This script applies the rule of runicon_plus.py
to them:
  1. a candidate stops after the first pass p >= 3 at which the Wilson half-width of its pooled recurrence is at most
     h* percentage points; otherwise it receives ten passes;
  2. completion step: RUN-ICON's rule is applied to the passes computed; every candidate that stopped early, has
     U <= 30% and a recurrence of at least that of the selected candidate minus h* is completed to ten passes; this is
     repeated until no such candidate is left (--no-completion leaves this step out).
and compares the decision with that of ten passes.

Usage:  python replay_early_stopping.py RESULTS [RESULTS ...] [--stop 1 2 3 5] [--no-completion]
        RESULTS   a results_<name>.csv file of runicon_plus.py, or its --workdir folder
        --stop    one or more values of h*, as in runicon_plus.py (default 3)
Prints, per file and h*, the K with ten passes and with early stopping, the mean number of passes per candidate, the
computing time saved (as a share of the time of the ten passes), the number of candidates whose eligibility (U <= 30%)
differs from that with ten passes and the candidates completed; then the totals over all files, with the median,
smallest and largest time saved, as in one group of the early-stopping table of the paper.
"""
import os, glob, argparse
import numpy as np
import pandas as pd
from runicon_engine import wilson, TOT_N, N_RUNS, MIN_PASSES

U_MAX = 30.0


def stats(c):
    """Mean and U (%) of per-pass counts c."""
    return sum(c) / len(c), (100.0 * (max(c) - min(c)) / max(c) if max(c) else 0.0)


def decide(st):
    """RUN-ICON's rule on {K: (mean, U)}: the highest mean among U <= 30%, ties to the smaller K; None if none."""
    ok = [K for K, (m, U) in st.items() if U <= U_MAX]
    if not ok:
        return None
    best = max(st[K][0] for K in ok)
    return min(K for K in ok if st[K][0] == best)


def passes(counts, h):
    """Number of passes of a candidate with early stopping at half-width h (0 = always ten)."""
    if h:
        for p in range(MIN_PASSES, len(counts) + 1):
            if wilson(sum(counts[:p]), N_RUNS * p)[1] <= h:
                return p
    return len(counts)


def replay(full, secs, h, complete=True):
    """full: {K: the ten logged per-pass counts}; secs: {K: time of the ten passes}. -> dict of the replay at h."""
    used = {K: passes(c, h) for K, c in full.items()}
    state = lambda: {K: stats(full[K][:used[K]]) for K in full}
    completed = []
    if h and complete:
        while True:
            st = state(); k = decide(st)
            if k is None:
                break
            need = [K for K in sorted(full) if used[K] < len(full[K]) and st[K][1] <= U_MAX and st[K][0] >= st[k][0] - h]
            if not need:
                break
            for K in need:
                used[K] = len(full[K]); completed.append(K)
    st, ten = state(), {K: stats(c) for K, c in full.items()}
    total = sum(secs.values())
    return dict(k=decide(st), k10=decide(ten), passes=sum(used.values()) / len(used),
                work=(sum(secs[K] * used[K] / len(full[K]) for K in full) / total) if total else 1.0,
                elig=sum((st[K][1] <= U_MAX) != (ten[K][1] <= U_MAX) for K in full), completed=completed)


def load(path):
    """-> (name, {K: counts}, {K: secs}) from a results file of runicon_plus.py (or the one in a --workdir folder)."""
    if os.path.isdir(path):
        found = glob.glob(os.path.join(path, "results_*.csv"))
        if len(found) != 1:
            raise SystemExit(f"{path}: expected one results_*.csv, found {len(found)}")
        path = found[0]
    df = pd.read_csv(path)
    full = {int(r["K"]): [int(v) for v in str(r["counts"]).split()] for _, r in df.iterrows()}
    secs = {int(r["K"]): float(r["secs"]) for _, r in df.iterrows()}
    short = [K for K, c in full.items() if len(c) != TOT_N]
    if short:
        raise SystemExit(f"{path}: K = {short} do not have ten passes; replay needs a run with --stop 0")
    return os.path.splitext(os.path.basename(path))[0].replace("results_", "", 1), full, secs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", help="results_<name>.csv files of runs with --stop 0, or their --workdir folders")
    ap.add_argument("--stop", type=float, nargs="+", default=[3.0], help="h* in percentage points, one or more values (default 3)")
    ap.add_argument("--no-completion", action="store_true", help="leave out the completion step")
    a = ap.parse_args()
    runs = [load(p) for p in a.results]
    for h in a.stop:
        print(f"\nh* = {h:g}" + (" without the completion step" if a.no_completion else ", with the completion step"))
        print(f"  {'data set':40s} {'K (10)':>6s} {'K (es)':>6s} {'passes':>7s} {'saved %':>8s} {'elig.':>6s}  completed")
        res, n_cand = [], 0
        for name, full, secs in runs:
            r = replay(full, secs, h, complete=not a.no_completion); res.append(r); n_cand += len(full)
            print(f"  {name:40s} {str(r['k10']):>6s} {str(r['k']):>6s} {r['passes']:7.1f} {100 * (1 - r['work']):8.1f} {r['elig']:6d}  "
                  f"{r['completed'] or '-'}" + ("   <- decision changed" if r["k"] != r["k10"] else ""))
        work = [r["work"] for r in res]
        mean_passes = sum(r["passes"] * len(full) for r, (_, full, _) in zip(res, runs)) / n_cand
        print(f"  all {len(runs)} data sets, {n_cand} candidates: decisions changed {sum(r['k'] != r['k10'] for r in res)}, "
              f"mean passes per candidate {mean_passes:.1f}, time saved median {100 * (1 - float(np.median(work))):.0f}% "
              f"(smallest {100 * (1 - max(work)):.0f}%, largest {100 * (1 - min(work)):.0f}%), "
              f"eligibility differs for {sum(r['elig'] for r in res)}, completed {sum(len(r['completed']) for r in res)}")


if __name__ == "__main__":
    main()
