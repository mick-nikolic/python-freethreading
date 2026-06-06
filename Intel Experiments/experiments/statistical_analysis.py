"""
Statistical significance analysis for all three experiments (Intel Core i7-13700 (Raptor Lake)).

Runs each experiment with N_RUNS=10 repetitions and performs:

  Exp 1: Shapiro-Wilk normality test on imperative observed counts, then
         Welch's t-test (two-sample: imp_results vs [expected]*N_RUNS) or
         Mann-Whitney U if non-normal.  Cohen's d at each thread count.

  Exp 2: Pairwise Welch's t-tests at each thread count:
           FP vs fine-lock wall times
           FP vs coarse-lock wall times
         Cohen's d for each pair.

  Exp 3 (single-stage): Pairwise Welch's t-tests at each thread count:
           lock vs indexed, lock vs writer, indexed vs writer.
         Cohen's d for each pair.

  Exp 3 (two-stage): Same pairwise tests as single-stage.

Output: one table per comparison group, columns:
  Threads | Mean A | Mean B | t-stat | p-value | Cohen's d | Significant

Run from the freethreading_python/ directory:
    python -m "AMD Experiments".experiments.statistical_analysis
"""

import os
import sys
import math
import time
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import stats as sp

from ..config import THREAD_COUNTS, N_ITEMS, N_RUNS, ALL_CORES
from ..workload import compute_item, compute_chunk_stats
from ..monads import Writer, merge_writers
from .exp_1_race_detection import run_imperative, ITERATIONS


# ── Statistical helpers ──────────────────────────────────────────────────────

def cohen_d(a, b):
    """Pooled-SD Cohen's d.  If one sample has zero variance use the other's SD."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    if n1 + n2 - 2 == 0:
        return 0.0
    sp_val = math.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))
    if sp_val == 0:
        return 0.0
    return float((a.mean() - b.mean()) / sp_val)


def welch_t(a, b):
    return sp.ttest_ind(a, b, equal_var=False)


def mann_whitney(a, b):
    return sp.mannwhitneyu(a, b, alternative="two-sided")


def shapiro(x):
    return sp.shapiro(x)


# ── Table printer ────────────────────────────────────────────────────────────

_HDR = ["Threads", "Mean A", "Mean B", "t/U-stat", "p-value", "Cohen's d", "Sig?"]


def _print_table(title, label_a, label_b, rows):
    print(f"\n{'─'*80}")
    print(f"  {title}")
    print(f"  A = {label_a}    B = {label_b}")
    print(f"{'─'*80}")
    col_w = [9, 14, 14, 11, 10, 10, 6]
    fmt = "  ".join(f"{{:>{w}}}" for w in col_w)
    print(fmt.format(*_HDR))
    print("  ".join("-" * w for w in col_w))
    for r in rows:
        print(fmt.format(*r))
    print()


def _row(n_threads, mean_a, mean_b, stat, p, d, *, float_a=True):
    sig = "yes" if p < 0.05 else "no"
    ma = f"{mean_a:.4f}" if float_a else f"{mean_a:,.0f}"
    mb = f"{mean_b:.4f}" if float_a else f"{mean_b:,.0f}"
    return (
        str(n_threads),
        ma,
        mb,
        f"{stat:.4f}",
        f"{p:.4f}",
        f"{abs(d):.3f}",
        sig,
    )


# ── Exp 1 raw data ───────────────────────────────────────────────────────────

def collect_exp1():
    """
    Return {n_threads: (imp_raw, expected)} by running the imperative counter
    N_RUNS times at each thread count.  Expected = n_threads * ITERATIONS.
    """
    result = {}
    for n in THREAD_COUNTS:
        expected = n * ITERATIONS
        imp_raw = [run_imperative(n, ITERATIONS) for _ in range(N_RUNS)]
        result[n] = (imp_raw, expected)
    return result


# ── Exp 2 raw wall-time collectors ──────────────────────────────────────────

def _raw_fp(n_threads, n_items, n_runs=N_RUNS):
    chunk = math.ceil(n_items / n_threads)

    def compute_chunk(tid):
        s, e = tid * chunk, min((tid + 1) * chunk, n_items)
        return sum(compute_item(i) for i in range(s, e))

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            list(ex.map(compute_chunk, range(n_threads)))
        times.append(time.perf_counter() - t0)
    return times


def _raw_coarse_lock(n_threads, n_items, n_runs=N_RUNS):
    chunk = math.ceil(n_items / n_threads)
    times = []
    for _ in range(n_runs):
        shared = [0.0]
        lock = threading.Lock()

        def worker(tid, _s=shared, _l=lock):
            s, e = tid * chunk, min((tid + 1) * chunk, n_items)
            partial = sum(compute_item(i) for i in range(s, e))
            with _l:
                _s[0] += partial

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            for f in [ex.submit(worker, t) for t in range(n_threads)]:
                f.result()
        times.append(time.perf_counter() - t0)
    return times


def _raw_fine_lock(n_threads, n_items, n_runs=N_RUNS):
    chunk = math.ceil(n_items / n_threads)
    times = []
    for _ in range(n_runs):
        shared = [0.0]
        lock = threading.Lock()

        def worker(tid, _s=shared, _l=lock):
            s, e = tid * chunk, min((tid + 1) * chunk, n_items)
            for i in range(s, e):
                val = compute_item(i)
                with _l:
                    _s[0] += val

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            for f in [ex.submit(worker, t) for t in range(n_threads)]:
                f.result()
        times.append(time.perf_counter() - t0)
    return times


# ── Exp 3 raw wall-time collectors (single-stage) ───────────────────────────

def _raw_lock(n_threads, n_items, n_runs=N_RUNS):
    chunk = math.ceil(n_items / n_threads)
    times = []
    for _ in range(n_runs):
        shared: dict = {}
        shared_log: list = []
        lock = threading.Lock()

        def worker(tid, _sh=shared, _sl=shared_log, _l=lock):
            s, e = tid * chunk, min((tid + 1) * chunk, n_items)
            stats = compute_chunk_stats(s, e)
            entry = f"thread={tid} sum={stats['sum']:.4f}"
            with _l:
                _sh[tid] = stats
                _sl.append(entry)

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            for f in [ex.submit(worker, t) for t in range(n_threads)]:
                f.result()
        times.append(time.perf_counter() - t0)
    return times


def _raw_indexed(n_threads, n_items, n_runs=N_RUNS):
    chunk = math.ceil(n_items / n_threads)
    times = []
    for _ in range(n_runs):
        results = [None] * n_threads
        logs = [None] * n_threads

        def worker(tid, _r=results, _l=logs):
            s, e = tid * chunk, min((tid + 1) * chunk, n_items)
            stats = compute_chunk_stats(s, e)
            _r[tid] = stats
            _l[tid] = f"thread={tid} sum={stats['sum']:.4f}"

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            for f in [ex.submit(worker, t) for t in range(n_threads)]:
                f.result()
        times.append(time.perf_counter() - t0)
    return times


def _raw_writer(n_threads, n_items, n_runs=N_RUNS):
    chunk = math.ceil(n_items / n_threads)

    def worker(tid):
        s, e = tid * chunk, min((tid + 1) * chunk, n_items)
        stats = compute_chunk_stats(s, e)
        return Writer(stats, [f"thread={tid} sum={stats['sum']:.4f}"])

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            writers = list(ex.map(worker, range(n_threads)))
        merge_writers(writers)
        times.append(time.perf_counter() - t0)
    return times


# ── Exp 3 raw wall-time collectors (two-stage) ──────────────────────────────

def _stage2(stats):
    mean = stats["mean"]
    spread = stats["max"] - stats["min"]
    return {"range": spread, "cv": spread / mean if mean != 0.0 else 0.0,
            "sum": stats["sum"], "count": stats["count"]}


def _raw_lock_chained(n_threads, n_items, n_runs=N_RUNS):
    chunk = math.ceil(n_items / n_threads)
    times = []
    for _ in range(n_runs):
        shared: dict = {}
        shared_log: list = []
        lock = threading.Lock()

        def worker(tid, _sh=shared, _sl=shared_log, _l=lock):
            s, e = tid * chunk, min((tid + 1) * chunk, n_items)
            s1 = compute_chunk_stats(s, e)
            s2 = _stage2(s1)
            e1 = f"s1 t={tid} sum={s1['sum']:.4f}"
            e2 = f"s2 t={tid} cv={s2['cv']:.4f}"
            with _l:
                _sh[tid] = s2
                _sl.extend([e1, e2])

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            for f in [ex.submit(worker, t) for t in range(n_threads)]:
                f.result()
        times.append(time.perf_counter() - t0)
    return times


def _raw_indexed_chained(n_threads, n_items, n_runs=N_RUNS):
    chunk = math.ceil(n_items / n_threads)
    times = []
    for _ in range(n_runs):
        s1r = [None] * n_threads
        s2r = [None] * n_threads
        s1l = [None] * n_threads
        s2l = [None] * n_threads

        def worker(tid, _s1r=s1r, _s2r=s2r, _s1l=s1l, _s2l=s2l):
            s, e = tid * chunk, min((tid + 1) * chunk, n_items)
            s1 = compute_chunk_stats(s, e)
            s2 = _stage2(s1)
            _s1r[tid] = s1
            _s2r[tid] = s2
            _s1l[tid] = f"s1 t={tid} sum={s1['sum']:.4f}"
            _s2l[tid] = f"s2 t={tid} cv={s2['cv']:.4f}"

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            for f in [ex.submit(worker, t) for t in range(n_threads)]:
                f.result()
        times.append(time.perf_counter() - t0)
    return times


def _raw_writer_chained(n_threads, n_items, n_runs=N_RUNS):
    chunk = math.ceil(n_items / n_threads)

    def worker(tid):
        s, e = tid * chunk, min((tid + 1) * chunk, n_items)
        s1 = compute_chunk_stats(s, e)
        w1 = Writer(s1, [f"s1 t={tid} sum={s1['sum']:.4f}"])

        def stage2_fn(stats):
            s2 = _stage2(stats)
            return Writer(s2, [f"s2 t={tid} cv={s2['cv']:.4f}"])

        return w1.bind(stage2_fn)

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            writers = list(ex.map(worker, range(n_threads)))
        merge_writers(writers)
        times.append(time.perf_counter() - t0)
    return times


# ── Analysis sections ────────────────────────────────────────────────────────

def run_exp1_stats():
    print("\n" + "=" * 80)
    print("EXPERIMENT 1 — Race Condition: Imperative observed counts vs. expected")
    print("=" * 80)

    print("\nCollecting imperative raw counts (N_RUNS={} per thread count)...".format(N_RUNS))
    data = collect_exp1()

    # Shapiro-Wilk table
    print("\nShapiro-Wilk normality test on imperative observed counts:")
    sw_hdr = ["Threads", "SW-stat", "p-value", "Normal?"]
    sw_w = [9, 10, 10, 8]
    sw_fmt = "  ".join(f"{{:>{w}}}" for w in sw_w)
    print(sw_fmt.format(*sw_hdr))
    print("  ".join("-" * w for w in sw_w))

    normality = {}
    for n in THREAD_COUNTS:
        imp_raw, _ = data[n]
        sw_stat, sw_p = shapiro(imp_raw)
        is_normal = sw_p >= 0.05
        normality[n] = is_normal
        print(sw_fmt.format(
            str(n), f"{sw_stat:.4f}", f"{sw_p:.4f}",
            "yes" if is_normal else "NO"
        ))

    # Main comparison table
    rows_t = []
    rows_mw = []
    for n in THREAD_COUNTS:
        imp_raw, expected = data[n]
        expected_arr = [expected] * N_RUNS
        mean_imp = float(np.mean(imp_raw))
        d = cohen_d(imp_raw, expected_arr)

        if normality[n]:
            t_stat, p_val = welch_t(imp_raw, expected_arr)
            rows_t.append(_row(n, mean_imp, float(expected), t_stat, p_val, d, float_a=False))
        else:
            u_stat, p_val = mann_whitney(imp_raw, expected_arr)
            rows_mw.append(_row(n, mean_imp, float(expected), u_stat, p_val, d, float_a=False))

    if rows_t:
        _print_table(
            "Exp 1 — Welch's t-test (normal distributions)",
            "imperative observed count (mean over runs)",
            "expected count",
            rows_t,
        )
    if rows_mw:
        _print_table(
            "Exp 1 — Mann-Whitney U (non-normal distributions)",
            "imperative observed count",
            "expected count",
            rows_mw,
        )


def run_exp2_stats():
    print("\n" + "=" * 80)
    print("EXPERIMENT 2 — Scalability: wall-time pairwise tests")
    print("=" * 80)

    rows_fp_fine = []
    rows_fp_coarse = []

    for n in THREAD_COUNTS:
        print(f"  Collecting Exp 2 times at {n} threads...", flush=True)
        fp_times     = _raw_fp(n, N_ITEMS)
        coarse_times = _raw_coarse_lock(n, N_ITEMS)
        fine_times   = _raw_fine_lock(n, N_ITEMS)

        mean_fp     = float(np.mean(fp_times))
        mean_coarse = float(np.mean(coarse_times))
        mean_fine   = float(np.mean(fine_times))

        t_fc, p_fc = welch_t(fp_times, fine_times)
        d_fc = cohen_d(fp_times, fine_times)
        rows_fp_fine.append(_row(n, mean_fp, mean_fine, t_fc, p_fc, d_fc))

        t_cc, p_cc = welch_t(fp_times, coarse_times)
        d_cc = cohen_d(fp_times, coarse_times)
        rows_fp_coarse.append(_row(n, mean_fp, mean_coarse, t_cc, p_cc, d_cc))

    _print_table(
        "Exp 2 — FP vs fine-lock wall times (Welch's t-test)",
        "FP wall time (s)", "fine-lock wall time (s)",
        rows_fp_fine,
    )
    _print_table(
        "Exp 2 — FP vs coarse-lock wall times (Welch's t-test)",
        "FP wall time (s)", "coarse-lock wall time (s)",
        rows_fp_coarse,
    )


def run_exp3_stats():
    print("\n" + "=" * 80)
    print("EXPERIMENT 3 (single-stage) — Writer monad: wall-time pairwise tests")
    print("=" * 80)

    rows_li = []   # lock vs indexed
    rows_lw = []   # lock vs writer
    rows_iw = []   # indexed vs writer

    for n in THREAD_COUNTS:
        print(f"  Collecting Exp 3 single-stage times at {n} threads...", flush=True)
        lock_t    = _raw_lock(n, N_ITEMS)
        indexed_t = _raw_indexed(n, N_ITEMS)
        writer_t  = _raw_writer(n, N_ITEMS)

        ml, mi, mw = map(lambda x: float(np.mean(x)), [lock_t, indexed_t, writer_t])

        t, p = welch_t(lock_t, indexed_t)
        rows_li.append(_row(n, ml, mi, t, p, cohen_d(lock_t, indexed_t)))

        t, p = welch_t(lock_t, writer_t)
        rows_lw.append(_row(n, ml, mw, t, p, cohen_d(lock_t, writer_t)))

        t, p = welch_t(indexed_t, writer_t)
        rows_iw.append(_row(n, mi, mw, t, p, cohen_d(indexed_t, writer_t)))

    _print_table(
        "Exp 3 single-stage — lock vs indexed (Welch's t-test)",
        "lock wall time (s)", "indexed wall time (s)", rows_li,
    )
    _print_table(
        "Exp 3 single-stage — lock vs writer (Welch's t-test)",
        "lock wall time (s)", "writer wall time (s)", rows_lw,
    )
    _print_table(
        "Exp 3 single-stage — indexed vs writer (Welch's t-test)",
        "indexed wall time (s)", "writer wall time (s)", rows_iw,
    )


def run_exp3_chained_stats():
    print("\n" + "=" * 80)
    print("EXPERIMENT 3 (two-stage) — Writer monad: wall-time pairwise tests")
    print("=" * 80)

    rows_li = []
    rows_lw = []
    rows_iw = []

    for n in THREAD_COUNTS:
        print(f"  Collecting Exp 3 two-stage times at {n} threads...", flush=True)
        lock_t    = _raw_lock_chained(n, N_ITEMS)
        indexed_t = _raw_indexed_chained(n, N_ITEMS)
        writer_t  = _raw_writer_chained(n, N_ITEMS)

        ml, mi, mw = map(lambda x: float(np.mean(x)), [lock_t, indexed_t, writer_t])

        t, p = welch_t(lock_t, indexed_t)
        rows_li.append(_row(n, ml, mi, t, p, cohen_d(lock_t, indexed_t)))

        t, p = welch_t(lock_t, writer_t)
        rows_lw.append(_row(n, ml, mw, t, p, cohen_d(lock_t, writer_t)))

        t, p = welch_t(indexed_t, writer_t)
        rows_iw.append(_row(n, mi, mw, t, p, cohen_d(indexed_t, writer_t)))

    _print_table(
        "Exp 3 two-stage — lock vs indexed (Welch's t-test)",
        "lock-chained wall time (s)", "indexed-chained wall time (s)", rows_li,
    )
    _print_table(
        "Exp 3 two-stage — lock vs writer (Welch's t-test)",
        "lock-chained wall time (s)", "writer-chained wall time (s)", rows_lw,
    )
    _print_table(
        "Exp 3 two-stage — indexed vs writer (Welch's t-test)",
        "indexed-chained wall time (s)", "writer-chained wall time (s)", rows_iw,
    )


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        os.sched_setaffinity(0, set(ALL_CORES))
    except AttributeError:
        pass

    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(f"Python {sys.version}")
    print(f"GIL enabled: {gil_enabled}")
    if gil_enabled:
        print(
            "WARNING: GIL is enabled — race conditions will not manifest and "
            "lock-contention overhead is masked.  Run on a free-threading build "
            "for accurate results.\n"
        )

    print(f"\nN_RUNS={N_RUNS}  THREAD_COUNTS={THREAD_COUNTS}  N_ITEMS={N_ITEMS:,}")
    print("Alpha = 0.05 for significance threshold.")
    print(
        "Cohen's d interpretation: small ≥ 0.2, medium ≥ 0.5, large ≥ 0.8  "
        "(absolute value shown)"
    )

    run_exp1_stats()
    run_exp2_stats()
    run_exp3_stats()
    run_exp3_chained_stats()

    print("\nDone.")
