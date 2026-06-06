"""
Experiment 2: Scalability under Thread-Count Sweep.

Sweeps THREAD_COUNTS and measures four approaches for each thread
count, averaged over N_RUNS repetitions. Reports wall time and
parallel efficiency to quantify the O(1) vs O(N) coordination cost
claim at the core of this study.

Research question:
    Does the coordination cost of synchronisation primitives prevent
    threads from exploiting free-threading's parallelism? Does the
    functional approach achieve the best attainable efficiency at every
    thread count while remaining correct?

Approaches measured:

  FP: pure functions dispatched via ThreadPoolExecutor.map; results
    combined by functools.reduce. Coordination cost: O(1).

  Coarse lock: one threading.Lock acquisition per thread at completion.
    Each thread accumulates locally, then adds its partial sum under
    lock once. Coordination cost: O(N_threads).

  Fine lock: one threading.Lock acquisition per item. The lock is
    inside the hot computation loop. Total acquisitions = N_ITEMS.
    Coordination cost: O(N_items). Efficiency collapses at high n.

  No lock: no synchronisation. shared[0] += val is a non-atomic
    read-modify-write. Included to document the correctness failure
    and cache-line thrashing performance pathology.

Efficiency = (single-thread time / n_threads) / actual time.
1.00x = perfect linear scaling.

Two workloads are available:
  synthetic:   compute_item kernel (sqrt/log)
  montecarlo:  Monte Carlo pi estimation (realistic numerical workload)

Run from the freethreading_python/ directory:
    python -m "Intel Experiments".experiments.exp_2_scaling
    python -m "Intel Experiments".experiments.exp_2_scaling --workload montecarlo
"""

import os
import sys
import math
import time
import argparse
import operator
import statistics
import threading
import functools
import random
from concurrent.futures import ThreadPoolExecutor
from ..config import THREAD_COUNTS, N_ITEMS, N_RUNS, ALL_CORES
from ..workload import compute_item, monte_carlo_pi_chunk


def _run_stats(times: list[float]) -> tuple[float, float, float]:
    """Return (mean, std, 95% CI half-width) for a list of wall times."""
    mean = sum(times) / len(times)
    std  = statistics.stdev(times) if len(times) > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(len(times))
    return mean, std, ci95


def run_fp(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, float]:
    """
    Accumulate n_items results using pure functions and monoid reduce.

    Each thread computes a partial sum and returns it as a value.
    functools.reduce combines partial sums in the main thread.
    Coordination cost: O(1).

    Returns:
        (mean_wall_time_s, std_s, ci95_s, result)
    """
    chunk = math.ceil(n_items / n_threads)

    def compute_chunk(thread_id: int) -> float:
        start = thread_id * chunk
        end = min(start + chunk, n_items)
        return sum(compute_item(i) for i in range(start, end))

    times = []
    result = 0.0
    for _ in range(n_runs):
        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            partials = list(ex.map(compute_chunk, range(n_threads)))
        result = functools.reduce(operator.add, partials, 0.0)
        times.append(time.perf_counter() - s)
    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, result


def run_coarse_lock(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, float]:
    """
    Accumulate n_items results using one lock acquisition per thread.

    Each thread accumulates locally, then acquires the lock once at
    completion. Total lock acquisitions = N_THREADS.
    Coordination cost: O(N_threads).

    Returns:
        (mean_wall_time_s, std_s, ci95_s, result)
    """
    chunk = math.ceil(n_items / n_threads)
    times = []
    result = 0.0

    for _ in range(n_runs):
        shared = [0.0]
        lock = threading.Lock()

        def worker_coarse(thread_id: int) -> None:
            start = thread_id * chunk
            end = min(start + chunk, n_items)
            partial = sum(compute_item(i) for i in range(start, end))
            with lock:
                shared[0] += partial

        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(worker_coarse, t) for t in range(n_threads)]
            for f in futs:
                f.result()
        times.append(time.perf_counter() - s)
        result = shared[0]

    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, result


def run_fine_lock(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, float]:
    """
    Accumulate n_items results using one lock acquisition per item.

    The lock is acquired inside the hot computation loop. Total lock
    acquisitions = N_ITEMS. Efficiency collapses at high thread count.
    Coordination cost: O(N_items).

    Returns:
        (mean_wall_time_s, std_s, ci95_s, result)
    """
    chunk = math.ceil(n_items / n_threads)
    times = []
    result = 0.0

    for _ in range(n_runs):
        shared = [0.0]
        lock = threading.Lock()

        def worker_fine(thread_id: int) -> None:
            start = thread_id * chunk
            end = min(start + chunk, n_items)
            for i in range(start, end):
                val = compute_item(i)
                with lock:
                    shared[0] += val

        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(worker_fine, t) for t in range(n_threads)]
            for f in futs:
                f.result()
        times.append(time.perf_counter() - s)
        result = shared[0]

    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, result


def run_no_lock(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, float]:
    """
    Accumulate n_items results with no synchronisation.

    shared[0] += val is a non-atomic read-modify-write under
    free-threading. Result is incorrect due to data races.

    Returns:
        (mean_wall_time_s, std_s, ci95_s, result) — result is incorrect.
    """
    chunk = math.ceil(n_items / n_threads)
    times = []
    result = 0.0

    for _ in range(n_runs):
        shared = [0.0]

        def worker_no_lock(thread_id: int) -> None:
            start = thread_id * chunk
            end = min(start + chunk, n_items)
            for i in range(start, end):
                val = compute_item(i)
                shared[0] += val

        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(worker_no_lock, t) for t in range(n_threads)]
            for f in futs:
                f.result()
        times.append(time.perf_counter() - s)
        result = shared[0]

    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, result


def compute_reference(n_items: int) -> float:
    """
    Compute the correct total sequentially in the main thread.

    Args:
        n_items: Total number of items to sum.

    Returns:
        Exact sum of compute_item(i) for i in range(n_items).
    """
    return sum(compute_item(i) for i in range(n_items))


def pct_error(result: float, reference: float) -> float:
    """Return percentage deviation of result from reference."""
    return abs(result - reference) / reference * 100.0


def run_fp_mc(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, float]:
    """
    Monte Carlo pi estimate using pure functions and monoid reduce.

    Each thread calls monte_carlo_pi_chunk and returns a pi estimate
    as a plain value. The main thread averages estimates after all
    futures complete. Coordination cost: O(1).

    Returns:
        (mean_wall_time_s, std_s, ci95_s, pi_estimate)
    """
    chunk = n_items // n_threads

    def worker_mc(thread_id: int) -> float:
        return monte_carlo_pi_chunk(chunk, seed=thread_id)

    times = []
    result = 0.0
    for _ in range(n_runs):
        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            partials = list(ex.map(worker_mc, range(n_threads)))
        result = sum(partials) / len(partials)
        times.append(time.perf_counter() - s)
    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, result


def run_coarse_lock_mc(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, float]:
    """
    Monte Carlo pi estimate with one lock acquisition per thread.

    Each thread samples independently using a thread-local RNG, then
    acquires the lock once at completion. Coordination cost: O(n_threads).

    Returns:
        (mean_wall_time_s, std_s, ci95_s, pi_estimate)
    """
    chunk = n_items // n_threads
    times = []
    result = 0.0

    for _ in range(n_runs):
        shared = [0.0]
        lock = threading.Lock()

        def worker_coarse_mc(thread_id: int) -> None:
            estimate = monte_carlo_pi_chunk(chunk, seed=thread_id)
            with lock:
                shared[0] += estimate

        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(worker_coarse_mc, t) for t in range(n_threads)]
            for f in futs:
                f.result()
        times.append(time.perf_counter() - s)
        result = shared[0] / n_threads

    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, result


def run_fine_lock_mc(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, float]:
    """
    Monte Carlo pi estimate with one lock acquisition per sample.

    The lock is acquired inside the hot sampling loop after every point.
    Total lock acquisitions = n_items. Coordination cost: O(n_items).

    Returns:
        (mean_wall_time_s, std_s, ci95_s, pi_estimate)
    """
    chunk = n_items // n_threads
    times = []
    result = 0.0

    for _ in range(n_runs):
        shared = [0]
        lock = threading.Lock()

        def worker_fine_mc(thread_id: int) -> None:
            rng = random.Random(thread_id)
            for _ in range(chunk):
                inside = int(rng.random() ** 2 + rng.random() ** 2 <= 1.0)
                with lock:
                    shared[0] += inside

        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(worker_fine_mc, t) for t in range(n_threads)]
            for f in futs:
                f.result()
        times.append(time.perf_counter() - s)
        result = 4.0 * shared[0] / (n_threads * chunk)

    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, result


def run_no_lock_mc(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, float]:
    """
    Monte Carlo pi estimate with no synchronisation.

    shared[0] += inside is non-atomic under free-threading, producing
    silent data loss. Result is incorrect.

    Returns:
        (mean_wall_time_s, std_s, ci95_s, pi_estimate) — estimate is incorrect.
    """
    chunk = n_items // n_threads
    times = []
    result = 0.0

    for _ in range(n_runs):
        shared = [0]

        def worker_no_lock_mc(thread_id: int) -> None:
            rng = random.Random(thread_id)
            for _ in range(chunk):
                inside = int(rng.random() ** 2 + rng.random() ** 2 <= 1.0)
                shared[0] += inside

        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(worker_no_lock_mc, t) for t in range(n_threads)]
            for f in futs:
                f.result()
        times.append(time.perf_counter() - s)
        result = 4.0 * shared[0] / (n_threads * chunk)

    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, result


if __name__ == "__main__":
    try:
        os.sched_setaffinity(0, set(ALL_CORES))
    except AttributeError:
        pass

    parser = argparse.ArgumentParser(
        description="Experiment 2: scaling benchmark across thread counts"
    )
    parser.add_argument(
        "--workload",
        choices=["synthetic", "montecarlo"],
        default="synthetic",
        help="synthetic: compute_item kernel  montecarlo: Monte Carlo pi estimation",
    )
    args = parser.parse_args()

    gil_enabled = getattr(sys, '_is_gil_enabled', lambda: True)()
    if gil_enabled:
        print(
            "WARNING: GIL is enabled. Run on a free-threading Python build "
            "for accurate results.\n"
            "  - Lock contention is masked: fine-lock and coarse-lock will "
            "appear equally fast.\n"
            "  - The no-lock race condition will not manifest.\n"
        )

    if args.workload == "montecarlo":
        run_fp_fn     = run_fp_mc
        run_coarse_fn = run_coarse_lock_mc
        run_fine_fn   = run_fine_lock_mc
        run_nolock_fn = run_no_lock_mc
        reference     = math.pi
        print(f"Workload: Monte Carlo pi estimation  (N_SAMPLES={N_ITEMS:,}, reference=pi)\n")
    else:
        run_fp_fn     = run_fp
        run_coarse_fn = run_coarse_lock
        run_fine_fn   = run_fine_lock
        run_nolock_fn = run_no_lock
        print(f"Computing reference total (N_ITEMS={N_ITEMS:,})...")
        reference = compute_reference(N_ITEMS)
        print(f"Reference: {reference:.6f}\n")

    print("Measuring single-thread baselines...")
    t1_fp,     _, _, _ = run_fp_fn(1, N_ITEMS)
    t1_coarse, _, _, _ = run_coarse_fn(1, N_ITEMS)
    print(f"  FP baseline:          {t1_fp:.3f} s")
    print(f"  Coarse-lock baseline: {t1_coarse:.3f} s\n")

    tw = 12
    ew = 7
    header = (
        f"{'Threads':>7} | "
        f"{'FP (s) +/-95%CI':>{tw}} | {'FP eff.':>{ew}} | "
        f"{'Coarse +/-95%CI':>{tw}} | {'Coar.eff.':>{ew}} | "
        f"{'Fine +/-95%CI':>{tw}} | {'Fine eff.':>{ew}} | "
        f"{'NoLock +/-95%CI':>{tw}} | {'Error %':>7}"
    )
    sep = "-" * len(header)

    wl_label   = "Monte Carlo pi" if args.workload == "montecarlo" else f"N_ITEMS={N_ITEMS:,}"
    gil_status = "disabled" if not gil_enabled else "ENABLED (inaccurate)"
    print(
        f"Experiment 2: Scaling Benchmark ({wl_label}) — GIL {gil_status}\n"
        f"({N_RUNS} runs per measurement, times = mean +/- 95% CI)"
    )
    print(sep)
    print(header)
    print(sep)

    for n in THREAD_COUNTS:
        if n == 16:
            print(f"  {'--- P/E-core boundary: threads >=16 use E-cores (4100 MHz) ---':^{len(sep) - 4}}")

        t_fp,     _, ci_fp,     r_fp     = run_fp_fn(n, N_ITEMS)
        t_coarse, _, ci_coarse, r_coarse = run_coarse_fn(n, N_ITEMS)
        t_fine,   _, ci_fine,   r_fine   = run_fine_fn(n, N_ITEMS)
        t_nolock, _, ci_nolock, r_nolock = run_nolock_fn(n, N_ITEMS)

        eff_fp     = (t1_fp / n) / t_fp
        eff_coarse = (t1_coarse / n) / t_coarse
        eff_fine   = (t1_coarse / n) / t_fine
        err_nolock = pct_error(r_nolock, reference)

        fp_str     = f"{t_fp:.3f}+/-{ci_fp:.3f}"
        coarse_str = f"{t_coarse:.3f}+/-{ci_coarse:.3f}"
        fine_str   = f"{t_fine:.3f}+/-{ci_fine:.3f}"
        nolock_str = f"{t_nolock:.3f}+/-{ci_nolock:.3f}"

        print(
            f"{n:>7} | "
            f"{fp_str:>{tw}} | {eff_fp:>{ew}.2f}x | "
            f"{coarse_str:>{tw}} | {eff_coarse:>{ew}.2f}x | "
            f"{fine_str:>{tw}} | {eff_fine:>{ew}.2f}x | "
            f"{nolock_str:>{tw}} | {err_nolock:>6.1f} %"
        )

    print(sep)
    print()
    print("Efficiency = (single-thread time / n_threads) / actual time")
    print("1.00x = perfect linear scaling    <1.00x = sub-linear (overhead)")
    print()
    print("FP:          O(1) coordination — near-linear scaling, always correct")
    print("Coarse lock: O(N_threads) acquisitions — scales well at low N")
    print("Fine lock:   O(N_items) acquisitions   — serialised at high N")
    print("No lock:     O(1) coordination — scales fast but result is incorrect")
    print()
    if args.workload == "montecarlo":
        print(f"Reference: pi = {reference:.6f}")
        print("Error % = |pi_estimate - pi| / pi x 100")
    else:
        print(f"Reference total: {reference:.6f}")
