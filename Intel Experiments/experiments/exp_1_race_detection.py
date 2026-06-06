"""
Experiment 1: Race Condition Detection under Free-Threading Python.

Sweeps THREAD_COUNTS and at each point runs N_RUNS independent
repetitions to quantify the mean, min, and max data-loss percentage
produced by unsynchronised imperative code versus the pure functional
approach.

Research question:
    Under free-threading Python (no GIL), does structural immutability
    alone guarantee correctness across all thread counts? And does
    unsynchronised shared-state concurrency produce data loss that grows
    with thread count?

Approaches compared:

  Imperative: a global counter is incremented by N threads without a
    lock. The operation `shared_counter += 1` decomposes into three
    separate bytecode instructions (LOAD / BINARY_ADD / STORE). Under
    free-threading these instructions are not atomic: concurrent threads
    interleave them, producing lost updates on every run.

  Functional: each thread writes to a pre-allocated, index-isolated
    slot and never touches any shared location. functools.reduce
    combines the per-thread counts in the main thread after all workers
    complete. No lock is required; correctness is structural.

Expected outcome under free-threading Python (no GIL):
  Imperative: loss % grows monotonically with thread count.
  Functional: 0 % loss at every thread count, zero variance.

Run from the freethreading_python/ directory:
    python -m "Intel Experiments".experiments.exp_1_race_detection
"""

import os
import sys
import math
import time
import argparse
import statistics
import threading
from functools import reduce
from ..config import THREAD_COUNTS, N_RUNS, ALL_CORES

ITERATIONS: int = 100_000

shared_counter: int = 0


def imperative_increment(n: int) -> None:
    """
    Mutate the global counter n times without synchronisation.

    shared_counter += 1 decomposes into LOAD / BINARY_ADD / STORE.
    Concurrent threads interleave these, producing lost increments.

    Args:
        n: Number of increment operations to perform.
    """
    global shared_counter
    for _ in range(n):
        shared_counter += 1


def run_imperative(num_threads: int, iterations: int) -> int:
    """
    Run num_threads threads each incrementing shared_counter without a lock.

    Args:
        num_threads: Number of concurrent worker threads.
        iterations:  Increment count per thread.

    Returns:
        Value of shared_counter after all threads complete.
    """
    global shared_counter
    shared_counter = 0
    threads = [
        threading.Thread(target=imperative_increment, args=(iterations,))
        for _ in range(num_threads)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return shared_counter


def pure_increment(n: int) -> list[int]:
    """
    Pure function — returns new data, never mutates shared state.

    Args:
        n: Size of the range to generate.

    Returns:
        list(range(n)) — a new list, independent of all other threads.
    """
    return list(range(n))


def run_functional(num_threads: int, iterations: int) -> int:
    """
    Run num_threads threads each writing to an index-isolated slot.

    No two threads share a memory location. functools.reduce combines
    the per-thread counts associatively. Result is always
    num_threads * iterations.

    Args:
        num_threads: Number of concurrent worker threads.
        iterations:  Work size per thread.

    Returns:
        Exact total — always num_threads * iterations.
    """
    results: list = [None] * num_threads

    def worker(idx: int) -> None:
        results[idx] = pure_increment(iterations)

    threads = [
        threading.Thread(target=worker, args=(i,))
        for i in range(num_threads)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    return reduce(lambda acc, r: acc + len(r), results, 0)


def sweep() -> dict[int, dict]:
    """
    Iterate over THREAD_COUNTS x N_RUNS and collect loss statistics.

    Returns:
        dict mapping n_threads to timing and loss statistics.
    """
    data: dict[int, dict] = {}

    for n in THREAD_COUNTS:
        expected = n * ITERATIONS
        imp_results: list[int] = []
        fp_results:  list[int] = []
        imp_times:   list[float] = []
        fp_times:    list[float] = []

        for _ in range(N_RUNS):
            t0 = time.perf_counter()
            imp_results.append(run_imperative(n, ITERATIONS))
            imp_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            fp_results.append(run_functional(n, ITERATIONS))
            fp_times.append(time.perf_counter() - t0)

        losses = [
            abs(expected - r) / expected * 100.0
            for r in imp_results
        ]

        def _ci95(times: list[float]) -> tuple[float, float, float]:
            mean = sum(times) / len(times)
            std  = statistics.stdev(times) if len(times) > 1 else 0.0
            ci   = 1.96 * std / math.sqrt(len(times))
            return mean, std, ci

        imp_mean_t, imp_std_t, imp_ci_t = _ci95(imp_times)
        fp_mean_t,  fp_std_t,  fp_ci_t  = _ci95(fp_times)

        data[n] = {
            'expected':      expected,
            'imp_results':   imp_results,
            'fp_results':    fp_results,
            'mean_loss':     sum(losses) / len(losses),
            'min_loss':      min(losses),
            'max_loss':      max(losses),
            'imp_time_mean': imp_mean_t,
            'imp_time_std':  imp_std_t,
            'imp_time_ci95': imp_ci_t,
            'fp_time_mean':  fp_mean_t,
            'fp_time_std':   fp_std_t,
            'fp_time_ci95':  fp_ci_t,
        }

    return data


def print_table(data: dict[int, dict], gil_enabled: bool) -> None:
    """
    Print a formatted summary table to stdout.

    Marks the P/E-core boundary at n=16. Reports mean, min, and max
    loss percentage for the imperative approach and a correctness flag
    for the functional approach.

    Args:
        data:        Sweep results from sweep().
        gil_enabled: Whether the GIL is currently active.
    """
    gil_status = "disabled" if not gil_enabled else "ENABLED (inaccurate)"
    print(
        f"\nExperiment 1: Race Condition Detection — GIL {gil_status}\n"
        f"(ITERATIONS/thread={ITERATIONS:,}, {N_RUNS} runs per thread count)\n"
    )

    tw = 14
    header = (
        f"{'Threads':>7} | "
        f"{'Expected':>10} | "
        f"{'Imp. mean':>12} | "
        f"{'Loss mean %':>11} | "
        f"{'Loss min %':>10} | "
        f"{'Loss max %':>10} | "
        f"{'FP correct':>10} | "
        f"{'Imp time (s)':>{tw}} | "
        f"{'FP time (s)':>{tw}}"
    )
    sep = "-" * len(header)

    print(sep)
    print(header)
    print(sep)

    for n, d in data.items():
        if n == 16:
            print(f"  {'--- P/E-core boundary (n=16) ---':^{len(header) - 4}}")

        imp_mean = sum(d['imp_results']) / len(d['imp_results'])
        fp_correct = all(r == d['expected'] for r in d['fp_results'])

        imp_t = f"{d['imp_time_mean']:.4f}±{d['imp_time_ci95']:.4f}"
        fp_t  = f"{d['fp_time_mean']:.4f}±{d['fp_time_ci95']:.4f}"

        print(
            f"{n:>7} | "
            f"{d['expected']:>10,} | "
            f"{imp_mean:>12,.0f} | "
            f"{d['mean_loss']:>11.1f} | "
            f"{d['min_loss']:>10.1f} | "
            f"{d['max_loss']:>10.1f} | "
            f"{'yes' if fp_correct else 'NO':>10} | "
            f"{imp_t:>{tw}} | "
            f"{fp_t:>{tw}}"
        )

    print(sep)
    print()
    print("Loss % = |expected - imperative| / expected x 100")
    print("FP correct: functional result == expected on all runs")
    print(f"Times: mean +/- 95% CI  (N_RUNS={N_RUNS})")


if __name__ == "__main__":
    try:
        os.sched_setaffinity(0, set(ALL_CORES))
    except AttributeError:
        pass

    parser = argparse.ArgumentParser(
        description="Experiment 1: race condition sweep across thread counts"
    )
    args = parser.parse_args()

    gil_enabled = getattr(sys, '_is_gil_enabled', lambda: True)()
    if gil_enabled:
        print(
            "WARNING: GIL is enabled. Run on a free-threading Python build "
            "for accurate results.\n"
            "  - Race conditions will not manifest; results will appear correct.\n"
        )

    print(f"Python {sys.version}")
    print(f"GIL enabled: {gil_enabled}")

    data = sweep()
    print_table(data, gil_enabled)
