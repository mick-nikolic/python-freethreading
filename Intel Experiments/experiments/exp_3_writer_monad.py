"""
Experiment 3: Writer Monad as Lock-Free Structured Accumulator.

Compares three approaches to collecting structured, multi-field results
from concurrent workers. The workload is compute_chunk_stats, a pure
function returning a statistics dict and a descriptive log string.

Research question:
    Can the Writer monad provide lock-free structured accumulation for
    arbitrary result types — and what advantages does it offer over the
    two obvious imperative alternatives?

Approaches compared:

  Lock: shared dict protected by threading.Lock. Each worker acquires
    the lock to write its stats and append its log entry.
    Lock contention grows with thread count.

  Indexed: pre-allocated arrays with index-isolated slots. No lock.
    Standard counter-argument to Writer. Requires knowing worker count
    upfront; does not compose without manual index bookkeeping.

  Writer: each worker returns Writer(stats, [log_entry]) as a plain
    value. No shared object. Main thread calls merge_writers once.
    Log accumulation is a monoid (list concatenation): associative,
    zero extra code, works for any result type.

All three approaches are correct. The experiment measures wall time
across THREAD_COUNTS and verifies correctness on every run.

A two-stage composability demonstration follows the main sweep:
  Stage 1: compute_chunk_stats
  Stage 2: derive {range, cv, sum, count} from Stage 1 output
This shows Writer.bind chains stages with zero coordination overhead,
while Lock and Indexed require additional shared state per stage.

Run from the freethreading_python/ directory:
    python -m "Intel Experiments".experiments.exp_3_writer_monad
"""

import os
import sys
import math
import time
import argparse
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor

from ..config import THREAD_COUNTS, N_ITEMS, N_RUNS, ALL_CORES
from ..workload import compute_chunk_stats
from ..monads import Writer, merge_writers


def _run_stats(times: list[float]) -> tuple[float, float, float]:
    """Return (mean, std, 95% CI half-width) for a list of wall times."""
    mean = sum(times) / len(times)
    std  = statistics.stdev(times) if len(times) > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(len(times))
    return mean, std, ci95


def run_lock(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, list[dict], list[str]]:
    """
    Collect structured stats from n_threads workers using a shared lock.

    Each worker computes compute_chunk_stats for its slice, then acquires
    a threading.Lock to write its stats and append its log string.
    Total lock acquisitions = n_threads.

    Returns:
        (mean_wall_time_s, std_s, ci95_s, final_stats_list, final_log)
    """
    chunk = math.ceil(n_items / n_threads)
    times = []
    final_stats: list[dict] = []
    final_log: list[str] = []

    for _ in range(n_runs):
        shared: dict[int, dict] = {}
        shared_log: list[str] = []
        lock = threading.Lock()

        def worker_lock(thread_id: int) -> None:
            start = thread_id * chunk
            end = min(start + chunk, n_items)
            stats = compute_chunk_stats(start, end)
            entry = (
                f"thread={thread_id} slice=[{start},{end}) "
                f"sum={stats['sum']:.4f} count={stats['count']}"
            )
            with lock:
                shared[thread_id] = stats
                shared_log.append(entry)

        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(worker_lock, t) for t in range(n_threads)]
            for f in futs:
                f.result()
        times.append(time.perf_counter() - s)

        final_stats = [shared[t] for t in range(n_threads)]
        final_log = list(shared_log)

    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, final_stats, final_log


def run_indexed(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, list[dict], list[str]]:
    """
    Collect structured stats using pre-allocated index-isolated slots.

    Each worker writes to results[thread_id] and logs[thread_id].
    No lock required. Requires knowing worker count upfront.

    Returns:
        (mean_wall_time_s, std_s, ci95_s, final_stats_list, final_log)
    """
    chunk = math.ceil(n_items / n_threads)
    times = []
    final_stats: list[dict] = []
    final_log: list[str] = []

    for _ in range(n_runs):
        results: list = [None] * n_threads
        logs: list = [None] * n_threads

        def worker_indexed(thread_id: int) -> None:
            start = thread_id * chunk
            end = min(start + chunk, n_items)
            stats = compute_chunk_stats(start, end)
            results[thread_id] = stats
            logs[thread_id] = (
                f"thread={thread_id} slice=[{start},{end}) "
                f"sum={stats['sum']:.4f} count={stats['count']}"
            )

        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(worker_indexed, t) for t in range(n_threads)]
            for f in futs:
                f.result()
        times.append(time.perf_counter() - s)

        final_stats = list(results)
        final_log = list(logs)

    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, final_stats, final_log


def run_writer(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, list[dict], list[str]]:
    """
    Collect structured stats using the Writer monad — no shared object.

    Each worker returns Writer(stats, [log_entry]) as a plain return
    value. Main thread calls merge_writers once after all futures
    complete. Works for any return type without pre-coordination on
    structure or count.

    Returns:
        (mean_wall_time_s, std_s, ci95_s, final_stats_list, final_log)
    """
    chunk = math.ceil(n_items / n_threads)
    times = []
    final_stats: list[dict] = []
    final_log: list[str] = []

    def worker_writer(thread_id: int) -> Writer:
        start = thread_id * chunk
        end = min(start + chunk, n_items)
        stats = compute_chunk_stats(start, end)
        entry = (
            f"thread={thread_id} slice=[{start},{end}) "
            f"sum={stats['sum']:.4f} count={stats['count']}"
        )
        return Writer(stats, [entry])

    for _ in range(n_runs):
        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            writers = list(ex.map(worker_writer, range(n_threads)))
        final_stats, final_log = merge_writers(writers)
        times.append(time.perf_counter() - s)

    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, final_stats, final_log


def _stage2(stats: dict) -> dict:
    """Pure Stage-2 transform: derive secondary metrics from Stage-1 stats."""
    mean = stats['mean']
    spread = stats['max'] - stats['min']
    return {
        'range': spread,
        'cv':    spread / mean if mean != 0.0 else 0.0,
        'sum':   stats['sum'],
        'count': stats['count'],
    }


def run_lock_chained(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, list[dict], list[str]]:
    """
    Two-stage pipeline: lock-protected shared dicts for each stage.

    Each worker acquires the lock once to write both Stage-1 and Stage-2
    results and both log entries. Total lock acquisitions = n_threads.

    Returns:
        (mean_wall_time_s, std_s, ci95_s, stage2_stats_list, combined_log)
    """
    chunk = math.ceil(n_items / n_threads)
    times = []
    final_stats: list[dict] = []
    final_log: list[str] = []

    for _ in range(n_runs):
        shared: dict[int, dict] = {}
        shared_log: list[str] = []
        lock = threading.Lock()

        def worker_lock_chained(thread_id: int) -> None:
            start = thread_id * chunk
            end = min(start + chunk, n_items)
            s1 = compute_chunk_stats(start, end)
            s2 = _stage2(s1)
            e1 = f"s1 thread={thread_id} sum={s1['sum']:.4f} mean={s1['mean']:.4f}"
            e2 = f"s2 thread={thread_id} cv={s2['cv']:.4f} range={s2['range']:.4f}"
            with lock:
                shared[thread_id] = s2
                shared_log.append(e1)
                shared_log.append(e2)

        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(worker_lock_chained, t) for t in range(n_threads)]
            for f in futs:
                f.result()
        times.append(time.perf_counter() - s)
        final_stats = [shared[t] for t in range(n_threads)]
        final_log = list(shared_log)

    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, final_stats, final_log


def run_indexed_chained(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, list[dict], list[str]]:
    """
    Two-stage pipeline: four pre-allocated index-isolated arrays.

    Requires pre-allocating stage1_results, stage2_results, stage1_logs,
    stage2_logs before submission. This cost multiplies with each
    additional stage.

    Returns:
        (mean_wall_time_s, std_s, ci95_s, stage2_stats_list, combined_log)
    """
    chunk = math.ceil(n_items / n_threads)
    times = []
    final_stats: list[dict] = []
    final_log: list[str] = []

    for _ in range(n_runs):
        stage1_results: list = [None] * n_threads
        stage2_results: list = [None] * n_threads
        stage1_logs:    list = [None] * n_threads
        stage2_logs:    list = [None] * n_threads

        def worker_indexed_chained(thread_id: int) -> None:
            start = thread_id * chunk
            end = min(start + chunk, n_items)
            s1 = compute_chunk_stats(start, end)
            s2 = _stage2(s1)
            stage1_results[thread_id] = s1
            stage2_results[thread_id] = s2
            stage1_logs[thread_id] = (
                f"s1 thread={thread_id} sum={s1['sum']:.4f} mean={s1['mean']:.4f}"
            )
            stage2_logs[thread_id] = (
                f"s2 thread={thread_id} cv={s2['cv']:.4f} range={s2['range']:.4f}"
            )

        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(worker_indexed_chained, t) for t in range(n_threads)]
            for f in futs:
                f.result()
        times.append(time.perf_counter() - s)
        final_stats = list(stage2_results)
        final_log = list(stage1_logs) + list(stage2_logs)

    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, final_stats, final_log


def run_writer_chained(n_threads: int, n_items: int, n_runs: int = N_RUNS) -> tuple[float, float, float, list[dict], list[str]]:
    """
    Two-stage pipeline: Writer.bind chains stages with zero coordination code.

    Stage 1 returns Writer(stats, [log1]). Writer.bind(stage2_fn) applies
    the Stage-2 transform and appends its log entry automatically.
    Adding a third stage is one more .bind() call.

    Returns:
        (mean_wall_time_s, std_s, ci95_s, stage2_stats_list, combined_log)
    """
    chunk = math.ceil(n_items / n_threads)
    times = []
    final_stats: list[dict] = []
    final_log: list[str] = []

    def worker_writer_chained(thread_id: int) -> Writer:
        start = thread_id * chunk
        end = min(start + chunk, n_items)
        s1 = compute_chunk_stats(start, end)
        w1 = Writer(s1, [
            f"s1 thread={thread_id} sum={s1['sum']:.4f} mean={s1['mean']:.4f}"
        ])

        def stage2_fn(stats: dict) -> Writer:
            s2 = _stage2(stats)
            return Writer(s2, [
                f"s2 thread={thread_id} cv={s2['cv']:.4f} range={s2['range']:.4f}"
            ])

        return w1.bind(stage2_fn)

    for _ in range(n_runs):
        s = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            writers = list(ex.map(worker_writer_chained, range(n_threads)))
        final_stats, final_log = merge_writers(writers)
        times.append(time.perf_counter() - s)

    mean, std, ci95 = _run_stats(times)
    return mean, std, ci95, final_stats, final_log


def aggregate_sum(stats_list: list[dict]) -> float:
    """Return the sum of the 'sum' fields across all stats dicts."""
    return sum(s['sum'] for s in stats_list)


def compute_reference_sum(n_items: int) -> float:
    """
    Compute the exact aggregate sum sequentially in the main thread.

    Args:
        n_items: Total number of items to process.

    Returns:
        Exact aggregate sum of compute_chunk_stats over [0, n_items).
    """
    return compute_chunk_stats(0, n_items)['sum']


def pct_error(result: float, reference: float) -> float:
    """Return percentage deviation of result from reference."""
    if reference == 0.0:
        return 0.0
    return abs(result - reference) / reference * 100.0


if __name__ == "__main__":
    try:
        os.sched_setaffinity(0, set(ALL_CORES))
    except AttributeError:
        pass

    parser = argparse.ArgumentParser(
        description="Experiment 3: Writer monad vs lock vs indexed structured accumulation"
    )
    args = parser.parse_args()

    gil_enabled = getattr(sys, '_is_gil_enabled', lambda: True)()
    if gil_enabled:
        print(
            "WARNING: GIL is enabled. Run on a free-threading Python build "
            "for accurate results.\n"
            "  - Lock contention overhead will be masked.\n"
            "  - All three approaches will appear equivalently fast.\n"
        )

    print(f"Computing reference aggregate sum (N_ITEMS={N_ITEMS:,})...")
    reference = compute_reference_sum(N_ITEMS)
    print(f"Reference sum: {reference:.6f}\n")

    tw = 14
    ew = 8
    header = (
        f"{'Threads':>7} | "
        f"{'Lock (s) +/-95%CI':>{tw}} | {'Lock err%':>{ew}} | {'Log':>4} | "
        f"{'Indexed +/-95%CI':>{tw}} | {'Idx err%':>{ew}} | "
        f"{'Writer +/-95%CI':>{tw}} | {'Wri err%':>{ew}} | {'Log':>4}"
    )
    sep = "-" * len(header)

    gil_status = "disabled" if not gil_enabled else "ENABLED (inaccurate)"
    print(
        f"Experiment 3: Writer Monad Accumulation — GIL {gil_status}\n"
        f"(N_ITEMS={N_ITEMS:,}, {N_RUNS} runs per measurement, times = mean +/- 95% CI)"
    )
    print(sep)
    print(header)
    print(sep)

    for n in THREAD_COUNTS:
        if n == 16:
            print(f"  {'--- P/E-core boundary: threads >=16 use E-cores (4100 MHz) ---':^{len(sep) - 4}}")

        t_lock,    _, ci_lock,    stats_lock,    log_lock    = run_lock(n, N_ITEMS)
        t_indexed, _, ci_indexed, stats_indexed, log_indexed = run_indexed(n, N_ITEMS)
        t_writer,  _, ci_writer,  stats_writer,  log_writer  = run_writer(n, N_ITEMS)

        err_lock    = pct_error(aggregate_sum(stats_lock),    reference)
        err_indexed = pct_error(aggregate_sum(stats_indexed), reference)
        err_writer  = pct_error(aggregate_sum(stats_writer),  reference)

        lock_str    = f"{t_lock:.4f}+/-{ci_lock:.4f}"
        indexed_str = f"{t_indexed:.4f}+/-{ci_indexed:.4f}"
        writer_str  = f"{t_writer:.4f}+/-{ci_writer:.4f}"

        print(
            f"{n:>7} | "
            f"{lock_str:>{tw}} | {err_lock:>{ew}.4f} | {len(log_lock):>4} | "
            f"{indexed_str:>{tw}} | {err_indexed:>{ew}.4f} | "
            f"{writer_str:>{tw}} | {err_writer:>{ew}.4f} | {len(log_writer):>4}"
        )

    print(sep)
    print()
    print("Lock:    one threading.Lock acquisition per thread at completion")
    print("Indexed: pre-allocated results[tid] / logs[tid] — no lock, no shared object")
    print("Writer:  Writer(stats, [log]) returned as value — no shared object, log free")
    print()
    print("Error % = |aggregate_sum - reference| / reference x 100")
    print("Log     = number of per-thread log strings collected by main thread")
    print(f"Times   = mean +/- 95% CI  (N_RUNS={N_RUNS})")
    print()
    print(f"Reference aggregate sum: {reference:.6f}")
    print()
    print("Writer monad advantages over Indexed:")
    print("  - No pre-coordination on worker count (dynamic dispatch possible)")
    print("  - No pre-allocation of result/log slots")
    print("  - Composes: Writer.bind chains structured computations without index tracking")
    print("  - Generalises to arbitrary result types with zero accumulation code change")

    print()
    print("=" * len(sep))
    print("Two-Stage Composability Demonstration")
    print(
        "Stage 1: compute_chunk_stats  ->  Stage 2: derive {range, cv, sum, count}\n"
        "Correctness: stage2 aggregate sum == reference  |  Log count == 2 x n_threads"
    )
    print("=" * len(sep))

    ch_header = (
        f"{'Threads':>7} | "
        f"{'Lock +/-95%CI':>{tw}} | {'Lock err%':>{ew}} | {'Log':>4} | "
        f"{'Indexed +/-95%CI':>{tw}} | {'Idx err%':>{ew}} | {'Log':>4} | "
        f"{'Writer +/-95%CI':>{tw}} | {'Wri err%':>{ew}} | {'Log':>4}"
    )
    ch_sep = "-" * len(ch_header)
    print(ch_sep)
    print(ch_header)
    print(ch_sep)

    for n in THREAD_COUNTS:
        if n == 16:
            print(f"  {'--- P/E-core boundary (n=16) ---':^{len(ch_sep) - 4}}")

        t_lc,  _, ci_lc,  sl_lc,  ll_lc  = run_lock_chained(n, N_ITEMS)
        t_ic,  _, ci_ic,  sl_ic,  ll_ic  = run_indexed_chained(n, N_ITEMS)
        t_wc,  _, ci_wc,  sl_wc,  ll_wc  = run_writer_chained(n, N_ITEMS)

        err_lc = pct_error(aggregate_sum(sl_lc), reference)
        err_ic = pct_error(aggregate_sum(sl_ic), reference)
        err_wc = pct_error(aggregate_sum(sl_wc), reference)

        lc_str = f"{t_lc:.4f}+/-{ci_lc:.4f}"
        ic_str = f"{t_ic:.4f}+/-{ci_ic:.4f}"
        wc_str = f"{t_wc:.4f}+/-{ci_wc:.4f}"

        print(
            f"{n:>7} | "
            f"{lc_str:>{tw}} | {err_lc:>{ew}.4f} | {len(ll_lc):>4} | "
            f"{ic_str:>{tw}} | {err_ic:>{ew}.4f} | {len(ll_ic):>4} | "
            f"{wc_str:>{tw}} | {err_wc:>{ew}.4f} | {len(ll_wc):>4}"
        )

    print(ch_sep)
    print()
    print("Coordination objects per stage added:")
    print("  Lock:    +1 shared dict  +1 lock acquisition per thread")
    print("  Indexed: +2 pre-allocated arrays (results + logs) — 4 arrays total across 2 stages")
    print("  Writer:  +0 (one .bind() call; merge_writers unchanged)")
    print()
    print("Log order:")
    print("  Lock:    arrival order (non-deterministic interleaving of s1/s2 entries)")
    print("  Indexed: all s1 entries then all s2 entries (stages separated)")
    print("  Writer:  s1+s2 together per thread in submission order (stages co-located)")
