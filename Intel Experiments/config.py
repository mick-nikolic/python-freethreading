"""
Shared configuration constants for all experiments.

Target hardware: Intel Core i7-13700 (Raptor Lake), 24 logical CPUs.

Core layout:
  P-cores (Performance): logical CPUs 0-15.
    8 physical P-cores, each with one hyperthreading sibling.
    Maximum clock: 5200 MHz.

  E-cores (Efficiency): logical CPUs 16-23.
    8 E-cores, no hyperthreading.
    Maximum clock: 4100 MHz.

The P/E-core boundary at n=16 is the key architectural inflection
point: adding threads beyond 16 spills onto the slower E-cores.

THREAD_COUNTS captures the single-thread baseline, the P/E boundary,
and the full 24-core ceiling.

N_RUNS=10 repetitions with 95% CI suppress OS scheduling noise.
"""

THREAD_COUNTS: list[int] = [1, 2, 4, 6, 8, 12, 16, 20, 24]

N_ITEMS: int = 500_000

N_RUNS: int = 10

ALL_CORES: list[int] = list(range(24))

P_CORES: list[int] = list(range(16))

E_CORES: list[int] = list(range(16, 24))
