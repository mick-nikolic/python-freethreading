"""
Shared configuration constants for all experiments.

Target hardware: AMD EPYC 7B13 (Milan), 16 physical cores.

Core layout:
  16 physical P-cores across two Core Complex Dies (CCDs):
    CCD 0: cores 0-7
    CCD 1: cores 8-15

  No hyperthreading (Thread(s) per core = 1).
  No E-core tier — all cores are identical, running at the same frequency.

All cores are homogeneous. There is no architectural boundary analogous
to the Intel P/E-core split. Scaling curves are expected to be smooth
across all thread counts.

THREAD_COUNTS captures the single-thread baseline and the full 16-core ceiling.

N_RUNS=10 repetitions with 95% CI suppress OS scheduling noise.
"""

THREAD_COUNTS: list[int] = [1, 2, 4, 6, 8, 10, 12, 14, 16]

N_ITEMS: int = 500_000

N_RUNS: int = 10

ALL_CORES: list[int] = list(range(16))

P_CORES: list[int] = list(range(16))

E_CORES: list[int] = []
