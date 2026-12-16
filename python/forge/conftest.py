"""Keeps the forge test suite light on the shared box (set before numpy is first imported)."""

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
