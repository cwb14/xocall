import os

# keep tests light on a shared machine: at most 4 threads, no huge-page stalls
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import pytest  # noqa: E402


@pytest.fixture
def tiny_ref(tmp_path):
    """Random 3-chromosome reference (5, 3 and 1 kb) written as FASTA; returns (path, seqs)."""
    from xocall.simulate.genome import random_genome, write_fasta
    seqs = random_genome({"c1": 5000, "c2": 3000, "c3": 1000}, seed=7)
    path = str(tmp_path / "ref.fa")
    write_fasta(seqs, path)
    return path, seqs
