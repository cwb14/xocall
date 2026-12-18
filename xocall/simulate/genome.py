"""Random reference genomes, SNVs, and reads with substitution errors."""
import contextlib
import gzip
import math
import os
import re

import numpy as np
import pysam

_BASES = np.frombuffer(b"ACGTN", dtype=np.uint8)
_CODE = np.full(256, 4, dtype=np.uint8)
for _i, _c in enumerate(b"ACGT"):
    _CODE[_c] = _CODE[_c + 32] = _i            # upper and lower case
_COMP = np.array([3, 2, 1, 0, 4], dtype=np.uint8)
_CHUNK_BP = 4_000_000                          # read bases drawn per batch


def _codes(seq: str) -> np.ndarray:
    return _CODE[np.frombuffer(seq.encode(), dtype=np.uint8)]


def _text(codes: np.ndarray) -> str:
    return _BASES[codes].tobytes().decode()


def revcomp(seq: str) -> str:
    """Reverse complement (non-ACGT bases become N)."""
    return _text(_COMP[_codes(seq)][::-1])


def random_genome(sizes: dict[str, int], seed: int) -> dict[str, str]:
    """Uniform random ACGT sequence per name."""
    rng = np.random.default_rng(seed)
    return {c: _text(rng.integers(0, 4, int(n)).astype(np.uint8)) for c, n in sizes.items()}


def mutate(seq: str, positions: np.ndarray, rng) -> str:
    """Copy of seq with an SNV at each 0-based position (a base drawn from the three others)."""
    a = _codes(seq).copy()
    pos = np.asarray(positions, dtype=np.int64)
    if pos.size and (pos.min() < 0 or pos.max() >= a.size):
        raise ValueError("mutate: position outside the sequence")
    old = a[pos]
    a[pos] = np.where(old < 4, (old + rng.integers(1, 4, pos.size)) % 4, rng.integers(0, 4, pos.size))
    return _text(a)


def write_fasta(seqs: dict[str, str], path: str) -> None:
    """FASTA with 60 bases per line; bgzip-compressed (indexable by samtools faidx) if path ends in .gz."""
    fh = pysam.BGZFile(path, "wb") if path.endswith(".gz") else open(path, "wb")
    with fh:
        for name, s in seqs.items():
            b = s.encode()
            fh.write(b">" + name.encode() + b"\n" + b"\n".join(b[i:i + 60] for i in range(0, len(b), 60)) + b"\n")


def r2_path(path: str) -> str:
    """Path of the second mate file: the last '_R1' in the file name becomes '_R2'; without '_R1', '_R2'
    goes before the FASTQ extension (reads.fq.gz -> reads_R2.fq.gz)."""
    d, b = os.path.split(path)
    i = b.rfind("_R1")
    if i >= 0:
        return os.path.join(d, b[:i] + "_R2" + b[i + 3:])
    root, ext = re.match(r"^(.*?)((?:\.(?:fastq|fq))?(?:\.gz)?)$", b).groups()
    return os.path.join(d, root + "_R2" + ext)


def _reads(codes, frm, n, rc, error, rng):
    """(m, n) base codes starting at frm, reverse-complemented where rc, with substitution errors."""
    r = codes[frm[:, None] + np.arange(n)]
    r[rc] = _COMP[r[rc][:, ::-1]]
    hit = (rng.random(r.shape) < error) & (r < 4)
    r[hit] = (r[hit] + rng.integers(1, 4, int(hit.sum()))) % 4
    return _BASES[r]


def simulate_reads(seqs: dict[str, str], depth: float, length: int, error: float, seed: int, path: str,
                   paired: bool = False) -> None:
    """Reads drawn uniformly from both strands to `depth`, with substitution errors at rate `error`
    (quality = that rate in Phred). FASTQ, gzipped if path ends in .gz.
    Read name: <index>:<chrom>:<start>:<strand>:<end>, the source fragment [start, end) 0-based on the
    forward strand. paired=True: fragments of about 3 x length (10% SD); R1 goes to `path`, R2 to
    r2_path(path) (the last '_R1' in the name becomes '_R2', else '_R2' before the extension)."""
    rng = np.random.default_rng(seed)
    q = 41 if error <= 0 else int(np.clip(round(-10 * math.log10(error)), 2, 41))
    opener = (lambda p: gzip.open(p, "wb", compresslevel=1)) if path.endswith(".gz") else (lambda p: open(p, "wb"))
    with opener(path) as f1, (opener(r2_path(path)) if paired else contextlib.nullcontext()) as f2:
        k = 0
        for chrom, seq in seqs.items():
            size = len(seq)
            if size == 0:
                continue
            codes = _codes(seq)
            rl = min(int(length), size)
            qual = b"+\n" + bytes([33 + q]) * rl + b"\n"
            total = int(round(depth * size / (rl * (2 if paired else 1))))
            step = max(1, _CHUNK_BP // rl)
            for done in range(0, total, step):
                m = min(step, total - done)
                if paired:
                    flen = np.clip(np.rint(rng.normal(3 * rl, 0.3 * rl, m)), rl, size).astype(np.int64)
                else:
                    flen = np.full(m, rl, dtype=np.int64)
                start = (rng.random(m) * (size - flen + 1)).astype(np.int64)
                end = start + flen
                minus = rng.random(m) < 0.5
                r1 = _reads(codes, np.where(minus, end - rl, start), rl, minus, error, rng)
                names = [f"@{k + j}:{chrom}:{s}:{'-' if mi else '+'}:{e}\n".encode()
                         for j, (s, e, mi) in enumerate(zip(start.tolist(), end.tolist(), minus.tolist()))]
                f1.write(b"".join(nm + r.tobytes() + b"\n" + qual for nm, r in zip(names, r1)))
                if paired:
                    r2 = _reads(codes, np.where(minus, start, end - rl), rl, ~minus, error, rng)
                    f2.write(b"".join(nm + r.tobytes() + b"\n" + qual for nm, r in zip(names, r2)))
                k += m
