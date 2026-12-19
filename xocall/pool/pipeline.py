"""xocall pool: crossovers on single DNA molecules in long reads from pooled gametes (pollen, sperm) of one
heterozygous individual.

Each read is one molecule. Its alleles at marker sites (where the individual's two haplotypes differ) are
weighed for one switch of parental haplotype against none (call.py), integrated over the read's own miscall
rate, whose spread between reads is fitted from the sample. The prior odds of a switch are a fixed low crossover
rate x the read's window, the informative span (first to last marker locus) minus 2 kb at each end, where a switch
could not be told from a conversion tract at the read end. A read is a crossover read when a switch is then the more
likely explanation; its interval is the 95% credible interval of the switch position. Reads with a supplementary
alignment (chimeras) or with two or more switches are set aside as complex, and of a molecule read twice one read is
used (copies.py).

The rate is the number of crossover reads over the summed windows and over the chance that a crossover in them is
called, which crossovers planted into the sample's own reads give (power.py): corrected for read length, marker
density and weak reads, and as reliable as the calls. The landscape, its hot spots and the map use the same calls and
the chance of a call in each window (windows.py). A second rate, fitted by EM to all reads with the undecided ones, is
given beside it: where it is clearly higher, undecided reads pile up, which points to wrong markers. A control sample
(somatic tissue of the same individual) run the same way gives the false-positive rate.

Three checks guard against faults of the markers. Markers whose allele balance among the pool reads differs
from that of the markers on both sides (a marker wrong in one haplotype, or not heterozygous) are dropped
(qc.allele_balance); then markers that the reads contradict more often than miscalls explain
(qc.marker_counts); both go to markers_dropped.bed.gz, before anything is fitted. And a site where more reads
switch than the background plus the strongest hotspot can carry (a phase error, a marker or assembly
artifact; undecided reads count too) has its reads flagged recurrent_switch; the phase set is broken there, and the
sample is checked, fitted and called again (qc.site_test).

Work runs in jobs of at most about CHUNK_READS reads: a stretch of a large sequence, or many small sequences
whole, so files and overhead follow the number of jobs, not of sequences. The alleles of each job are cached, so a
run that stops resumes where it was. Markers are numbered through all sequences (_State), and where sequences
are handled together their positions lie on one joint axis, each sequence after the one before.
"""
import argparse
import concurrent.futures as cf
import contextlib
import gzip
import importlib
import itertools
import json
import math
import os
import re
import shutil
from typing import NamedTuple

import numpy as np
import pandas as pd
import pysam
from scipy.special import expit

from .. import constants, layout, model, refs, samplesheet
from ..run import Run
from . import _constants as K
from . import call, copies, foreign, power, qc, reads

EVIDENCE_COLUMNS = ["sample", "read", "chrom", "kind", "pos", "allele"]
COPY_COLUMNS = ["sample", "read", "chrom", "start", "end", "kept"]
CONTROL_TABLE = "control_crossovers.tsv"
CONTROL_HEADER = ("# reads of the control samples that are called as crossovers (columns as in crossovers.tsv): false calls, "
                  "since the control went through no meiosis. Calls of the pool at the same places are suspect")
COMPLEX_COLUMNS = ["sample", "read", "chrom", "start", "end", "reason", "n_loci"]
SAMPLE_COLUMNS = ["sample", "role", "reads", "informative_reads", "crossover_reads", "recurrent_switch_reads",
                  "complex_reads", "informative_span_bp", "crossovers_per_mb", "called_per_mb", "power",
                  "fitted_error", "error_sd", "expected_crossovers", "expected_false_calls", "end_switch_rate",
                  "em_iterations", "crossovers_per_mb_upper", "crossovers_per_mb_lower", "power_lower", "power_upper",
                  "with_undecided_per_mb", "with_undecided_lower", "with_undecided_upper", "read_twice",
                  "read_twice_by_chance"]
# crossovers_per_mb: crossover_reads / (informative_span_bp x power), with its 95% interval; power: the chance that a
# crossover in the informative span is called; with_undecided_per_mb: the rate fitted to all reads, undecided ones too
# (expected_crossovers / informative_span_bp); read_twice: second copies of molecules left out (read_twice.tsv), and how
# many of them are expected to be other molecules that share both ends by chance
DROPPED_EXTRA = ("reason", "reads", "observed", "expected")
# markers_dropped.bed.gz: reason allele_balance (reads: pool reads showing either allele; observed: of them
# showing a2; expected: from the markers on both sides) or disagreement (reads: reads testing the marker;
# observed: of them disagreeing; expected: from the miscall rate)
# reads_fit_neither_parent (reads: judged reads over the marker; observed: of them fitting neither parent),
# one_allele_missing (as allele_balance), one_parent_switches (reads: fitting reads; observed: of them contradicting
# the rest of their own read there), too_deep (observed: reads over the marker; expected: the ordinary depth there),
# parent_reads_mixed, and between_failed_markers (foreign.fill)
NOCALL_REASON = "no informative read span"
NOCALL_FAILED = "markers_fail_in_the_pool:_only_reads_spanning_the_stretch_can_show_a_crossover"
RECURRENT = "recurrent_switch"
_CACHE_VERSION = 5
_SEED = 1                      # fixed seed: planted crossovers and evidence neighbors are reproducible
_BLOCK_READS = 20_000          # reads per vectorized block in a worker (temporary arrays: ~100 bytes per allele)
_EM_ROWS = 1_000_000           # segments per block when the EM reads its terms back from disk (24 MB)


def add_arguments(p) -> None:
    p.add_argument("-r", "--ref", required=True, metavar="FASTA", help="reference genome (FASTA, plain or bgzipped)")
    p.add_argument("-s", "--samples", metavar="TSV",
                   help="sample sheet: columns sample, role (pool, control, parent1, parent2), file, optional tech "
                        "(hifi, ont; default: chosen from read lengths and qualities)")
    p.add_argument("-o", "--outdir", required=True, metavar="DIR", help="output folder")
    p.add_argument("-t", "--threads", type=int, default=4, metavar="N", help="threads [4]")
    p.add_argument("--pool", action="append", metavar="FILE",
                   help="long reads (FASTQ or sorted BAM) of pooled gametes of one individual; name=FILE sets "
                        "the sample name, FILE:hifi or FILE:ont the kind of reads in a FASTQ [chosen from read "
                        "lengths and qualities]; repeatable")
    p.add_argument("--control", action="append", metavar="FILE",
                   help="long reads of a pool without crossovers (leaf DNA of the same hybrid, or a mixture of its "
                        "parents), to measure the false crossovers of the library; as --pool, repeatable")
    p.add_argument("--parent1", metavar="FILE",
                   help="parent 1 as an assembly (FASTA, or its PAF against -r from minimap2 -c --cs -x asm10, "
                        "ending in .paf or .paf.gz), reads (FASTQ/BAM, FILE:tech as --pool) or VCF (name=FILE picks a "
                        "VCF column). One parent alone works only if the reference genome is the other parent, for "
                        "which it stands in")
    p.add_argument("--parent2", metavar="FILE", help="parent 2, as --parent1")
    p.add_argument("--phased-vcf", metavar="VCF",
                   help="phased heterozygous SNVs of the pooled individual itself (GT 0|1 or 1|0; PS = phase "
                        "set), instead of parents; the first sample column of the file is read")
    p.add_argument("--chroms", metavar="A,B",
                   help="chromosomes to analyze [the sequences holding 95%% of the reference]")
    p.add_argument("--features", action="append", metavar="FILE",
                   help="GFF3 or BED of features (genes, repeats) for the report; repeatable")
    p.add_argument("--window", type=_window, metavar="BP",
                   help=f"landscape window in bp, rounded to a multiple of {K.EXPOSURE_BIN_BP:,} bp (the grid on which "
                        "read exposure is summed) [chosen from the data]")


def _window(text: str) -> int:
    """--window as a whole number of bp, at least 1."""
    try:
        w = int(text)
    except ValueError:
        w = 0
    if w < 1:
        raise argparse.ArgumentTypeError(f"give a whole number of bp, 1 or more (got {text})")
    return w


def _round_window(window: int) -> int:
    """The nearest multiple of EXPOSURE_BIN_BP (at least one bin): exposure is summed on that grid, so only
    such windows get exact exposures."""
    b = K.EXPOSURE_BIN_BP
    return max(1, (2 * int(window) + b) // (2 * b)) * b


# ---------------------------------------------------------------- helpers

def _imap(fn, jobs: list, threads: int):
    """(job index, fn(job)) for every job, in the order they finish; in this process with one thread."""
    if threads <= 1 or len(jobs) <= 1:
        for i, j in enumerate(jobs):
            yield i, fn(j)
        return
    with cf.ProcessPoolExecutor(max_workers=min(threads, len(jobs))) as ex:
        futs = {ex.submit(fn, j): i for i, j in enumerate(jobs)}
        for f in cf.as_completed(list(futs)):
            i = futs.pop(f)                     # drop the future, so its result is freed once the caller is done
            yield i, f.result()


class _Buf:
    """A growing numpy array."""

    def __init__(self, dtype):
        self.a = np.empty(1024, dtype=dtype)
        self.n = 0

    def add(self, x) -> None:
        x = np.asarray(x, dtype=self.a.dtype).ravel()
        need = self.n + x.size
        if need > self.a.size:
            grown = np.empty(max(need, 2 * self.a.size), dtype=self.a.dtype)
            grown[:self.n] = self.a[:self.n]
            self.a = grown
        self.a[self.n:need] = x
        self.n = need

    def get(self) -> np.ndarray:
        return self.a[:self.n]


def _add_hist(acc: np.ndarray, h: np.ndarray) -> np.ndarray:
    if h.size > acc.size:
        acc = np.r_[acc, np.zeros(h.size - acc.size, dtype=acc.dtype)]
    acc[:h.size] += h
    return acc


def _write_raw(a: np.ndarray, path: str) -> None:
    tmp = path + ".tmp"
    np.ascontiguousarray(a).tofile(tmp)
    os.replace(tmp, path)


def _read_raw(path: str, dtype, width: int) -> np.ndarray:
    if not os.path.exists(path):
        return np.zeros((0, width), dtype=dtype)
    return np.fromfile(path, dtype=dtype).reshape(-1, width)


def _load(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _copies_path(cache: str) -> str:
    """The file naming the second copies of molecules among the reads of an alleles file (_mark_copies)."""
    return os.path.join(os.path.dirname(cache), "copies." + os.path.basename(cache).removeprefix("alleles."))


def _alleles(cache: str) -> dict:
    """The reads of an alleles file (_extract) without the second copies of molecules read twice (_mark_copies)."""
    d = _load(cache)
    second = _load(_copies_path(cache))["second"]
    if second.any():
        of = np.repeat(second, np.diff(d["off"]))
        n = np.diff(d["off"])[~second]
        d.update(idx=d["idx"][~of], allele=d["allele"][~of], off=np.r_[0, np.cumsum(n)],
                 first=d["first"] - np.r_[0, np.cumsum(second)][d["first"]],
                 **{k: d[k][~second] for k in ("names", "supp", "start", "end", "qlen")})
    return d


def _mark_copies(sample: str, jobs: dict) -> tuple[list, float, int]:
    """Find the molecules read twice among the reads of one sample (copies) and mark the second copies of each alleles
    file in a file beside it (_copies_path). jobs: {alleles file: its stretches}, in genome order. Only reads that could
    show a crossover are looked at: in one piece and longer than two shortest sides. Returns (a row of COPY_COLUMNS per
    second copy, how many of them are expected to be independent reads, reads looked at)."""
    by_seq: dict = {}
    for path, pieces in jobs.items():
        for i, p in enumerate(pieces):
            by_seq.setdefault(p.chrom, []).append((path, i))
    columns = ("mol_start", "mol_end", "reverse", "error", "start", "end", "names")
    looked, nears = {}, {}
    for c, parts in by_seq.items():
        at, cols = [], []
        for path, i in parts:
            with np.load(path) as z:
                a, b = z["first"][i:i + 2]
                use = ~z["supp"][a:b] & (z["end"][a:b] - z["start"][a:b] > 2 * K.MIN_SIDE_BP)
                cols.append([z[k][a:b][use] for k in columns])
            at.append((path, a + np.flatnonzero(use)))
        looked[c] = at, [np.concatenate(x) for x in zip(*cols)]
        nears[c] = copies.near(*looked[c][1][:3])
    f = copies.fit(list(nears.values()))
    second, rows, lost = {path: [] for path in jobs}, [], 0.0
    for c, (at, (*_, error, start, end, names)) in looked.items():
        kept, x = copies.second_copies(nears[c], f, end - start, error)
        lost += x
        rows += [(sample, names[i].decode(), c, int(start[i]), int(end[i]), names[kept[i]].decode())
                 for i in np.flatnonzero(kept >= 0)]
        for (path, k), v in zip(at, np.split(kept >= 0, np.cumsum([k.size for _, k in at])[:-1])):
            second[path].append(k[v])
    for path, ks in second.items():
        with np.load(path) as z:
            mask = np.zeros(z["supp"].size, bool)
        mask[np.concatenate(ks)] = True
        tmp = _copies_path(path)[:-4] + ".tmp.npz"
        np.savez(tmp, second=mask)
        os.replace(tmp, _copies_path(path))
    return rows, lost, sum(x.around.size for x in nears.values())


class Piece(NamedTuple):
    """One stretch [start, end) (0-based, half-open) of a sequence: what a job works on, one or many."""
    chrom: str
    start: int
    end: int
    index: int                 # the sequence's number among those analyzed
    offset: int                # position on the joint axis = position + offset
    lo: int                    # the sequence's markers: numbers lo .. hi - 1
    hi: int


def _name(sample: str, k: int) -> str:
    return f"{reads.safe_name(sample)}.{k:05d}"


def _chunks(bam: str, ref: str, chroms: list, sizes: dict) -> list[list[tuple]]:
    """Jobs, each a list of stretches (chrom, start, end; 0-based, half-open), in the order of the sequences,
    from the read counts of the BAM index. A sequence with more than CHUNK_READS reads is cut into stretches of
    about that many, a job each. Neighboring sequences with few reads are packed whole into one job, up to
    1 / PACK_JOBS of the reads (at most CHUNK_READS). Without read counts in the index (CRAM), lengths take
    their place: stretches and packs of CHUNK_BP_NO_INDEX_STATS bp."""
    counts = None
    with pysam.AlignmentFile(bam, reference_filename=ref) as bf:
        if bf.is_bam:
            try:
                counts = {s.contig: s.mapped for s in bf.get_index_statistics()}
            except (ValueError, AttributeError):
                counts = None
    total = sum(counts.get(c, 0) for c in chroms) if counts is not None else 0
    if total == 0:
        counts, pack = sizes, K.CHUNK_BP_NO_INDEX_STATS
    else:
        pack = min(K.CHUNK_READS, math.ceil(total / K.PACK_JOBS))
    jobs, room = [], 0
    for c in chroms:
        n, w = int(sizes[c]), counts.get(c, 0)
        if w > pack:
            step = pack if counts is sizes else max(1, math.ceil(n / math.ceil(w / K.CHUNK_READS)))
            jobs += [[(c, s, min(n, s + step))] for s in range(0, n, step)]
            room = 0
        elif jobs and w <= room:
            jobs[-1].append((c, 0, n))
            room -= w
        else:
            jobs.append([(c, 0, n)])
            room = pack - w
    return jobs


def _markers_of(d: dict, k: int, job: dict):
    """Positions, alleles and phase sets of read k's kept markers."""
    o0, o1 = d["off"][k], d["off"][k + 1]
    i = d["idx"][o0:o1].astype(np.int64) - job["base"]
    a = d["allele"][o0:o1]
    keep = job["keep"]
    if keep is not None:
        m = keep[i]
        i, a = i[m], a[m]
    return job["pos"][i], a, job["ps"][i]


def pick_neighbors(starts, ends, read_starts, read_ends, cap: int, rng) -> list[np.ndarray]:
    """For each interval [starts[i], ends[i]), the indices of at most `cap` reads overlapping it (reference
    spans read_starts, read_ends), drawn at random when more overlap."""
    read_starts = np.asarray(read_starts, dtype=np.int64)
    read_ends = np.asarray(read_ends, dtype=np.int64)
    o = np.argsort(read_starts, kind="stable")
    rs, re_ = read_starts[o], read_ends[o]
    longest = int((re_ - rs).max()) if rs.size else 0
    out = []
    for s, e in zip(np.asarray(starts), np.asarray(ends)):
        c = np.arange(np.searchsorted(rs, s - longest, side="left"), np.searchsorted(rs, e, side="left"))
        c = c[re_[c] > s]
        if c.size > cap:
            c = rng.choice(c, cap, replace=False)
        out.append(np.sort(o[c]))
    return out


def _weighted_median_hist(h: np.ndarray) -> float:
    """The value below which half of the total weight lies, from weights per value (h[value])."""
    if h.size == 0 or h.sum() <= 0:
        return 0.0
    cw = np.cumsum(h)
    return float(np.searchsorted(cw, cw[-1] / 2))


def _n50_hist(h: np.ndarray) -> int:
    """N50 from read counts per length (h[length])."""
    if h.size == 0 or h.sum() == 0:
        return 0
    bases = np.arange(h.size, dtype=np.float64) * h
    cum = np.cumsum(bases[::-1])
    return int(h.size - 1 - np.searchsorted(cum, bases.sum() / 2))


def _bins(s: np.ndarray, e: np.ndarray) -> tuple[int, np.ndarray]:
    """The windows [s, e) of one stretch summed on the grid of EXPOSURE_BIN_BP bins: (index of the first
    bin, bp x windows in each bin from it on). Each window adds its overlap with each bin, so the total is
    exact. Bin integrals come from F(x) = sum over windows of the bp of [s, e) left of x."""
    if s.size == 0:
        return 0, np.zeros(0)
    b = K.EXPOSURE_BIN_BP
    b0, b1 = int(s.min()) // b, (int(e.max()) - 1) // b + 1
    g = np.arange(b0, b1 + 1, dtype=np.int64) * b
    ss, es = np.sort(s), np.sort(e)
    cs, ce = np.r_[0, np.cumsum(ss)], np.r_[0, np.cumsum(es)]
    i, j = np.searchsorted(ss, g, side="left"), np.searchsorted(es, g, side="left")
    f = (i * g - cs[i]) - (j * g - ce[j])
    return b0, np.diff(f).astype(np.float64)


def _exposure_from_bins(grid: dict, sizes: dict) -> model.Exposure:
    """A model.Exposure whose weight in each bin is the bin's bp x windows over its length."""
    ex = model.Exposure(sizes)
    b = K.EXPOSURE_BIN_BP
    for c, v in grid.items():
        k = np.flatnonzero(v > 0)
        if k.size:
            lo, hi = k * b, np.minimum((k + 1) * b, sizes[c])
            ex.add(c, lo, hi, v[k] / (hi - lo))
    ex.finalize()
    return ex


# ---------------------------------------------------------------- work on one stretch (worker processes)

def _extract(job: dict) -> None:
    """Alleles of every read of one sample starting in the job's stretches, saved as a compact npz: per read
    its name, the columns of reads.Read (qlen: its length) and the offsets into idx (marker number)
    and allele (0 = a1, 1 = a2, call.THIRD = neither); first: the number of the first read of each stretch, and the
    number of reads."""
    pos, codes = (np.load(f"{job['markers']}.{x}.npy", mmap_mode="r") for x in ("pos", "alleles"))
    stats: dict = {}
    names, first = [], [0]
    cols = {k: _Buf(t) for k, t in dict(supp=bool, start=np.int64, end=np.int64, length=np.int64, mol_start=np.int64,
                                        mol_end=np.int64, reverse=bool, error=np.float32).items()}
    off, idx, al = _Buf(np.int64), _Buf(np.int32), _Buf(np.int8)
    off.add(0)
    n = 0
    with pysam.AlignmentFile(job["bam"], reference_filename=job["ref"]) as bf:
        for p in job["pieces"]:
            for r in reads.scan_arrays(
                    bf, p.chrom, np.asarray(pos[p.lo:p.hi]), np.asarray(codes[0, p.lo:p.hi]),
                    np.asarray(codes[1, p.lo:p.hi]), stats, p.start, p.end):
                names.append(r.name)
                for k, b in cols.items():
                    b.add(getattr(r, k))
                idx.add(r.idx + p.lo)
                al.add(r.allele)
                n += r.idx.size
                off.add(n)
            first.append(len(names))
    ii = idx.get()
    lo, hi = (int(ii.min()), int(ii.max()) + 1) if ii.size else (0, 0)
    tmp = job["out"][:-4] + ".tmp.npz"
    np.savez_compressed(
        tmp, names=np.array(names, dtype="S") if names else np.zeros(0, dtype="S1"),
        **{"qlen" if k == "length" else k: b.get() for k, b in cols.items()}, off=off.get(), idx=ii, allele=al.get(),
        first=np.array(first, dtype=np.int64), idx_lo=np.int64(lo), idx_hi=np.int64(hi),
        stats_keys=np.array(list(stats), dtype=str), stats_vals=np.array(list(stats.values()), dtype=np.int64))
    os.replace(tmp, job["out"])


def _stats_chunk(job: dict) -> dict:
    """Counts of one sample's reads in one job: per-read triplet counts (as (k, n, reads) pairs; without the reads
    marked in job['skip'], if given, as fitting neither parent), and
    by job['mode']: 'balance': per marker, reads showing either allele and reads showing a2
    (qc.allele_counts); 'qc': per-marker tested and disagreeing counts (qc.marker_counts); 'pairs': no
    more."""
    d = _alleles(job["cache"])
    use = ~d["supp"]
    if job.get("skip"):
        use &= ~_load(job["skip"])["misfit"]
    d["off"], d["idx"], d["allele"] = qc.two_alleles(d["off"], d["idx"], d["allele"])
    pos, ps, keep, base, mode = job["pos"], job["ps"], job["keep"], job["base"], job["mode"]
    a = np.zeros(pos.size, np.int64) if mode != "pairs" else None
    b = np.zeros(pos.size, np.int64) if mode != "pairs" else None
    pairs = []
    for r0 in range(0, use.size, _BLOCK_READS):
        r1 = min(use.size, r0 + _BLOCK_READS)
        o0, o1 = d["off"][r0], d["off"][r1]
        off = d["off"][r0:r1 + 1] - o0
        idx = d["idx"][o0:o1].astype(np.int64) - base
        al = d["allele"][o0:o1]
        if mode == "balance":
            n, k2 = qc.allele_counts(off, idx, al, pos.size, use[r0:r1], keep)
            a += n
            b += k2
        k, n = qc.triplet_counts(off, idx, al, pos, ps, use[r0:r1], keep)
        pairs.append(qc.count_pairs(k, n))
        if mode == "qc":
            lo, t, x = qc.marker_counts(off, idx, al, ps, use[r0:r1], keep)
            a[lo:lo + t.size] += t
            b[lo:lo + x.size] += x
    return dict(sample=job["sample"], base=base, reads=int(use.sum()),
                pairs=qc.merge_pairs(pairs), a=a, b=b)


def _block_chunk(job: dict) -> dict:
    """Cut every read of one job (with a supplementary alignment or not: the aligned part is one molecule) into
    blocks of one haplotype (call.haplotype_path), saved to job['blocks']: per block its haplotype, the haplotype of
    the largest block of its read and phase set, contradicting loci k and loci n (foreign.block_counts), its read,
    and per marker of the cache the number of its block (-1: none). Returned, for the reads without a supplementary
    alignment: pairs, the (k, n, blocks) of all blocks; two, the k and n of both parts of every read of two parts
    (foreign.parts) long enough for a callable switch; long, the number of reads that long."""
    d = _alleles(job["cache"])
    off, al = d["off"], d["allele"]
    i = d["idx"].astype(np.int64) - job["base"]
    of = np.full(i.size, -1, dtype=np.int32)
    ok = np.ones(i.size, bool) if job["keep"] is None else job["keep"][i]
    cols = [_Buf(np.int32) for _ in range(5)]
    n_blocks = n_long = 0
    two = _Buf(np.int32)
    for r in range(d["supp"].size):
        at = off[r] + np.flatnonzero(ok[off[r]:off[r + 1]])
        ps = job["ps"][i[at]]
        for v in np.unique(ps):
            sel = at[ps == v] if ps.size and (ps != v).any() else at
            p = job["pos"][i[sel]]
            q, a, third = call.split_third(p, al[sel])
            first, last, la = call.collapse(q, a)
            if la.size == 0:
                continue
            path = call.haplotype_path(la, job["prior"])
            b, k, n = foreign.block_counts(first, la, path, third)
            of[sel] = n_blocks + np.clip(np.searchsorted(first[b], p, side="right") - 1, 0, None)
            state = path[b]
            for c, x in zip(cols, (state, np.full(b.size, state[np.argmax(n)]), k, n, np.full(b.size, r))):
                c.add(x)
            n_blocks += b.size
            if not d["supp"][r] and last[-1] + 1 - first[0] > 2 * K.MIN_SIDE_BP:
                n_long += 1
                pk, pn = foreign.parts(first, la, path, third)
                if pk.size == 2:
                    two.add((*pk, *pn))
    state, most, k, n, read = (c.get() for c in cols)
    np.savez(job["blocks"][:-4] + ".tmp.npz", state=state, most=most, k=k, n=n, read=read, of=of)
    os.replace(job["blocks"][:-4] + ".tmp.npz", job["blocks"])
    called = ~d["supp"][read]
    return dict(sample=job["sample"], pairs=qc.count_pairs(k[called], n[called]),
                two=two.get().reshape(-1, 4), long=n_long)


def _marker_chunk(job: dict) -> dict:
    """What the reads of one job say about each marker, from their blocks and the sample's foreign.Fit: the counts
    foreign.marker_odds takes, over the markers of the job's range, and the depth over those of each stretch (first
    marker, reads covering each). Marks the reads with a block that fits neither parent (job['skip'])."""
    d, b = _alleles(job["cache"]), _load(job["blocks"])
    fit, m = job["fit"], job["pos"].size
    misfit = foreign.log_odds(b["k"], b["n"], fit) > 0
    judged, poor = b["n"] >= foreign.poor_from(fit), foreign.poor(b["k"], b["n"], fit)
    bad = np.zeros(d["supp"].size, bool)
    bad[b["read"][misfit]] = True
    np.savez(job["skip"][:-4] + ".tmp.npz", misfit=bad)
    os.replace(job["skip"][:-4] + ".tmp.npz", job["skip"])
    has = np.flatnonzero(b["of"] >= 0)
    has = has[np.argsort(b["of"][has], kind="stable")]              # block by block, each in marker order
    i, of = d["idx"][has].astype(np.int64) - job["base"], b["of"][has]
    wrong = d["allele"][has] != b["state"][of]
    poor_at, foreign_at = np.zeros(i.size, bool), np.zeros(i.size, bool)
    lo = np.searchsorted(of, np.arange(b["k"].size + 1))
    for x in np.flatnonzero(poor | misfit):
        u, v = foreign.foreign_stretch(wrong[lo[x]:lo[x + 1]], fit)
        poor_at[lo[x] + u:lo[x] + v] = True
        foreign_at[lo[x] + u:lo[x] + v] = misfit[x]
    count = lambda q: np.bincount(i[q], minlength=m)
    fits, on2, rest2 = ~foreign_at, (b["state"] == 1)[of], (b["most"] == 1)[of]
    out = dict(reads=count(judged[of]), neither=count(judged[of] & poor_at), n1=count(fits & ~rest2),
               n2=count(fits & rest2), x1=count(fits & ~rest2 & on2), x2=count(fits & rest2 & ~on2),
               on2=count(fits & on2))
    depth = []
    pos = np.load(f"{job['markers']}.pos.npy", mmap_mode="r")
    for p, r0, r1 in zip(job["pieces"], d["first"], d["first"][1:]):
        x = np.asarray(pos[p.lo:p.hi])
        u, v = np.searchsorted(x, d["start"][r0:r1]), np.searchsorted(x, d["end"][r0:r1])
        if u.size and v.max() > u.min():
            lo, size = int(u.min()), int(v.max() - u.min())
            depth.append((p.lo + lo, np.cumsum(np.bincount(u - lo, minlength=size + 1)
                                               - np.bincount(v - lo, minlength=size + 1))[:size]))
    return dict(sample=job["sample"], base=job["base"], counts=out, depth=depth, misfit=int(bad.sum()))


def _em_chunk(job: dict) -> dict:
    """EM input of one sample's reads in one job, written to disk: per segment (phase set of a read, not
    complex, with a window) its log terms less P0 and its window length (float32), and its window (int64
    start, end on the joint axis; for the recurrent-switch counts)."""
    d = _alleles(job["cache"])
    terms, win = _Buf(np.float32), _Buf(np.int64)
    offset = np.repeat([p.offset for p in job["pieces"]], np.diff(d["first"]))
    n = 0
    for k in np.flatnonzero(~d["supp"]):
        mp, ma, mps = _markers_of(d, k, job)
        segs = call.segments(mp, ma, mps, job["prior"], job["side"])
        if any(ev["complex"] for _, ev in segs):
            continue
        for _, ev in segs:
            if ev["terms"] is not None:
                t = ev["terms"]
                terms.add(np.r_[t[1:] - t[0], ev["span"]])
                win.add(np.add(ev["window"], offset[k]))
                n += 1
    _write_raw(terms.get(), job["terms_out"])
    _write_raw(win.get(), job["win_out"])
    return dict(sample=job["sample"], n=n)


def _plant_chunk(job: dict) -> list:
    """Plant crossovers on the parental reads of one job's stretches (power.plant), job['plant'][j] of them on
    stretch j: reads are drawn among those starting in the stretch and called only
    when drawn. Returns power.plant's result per stretch, None where none was asked for."""
    prior, q, side = job["prior"], job["end_rate"], job["side"]
    d = _alleles(job["cache"])
    seen: dict = {}

    def read(k):                              # markers from the cache; None unless the read is parental
        if k not in seen:
            mp, ma, mps = _markers_of(d, k, job)
            res = call.combine(call.segments(mp, ma, mps, prior, side), 0.0, q, ma.size)
            seen[k] = (mp, ma, mps, res["states"]) if res["kind"] == "parental" else None
        return seen[k]

    out = []
    for p, n, r0, r1 in zip(job["pieces"], job["plant"], d["first"], d["first"][1:]):
        use = r0 + np.flatnonzero(~d["supp"][r0:r1])
        out.append(power.plant(d["start"][use], d["end"][use], lambda i, use=use: read(int(use[i])), prior, int(n),
                               np.random.default_rng([_SEED, p.index, p.start, 1]), q, side) if n else None)
        seen.clear()
    return out


def _call_chunk(job: dict) -> dict:
    """Call every read of one sample in one job (posteriors at the sample's fitted rate). Complex reads and the
    evidence rows go to part files; returned: the crossover rows, counts, the summed informative span of each
    stretch, histograms of informative span (weighted by read span) and of read length, and the windows
    summed on the exposure grid of the joint axis (_bins)."""
    sample = job["sample"]
    prior, rho, q, side = job["prior"], job["rho"], job["end_rate"], job["side"]
    d = _alleles(job["cache"])
    stats = dict(zip(d["stats_keys"].tolist(), d["stats_vals"].tolist()))
    xo, spans, lean = [], [], []
    win_s, win_e, span_bp, weight = _Buf(np.int64), _Buf(np.int64), _Buf(np.int64), _Buf(np.int64)
    post = 0.0
    inf = n_cx = markers = ones = 0
    with open(job["complex_out"] + ".tmp", "w") as cxf, \
            (gzip.open(job["evidence_out"] + ".tmp", "wt", compresslevel=1) if job["evidence"]
             else contextlib.nullcontext()) as evf:
        for p, k0, k1 in zip(job["pieces"], d["first"].tolist(), d["first"][1:].tolist()):
            chrom, here, xo_k, parental, span = p.chrom, [], [], [], 0
            for k in range(k0, k1):
                name = d["names"][k].decode()
                r0, r1 = int(d["start"][k]), int(d["end"][k])
                if d["supp"][k]:
                    cxf.write(f"{sample}\t{name}\t{chrom}\t{r0}\t{r1}\tsupplementary\t0\n")
                    n_cx += 1
                    continue
                mp, ma, mps = _markers_of(d, k, job)
                res = call.combine(call.segments(mp, ma, mps, prior, side), rho, q, ma.size)
                kind = res["kind"]
                span_bp.add(res["span"])
                weight.add(r1 - r0)
                span += res["span"]
                post += res["posterior_sum"]
                inf += res["span"] > 0
                for s, e in res["spans"]:
                    win_s.add(s + p.offset)
                    win_e.add(e + p.offset)
                markers += int((ma < call.THIRD).sum())
                ones += int((ma == 1).sum())
                if kind == "crossover":
                    s, e = res["interval"]
                    here.append(dict(chrom=chrom, start=s, end=e, mid=res["mid"], width=e - s, design="pool",
                                     unit=name, track="", left_state=res["left_state"],
                                     right_state=res["right_state"], support_left=res["support_left"],
                                     support_right=res["support_right"], lod=res["lod"], filter="PASS",
                                     event_id=f"{sample}:{name}", sample=sample, posterior=res["posterior"],
                                     short_side_bp=res["short_side"], _span=res["span"]))
                    xo_k.append(k)
                elif kind == "complex":
                    cxf.write(f"{sample}\t{name}\t{chrom}\t{r0}\t{r1}\t{res['reason']}\t{res['n_loci']}\n")
                    n_cx += 1
                elif kind == "parental":
                    parental.append(k)
                if res["lean"]:
                    lean.append((sample, chrom, *res["lean"]))
            if here and evf is not None:
                _write_evidence(evf, job, p, d, here, xo_k, parental)
            xo += here
            spans.append(span)
    os.replace(job["complex_out"] + ".tmp", job["complex_out"])
    if job["evidence"]:
        os.replace(job["evidence_out"] + ".tmp", job["evidence_out"])
    sb, wb = span_bp.get(), weight.get()
    return dict(sample=sample, xo=xo, lean=lean, n_cx=n_cx, post=post, inf=inf, spans=np.array(spans, dtype=np.int64),
                span_hist=np.bincount(sb, weights=wb) if sb.size else np.zeros(1),
                bins=_bins(win_s.get(), win_e.get()), stats=stats, markers=markers, ones=ones)


def _write_evidence(fh, job: dict, p: Piece, d: dict, xo: list, xo_k: list, parental: list) -> None:
    """reads_evidence rows of one stretch p (columns as EVIDENCE_COLUMNS: sample, read, chrom, kind
    (crossover | parental), pos (0-based position of the locus's first marker), allele (1 = parent 1, 2 =
    parent 2)): every locus of each crossover read, and those of up to EVIDENCE_NEIGHBORS parental reads
    overlapping its interval (reads starting in this stretch or, near its start, in the one before)."""
    cand = [(d, k) for k in parental]
    if job["prev"] is not None:
        v = _alleles(job["prev"])
        first = min(r["start"] for r in xo)
        for k in np.flatnonzero(~v["supp"] & (v["end"] > first)):
            mp, ma, mps = _markers_of(v, int(k), job)
            if call.combine(call.segments(mp, ma, mps, job["prior"], job["side"]), job["rho"], job["end_rate"],
                            ma.size)["kind"] == "parental":
                cand.append((v, int(k)))
    cs = np.array([dd["start"][k] for dd, k in cand], dtype=np.int64)
    ce = np.array([dd["end"][k] for dd, k in cand], dtype=np.int64)
    picks = pick_neighbors([r["start"] for r in xo], [r["end"] for r in xo], cs, ce, K.EVIDENCE_NEIGHBORS,
                           np.random.default_rng([_SEED, p.index, p.start]))

    def rows(dd, k, kind):
        ls, _, la = call.collapse(*call.split_third(*_markers_of(dd, k, job)[:2])[:2])
        name = dd["names"][k].decode()
        for p_, a_ in zip(ls.tolist(), la.tolist()):
            fh.write(f"{job['sample']}\t{name}\t{p.chrom}\t{kind}\t{p_}\t{a_ + 1}\n")

    for k in xo_k:
        rows(d, k, "crossover")
    for j in np.unique(np.concatenate(picks)).astype(np.int64):
        rows(cand[j][0], cand[j][1], "parental")


# ---------------------------------------------------------------- the command

def _rate(x: float) -> str:
    """A rate for a sentence: three digits, written out from 100 on (2,040, not 2.04e+03)."""
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3g}"


def _spec(spec: str) -> tuple[str, str | None]:
    """(NAME=FILE, tech) of an input flag NAME=FILE[:TECH]."""
    path, _, tech = spec.rpartition(":")
    if path and tech in samplesheet.TECHS and not os.path.exists(spec):
        return path, tech
    return spec, None


def _samples(args):
    tech, pafs = {}, []
    shortcuts = {"pool": args.pool or [], "control": args.control or [],
                 "parent1": [args.parent1] if args.parent1 else [], "parent2": [args.parent2] if args.parent2 else []}
    for r, specs in shortcuts.items():
        for i, x in enumerate(specs):
            specs[i], t = _spec(x)
            name, _, path = specs[i].rpartition("=") if not os.path.exists(specs[i]) else ("", "", specs[i])
            if t:
                tech[(r, os.path.abspath(path))] = t
            if r.startswith("parent") and re.search(r"\.paf(\.gz)?$", path):
                if not os.path.isfile(path):
                    raise SystemExit(f"xocall: file not found: {path} (--{r})")
                pafs.append(samplesheet.Sample(name=name or re.sub(r"\.paf(\.gz)?$", "", os.path.basename(path)),
                                               role=r, files=[os.path.abspath(path)], kind="paf"))
        shortcuts[r] = [x for x in specs if not (r.startswith("parent") and re.search(r"\.paf(\.gz)?$", x))]
    samples = samplesheet.load(args.samples, shortcuts, door="pool")
    for p in pafs:
        if any(s.role == p.role or s.name == p.name for s in samples):
            raise SystemExit(f"xocall pool: {p.role} or its name {p.name} is given twice")
    samples += pafs
    for s in samples:
        s.tech = s.tech or tech.get((s.role, s.files[0]))
    role = lambda r: [s for s in samples if s.role == r]
    first = lambda r: role(r)[0] if role(r) else None
    for s in role("pool") + role("control"):
        if s.kind not in ("bam", "fastq"):
            raise SystemExit(f"xocall pool: sample {s.name} ({s.role}) must be reads (FASTQ or BAM), "
                             f"got {s.kind}: {s.files[0]}")
    return samples, role("pool"), role("control"), first("parent1"), first("parent2")


def _markers(run, ref, p1, p2, phased_vcf, chroms, threads) -> tuple[pd.DataFrame, str, dict]:
    files = [ref] + [f for p in (p1, p2) if p for f in p.files] + ([phased_vcf] if phased_vcf else [])
    for f in files:
        if not os.path.exists(f):
            raise SystemExit(f"xocall: file not found: {f}")
    path = os.path.join(run.work, "markers.tsv.gz")
    info_path = os.path.join(run.work, "markers.info.json")
    params = dict(chroms=chroms, phased=bool(phased_vcf), version=_CACHE_VERSION,
                  parents=[(p.role, p.kind, p.column) if p else None for p in (p1, p2)])
    if run.stage("markers", files, params) and os.path.exists(path) and os.path.exists(info_path):
        sites = pd.read_csv(path, sep="\t", dtype={"chrom": str, "a1": str, "a2": str}, keep_default_na=False)
        with open(info_path) as fh:
            info = json.load(fh)
        run.log.info(f"markers: {len(sites):,} sites")
    else:
        info: dict = {}
        sites = reads.marker_sites(run, ref, p1, p2, phased_vcf, chroms, threads, info)
        sites.to_csv(path + ".tmp", sep="\t", index=False, compression="gzip", lineterminator="\n")
        os.replace(path + ".tmp", path)
        with open(info_path, "w") as fh:
            json.dump(info, fh)
        run.done("markers")
    sites["pos"] = sites["pos"].astype(np.int64)
    sites["ps"] = sites["ps"].astype(np.int64)
    return sites, path, info


def _report(run, outdir: str, features, window) -> None:
    try:
        rp = importlib.import_module("xocall.report.pipeline")
    except ModuleNotFoundError as e:
        if e.name in ("xocall.report", "xocall.report.pipeline"):
            run.log.info("the report step is not part of this installation: landscape, summary and figure not made")
            return
        raise
    rp.build(outdir, features or None, **({"window": window} if window else {}))


def _concat_parts(header: str, parts: list[str], out: str, gz: bool) -> None:
    """Write header, then each existing part file's bytes (gzip parts are members of one gzip file)."""
    tmp = out + ".tmp"
    with open(tmp, "wb") as dst:
        if gz:
            dst.write(gzip.compress(header.encode()))
        else:
            dst.write(header.encode())
        for p in parts:
            if os.path.exists(p):
                with open(p, "rb") as src:
                    shutil.copyfileobj(src, dst)
    os.replace(tmp, out)


class _State:
    """Everything the run knows about the markers, numbered through the sequences in their order: positions,
    phase sets (with any breaks), the mask of markers kept by the marker check, and each sequence's markers
    (span[c] = numbers lo, hi). The joint axis places every sequence at a multiple of EXPOSURE_BIN_BP
    (offset[c]), at least one free base after the one before, so that intervals of two sequences never touch."""

    def __init__(self, sites: pd.DataFrame, chroms: list, sizes: dict):
        self.pos, self.ps = sites["pos"].to_numpy(np.int64), sites["ps"].to_numpy(np.int64).copy()
        self.keep = np.ones(self.pos.size, dtype=bool)
        self.chroms = chroms
        name = sites["chrom"].to_numpy(dtype=object)
        new = np.flatnonzero(np.r_[True, name[1:] != name[:-1]]) if name.size else np.zeros(0, np.int64)
        self.span = {c: (0, 0) for c in chroms}
        self.span.update(zip(name[new], zip(new.tolist(), [*new[1:].tolist(), name.size])))
        b = K.EXPOSURE_BIN_BP
        ends = np.cumsum([(int(sizes[c]) // b + 1) * b for c in chroms])
        self.offset = dict(zip(chroms, [0, *ends[:-1].tolist()]))
        self.length = int(ends[-1])
        self.index = {c: i for i, c in enumerate(chroms)}

    def blocks(self, width: int) -> np.ndarray:
        """The stretch of `width` bp of the joint axis that each marker lies in."""
        x = np.zeros(self.pos.size, np.int64)
        for c, (a, b) in self.span.items():
            x[a:b] = (self.offset[c] + self.pos[a:b]) // width
        return x

    def piece(self, chrom: str, start: int, end: int) -> Piece:
        return Piece(chrom, start, end, self.index[chrom], self.offset[chrom], *self.span[chrom])

    def job(self, lo: int, hi: int) -> dict:
        k = self.keep[lo:hi]
        return dict(base=lo, pos=self.pos[lo:hi], ps=self.ps[lo:hi], keep=None if k.all() else k)


def main(args) -> int:
    run = Run(args.outdir, "pool", args.verbose)
    log = run.log
    threads = max(1, int(args.threads))
    if args.window:
        w = _round_window(args.window)
        if w != args.window:
            log.info(f"--window {args.window:,} bp rounded to {w:,} bp, a multiple of the {K.EXPOSURE_BIN_BP:,}-bp grid "
                     "on which read exposure is summed")
        args.window = w
    ref = os.path.abspath(args.ref)
    sizes = refs.read_fai(ref)
    chroms = refs.select_chroms(sizes, [c for c in args.chroms.split(",") if c] if args.chroms else None)
    samples, pools, controls, p1, p2 = _samples(args)
    role = {s.name: s.role for s in samples}
    sites, markers_path, minfo = _markers(run, ref, p1, p2, args.phased_vcf, chroms, threads)
    chrom_sizes = {c: sizes[c] for c in chroms}
    notes = []
    if args.phased_vcf:
        notes.append("markers from a phased VCF: parent1 and parent2 are haplotypes 1 and 2 of each phase set; "
                     "phases of different sets are not linked")
    elif p1 is None or p2 is None:
        msg = (f"{'parent1' if p1 is None else 'parent2'} not given: the reference stands in for it, which is right only "
               "if the reference genome is that parent")
        log.warning(msg)
        notes.append(msg)
    if minfo.get("callable") == "assumed":
        notes.append("parents from two variants-only VCFs: a site missing from one parent's file was taken as "
                     "homozygous for the reference base in that parent (assumed, not seen)")
    tools = {t: run.tool_version(t) for t in ("minimap2", "samtools")}
    inputs = [ref] + [f for s in samples for f in s.files] + ([args.phased_vcf] if args.phased_vcf else [])
    spacing = reads.median_spacing(sites)
    extra = dict(parent_names={s.role: s.name for s in samples if s.role in ("parent1", "parent2")},
                 n_markers=int(len(sites)), markers_dropped=0, markers_dropped_balance=0,
                 median_marker_spacing=spacing, read_n50=None,
                 informative_reads=0, informative_span_bp=0, fitted_error=None, error_sd=None, crossover_reads=0,
                 recurrent_switch_reads=0, complex_reads=0, expected_crossovers=None, expected_false_calls=None,
                 power=None, power_lower=None, power_upper=None, with_undecided_cm_per_mb=None,
                 with_undecided_cm_per_mb_lower=None, with_undecided_cm_per_mb_upper=None, read_twice=0,
                 read_twice_by_chance=None, rho_per_bp=None, end_switch_rate=None, em_iterations=None, control_fp_per_Mb=None, cm_per_mb=None,
                 cm_per_mb_upper=None, cm_per_mb_lower=None,
                 called_per_mb=None, cm_per_mb_minus_control=None, cm_per_mb_minus_control_lower=None,
                 cm_per_mb_minus_control_upper=None, median_informative_span=None, phase_breaks=[],
                 marker_source="phased VCF" if args.phased_vcf else "parents",
                 callable=minfo.get("callable", "observed"), call_rate_cm_per_mb=K.CALL_RATE_CM, credible=K.CREDIBLE,
                 min_side_bp=K.MIN_SIDE_BP)
    st = _State(sites, chroms, sizes)
    copy_rows: list = []                   # second copies of molecules read twice (COPY_COLUMNS)
    planted_in = pools[0].name             # the sample power.tsv describes: the pool with most reads
    n_plant = power.numbers(0)             # plantings per sample, and at most per sequence
    spans = {c: 0 for c in chroms}         # informative read span per sequence, of the sample power.tsv describes
    dropped = sites.iloc[0:0].assign(reason=pd.Series(dtype=str), reads=pd.Series(dtype=np.int64),
                                     observed=pd.Series(dtype=np.int64), expected=pd.Series(dtype=float))

    def add_failed_stretches(path: str) -> None:
        """Adds the stretches of two or more neighboring markers that all fail (from the first to the last) to
        nocall.bed, in chromosome order."""
        rows = []
        for c, (a, b) in st.span.items():
            off = np.r_[False, ~st.keep[a:b], False]
            u, v = np.flatnonzero(off[1:] & ~off[:-1]), np.flatnonzero(off[:-1] & ~off[1:])
            rows += [(c, st.pos[a + i], st.pos[a + j - 1] + 1, NOCALL_FAILED) for i, j in zip(u, v) if j - i > 1]
        if rows:
            with open(path) as fh:
                have = [ln.rstrip("\n").split("\t") for ln in fh]
            rows += [(c, int(x), int(y), *r) for c, x, y, *r in have]
            rows.sort(key=lambda r: (st.index[r[0]], r[1], r[2]))
            with open(path + ".tmp", "w") as fh:
                fh.writelines("\t".join(map(str, r)) + "\n" for r in rows)
            os.replace(path + ".tmp", path)

    def write_all(xo, xo_control, cx_parts, ev_parts, rows, planted, exposure, meta):
        out = run.outdir
        df = xo if len(xo) else model.empty_crossovers().assign(sample=pd.Series(dtype=str))
        model.write_crossovers(df, out)
        path = layout.place(out, CONTROL_TABLE)
        if controls:
            # its columns are those of crossovers.tsv, written the same way
            t = xo_control if len(xo_control) else df.iloc[:0]
            t = t[[*df.columns]].sort_values(["sample"], kind="stable") if len(t) else t
            with open(path + ".tmp", "w") as fh:
                fh.write(model.TSV_HEADER + "\n" + CONTROL_HEADER + "\n")
                t.to_csv(fh, sep="\t", index=False, na_rep="NA", float_format="%.10g", lineterminator="\n")
            os.replace(path + ".tmp", path)
        elif os.path.exists(path):             # of an earlier run with a control
            os.remove(path)
        _concat_parts(model.TSV_HEADER + "\n" + "\t".join(COMPLEX_COLUMNS) + "\n", cx_parts,
                      layout.place(out, "complex_reads.tsv"), gz=False)
        for df, f in ((pd.DataFrame(rows, columns=SAMPLE_COLUMNS), "samples.tsv"),
                      (pd.DataFrame(copy_rows, columns=COPY_COLUMNS), "read_twice.tsv")):
            df.to_csv(layout.place(out, f), sep="\t", index=False, na_rep="NA", float_format="%.6g",
                      lineterminator="\n")
        reads.write_markers_bed(sites.assign(ps=st.ps)[st.keep], layout.place(out, "markers.bed.gz"))
        reads.write_markers_bed(dropped, layout.place(out, "markers_dropped.bed.gz"), DROPPED_EXTRA)
        for df, path, header in ((power.table(planted.get(planted_in, {}), spans, *n_plant), layout.place(out, "power.tsv"),
                                  power.header(extra["min_side_bp"])),
                                 (power.planted_table({k: planted[k] for k in sorted(planted, key=planted_in.__ne__)}), os.path.join(run.work, "planted.tsv"),
                                  power.PLANTED_HEADER)):
            with open(path + ".tmp", "w") as fh:
                fh.write(header + "\n")
                df.to_csv(fh, sep="\t", index=False, na_rep="NA", float_format="%.6g", lineterminator="\n")
            os.replace(path + ".tmp", path)
        model.write_nocall(exposure, out, NOCALL_REASON)
        add_failed_stretches(layout.find(out, "nocall.bed"))
        exposure.save(os.path.join(run.work, "exposure.npz"))
        _concat_parts("\t".join(EVIDENCE_COLUMNS) + "\n", ev_parts, layout.place(out, "reads_evidence.tsv.gz"), gz=True)
        model.write_meta(meta, out)

    def finish_empty(reason: str) -> int:
        log.warning(reason)
        notes.append(reason)
        rows = [dict(sample=s.name, role=s.role, reads=None, informative_reads=0, crossover_reads=0,
                     recurrent_switch_reads=0, complex_reads=0, informative_span_bp=0) for s in pools + controls]
        meta = model.RunMeta(design="pool", cross=None, n_units=0, meioses_per_unit=1, rate_unit="cM/Mb",
                             chrom_sizes=chrom_sizes, inputs=inputs, tools=tools, notes=[n.rstrip(".") + "." for n in notes], extra=extra)
        write_all([], [], [], [], rows, {}, model.Exposure(chrom_sizes), meta)
        _report(run, run.outdir, args.features, args.window)
        log.info("done: no crossovers could be called")
        return 0

    parents_as_reads = any(p is not None and p.kind in ("bam", "fastq") for p in (p1, p2))
    if len(sites) == 0:
        return finish_empty("no markers: the two haplotypes do not differ at any callable site of the analyzed "
                            "chromosomes, so nothing could be called")
    log.debug(f"markers: median spacing {spacing:.0f} bp")
    mfile = os.path.join(run.work, "markers")
    codes = np.array([np.frombuffer("".join(sites[x].str.upper()).encode(), np.uint8) for x in ("a1", "a2")])
    for what, a in (("pos", st.pos), ("alleles", codes)):
        np.save(f"{mfile}.{what}.tmp.npy", a)
        os.replace(f"{mfile}.{what}.tmp.npy", f"{mfile}.{what}.npy")

    # reads -> alleles at the markers, cached per sample and job
    chunks, ranges, twice = {}, {}, {}             # twice: second copies, and how many of them by chance
    cache = lambda s, k: os.path.join(run.work, f"alleles.{_name(s, k)}.npz")
    for s in pools + controls:
        bam = reads.reads_bam(run, ref, s, threads)
        with pysam.AlignmentFile(bam, reference_filename=ref) as bf:
            refs.check_names(set(sizes), set(bf.references), bam)
        jobs = _chunks(bam, ref, chroms, sizes)
        chunks[s.name] = [[st.piece(*x) for x in j] for j in jobs]
        todo = []
        for k, j in enumerate(jobs):
            step = f"alleles.{_name(s.name, k)}"
            if run.stage(step, [bam, markers_path], dict(chunk=j, version=_CACHE_VERSION)) \
                    and os.path.exists(cache(s.name, k)):
                continue
            todo.append((step, dict(bam=bam, ref=ref, pieces=chunks[s.name][k], markers=mfile, out=cache(s.name, k))))
        if todo:
            log.info(f"{s.name}: reading alleles at the markers ({len(todo)} of {len(jobs)} stretches or groups of "
                     "small sequences)")
        for i, _ in _imap(_extract, [j for _, j in todo], threads):
            run.done(todo[i][0])
        for k in range(len(jobs)):
            with np.load(cache(s.name, k)) as z:
                ranges[(s.name, k)] = (int(z["idx_lo"]), int(z["idx_hi"]))
        again, lost, looked = _mark_copies(s.name, {cache(s.name, k): chunks[s.name][k] for k in range(len(jobs))})
        twice[s.name] = (len(again), lost)
        copy_rows += again
        log.info(f"{s.name}: {len(again):,} of {looked:,} reads long enough to show a crossover show a molecule that another read "
                 f"shows too, and are left out ({_rate(lost)} of them expected to be other molecules with the same ends)")
    every = [(s, k) for s in pools + controls for k in range(len(chunks[s.name]))]

    skip_name = lambda s, k: os.path.join(run.work, f"misfit.{_name(s, k)}.npz")

    # marker check, and the spread of the miscall rate between reads
    def stats_pass(mode: str, samples=None, skip: bool = False):
        """_stats_chunk over every job of `samples` (default all): (triplet pairs per sample, reads per
        sample, per sample the two per-marker count arrays of the mode). skip: without the reads that fit neither
        parent (as _marker_chunk marked them)."""
        names = [s.name for s in (samples if samples is not None else pools + controls)]
        jobs = [dict(sample=s.name, cache=cache(s.name, k), mode=mode,
                     skip=skip_name(s.name, k) if skip and os.path.exists(skip_name(s.name, k)) else None,
                     **st.job(*ranges[(s.name, k)])) for s, k in every if s.name in names]
        pairs = {s.name: [] for s in pools + controls}
        nr = {s.name: 0 for s in pools + controls}
        counts = {n: np.zeros((2, st.pos.size), np.int64) for n in names} if mode != "pairs" else {}
        for _, r in _imap(_stats_chunk, jobs, threads):
            pairs[r["sample"]].append(r["pairs"])
            nr[r["sample"]] += r["reads"]
            if r["a"] is not None:
                at = slice(r["base"], r["base"] + r["a"].size)
                counts[r["sample"]][0, at] += r["a"]
                counts[r["sample"]][1, at] += r["b"]
        return {k: qc.merge_pairs(v) for k, v in pairs.items()}, nr, counts

    def block_jobs(pri: dict) -> list[dict]:
        return [dict(sample=s.name, pieces=chunks[s.name][k], cache=cache(s.name, k), prior=pri[s.name], markers=mfile,
                     blocks=os.path.join(run.work, f"blocks.{_name(s.name, k)}.npz"), skip=skip_name(s.name, k),
                     **st.job(*ranges[(s.name, k)])) for s, k in every if pri[s.name] is not None]

    def blocks_of(jobs: list) -> dict:
        """A foreign.Fit per sample from the haplotype blocks of its reads (_block_chunk)."""
        got = {j["sample"]: [] for j in jobs}
        for _, r in _imap(_block_chunk, jobs, threads):
            got[r["sample"]].append(r)
        fit = {}
        for s_, rs in got.items():
            f = foreign.fit_blocks(qc.merge_pairs([r["pairs"] for r in rs]))
            fit[s_] = foreign.fit_ends(np.concatenate([r["two"] for r in rs]), sum(r["long"] for r in rs), f)
        return fit

    def check_stretches(pri: dict, tolerance: float, one_allele: float) -> tuple[dict, pd.DataFrame]:
        """The second half of the marker check: which stretches of the reads fit neither parent (foreign.fit_blocks,
        per sample), and which markers fail under them (foreign.marker_odds), over all reads, also those with a
        supplementary alignment. Takes the failing markers out of st.keep. Returns (a foreign.Fit per sample, the
        failing markers with their reason). one_allele: share of the markers at which the pool shows one allele only."""
        jobs = block_jobs(pri)
        fit = blocks_of(jobs)
        for s_, f in fit.items():
            log.info(f"{s_}: {f.foreign:.2%} of the reads' haplotype stretches fit neither parent")
        for s_ in pools:
            if s_.name not in fit or fit[s_.name].foreign < K.WRONG_PARENT_SHARE:
                continue
            share = fit[s_.name].foreign
            if one_allele >= K.WRONG_PARENT_SHARE:
                raise SystemExit("xocall pool: no calls made. " + wrong_parents(s_.name, share, one_allele))
            text = (f"{share:.0%} of the read stretches of {s_.name} fit neither parental haplotype and are set aside. The "
                    f"markers do show the alleles of both parents ({one_allele:.0%} of them show one allele only), so "
                    "the parents are not the cause: look for contamination, or for reads mapped to the wrong place")
            if text not in notes:
                log.warning(text)
                notes.append(text)
        c = {k: np.zeros(st.pos.size, np.int64) for k in ("reads", "neither", "n1", "n2", "x1", "x2", "on2", "depth")}
        n_bad = 0
        for _, r in _imap(_marker_chunk, [dict(j, fit=fit[j["sample"]]) for j in jobs], threads):
            for k, v in r["counts"].items():
                c[k][r["base"]:r["base"] + v.size] += v
            for lo, v in r["depth"]:
                c["depth"][lo:lo + v.size] += v
            n_bad += r["misfit"]
        for j in jobs:
            os.remove(j["blocks"])
        ki = np.flatnonzero(st.keep)
        if ki.size == 0:
            return fit, sites.iloc[0:0].assign(reason="", reads=0, observed=0, expected=0.0)
        c = {k: v[ki] for k, v in c.items()}
        pos, ps = st.pos[ki], st.ps[ki]
        at = [slice(*np.searchsorted(ki, [a, b])) for a, b in st.span.values() if b > a]
        shares = [qc.side_shares(pos[x], ps[x], c["n1"][x] + c["n2"][x], c["on2"][x]) for x in at]
        sides = [tuple(np.concatenate([sh[i][j] for sh in shares]) for j in range(2)) for i in range(2)]
        parents = [(sites[d].to_numpy()[ki], sites[o].to_numpy()[ki])
                   for d, o in (("depth1", "other1"), ("depth2", "other2")) if d in sites and (sites[d] > 0).any()]
        m = foreign.marker_odds(c, [(pos[x], x) for x in at], sides, tolerance, parents)
        bad = m.odds > 0
        between = np.concatenate([foreign.fill(pos[x], bad[x]) for x in at])
        log.debug(f"markers against the pool: at good ones {m.neither:.3g} of the reads have more contradictions than miscalls explain and "
                  f"{m.switch:.3g} contradict themselves; depth varies with a coefficient of variation of "
                  f"{math.sqrt(1 / m.size + 1 / np.median(m.ordinary)):.2g}; {m.prior:.3g} of the markers fail")
        out = bad | between
        if out.any():
            main_part = np.argmax([m.parts[p] for p in foreign.PARTS], axis=0)
            reason = np.array([foreign.REASONS[p] for p in foreign.PARTS], dtype=object)[main_part]
            reason[between] = foreign.BETWEEN
            n12 = c["n1"] + c["n2"]
            share = np.fmax(*(k / np.maximum(n, 1) for k, n in sides))
            by = {foreign.REASONS["neither"]: (c["reads"], c["neither"], m.neither * c["reads"]),
                  foreign.REASONS["balance"]: (n12, c["on2"], share * n12),
                  foreign.REASONS["switch"]: (n12, c["x1"] + c["x2"], m.switch * n12),
                  foreign.REASONS["depth"]: (c["depth"], c["depth"], m.ordinary),
                  foreign.REASONS["parents"]: (c["depth"], c["depth"], m.ordinary),
                  foreign.BETWEEN: (c["reads"], c["neither"], m.neither * c["reads"])}
            got = [np.select([reason == k for k in by], [v[i] for v in by.values()]) for i in range(3)]
            failed = sites.iloc[ki[out]].assign(reason=reason[out], reads=got[0][out].astype(np.int64),
                                                observed=got[1][out].astype(np.int64), expected=got[2][out].round(2))
            log.info(f"{int(out.sum()):,} of {len(sites):,} markers dropped: the pool shows that they do not tell the two "
                     "parents apart ("
                     + ", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in failed["reason"].value_counts().items()) + ")")
            st.keep[ki[out]] = False
        else:
            failed = sites.iloc[0:0].assign(reason="", reads=0, observed=0, expected=0.0)
        return fit, failed

    def wrong_parents(name: str, share: float, one_allele: float) -> str:
        """Why the markers do not describe the pool."""
        out = (f"{share:.0%} of the read stretches of {name} fit neither parental haplotype, and {one_allele:.0%} of the "
               "markers show one of the two alleles only, so the markers do not describe the individual whose gametes "
               "were pooled. ")
        if args.phased_vcf:
            return out + "Check that the phased VCF belongs to this individual."
        if p1 is None or p2 is None:
            return out + (f"Only {'parent2' if p1 is None else 'parent1'} was given, and the reference stood in for the "
                          "other parent: that works only if the reference genome is that parent. Give both parents.")
        return out + "Check that parent1 and parent2 are the two parents of this individual."

    def check_markers() -> tuple[dict, dict]:
        """Drop the markers whose allele balance differs from their neighbors', then those the reads
        contradict (both within the current phase sets), then fit each sample's distribution of the miscall
        rate from the markers kept. Returns (priors, reads per sample)."""
        nonlocal dropped
        log.info("checking the markers against the reads")
        st.keep[:] = True
        # allele balance among the pool reads, against the markers on each side, with the tolerance set by
        # the pool reads' miscall rate (from the triplets of every marker, before any is dropped)
        bpairs, _, ab = stats_pass("balance", pools)
        bal_n, bal_k = sum(ab.values())
        bp = qc.merge_pairs([bpairs[s_.name] for s_ in pools])
        den = bp[:, 1] @ bp[:, 2] if bp.size else 0
        e_bal = max(K.MIN_ERROR, call._e_of_q(bp[:, 0] @ bp[:, 2] / den) if den > 0 else 0.0)
        one_allele = qc.one_allele_share(bal_n, bal_k, st.blocks(K.DEPTH_BIN_BP), min(e_bal, 1 - K.HOM_FRACTION))
        log.debug(f"{one_allele:.1%} of the markers show one of the two alleles only")
        log.debug(f"allele balance: a marker may differ from its neighbors' a2 share by about {e_bal:.3g} (miscall "
                  f"rate per locus of the pool reads, all markers) before it matters to a call")
        res = qc.allele_balance([(st.pos[a:b], st.ps[a:b], bal_n[a:b], bal_k[a:b])
                                 for a, b in st.span.values() if b > a], e_bal)
        bal = np.concatenate([r[0] for r in res])
        tolerance = e_bal
        bal_e = np.concatenate([r[2] for r in res])
        if bal.any():
            st.keep[:] = ~bal
            log.info(f"{int(bal.sum()):,} of {len(sites):,} markers dropped: their allele balance differs from "
                     "that of the markers on both sides by more than miscalls allow")
        # the reads' disagreement with each marker, between flanks that agree
        pairs, nr, counts = stats_pass("qc")
        qbar = {}
        for s_, p in pairs.items():
            den = p[:, 1] @ p[:, 2] if p.size else 0
            qbar[s_] = p[:, 0] @ p[:, 2] / den if den > 0 else math.nan
        floor = K.MIN_ERROR * (1 - K.MIN_ERROR) / ((1 - K.MIN_ERROR) ** 2 + K.MIN_ERROR ** 2)
        tested, dis, expected = np.zeros(len(sites), np.int64), np.zeros(len(sites), np.int64), np.zeros(len(sites))
        for s_, (t, x) in counts.items():
            if not math.isnan(qbar[s_]):
                tested += t
                dis += x
                expected += t * max(qbar[s_], floor)
        bad, _ = qc.bad_markers(tested, dis, expected)
        bad &= ~bal
        dropped = pd.concat([
            sites[bal].assign(reason="allele_balance", reads=bal_n[bal], observed=bal_k[bal],
                              expected=bal_e[bal].round(2)),
            sites[bad].assign(reason="disagreement", reads=tested[bad], observed=dis[bad],
                              expected=expected[bad].round(2))])
        gone = bal | bad
        st.keep[:] = ~gone
        if bad.any():
            log.info(f"{int(bad.sum()):,} of {len(sites):,} markers dropped: the reads disagree with them more than "
                     f"{K.MARKER_ERROR_FOLD:g} times as often as miscalls explain")
            pairs, nr, _ = stats_pass("pairs")
        prior_of = lambda pairs: {s_: call.fit_error_prior(p[:, 0], p[:, 1], p[:, 2]) if p.size else None
                                  for s_, p in pairs.items()}
        pri = prior_of(pairs)
        fit, failed = check_stretches(pri, tolerance, one_allele)
        gone = ~st.keep
        if any(f.foreign > 0 for f in fit.values()):
            # the miscall rates again, from the reads that fit the parents at the markers kept, then the foreign stretches
            pri = {s_: e or pri[s_] for s_, e in prior_of(stats_pass("pairs", skip=True)[0]).items()}
            jobs = block_jobs(pri)
            fit = blocks_of(jobs)
            for j in jobs:
                os.remove(j["blocks"])
            for s_, f in fit.items():
                log.debug(f"{s_}: {f}")
                log.info(f"{s_}: at the markers kept, {f.foreign:.2%} of the haplotype stretches fit neither parent, and "
                         f"{f.ends:.2%} of the reads have one such end")
        pri = {s_: None if e is None else e._replace(fit=fit.get(s_, foreign.Fit())) for s_, e in pri.items()}
        dropped = pd.concat([dropped, failed]).sort_index(kind="stable")
        extra.update(markers_dropped=int(gone.sum()), markers_dropped_balance=int(bal.sum()),
                     markers_dropped_disagreement=int(bad.sum()), markers_dropped_stretches=len(failed),
                     markers_dropped_reasons={str(k): int(v) for k, v in dropped["reason"].value_counts().items()},
                     foreign_share={s_: f.foreign for s_, f in fit.items()},
                     foreign_end_share={s_: f.ends for s_, f in fit.items()}, n_markers=int(len(sites) - gone.sum()))
        for s_ in pools + controls:
            e = pri[s_.name]
            log.info(f"{s_.name}: {nr[s_.name]:,} reads; miscall rate per locus "
                     + ("not estimable" if e is None else f"{e.mean:.4f}, spread between reads (sd) {e.sd:.4f}"))
            if e is not None and e.mean > 1 - K.HOM_FRACTION:      # more than read errors at a true marker allow
                log.warning(f"{s_.name}: reads disagree with the markers at {e.mean:.0%} of loci; check that the "
                            "parents (or the phased VCF) belong to the pooled individual")
        pool_pri = [pri[s_.name] for s_ in sorted(pools, key=lambda x: -nr[x.name]) if pri[s_.name] is not None]
        for s_ in controls:
            if pri[s_.name] is None and pool_pri:
                pri[s_.name] = pool_pri[0]
                log.info(f"{s_.name}: too few loci to fit a miscall rate; using the pool's")
        return pri, nr

    # numba's one-time setup reads installed-package metadata; run it here, before worker processes fork,
    # so that workers never share a metadata file handle inherited from this process
    call.call_read(np.arange(0, 20_000, 200), np.r_[np.zeros(50), np.ones(50)].astype(np.int8),
                   call.ErrorPrior(0.01, 1.0, 99.0, foreign.Fit(1.0, 99.0, 0.01, 1.0, 1.0, 0.01)), 1e-4, 1e-3)

    priors, nreads = check_markers()
    if sum(nreads[s.name] for s in pools) == 0:
        return finish_empty("no pool reads aligned to the analyzed chromosomes with mapping quality >= "
                            f"{constants.MIN_MAPQ}, so nothing could be called")
    qlen_hist = np.zeros(1, np.int64)
    for s, k in every:
        if role[s.name] == "pool":
            with np.load(cache(s.name, k)) as z:
                if z["qlen"].size:
                    qlen_hist = _add_hist(qlen_hist, np.bincount(z["qlen"]))
    n50 = _n50_hist(qlen_hist)

    def what_limits(side: int) -> str:
        """What keeps the reads from showing crossovers: sequence without markers within a read's reach, or reads too
        short to hold two callable sides."""
        kept = [(c, st.pos[a:b][st.keep[a:b]]) for c, (a, b) in st.span.items()]
        gaps = [np.diff(np.r_[0, p, chrom_sizes[c]]) for c, p in kept]
        bare = sum(int(g[g > n50].sum()) for g in gaps) / sum(chrom_sizes.values())
        bases = np.arange(qlen_hist.size, dtype=np.float64) * qlen_hist
        short = bases[:2 * side].sum() / bases.sum()
        why = ("there the two haplotypes are identical" + (", or a parent has too few reads to tell" if parents_as_reads
                                                           else " or the parents' sequence is missing"))
        return (f"{bare:.0%} of the analyzed sequence lies in stretches longer than a read (N50 {n50:,} bp) without a "
                f"marker ({why}), where no read can show a crossover; {short:.0%} of the read bases lie in reads shorter "
                f"than {2 * side:,} bp, which cannot have markers {side:,} bp to both sides of a switch")

    def refuse(span: float) -> None:
        """Stop when the informative span cannot show anything useful: when the reads show no crossover and would not
        even exclude a rate of MAX_RATE_CM."""
        seen = 100 * -math.log(1 - K.RATE_CONFIDENCE) / (span / 1e6) if span else math.inf
        if seen > K.MAX_RATE_CM:
            raise SystemExit(
                f"xocall pool: no calls made. The pool reads have {span / 1e6:.2g} Mb of informative span in all"
                + (f"; without a single crossover they would exclude only rates above {seen:.3g} cM/Mb" if span else "")
                + f". {what_limits(K.MIN_SIDE_BP)}.")

    if not any(priors[s.name] is not None for s in pools):
        log.debug("refused: no pool read has three marker loci")
        refuse(0)

    em_name = lambda s, k, ext: os.path.join(run.work, f"em.{_name(s, k)}.{ext}")

    def em_blocks(s: str):
        """A function that reads the sample's EM input back from disk, in blocks (call.fit_rates)."""
        paths = [em_name(s, k, "terms") for k in range(len(chunks[s]))]

        def blocks():
            for p in paths:
                with open(p, "rb") as fh:
                    while (a := np.fromfile(fh, dtype=np.float32, count=6 * _EM_ROWS)).size:
                        a = a.reshape(-1, 6).astype(np.float64)
                        t = np.zeros((a.shape[0], call.N_TERMS))
                        t[:, 1:] = a[:, :5]
                        yield t, a[:, 5]
        return blocks

    def fit_all() -> dict:
        """The EM input of every job, then rho and end_rate per sample."""
        jobs = [dict(sample=s.name, pieces=chunks[s.name][k], cache=cache(s.name, k), prior=priors[s.name], side=side,
                     terms_out=em_name(s.name, k, "terms"), win_out=em_name(s.name, k, "win"),
                     **st.job(*ranges[(s.name, k)])) for s, k in every]
        for _ in _imap(_em_chunk, jobs, threads):
            pass
        fits = {}
        for s in pools + controls:
            rho, q, it = call.fit_rates(em_blocks(s.name))
            if np.isnan(rho):
                rho, q = 0.0, 0.0
                log.info(f"{s.name}: no read has a window open to a crossover")
            else:
                log.info(f"{s.name}: EM converged in {it} iterations: {1e6 * rho:.3g} crossovers per Mb of read "
                         f"window, terminal switches at {q:.3g} of read ends")
                if it >= K.EM_MAX_ITER:
                    log.warning(f"{s.name}: the EM did not converge in {K.EM_MAX_ITER:,} iterations")
            fits[s.name] = (rho, q, it)
        return fits

    planted_in = max(pools, key=lambda s: nreads[s.name]).name
    side = K.MIN_SIDE_BP                             # shortest side of a callable switch (raised below if need be)

    def jobs_of(fits) -> list[dict]:
        """One job per sample and group of stretches, at the sample's fitted rates. prev: the stretch before,
        when the job is a later stretch of a sequence that was cut."""
        jobs = []
        for s, k in every:
            pieces = chunks[s.name][k]
            prev = k - 1 if pieces[0].start > 0 else None
            lo, hi = ranges[(s.name, k)]
            if prev is not None:
                plo, phi = ranges[(s.name, prev)]
                if phi > plo:
                    lo, hi = (min(lo, plo), max(hi, phi)) if hi > lo else (plo, phi)
            jobs.append(dict(sample=s.name, pieces=pieces, cache=cache(s.name, k),
                             prev=cache(s.name, prev) if prev is not None else None, prior=priors[s.name],
                             side=side, rho=fits[s.name][0], end_rate=fits[s.name][1], evidence=role[s.name] == "pool",
                             complex_out=os.path.join(run.work, f"complex.{_name(s.name, k)}.tsv"),
                             evidence_out=os.path.join(run.work, f"evidence.{_name(s.name, k)}.tsv.gz"),
                             **st.job(lo, hi)))
        return jobs

    def call_all(fits) -> dict:
        """Call every read; aggregate per sample; the informative read span of each pool sample on the
        exposure grid, and of every sample per job and stretch (which shares out the plantings)."""
        jobs = jobs_of(fits)
        res = dict(xo=[], lean=[], spans={}, agg={}, grid={s.name: np.zeros(st.length // K.EXPOSURE_BIN_BP) for s in pools})
        for s in pools + controls:
            res["agg"][s.name] = dict(xo=0, cx=0, span=0, inf=0, reads=0, markers=0, ones=0, neither=0, alleles=0,
                                      post=0.0, span_hist=np.zeros(1))
        for i, r in _imap(_call_chunk, jobs, threads):
            a = res["agg"][r["sample"]]
            a["xo"] += len(r["xo"])
            a["post"] += r["post"]
            a["cx"] += r["n_cx"]
            a["span"] += int(r["spans"].sum())
            a["inf"] += r["inf"]
            a["reads"] += int(r["stats"].get("reads", 0))
            a["neither"] += int(r["stats"].get("neither", 0))
            a["alleles"] += int(r["stats"].get("alleles", 0))
            a["markers"] += r["markers"]
            a["ones"] += r["ones"]
            a["span_hist"] = _add_hist(a["span_hist"], r["span_hist"])
            res["xo"] += r["xo"]
            res["lean"] += r["lean"]
            if role[r["sample"]] == "pool":
                b0, v = r["bins"]
                res["grid"][r["sample"]][b0:b0 + v.size] += v
            res["spans"][(r["sample"], every[i][1])] = r["spans"]
            p = jobs[i]["pieces"]
            log.debug(f"{r['sample']} {p[0].chrom}:{p[0].start}"
                      + (f" to {p[-1].chrom} ({len(p):,} sequences)" if len(p) > 1 else "")
                      + f": {r['stats'].get('reads', 0):,} reads, {len(r['xo'])} crossover, {r['n_cx']} complex, "
                      f"informative span {int(r['spans'].sum()):,} bp, {r['post']:.3g} expected crossovers")
        return res

    def sites_of(res: dict) -> tuple[pd.DataFrame, list]:
        """site_share and site_reads of every crossover row, and the sites where more reads switch than the
        background over the interval plus the strongest hotspot can carry (qc.site_test; Bonferroni over all
        the places of a sample where a read is called, qc.site_flags). Reads that lean toward a switch but are not
        called (call.decide) count as switching. The background is the sample's rate of switching reads, called or leaning,
        away from such sites (qc.site_background)."""
        xo, agg = pd.DataFrame(res["xo"]), res["agg"]
        leaning = pd.DataFrame(res["lean"], columns=["sample", "chrom", "start", "end"])
        if xo.empty:
            return xo.assign(site_share=pd.Series(dtype=float), site_reads=pd.Series(dtype=np.int64),
                             _flag=pd.Series(dtype=bool)), []
        parts, found = [], []
        for s, g in xo.groupby("sample", sort=False):
            off = g["chrom"].map(st.offset).to_numpy(np.int64)       # all sequences at once, on the joint axis
            both = pd.concat([g, leaning[leaning["sample"] == s]])[["chrom", "start", "end"]]
            s0, e0 = (both[c].to_numpy(np.int64) + both["chrom"].map(st.offset).to_numpy(np.int64) for c in ("start", "end"))
            every_cid, a, b, k, _ = qc.clusters(s0, e0)
            here, cid = np.unique(every_cid[:len(g)], return_inverse=True)   # the places with a called read
            size = np.bincount(every_cid)
            width = (np.bincount(every_cid, weights=e0 - s0) / size)[here]
            a, b, k, size = a[here], b[here], k[here], size[here]
            n = np.zeros(a.size, np.int64)
            for i in range(len(chunks[s])):
                w = _read_raw(em_name(s, i, "win"), np.int64, 2)
                n += qc.spanning(w[:, 0], w[:, 1], a, b)
            n = np.maximum(n, k)
            rho = qc.site_background(len(both), size, agg[s]["span"], k, n, width)
            p, share = qc.site_test(k, n, width, rho)
            flag, m = qc.site_flags(k, p)
            parts.append(g.assign(site_share=k[cid] / n[cid], site_reads=n[cid], _flag=flag[cid]))
            member = np.unique(cid, return_index=True)[1]            # one read of each site, for its sequence
            found += [dict(sample=s, chrom=g["chrom"].iloc[member[j]], start=int(a[j] - off[member[j]]),
                           end=int(b[j] - off[member[j]]), switching=int(k[j]), reads=int(n[j]),
                           max_share=float(share[j]), p=float(p[j]), tested=m) for j in np.flatnonzero(flag)]
        return pd.concat(parts), found

    flagged, breaks = [], {}
    fits = fit_all()
    res = call_all(fits)
    xo, found = sites_of(res)
    while found:
        # each site's markers become a phase set of their own; marker check, fit and calls are redone. A
        # site found again where the sets are already broken cannot be broken further: it stays flagged but
        # in the rate (with a warning). The breaks only grow, so this ends.
        new = [f for f in found if not {f["start"], f["end"] + 1} <= breaks.get(f["chrom"], set())]
        for f in found:
            if f in new:
                msg = (f"recurrent switch site at {f['chrom']}:{f['start']}-{f['end']} (switch positions, 0-based "
                       f"as in crossovers.tsv) in {f['sample']}: "
                       f"{qc.site_text(f['switching'], f['reads'], f['max_share'], f['p'], f['tested'])}; likely a "
                       "phase error or a marker or assembly artifact, so these reads are flagged recurrent_switch, "
                       "leave the rate, and the phase set is broken there")
                notes.append(msg)
                extra["phase_breaks"].append(f)
            else:
                msg = (f"after the phase set breaks, reads still switch too often at {f['chrom']}:{f['start']}-"
                       f"{f['end']} in {f['sample']} "
                       f"({qc.site_text(f['switching'], f['reads'], f['max_share'], f['p'], f['tested'])}); "
                       "flagged recurrent_switch, but left in the rate")
            log.warning(msg)
        if not new:
            break
        flagged.append(xo[xo["_flag"]].assign(filter=RECURRENT))
        for f in new:
            breaks.setdefault(f["chrom"], set()).update((f["start"], f["end"] + 1))
            lo, hi = st.span[f["chrom"]]
            st.ps[lo:hi] = qc.phase_set_breaks(st.pos[lo:hi], st.ps[lo:hi], [f["start"], f["end"] + 1])
        log.info(f"checking, fitting and calling again with the phase sets broken at {len(new)} new site(s)")
        priors, nreads = check_markers()
        fits = fit_all()
        res = call_all(fits)
        xo, found = sites_of(res)

    def finish(xo, flagged) -> pd.DataFrame:
        """The calls of the last round with the reads flagged in it and in earlier rounds, in chromosome order."""
        if len(xo):
            xo.loc[xo["_flag"], "filter"] = RECURRENT
        for fl in reversed(flagged):                  # reads flagged in an earlier round (latest first), unless
                                                      # called again
            called = xo.set_index(["sample", "unit"]).index if len(xo) else pd.Index([])
            fl = fl[~fl.set_index(["sample", "unit"]).index.isin(called)]
            xo = pd.concat([xo, fl], ignore_index=True) if len(xo) else fl
        if len(xo):                                   # stretches finish in any order
            xo = xo.drop(columns="_flag").assign(_c=xo["chrom"].map(st.index))
            xo = xo.sort_values(["_c", "start", "end", "sample", "unit"], kind="stable").drop(columns="_c")
        return xo

    xo = finish(xo, flagged)

    def plant_all(fits, res) -> tuple[dict, dict]:
        """Crossovers planted on the run's own reads, per sample and sequence (power.plant): in each sample shared
        among the sequences, then among the stretches of each, by informative read span. Returns (the counts, the
        spans), both by sample and then sequence."""
        nonlocal n_plant
        n_plant = power.numbers(max(res["agg"][s.name]["xo"] for s in pools))
        jobs, pjobs, sp = {(s.name, k): j for (s, k), j in zip(every, jobs_of(fits))}, [], {}
        for s in pools + controls:
            pieces = [(k, j, p.chrom, int(v)) for k, ps_ in enumerate(chunks[s.name])
                      for j, (p, v) in enumerate(zip(ps_, res["spans"][(s.name, k)]))]
            sp[s.name] = dict.fromkeys(chroms, 0)
            for _, _, c, v in pieces:
                sp[s.name][c] += v
            rng = np.random.default_rng([_SEED, 1])
            n_seq = power.allocate(sp[s.name], rng, *n_plant)
            plant = {k: np.zeros(len(ps_), np.int64) for k, ps_ in enumerate(chunks[s.name])}
            for c, ps_ in itertools.groupby((x for x in pieces if n_seq[x[2]]), key=lambda x: x[2]):
                ps_ = list(ps_)
                for (k, j, _, _), n in zip(ps_, power.spread([n_seq[c] * v / sp[s.name][c] for *_, v in ps_], rng)):
                    plant[k][j] = n
            pjobs += [dict(jobs[(s.name, k)], plant=v) for k, v in plant.items() if v.any()]
            log.info(f"planting {sum(n_seq.values()):,} crossovers on {s.name}'s parental reads in "
                     f"{sum(v > 0 for v in n_seq.values()):,} of {len(chroms):,} sequences (by informative read span, at "
                     f"most {n_plant[1]:,} each)")
        planted = {s.name: dict.fromkeys(chroms) for s in pools + controls}
        for i, r in _imap(_plant_chunk, pjobs, threads):
            got = planted[pjobs[i]["sample"]]
            for p, x in zip(pjobs[i]["pieces"], r):
                got[p.chrom] = power.add(got[p.chrom], x)
        return planted, sp

    def short_sides(xo, planted) -> tuple[np.ndarray, np.ndarray]:
        """Short sides of the PASS calls of the pool samples, and of the planted crossovers found."""
        ok = xo[(xo["filter"] == "PASS") & (xo["sample"].map(role) == "pool")] if len(xo) else None
        rows = [r["rows"] for s in pools for r in planted[s.name].values() if r is not None]
        rows = np.concatenate(rows) if rows else np.zeros((0, power._ROW), np.int64)
        return (ok["short_side_bp"].to_numpy(np.int64) if ok is not None else np.zeros(0, np.int64),
                rows[rows[:, 2] == 1, 5])

    # Crossovers fall evenly along the reads, false calls near their ends: when the called reads have more short sides
    # than the planted crossovers, the shortest side of a call is raised to where the excess ends, and the rates, the
    # calls and the planting are redone with it (once; the markers stay as they are).
    if not len(xo) or not (xo["sample"].map(role) == "pool").any():
        refuse(sum(res["agg"][s.name]["span"] for s in pools))
    planted, sample_spans = plant_all(fits, res)
    sides = short_sides(xo, planted)
    first_test = test = power.side_test(*sides)
    raised = power.shortest_side(*sides, side)
    if raised > side:
        old_span, old_found = sum(res["agg"][s.name]["span"] for s in pools), sides[1].size
        kept = int((sides[1] >= raised).sum())
        msg = (f"called reads switch near a read end more often than crossovers can (an estimated {test.false_share:.0%} of "
               f"the calls are false, 95% interval {test.lo:.0%} to {test.hi:.0%}): the shortest side of a call is raised "
               f"from {side:,} to {raised:,} bp, where the excess ends. {old_found - kept:,} of the {old_found:,} planted "
               "crossovers found had a shorter side and would be lost with it")
        log.warning(msg)
        notes.append(msg)
        side = raised
        fits = fit_all()
        res = call_all(fits)
        xo, found = sites_of(res)
        xo = finish(xo, flagged)
        planted, sample_spans = plant_all(fits, res)
        test = power.side_test(*short_sides(xo, planted))
        log.info(f"informative span {sum(res['agg'][s.name]['span'] for s in pools) / 1e6:.3g} Mb at the new shortest side, "
                 f"{old_span / 1e6:.3g} Mb before")
    agg = res["agg"]
    spans.update(sample_spans[planted_in])

    def chance_of(ss) -> power.Rate:
        """The chance that a crossover in the informative span of these samples is called."""
        return power.chance({(s.name, c): v for s in ss for c, v in planted[s.name].items()},
                            {(s.name, c): v for s in ss for c, v in sample_spans[s.name].items()}, len(ss), *n_plant)

    def false_of(s) -> float:
        """Reads of this sample expected to be called without a crossover."""
        return power.false_calls(planted[s.name], sample_spans[s.name])

    def fitted(ss) -> power.Rate:
        """The rate per bp fitted to all reads of these samples, the undecided ones too, with its interval."""
        n = sum(agg[s.name]["post"] for s in ss)
        return power.Rate(n / sum(agg[s.name]["span"] for s in ss),
                          *call.rate_limits([(em_blocks(s.name), fits[s.name][1]) for s in ss], n))

    none = power.Rate(None, None, None)
    times = lambda x, f: none if x is None else power.Rate(*(f * v if np.isfinite(v) else None for v in x))
    grid = np.zeros(st.length // K.EXPOSURE_BIN_BP)
    if len(xo):
        xo = xo.assign(posterior=0.0)
    rows = []
    for s in pools + controls:
        a = agg[s.name]
        at = xo["sample"] == s.name if len(xo) else np.zeros(0, bool)
        ok = at & (xo["filter"] == "PASS") if len(xo) else at
        a["called"], a["flagged"] = int(ok.sum()), int(at.sum() - ok.sum())
        p = chance_of([s]) if a["span"] else none
        a["false_pass"] = false_of(s) if a["span"] else 0.0
        v = power.rate(a["called"], a["span"], p, a["false_pass"]) if a["span"] else None
        if s.name in res["grid"]:          # the windows of the landscape: the span in which a crossover would be called
            grid += res["grid"][s.name] * (1.0 if v is None else p.value)
        rho, q, it = fits[s.name]
        if at.any():
            # each call's posterior at the rate of its sample: from the calls or, where they give none, from all reads
            base = v.value if v is not None and v.value > 0 else max(rho, 1 / a["span"])
            xo.loc[at, "posterior"] = expit(np.log(base * xo.loc[at, "_span"].astype(float))
                                            + xo.loc[at, "lod"].astype(float) * math.log(10))
        e = priors[s.name]
        rate, every_read = times(v, 1e6), times(fitted([s]) if a["span"] else None, 1e6)
        rows.append(dict(sample=s.name, role=s.role, reads=a["reads"], informative_reads=a["inf"],
                         crossover_reads=a["called"], recurrent_switch_reads=a["flagged"], complex_reads=a["cx"],
                         informative_span_bp=a["span"], crossovers_per_mb=rate.value, crossovers_per_mb_lower=rate.lo,
                         crossovers_per_mb_upper=rate.hi, called_per_mb=a["called"] / a["span"] * 1e6 if a["span"] else None,
                         power=p.value, power_lower=p.lo, power_upper=p.hi, with_undecided_per_mb=every_read.value,
                         with_undecided_lower=every_read.lo, with_undecided_upper=every_read.hi,
                         fitted_error=e.mean, error_sd=e.sd, expected_crossovers=a["post"],
                         expected_false_calls=a["false_pass"], end_switch_rate=q, em_iterations=it,
                         read_twice=twice[s.name][0], read_twice_by_chance=twice[s.name][1]))
        tot = a["alleles"] + a["neither"]
        log.info(f"{s.name}: {a['inf']:,} informative reads, {a['called']:,} crossover reads ("
                 f"{a['false_pass']:.2g} expected false from base miscalls alone; wrong markers, wrong read ends and "
                 f"molecules joined in the library are not in this number), {a['cx']:,} complex reads, {a['flagged']:,} "
                 f"recurrent-switch reads, informative span {a['span'] / 1e6:.3g} Mb"
                 + (f", in which {p.value:.0%} of planted crossovers are called" if v is not None else ""))
        log.debug(f"{s.name}: {a['neither'] / tot if tot else 0:.1%} of read bases at markers match neither allele; "
                  f"{a['ones'] / a['markers'] if a['markers'] else 0:.1%} of marker alleles are parent 2's (about half "
                  "expected in gametes of one heterozygous individual)")
    if len(xo):
        xo = xo.drop(columns="_span")
    xo_pool = xo[xo["sample"].map(role) == "pool"] if len(xo) else xo
    b = K.EXPOSURE_BIN_BP
    exposure = _exposure_from_bins(
        {c: grid[st.offset[c] // b:st.offset[c] // b - (-chrom_sizes[c] // b)] for c in chroms}, chrom_sizes)

    span_hist = np.zeros(1)
    for s in pools:
        span_hist = _add_hist(span_hist, agg[s.name]["span_hist"])
    med_span = _weighted_median_hist(span_hist)
    n_xo = sum(agg[s.name]["called"] for s in pools)
    n_post = sum(agg[s.name]["post"] for s in pools)
    span = sum(agg[s.name]["span"] for s in pools)
    n_inf = sum(agg[s.name]["inf"] for s in pools)
    n_false = sum(agg[s.name]["false_pass"] for s in pools)
    used = [s for s in pools if agg[s.name]["span"]]
    p_all = chance_of(used)
    rate = power.rate(n_xo, span, p_all, n_false)
    cm, undecided = times(rate, 1e8), times(fitted(used), 1e8)
    one = lambda vals: float(np.mean(vals)) if len(vals) > 1 else vals[0]
    extra.update(read_n50=n50, informative_reads=n_inf, informative_span_bp=span,
                 crossover_reads=n_xo, recurrent_switch_reads=sum(agg[s.name]["flagged"] for s in pools),
                 expected_crossovers=n_post, expected_false_calls=n_false, rho_per_bp=n_post / span,
                 end_switch_rate=one([fits[s.name][1] for s in pools]),
                 em_iterations=max(fits[s.name][2] for s in pools),
                 complex_reads=sum(agg[s.name]["cx"] for s in pools), cm_per_mb=cm.value,
                 called_per_mb=n_xo / span * 1e6, cm_per_mb_upper=cm.hi, cm_per_mb_lower=cm.lo, min_side_bp=side,
                 **(dict(power=p_all.value, power_lower=p_all.lo, power_upper=p_all.hi) if rate is not None else {}),
                 **{f"with_undecided_cm_per_mb{k}": v for k, v in zip(("", "_lower", "_upper"), undecided)},
                 read_twice=sum(twice[s.name][0] for s in pools),
                 read_twice_by_chance=sum(twice[s.name][1] for s in pools),
                 **{f"short_side_{k}": None if math.isnan(v) else v for k, v in
                    (("false_share", first_test.false_share), ("false_share_lo", first_test.lo),
                     ("false_share_hi", first_test.hi), ("p", first_test.p), ("false_share_left", test.false_share))},
                 median_informative_span=med_span, fitted_error=one([priors[s.name].mean for s in pools]),
                 error_sd=one([priors[s.name].sd for s in pools]))
    level = f"{K.RECALL_CONFIDENCE:.0%}"
    between = lambda x: (f"{_rate(x.value)} cM/Mb ({level} interval {_rate(x.lo)} "
                         + (f"to {_rate(x.hi)})" if x.hi is not None else "upward)"))
    extra["methods_calls"] = (
        f"A read was called a crossover read when one switch of haplotype explained it better than none, with the prior "
        f"odds of a genome with {K.CALL_RATE_CM:g} cM/Mb whatever the rate of the sample. Switches within {side:,} bp of "
        f"the ends of a read's markers were not called. The overall rate is the number of called reads ({n_xo:,}) over the "
        f"informative span ({span / 1e6:.4g} Mb) and over the chance that a crossover in it is called"
        + (f" ({p_all.value:.0%}" if rate is not None else " (unknown here")
        + ", from crossovers planted into the sample's own reads). "
        f"Of molecules read twice ({extra['read_twice']:,} here, told by both ends), one read was used.")
    if rate is None:
        notes.append("no rate: not one crossover planted into the reads was called, so the number of called reads says nothing "
                     "about how many crossovers there were")
        log.warning(notes[-1])
    else:
        notes.append(f"the rate, {between(cm)}, is the {n_xo:,} called reads over {span / 1e6:.4g} Mb of informative span and "
                     f"the {p_all.value:.0%} ({p_all.lo:.0%} to {p_all.hi:.0%}) of planted crossovers that are called. The "
                     f"interval covers chance and the {'fewer than 0.01' if n_false < 0.01 else format(n_false, '.2g')} false "
                     "calls expected from base miscalls, not joined "
                     "molecules or wrong stretches in the parents' sequence, which add to the rate")
        notes.append(f"with undecided reads, which lean toward a crossover but are not called, the rate would be "
                     f"{between(undecided)}")
        if cm.hi is not None and power.minus(undecided, cm).lo > 0:
            notes[-1] += (". The two differ by more than their intervals allow: more reads are undecided "
                          "than crossovers explain, which "
                          "points to wrong markers. Use the rate from the called reads")
            log.warning(notes[-1])
    if extra["read_twice"]:
        n = extra["read_twice"]
        notes.append(f"{n:,} {'read shows' if n == 1 else 'reads show'} a molecule that another read shows too "
                     f"(same place, both ends within {K.COPY_REACH_BP} bp; read_twice.tsv): one read of each such molecule "
                     f"was used. Chance alone would give {_rate(extra['read_twice_by_chance'])} such reads from different "
                     "molecules")
    if med_span <= 0:
        msg = (f"most pool reads cannot show a crossover, the others have {span / 1e6:.3g} Mb of informative span in all: "
               + what_limits(side))
        log.warning(msg)
        notes.append(msg)
    if not controls:
        notes.append("without a control the rate may be too high: it includes library chimeras, two molecules joined while "
                     "the library was made, which look like a crossover. A control sample (leaf DNA of the hybrid, or a "
                     "mixture of its parents) measures them, and only a control shows whether a rate of a few cM/Mb is above "
                     "zero")
        log.info(notes[-1])
    if not math.isnan(first_test.false_share):
        notes.append(f"false calls estimated from where the called reads switch (calls near read ends beyond what "
                     f"crossovers planted evenly on the same reads show): {first_test.false_share:.0%} of the calls, 95% "
                     f"interval {first_test.lo:.0%} to {first_test.hi:.0%}"
                     + (f", before the shortest side was raised to {side:,} bp" if raised > K.MIN_SIDE_BP else "")
                     + "; false calls far from both read ends are not seen by this")
    notes.append("the false calls expected among the crossover reads count sequencing errors alone: joined molecules, "
                 "wrong markers and wrong read ends are not in that number and are measured by the control"
                 + ("" if controls else " (none given here)"))
    if controls:
        c_used = [s for s in controls if agg[s.name]["span"]]
        c_xo = sum(agg[s.name]["called"] for s in controls)
        c_span = sum(agg[s.name]["span"] for s in controls)
        false = power.rate(c_xo, c_span, chance_of(c_used)) if c_used else None
        if false is not None:
            # the control's rate on the scale of the pool's: as if its false calls were crossovers, found as rarely
            extra.update(control_fp_per_Mb=1e6 * false.value)
            log.info(f"control: {c_xo:,} crossover reads in {c_span / 1e6:.3g} Mb of informative span, "
                     f"{between(times(false, 1e8))} of background")
            if rate is not None:
                net = times(power.minus(power.rate(n_xo, span, p_all), false), 1e8)
                extra.update(cm_per_mb_minus_control=net.value, cm_per_mb_minus_control_lower=net.lo,
                             cm_per_mb_minus_control_upper=net.hi)
                notes.append(f"after subtracting the control the rate is {between(net)}")
        else:
            notes.append("the control sample cannot show a crossover, so it gives no false-positive rate"
                         + ("" if c_span else ": it has no informative read span"))
            log.warning(notes[-1])
    log.info(f"pool: {n_xo:,} crossover reads in {span / 1e6:.3g} Mb of informative span"
             + (f" = {between(cm)}" if rate is not None else "")
             + (f"; {between(net)} after subtracting the control" if extra["cm_per_mb_minus_control"] is not None else ""))
    if extra["markers_dropped"]:
        nb, nd, nf = (extra[f"markers_dropped_{k}"] for k in ("balance", "disagreement", "stretches"))
        notes.append(f"{extra['markers_dropped']:,} of {len(sites):,} markers dropped (markers_dropped.bed.gz): "
                     f"{nb:,} whose allele balance among the pool reads differs from that of the markers on both "
                     f"sides, and {nd:,} that the reads disagree with more often than miscalls explain, both by more "
                     f"than a marker miscalled {K.MARKER_ERROR_FOLD:g} times as often as the read model says could "
                     f"show (exact and binomial tests, Bonferroni at {K.ALLELE_BALANCE_ALPHA:g} and "
                     f"{K.MARKER_ALPHA:g}); {nf:,} in stretches that the pool reads show not to tell the parents apart "
                     "(reads that fit neither parent, one allele missing, one parent's reads switching, or too much "
                     "depth: collapsed repeats and places where the individual differs from its parents' sequence)")
    meta = model.RunMeta(design="pool", cross=None, n_units=n_inf, meioses_per_unit=1, rate_unit="cM/Mb",
                         chrom_sizes=chrom_sizes, inputs=inputs, tools=tools, notes=[n.rstrip(".") + "." for n in notes], extra=extra)
    cx_parts = [os.path.join(run.work, f"complex.{_name(s.name, k)}.tsv") for s, k in every]
    ev_parts = [os.path.join(run.work, f"evidence.{_name(s.name, k)}.tsv.gz") for s, k in every
                if role[s.name] == "pool"]
    write_all(xo_pool, xo[xo["sample"].map(role) == "control"] if len(xo) else xo, cx_parts, ev_parts, rows,
              {s.name: planted[s.name] for s in pools}, exposure, meta)
    _report(run, run.outdir, args.features, args.window)
    n_pass = int((xo_pool["filter"] == "PASS").sum()) if len(xo_pool) else 0
    log.info(f"done: {n_pass:,} crossover reads in {os.path.join(args.outdir, 'crossovers.tsv')}")
    return 0
