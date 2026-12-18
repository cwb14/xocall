"""Assembly-free track of one sample from its reads on the reference (BAM/CRAM, sorted and indexed).

Per base: depth and the commonest non-reference base, counting bases of quality >= MIN_BASEQ in primary
alignments (mapped, not secondary, not supplementary, not QC-failed; reads flagged as duplicates are left
out too, but xocall does not mark duplicates itself) with MAPQ >= MIN_MAPQ.
Depth window from the sample's own depth: the median depth of the covered bases (depth >= 1) in
DEPTH_SAMPLE_WINDOWS windows of DEPTH_SAMPLE_WINDOW_BP, spread evenly over the analyzed chromosomes
(reference bases other than A/C/G/T left out; every base if the chromosomes are shorter than the windows
together). Bases without a read (deleted, unassembled or unmappable in the sample) are left out of the
median: they would pull it down and with it the whole window. Pass only autosomes in
`chroms` if a sex chromosome is a large share of the genome.
callable: max(MIN_DEPTH, DEPTH_LOW_FACTOR x median) <= depth <= DEPTH_HIGH_FACTOR x median, reference
base A/C/G/T (either case). Homozygous SNV: non-reference fraction >= HOM_ALT_FRACTION. Heterozygous
site: HET_ALT_FRACTION <= fraction < HOM_ALT_FRACTION with >= MIN_HET_ALT_READS non-reference reads.
Track layout as for assemblies, one unit per chromosome (bchain = index of the chromosome in `chroms`),
plus het_pos/het_ref/het_alt, depth_window = [median, low, high, positions sampled, whole-data median]
and track_kind = "reads". Chunks run in parallel; finished chromosomes are kept in <out>.parts/ and
reused when the run is repeated with the same BAM, reference and depth window.
"""
import hashlib
import logging
import multiprocessing as mp
import os

import numpy as np
import pysam

from .. import constants
from ..intervals import merge_iv
from ..refs import check_names, read_fai
from . import _constants as K

log = logging.getLogger("xocall")

B2I = np.full(256, 4, dtype=np.int8)
for _i, _b in enumerate(b"ACGT"):
    B2I[_b] = B2I[_b + 32] = _i
_SKIP_FLAGS = 0x4 | 0x100 | 0x200 | 0x400 | 0x800
# Reads that count: primary alignments only (not unmapped, secondary, QC-failed or supplementary; a
# duplicate flag set by an earlier duplicate-marking step is honored, but xocall marks none). Supplementary
# segments of split long reads often sit at structural variants and repeats: in a 2-Mb test region of
# nanopore reads they added 22% more homozygous SNVs and 67% more heterozygous sites than the primary
# alignments support.
_HANDLES = {}
_FIELDS = ("s", "e", "snv_p", "snv_r", "snv_a", "het_p", "het_r", "het_a")


def _keep(read) -> bool:
    return not (read.flag & _SKIP_FLAGS) and read.mapping_quality >= constants.MIN_MAPQ


def _handles(bam, ref_fa):
    key = (bam, ref_fa)
    if key not in _HANDLES:
        _HANDLES[key] = (pysam.AlignmentFile(bam, reference_filename=ref_fa), pysam.FastaFile(ref_fa))
    return _HANDLES[key]


def _pileup(bamf, fa, chrom, st, en):
    """(4, n) base counts A, C, G, T and reference codes (0-3, 4 = other) over [st, en)."""
    cov = bamf.count_coverage(chrom, st, en, quality_threshold=K.MIN_BASEQ, read_callback=_keep)
    cnt = np.array(cov, dtype=np.int32)
    ref = B2I[np.frombuffer(fa.fetch(chrom, st, en).encode(), dtype=np.uint8)]
    return cnt, ref


def _chunk(args):
    """Callable runs, homozygous and heterozygous sites, and a depth histogram for one chunk."""
    bam, ref_fa, chrom, st, en, lo, hi, cap = args
    bamf, fa = _handles(bam, ref_fa)
    cnt, ref = _pileup(bamf, fa, chrom, st, en)
    depth = cnt.sum(axis=0)
    hist = np.bincount(np.minimum(depth, cap), minlength=cap + 1)
    ok = (depth >= lo) & (depth <= hi) & (ref < 4)
    d = np.diff(np.r_[0, ok.astype(np.int8), 0])
    out = dict(s=st + np.flatnonzero(d == 1), e=st + np.flatnonzero(d == -1))
    idx = np.flatnonzero(ok)
    c = cnt[:, idx].copy()
    r = ref[idx]
    cols = np.arange(idx.size)
    c[r, cols] = -1
    alt = c.argmax(axis=0).astype(np.int8) if idx.size else np.zeros(0, dtype=np.int8)
    altc = c[alt, cols]
    frac = altc / np.maximum(depth[idx], 1)
    hom = frac >= K.HOM_ALT_FRACTION
    het = (frac >= K.HET_ALT_FRACTION) & (frac < K.HOM_ALT_FRACTION) & (altc >= K.MIN_HET_ALT_READS)
    out.update(snv_p=st + idx[hom], snv_r=r[hom], snv_a=alt[hom], het_p=st + idx[het], het_r=r[het], het_a=alt[het])
    return chrom, out, hist


def _sample_windows(chroms, sizes):
    """DEPTH_SAMPLE_WINDOWS windows of DEPTH_SAMPLE_WINDOW_BP spread evenly over the chromosomes (all of
    them, whole, when they are shorter than the windows together)."""
    total = sum(sizes[c] for c in chroms)
    n, w = K.DEPTH_SAMPLE_WINDOWS, K.DEPTH_SAMPLE_WINDOW_BP
    if total <= n * w:
        return [(c, 0, sizes[c]) for c in chroms if sizes[c] > 0]
    cum = np.cumsum([0] + [sizes[c] for c in chroms])
    windows = []
    for o in ((np.arange(n) + 0.5) * total / n).astype(np.int64):
        ci = int(np.searchsorted(cum, o, side="right")) - 1
        L = sizes[chroms[ci]]
        s = int(min(max(o - cum[ci] - w // 2, 0), max(L - w, 0)))
        windows.append((chroms[ci], s, min(s + w, L)))
    return windows


def _depths(args):
    """Depths over a batch of windows (reference A/C/G/T bases only)."""
    bam, ref_fa, windows = args
    bamf, fa = _handles(bam, ref_fa)
    out = [np.zeros(0, dtype=np.int64)]
    for c, s, e in windows:
        cnt, ref = _pileup(bamf, fa, c, s, e)
        out.append(cnt.sum(axis=0)[ref < 4])
    return np.concatenate(out)


def _part_key(bam, ref_fa, lo, hi):
    st = os.stat(bam)
    txt = (f"{os.path.abspath(bam)}|{st.st_size}|{st.st_mtime_ns}|{os.path.abspath(ref_fa)}|{lo}|{hi}|"
           f"{constants.MIN_MAPQ}|{K.MIN_BASEQ}|{K.HOM_ALT_FRACTION}|{K.HET_ALT_FRACTION}|{K.MIN_HET_ALT_READS}")
    return hashlib.sha1(txt.encode()).hexdigest()


def _save_part(path, key, chrom, pieces, hist):
    cat = {f: np.concatenate([p[f] for p in pieces]) for f in _FIELDS}
    s, e = merge_iv(cat["s"], cat["e"])        # stitch runs broken at chunk edges
    cat["s"], cat["e"] = s, e
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, key=np.array(key), chrom=np.array(chrom), hist=hist, **cat)
    os.replace(tmp, path)


def bam_to_track(bam: str, ref_fa: str, chroms: list[str], out_npz: str, threads: int) -> dict:
    """Build the pileup track of one sample (see module docstring) using `threads` processes.
    Returns {chrom: callable bp}."""
    sizes = read_fai(ref_fa)
    try:
        bamf = pysam.AlignmentFile(bam, reference_filename=ref_fa)
    except (OSError, ValueError) as e:
        raise SystemExit(f"xocall: cannot read {bam}: {e}")
    with bamf:
        if not bamf.has_index():
            raise SystemExit(f"xocall: {bam} has no index; sort it and run samtools index on it.")
        in_bam = set(bamf.references)
    missing = [c for c in chroms if c not in sizes]
    if missing:
        raise SystemExit(f"xocall: chromosome(s) not in the reference {ref_fa}: {', '.join(missing[:3])}")
    if not in_bam & set(chroms):
        check_names(set(chroms), in_bam, bam)
    absent = [c for c in chroms if c not in in_bam]
    if absent:
        log.warning(f"{bam}: no reads possible on {len(absent)} chromosome(s) absent from its header "
                    f"(e.g. {', '.join(absent[:3])}); they get no callable bases")
    present = [c for c in chroms if c in in_bam]
    pool = mp.get_context("spawn").Pool(threads) if threads > 1 else None
    try:
        run = pool.imap if pool else map
        windows = _sample_windows(present, sizes)
        nb = max(1, threads)
        depths = np.concatenate([np.zeros(0, dtype=np.int64)]
                                + list(run(_depths, [(bam, ref_fa, windows[i::nb]) for i in range(nb)])))
        depths = depths[depths > 0]
        med = float(np.median(depths)) if depths.size else 0.0
        if med < K.MIN_DEPTH:
            raise SystemExit(f"xocall: {bam}: median read depth {med:g} of the covered bases is below "
                             f"{K.MIN_DEPTH}; a pileup track needs deeper sequencing (or give the sample's assembly).")
        lo = max(float(K.MIN_DEPTH), K.DEPTH_LOW_FACTOR * med)
        hi = K.DEPTH_HIGH_FACTOR * med
        cap = int(hi) + 1
        log.info(f"{os.path.basename(bam)}: median depth {med:g} ({depths.size} covered positions sampled); callable "
                 f"depth {lo:g}-{hi:g}")
        parts = out_npz + ".parts"
        os.makedirs(parts, exist_ok=True)
        key = _part_key(bam, ref_fa, lo, hi)
        part = {c: os.path.join(parts, f"{i:05d}.npz") for i, c in enumerate(chroms)}
        todo = []
        for c in present:
            p = part[c]
            if os.path.exists(p):
                with np.load(p) as d:
                    if str(d["key"]) == key and str(d["chrom"]) == c:
                        log.debug(f"{c}: reusing finished part")
                        continue
            todo.append(c)
        tasks = [(bam, ref_fa, c, st, min(st + K.READ_CHUNK_BP, sizes[c]), lo, hi, cap)
                 for c in todo for st in range(0, sizes[c], K.READ_CHUNK_BP)]
        n_chunks = {c: len(range(0, sizes[c], K.READ_CHUNK_BP)) for c in todo}
        got = {c: [] for c in todo}
        hists = {c: np.zeros(cap + 1, dtype=np.int64) for c in todo}
        for c, res, hist in run(_chunk, tasks):     # in task order: a chromosome's chunks arrive together
            got[c].append(res)
            hists[c] += hist
            if len(got[c]) == n_chunks[c]:
                _save_part(part[c], key, c, got.pop(c), hists[c])
                log.debug(f"{c}: done")
    finally:
        if pool:
            pool.close()
            pool.join()
    out = {}
    cal = {}
    hist = np.zeros(cap + 1, dtype=np.int64)
    empty64, empty8 = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int8)
    for i, c in enumerate(chroms):
        if c in in_bam:
            with np.load(part[c]) as d:
                arr = {f: d[f] for f in _FIELDS}
                hist[:d["hist"].size] += d["hist"][:cap + 1]
        else:
            arr = dict(s=empty64, e=empty64, snv_p=empty64, snv_r=empty8, snv_a=empty8, het_p=empty64,
                       het_r=empty8, het_a=empty8)
        s, e = arr["s"].astype(np.int64), arr["e"].astype(np.int64)
        out[f"{c}|bs"], out[f"{c}|be"] = s, e
        out[f"{c}|bchain"] = np.full(s.size, i, dtype=np.int64)
        out[f"{c}|bq"] = np.zeros(s.size, dtype=np.int64)
        out[f"{c}|bstrand"] = np.ones(s.size, dtype=np.int8)
        out[f"{c}|snv_pos"] = arr["snv_p"].astype(np.int64)
        out[f"{c}|snv_ref"] = arr["snv_r"].astype(np.int8)
        out[f"{c}|snv_alt"] = arr["snv_a"].astype(np.int8)
        out[f"{c}|snv_chain"] = np.full(arr["snv_p"].size, i, dtype=np.int64)
        out[f"{c}|het_pos"] = arr["het_p"].astype(np.int64)
        out[f"{c}|het_ref"] = arr["het_r"].astype(np.int8)
        out[f"{c}|het_alt"] = arr["het_a"].astype(np.int8)
        out[f"{c}|ind_pos"], out[f"{c}|ind_len"], out[f"{c}|ind_chain"] = empty64, empty64, empty64
        cal[c] = int((e - s).sum())
        log.debug(f"{c}\tcallable={cal[c] / 1e6:.2f} Mb\thom={arr['snv_p'].size}\thet={arr['het_p'].size}")
    hist[0] = 0                                   # covered bases only, as the sampled median
    whole = float(np.searchsorted(np.cumsum(hist), hist.sum() / 2)) if hist.sum() else 0.0
    log.debug(f"median depth: sampled {med:g}, whole data {whole:g} (capped at {cap})")
    out["depth_window"] = np.array([med, lo, hi, depths.size, whole], dtype=np.float64)
    out["track_kind"] = np.array("reads")
    tmp = out_npz + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, out_npz)
    log.info(f"{os.path.basename(bam)}: {sum(cal.values()) / 1e6:.1f} Mb callable")
    return cal
