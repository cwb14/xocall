"""Pool inputs: marker sites that separate the pooled individual's two haplotypes, aligned reads, and each
read's alleles at those sites.

Marker sites come from the parents (both, or one with the reference standing in for the other) given as
assemblies, reads or VCF columns, or from a phased VCF of the individual itself. All positions are
0-based; VCF and SAM positions (1-based) are converted when read.
"""
import concurrent.futures as cf
import gzip
import itertools
import math
import os
import re
import subprocess
import zlib
from typing import NamedTuple

import numpy as np
import pandas as pd
import pysam
from scipy import stats as sps

from .. import constants, intervals, refs
from ..run import find_exe
from . import _constants as K
from .call import THIRD

SITE_COLUMNS = ["chrom", "pos", "a1", "a2", "ps"]
_PILEUP_CHUNK = 100_000        # reference bases per pileup batch (memory: about 40 bytes per read base)
_DEPTH_CAP = 100_000           # depth histogram bins for the median depth
_TECH_SAMPLE = 100_000         # reads looked at to choose the mapping preset: enough for any mix of lengths to show,
                               # and seconds of reading beside hours of mapping
_TECH_PLACES = 20              # places of the file they come from, evenly spaced: a run joined to others in one file
                               # shows in proportion to its size from a twentieth of the file on
_GZ_SEARCH = 64 << 20          # compressed bytes searched at each place for the start of a gzip member (bgzip files have
                               # one every 64 kb, joined sequencer files one per file, tens of Mb)
_ASM_BATCH = "100M"            # bases of contigs minimap2 aligns together (default 500M, whose alignments of several
                               # whole chromosomes at once take 70 GB of memory)
_PILEUP_JOB = 5_000_000        # reference bases of a parental pileup done by one process at a time
_TAIL = 20                     # stderr lines shown when mapping fails
_CS = re.compile(r":(\d+)|\*([a-zA-Z])([a-zA-Z])|=([A-Za-z]+)|\+([A-Za-z]+)|-([A-Za-z]+)|~[a-z]{2}(\d+)[a-z]{2}")
_BASES = np.frombuffer(b"ACGT", dtype=np.uint8)
_GZ_MAGIC = b"\x1f\x8b\x08"
_Q_ERROR = 10.0 ** (-(np.arange(256) - 33.0) / 10)              # error probability by quality character
_IS_BASE = np.zeros(256, dtype=bool)
_IS_BASE[_BASES] = True
_CODE = np.full(256, 4, dtype=np.uint8)        # ASCII -> 0..3 for ACGT (either case), 4 otherwise
for _i, _c in enumerate(b"ACGT"):
    _CODE[_c] = _CODE[_c + 32] = _i


def safe_name(name: str) -> str:
    """A sample or chromosome name usable in a file name."""
    return re.sub(r"[^\w.+-]", "_", str(name))


def _empty_sites() -> pd.DataFrame:
    return pd.DataFrame({"chrom": pd.Series(dtype=str), "pos": pd.Series(dtype=np.int64),
                         "a1": pd.Series(dtype=str), "a2": pd.Series(dtype=str), "ps": pd.Series(dtype=np.int64)})


def _frame(parts: dict, chroms: list[str]) -> pd.DataFrame:
    """Sites from {chrom: (pos, a1 codes, a2 codes, ps)}, chromosomes in the given order, by position."""
    names = [c for c in chroms if c in parts and len(parts[c][0])]
    if not names:
        return _empty_sites()
    cols = [[], [], [], []]
    for c in names:
        o = np.argsort(np.asarray(parts[c][0], dtype=np.int64), kind="stable")
        for col, v, t in zip(cols, parts[c], (np.int64, np.uint8, np.uint8, np.int64)):
            col.append(np.asarray(v, dtype=t)[o])
    n = [x.size for x in cols[0]]
    pos, a1, a2, ps = (np.concatenate(x) for x in cols)
    return pd.DataFrame({"chrom": np.repeat(np.array(names, dtype=object), n), "pos": pos,
                         "a1": a1.view("S1").astype(str), "a2": a2.view("S1").astype(str), "ps": ps})


def _ref_codes(fa: pysam.FastaFile, chrom: str) -> np.ndarray:
    """One reference chromosome as upper-case ASCII codes (one chromosome at a time, never the genome)."""
    return np.frombuffer(fa.fetch(chrom).upper().encode(), dtype=np.uint8)


def marker_sites(run, ref_fa, parent1, parent2, phased_vcf, chroms, threads, info: dict | None = None) -> pd.DataFrame:
    """Sites where the pooled individual's two haplotypes differ: chrom, pos (0-based), a1 (allele of
    parent 1, or of haplotype 1 of a phased VCF), a2, ps (phase set; 0 when the source has none).
    Sources: parents as assemblies (FASTA), reads (BAM/FASTQ) or VCF columns, both of one kind; one
    parent alone means the reference stands in for the other. Or phased_vcf (then no parents). VCF
    records must pass (FILTER PASS or '.'). info, if given, receives 'callable' = 'assumed' when sites
    were taken as homozygous reference where a variants-only parent VCF does not list them."""
    chroms = list(chroms)
    parents = [p for p in (parent1, parent2) if p is not None]
    if phased_vcf:
        if parents:
            raise SystemExit("xocall pool: give either parents or --phased-vcf, not both")
        df = _sites_phased_vcf(run, phased_vcf, chroms)
        run.log.info(f"markers: {len(df):,} phased heterozygous SNVs from {phased_vcf}")
        return df
    if not parents:
        raise SystemExit("xocall pool: no source of markers. Give parent1 and/or parent2 (assembly, reads or "
                         "VCF) or --phased-vcf with the pooled individual's phased SNVs")
    kinds = {{"bam": "reads", "fastq": "reads", "paf": "fasta"}.get(p.kind, p.kind) for p in parents}
    if len(kinds) > 1:
        raise SystemExit("xocall pool: give both parents as the same kind of data (both assemblies, both "
                         f"reads or both VCF); got {', '.join(f'{p.name}: {p.kind}' for p in parents)}")
    if len(parents) == 1:
        missing = "parent1" if parent1 is None else "parent2"
        run.log.info(f"markers: {missing} not given, the reference stands in for it")
    kind = kinds.pop()
    if kind == "fasta":
        df = _sites_assemblies(run, ref_fa, parent1, parent2, chroms, threads)
    elif kind == "reads":
        df = _sites_reads(run, ref_fa, parent1, parent2, chroms, threads)
    else:
        df = _sites_parent_vcf(run, ref_fa, parent1, parent2, chroms, info)
    run.log.info(f"markers: {len(df):,} sites where the parents differ (from {kind})")
    return df


# ---------------------------------------------------------------- parents as assemblies (minimap2 PAF)

def parse_cs(cs: str, tstart: int):
    """Walk one cs tag from target position tstart (0-based). Returns (end, deletions as (start, end)
    lists, SNV positions, reference bases, query bases); bases upper case, on the target strand."""
    t = tstart
    ds, de, sp, sr, sq = [], [], [], [], []
    for m in _CS.finditer(cs):
        g = m.lastindex
        if g == 1:
            t += int(m.group(1))
        elif g == 3:
            sp.append(t)
            sr.append(m.group(2).upper())
            sq.append(m.group(3).upper())
            t += 1
        elif g == 4:
            t += len(m.group(4))
        elif g == 6 or g == 7:
            n = len(m.group(6)) if g == 6 else int(m.group(7))
            ds.append(t)
            de.append(t + n)
            t += n
    return t, (ds, de), sp, sr, sq


def _paf_track(paf: str, chroms: set, log) -> dict:
    """Per chromosome of one assembly's PAF: callable bases (merged starts, ends: covered one-to-one by a
    primary alignment of MAPQ >= MIN_MAPQ, minus deletions, minus bases covered by two or more primary
    alignments) and its SNVs (sorted positions, query base codes)."""
    acc = {}
    with (gzip.open if paf.endswith(".gz") else open)(paf, "rt") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 12 or f[5] not in chroms:
                continue
            tags = {t[:2]: t[5:] for t in f[12:]}
            if tags.get("tp", "P") != "P":
                continue
            a = acc.setdefault(f[5], dict(all_s=[], all_e=[], s=[], e=[], ds=[], de=[], sp=[], sq=[]))
            ts, te = int(f[7]), int(f[8])
            a["all_s"].append(ts)
            a["all_e"].append(te)
            if int(f[11]) < constants.MIN_MAPQ:
                continue
            if "cs" not in tags:
                raise SystemExit(f"xocall: {paf} has no cs tags; it must come from minimap2 -c --cs")
            end, (ds, de), sp, _, sq = parse_cs(tags["cs"], ts)
            if end != te:
                log.warning(f"{paf}: cs tag of {f[0]} does not match its target span; alignment skipped")
                continue
            a["s"].append(ts)
            a["e"].append(te)
            a["ds"] += ds
            a["de"] += de
            a["sp"] += sp
            a["sq"] += sq
    out = {}
    for c, a in acc.items():
        ms, me = intervals.mask_multi(a["all_s"], a["all_e"])
        cs, ce, _ = intervals.subtract(a["s"], a["e"], np.r_[a["ds"], ms], np.r_[a["de"], me])
        cs, ce = intervals.merge_iv(cs, ce)
        sp = np.asarray(a["sp"], dtype=np.int64)
        sq = np.frombuffer("".join(a["sq"]).encode(), dtype=np.uint8) if a["sq"] else np.zeros(0, np.uint8)
        o = np.argsort(sp, kind="stable")
        out[c] = (cs, ce, sp[o], sq[o])
    return out


def _sites_assemblies(run, ref_fa, p1, p2, chroms, threads) -> pd.DataFrame:
    tracks = []
    for p in (p1, p2):
        if p is None:
            tracks.append(None)
            continue
        if p.kind == "paf":
            tracks.append(_paf_track(p.files[0], set(chroms), run.log))
            if not tracks[-1]:
                raise SystemExit(f"xocall pool: {p.files[0]} has no alignment on the analyzed chromosomes")
            continue
        paf = os.path.join(run.work, f"{safe_name(p.name)}.asm10.paf")
        if not run.stage(f"paf_{p.name}", [ref_fa, p.files[0]], {"preset": "asm10"}) or not os.path.exists(paf):
            run.log.info(f"aligning assembly {p.name} to the reference")
            run.sh(["minimap2", "-c", "--cs", "--secondary=no", "-x", "asm10", "-K", _ASM_BATCH, "-t", max(1, threads),
                    ref_fa, p.files[0]], stdout=paf)
            run.done(f"paf_{p.name}")
        tracks.append(_paf_track(paf, set(chroms), run.log))
    parts = {}
    with pysam.FastaFile(ref_fa) as fa:
        for c in chroms:
            if any(t is not None and c not in t for t in tracks):
                continue
            ref = _ref_codes(fa, c)
            snv = [t[c][2] for t in tracks if t is not None]
            cand = np.unique(np.concatenate(snv)) if snv else np.zeros(0, np.int64)
            ok = np.ones(cand.size, dtype=bool)
            bases = []
            for t in tracks:
                if t is None:
                    bases.append(ref[cand])
                    continue
                cs, ce, sp, sq = t[c]
                ok &= intervals.overlaps_any(cand, cand + 1, cs, ce)
                b = ref[cand].copy()
                i = np.searchsorted(sp, cand)
                hit = i < sp.size
                hit[hit] = sp[i[hit]] == cand[hit]
                b[hit] = sq[i[hit]]
                bases.append(b)
            ok &= _IS_BASE[bases[0]] & _IS_BASE[bases[1]] & (bases[0] != bases[1])
            parts[c] = (cand[ok], bases[0][ok], bases[1][ok], np.zeros(int(ok.sum()), np.int64))
    return _frame(parts, chroms)


# ---------------------------------------------------------------- reads: mapping and BAM checks

def _fastq_reads(lines, n: int):
    """(length, expected errors per base from the base qualities) of up to n reads of a FASTQ stream that may start
    anywhere in a read."""
    head = list(itertools.islice(lines, 8))
    k = next((k for k in range(len(head) - 3) if head[k][:1] == b"@" and head[k + 2][:1] == b"+"
              and len(head[k + 1].rstrip()) == len(head[k + 3].rstrip())), None)
    if k is None:
        return
    for i, line in enumerate(itertools.islice(itertools.chain(head[k:], lines), 4 * n)):
        if i % 4 == 3:
            q = np.frombuffer(line.rstrip(b"\r\n"), dtype=np.uint8)
            yield q.size, float(_Q_ERROR[q].mean()) if q.size else 0.0


def _gz_member(fh, at: int) -> int | None:
    """File offset of the first gzip member at or after `at`, within _GZ_SEARCH bytes; None when there is none."""
    fh.seek(at)
    buf, i = fh.read(_GZ_SEARCH), -1
    while (i := buf.find(_GZ_MAGIC, i + 1)) >= 0:
        try:                                   # the three bytes also turn up by chance inside compressed data
            if zlib.decompressobj(31).decompress(buf[i:i + 65536], 1024):
                return at + i
        except zlib.error:
            pass
    return None


def _read_sample(path: str, n: int) -> tuple[np.ndarray, np.ndarray, str]:
    """(length, expected errors per base, which reads) of n reads of a FASTQ: every read of a file with fewer, else from
    _TECH_PLACES places spread over the file. In a file compressed in one piece, which can only be read from its start,
    they are the first n."""
    got, places = [], 1
    with open(path, "rb") as fh:
        gz = fh.read(2) == _GZ_MAGIC[:2]
        fh.seek(0)
        first = list(_fastq_reads(gzip.GzipFile(fileobj=fh) if gz else fh, n))
        if len(first) == n:
            size, per = os.path.getsize(path), n // _TECH_PLACES
            got = first[:per]
            for at in (size * i // _TECH_PLACES for i in range(1, _TECH_PLACES)):
                if gz and (at := _gz_member(fh, at)) is None:
                    continue
                fh.seek(at)
                got += _fastq_reads(gzip.GzipFile(fileobj=fh) if gz else fh, per)
                places += 1
    if places == 1:
        got, which = first, f"{'first' if len(first) == n else 'all'} {len(first):,} reads"
    else:
        which = f"{len(got):,} reads from {places} places of the file"
    return np.array([x for x, _ in got], dtype=np.int64), np.array([e for _, e in got]), which


def _preset(sample, log=None) -> str:
    """minimap2 preset of a FASTQ sample: from its tech, else from the lengths and qualities of its reads (long when
    half of the bases lie in reads of LONG_READ_BP or more; then noisy when the median read is)."""
    tech = sample.tech
    if tech in ("rna", "rna-long"):
        raise SystemExit(f"xocall pool: sample {sample.name} is RNA ({tech}); pool and parent reads must be DNA")
    if tech is not None:
        return {"hifi": "map-hifi", "ont": "map-ont", "short": "sr"}[tech]
    n, e, which = _read_sample(sample.files[0], _TECH_SAMPLE)
    long = n >= K.LONG_READ_BP
    if n.sum() == 0 or n[long].sum() < n.sum() / 2:
        preset, why = "sr", f"{n[long].sum() / max(1, n.sum()):.0%} of the bases in reads of {K.LONG_READ_BP:,} bp or more"
    else:
        err = float(np.median(e[long]))
        preset = "map-ont" if err > K.NOISY_READ_ERROR else "lr:hq"
        why = f"long reads, about {err:.1%} errors per base by their qualities"
    if log:
        log.info(f"{sample.name}: minimap2 preset {preset} ({why}; {which}). FILE:hifi, FILE:ont or "
                 "FILE:short sets the kind of reads")
    return preset


def _map(run, ref_fa, files, preset, threads, out_bam):
    """minimap2 -a | samtools sort, then samtools index; output written whole or not at all."""
    mm = [find_exe("minimap2"), "-a", "-x", preset, "-t", str(max(1, threads)), ref_fa, *files]
    tmp = out_bam + ".tmp.bam"
    so = [find_exe("samtools"), "sort", "-@", str(max(1, threads // 4)), "-T", out_bam + ".sorttmp",
          "-o", tmp, "-"]
    run.log.debug(f"run: {' '.join(mm)} | {' '.join(so)}")
    with open(out_bam + ".minimap2.err", "wb") as e1, open(out_bam + ".sort.err", "wb") as e2:
        p1 = subprocess.Popen(mm, stdout=subprocess.PIPE, stderr=e1)
        p2 = subprocess.Popen(so, stdin=p1.stdout, stderr=e2)
        p1.stdout.close()
        r2 = p2.wait()
        r1 = p1.wait()
    for rc, name, err in ((r1, "minimap2", out_bam + ".minimap2.err"), (r2, "samtools sort", out_bam + ".sort.err")):
        if rc != 0:
            with open(err, errors="replace") as fh:
                tail = "\n".join(fh.read().rstrip().splitlines()[-_TAIL:])
            if os.path.exists(tmp):
                os.remove(tmp)
            raise SystemExit(f"xocall: {name} failed (exit {rc}) while mapping {', '.join(files)}:\n{tail}")
    os.replace(tmp, out_bam)
    run.sh(["samtools", "index", out_bam])


def _check_bam(run, path: str, ref_fa: str) -> str:
    """A user's BAM/CRAM, used as is: it must be sorted by coordinate; a missing index is built."""
    with pysam.AlignmentFile(path, reference_filename=ref_fa) as bf:
        if not (bf.is_bam or bf.is_cram):
            raise SystemExit(f"xocall: {path} is SAM text; convert, sort and index it: "
                             f"samtools sort -o reads.bam {path} && samtools index reads.bam")
        so = bf.header.to_dict().get("HD", {}).get("SO")
        indexed = bf.has_index()
    if so not in ("coordinate", None) or (so is None and not indexed):
        raise SystemExit(f"xocall: {path} is not sorted by coordinate (header SO:{so}). Sort and index it: "
                         f"samtools sort -o sorted.bam {path} && samtools index sorted.bam")
    if not indexed:
        if not os.access(os.path.dirname(os.path.abspath(path)), os.W_OK):
            raise SystemExit(f"xocall: {path} has no index and its folder is not writable. Index it "
                             f"(samtools index {path}) or copy it to a writable folder.")
        run.log.info(f"indexing {path}")
        run.sh(["samtools", "index", path])
    return path


def reads_bam(run, ref_fa: str, sample, threads: int) -> str:
    """Sorted, indexed BAM of a reads sample: a BAM/CRAM as given, or FASTQ mapped with minimap2
    (map-hifi for tech hifi, map-ont for ont, sr for short; without a tech lr:hq, map-ont or sr: _preset)."""
    if sample.kind == "bam":
        return _check_bam(run, sample.files[0], ref_fa)
    if sample.kind != "fastq":
        raise SystemExit(f"xocall pool: sample {sample.name} ({sample.role}) must be reads (FASTQ or BAM), "
                         f"got {sample.kind}: {sample.files[0]}")
    preset = _preset(sample, run.log)
    if preset != "sr" and len(sample.files) > 1:
        raise SystemExit(f"xocall pool: sample {sample.name}: long reads are single molecules; give one FASTQ")
    out = os.path.join(run.work, f"{safe_name(sample.name)}.bam")
    step = f"map_{sample.name}"
    if not run.stage(step, [ref_fa] + sample.files, {"preset": preset}) or not os.path.exists(out + ".bai"):
        run.log.info(f"mapping {sample.name} with minimap2 -x {preset}")
        _map(run, ref_fa, sample.files, preset, threads, out)
        run.done(step)
    return out


# ---------------------------------------------------------------- parents as reads (pileup)

def min_parent_depth() -> int:
    """Smallest depth from which on a heterozygous site passes HOM_FRACTION with probability < HET_ALPHA."""
    d = np.arange(1, 501)
    k = np.ceil(K.HOM_FRACTION * d - 1e-9)
    p = np.minimum(1.0, 2 * sps.binom.sf(k - 1, d, 0.5))
    bad = np.flatnonzero(p >= K.HET_ALPHA)
    return int(d[bad[-1] + 1]) if bad.size else 1


def base_counts(bf, chrom: str, start: int, end: int) -> np.ndarray:
    """(4, end - start) counts of A, C, G, T per reference base of [start, end) in primary alignments with
    MAPQ >= MIN_MAPQ (as pysam count_coverage with no base-quality cutoff, but vectorized over reads)."""
    br, bq, bl, seqs, qoff = [], [], [], [], 0
    for r in bf.fetch(chrom, start, end):
        if r.flag & 0xF04 or r.mapping_quality < constants.MIN_MAPQ:
            continue
        seq = r.query_sequence
        if seq is None:
            continue
        rp, qp = r.reference_start, qoff
        for op, ln in r.cigartuples:
            if op == 0 or op == 7 or op == 8:          # aligned bases
                br.append(rp)
                bq.append(qp)
                bl.append(ln)
                rp += ln
                qp += ln
            elif op == 2 or op == 3:                   # deletion, skipped region
                rp += ln
            elif op == 1 or op == 4:                   # insertion, soft clip
                qp += ln
        seqs.append(seq)
        qoff += len(seq)
    out = np.zeros((4, end - start), dtype=np.int64)
    if not bl:
        return out
    n = np.array(bl, dtype=np.int64)
    within = np.arange(int(n.sum()), dtype=np.int64) - np.repeat(np.cumsum(n) - n, n)
    rpos = np.repeat(np.array(br, dtype=np.int64), n) + within
    keep = (rpos >= start) & (rpos < end)
    qpos = (np.repeat(np.array(bq, dtype=np.int64), n) + within)[keep]
    code = _CODE[np.frombuffer("".join(seqs).encode(), dtype=np.uint8)[qpos]]
    ok = code < 4
    idx = code[ok].astype(np.int64) * (end - start) + (rpos[keep][ok] - start)
    return np.bincount(idx, minlength=4 * (end - start)).reshape(4, end - start)


def _pileup(bf, chrom: str, start: int, end: int):
    """(depth, major base code, reads with the major base) per base of [start, end)."""
    cov = base_counts(bf, chrom, start, end)
    major = cov.argmax(axis=0)
    return cov.sum(axis=0), _BASES[major], cov.max(axis=0)


def _pileup_job(job: tuple) -> tuple:
    """Bases of one stretch where both parents are homozygous and differ (HOM_FRACTION of min_d reads or more), as
    (chrom, (pos, a1, a2, depth1, depth2, other1, other2) or None, a depth histogram per parent). other: reads with
    another base than the parent's. A parent given as None is the reference: callable at any depth (depth 0)."""
    ref_fa, bams, min_d, c, start, end = job
    files = [pysam.AlignmentFile(b, reference_filename=ref_fa) if b else None for b in bams]
    hists = [np.zeros(_DEPTH_CAP + 1, dtype=np.int64) for _ in bams]
    rows = []
    with pysam.FastaFile(ref_fa) as fa:
        for s in range(start, end, _PILEUP_CHUNK):
            e = min(end, s + _PILEUP_CHUNK)
            calls, hom = [], np.ones(e - s, dtype=bool)
            for k, f in enumerate(files):
                if f is None:
                    ref = np.frombuffer(fa.fetch(c, s, e).upper().encode(), np.uint8)
                    calls.append((np.zeros(e - s, np.int64), ref, np.zeros(e - s, np.int64)))
                else:
                    depth, base, top = _pileup(f, c, s, e)
                    hists[k] += np.bincount(np.minimum(depth[depth > 0], _DEPTH_CAP), minlength=_DEPTH_CAP + 1)
                    calls.append((depth, base, depth - top))
                    hom &= (depth >= min_d) & (top >= K.HOM_FRACTION * depth - 1e-9)
                hom &= _IS_BASE[calls[k][1]]
            (d1, b1, o1), (d2, b2, o2) = calls
            i = np.flatnonzero(hom & (b1 != b2))
            if i.size:
                rows.append((i + s, b1[i], b2[i], d1[i], d2[i], o1[i], o2[i]))
    for f in files:
        if f is not None:
            f.close()
    return c, tuple(np.concatenate(x) for x in zip(*rows)) if rows else None, hists


def _sites_reads(run, ref_fa, p1, p2, chroms, threads) -> pd.DataFrame:
    """Markers from the pileups of parents given as reads. Columns depth1, depth2 (reads of each parent there) and
    other1, other2 (of them, reads with another base) come with the sites, for the check against the pool."""
    bams = [reads_bam(run, ref_fa, p, threads) if p is not None else None for p in (p1, p2)]
    min_d = min_parent_depth()
    with pysam.FastaFile(ref_fa) as fa:
        length = dict(zip(fa.references, fa.lengths))
    have = set(chroms)
    for b in bams:
        if b:
            with pysam.AlignmentFile(b, reference_filename=ref_fa) as f:
                refs.check_names(set(length), set(f.references), b)
                have &= set(f.references)
    jobs = [(ref_fa, bams, min_d, c, s, min(length[c], s + _PILEUP_JOB)) for c in chroms if c in have
            for s in range(0, length[c], _PILEUP_JOB)]
    hists = [np.zeros(_DEPTH_CAP + 1, dtype=np.int64) for _ in bams]
    cand = {}
    with cf.ProcessPoolExecutor(max_workers=max(1, min(threads, len(jobs)))) as ex:
        for c, rows, h in ex.map(_pileup_job, jobs) if threads > 1 else map(_pileup_job, jobs):
            for k in range(2):
                hists[k] += h[k]
            if rows is not None:
                cand.setdefault(c, []).append(rows)
    caps = []
    for h, p in zip(hists, (p1, p2)):
        if p is None:
            caps.append(0)
            continue
        if h.sum() == 0:
            raise SystemExit(f"xocall pool: no reads of {p.name} on the analyzed chromosomes")
        med = int(np.searchsorted(np.cumsum(h), h.sum() / 2))
        caps.append(K.MAX_DEPTH_FOLD * med)
        run.log.debug(f"{p.name}: median depth {med}, homozygous calls need depth {min_d} to {caps[-1]:.0f}")
        if med < min_d:
            run.log.warning(f"{p.name}: median depth {med} is below the {min_d} reads a homozygous call needs; "
                            "few markers will be found")
    parts, extra = {}, []
    for c, rows in cand.items():                             # rows in sequence order, as the jobs were made
        pos, a1, a2, d1, d2, o1, o2 = (np.concatenate(x) for x in zip(*rows))
        keep = (d1 <= caps[0]) & (d2 <= caps[1])
        parts[c] = (pos[keep], a1[keep], a2[keep], np.zeros(int(keep.sum()), np.int64))
        extra.append((c, np.stack([d1, d2, o1, o2])[:, keep]))
    df = _frame(parts, chroms)
    more = dict(extra)
    v = np.concatenate([more[c] for c in dict.fromkeys(df["chrom"])], axis=1) if len(df) else np.zeros((4, 0), np.int64)
    return df.assign(depth1=v[0], depth2=v[1], other1=v[2], other2=v[3])


# ---------------------------------------------------------------- VCF sources

def _vcf_genotypes(path: str, column: str | None, chroms: set, seen: dict | None = None):
    """Yield (chrom, pos 0-based, alleles, genotype tuple, phased, phase set) for SNV records that pass
    (FILTER PASS or '.'). seen, if given, gathers: 'filtered' (records failing a filter), 'other'
    (positions of records not yielded: filtered, indels, no genotype), 'all_sites' (True when the file
    also lists non-variant sites: a record without ALT, or with the symbolic ALT <NON_REF> or <*>. A homozygous
    reference genotype does not tell: in a file of several samples the variant may be another sample's), 'blocks'
    (per chromosome the stretches a gVCF gives as homozygous reference in one record, 0-based half-open)."""
    st = seen if seen is not None else {}
    st.setdefault("filtered", 0)
    st.setdefault("other", set())
    st.setdefault("all_sites", False)
    st.setdefault("blocks", {})
    with pysam.VariantFile(path) as vf:
        cols = list(vf.header.samples)
        if not cols:
            raise SystemExit(f"xocall: {path} has no sample columns")
        col = column or cols[0]
        has_ps = "PS" in vf.header.formats
        for rec in vf:
            if rec.chrom not in chroms:
                continue
            if rec.alts is None or any(a in ("<NON_REF>", "<*>") for a in rec.alts):
                st["all_sites"] = True
            smp = rec.samples[col]
            gt = smp.get("GT")
            keys = list(rec.filter.keys())
            if keys and keys != ["PASS"]:
                st["filtered"] += 1
                st["other"].add((rec.chrom, rec.start))
                continue
            alleles = rec.alleles
            if gt is not None and len(gt) == 1:
                gt = (gt[0], gt[0])                         # a haploid call k (an inbred line called with ploidy 1)
            if gt is None or len(gt) != 2 or None in gt \
                    or any(len(a) != 1 or a.upper() not in "ACGT" for a in (alleles[0], *(alleles[g] for g in gt))):
                st["other"].add((rec.chrom, rec.start))     # indels, symbolic or N alleles, no genotype
                continue
            if gt[0] == gt[1] == 0 and rec.stop - rec.start > 1:
                st["blocks"].setdefault(rec.chrom, []).append((rec.start, rec.stop))
            ps = smp.get("PS") if has_ps else None
            yield rec.chrom, rec.start, alleles, gt, smp.phased, ps


def _sites_phased_vcf(run, path, chroms) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise SystemExit(f"xocall: phased VCF not found: {path}")
    refs.check_vcf_names(set(chroms), path)
    with pysam.VariantFile(path) as vf:
        cols = list(vf.header.samples)
    if len(cols) > 1:
        run.log.warning(f"{path} has {len(cols)} samples; using the first, {cols[0]}")
    acc = {}
    skipped = 0
    seen: dict = {}
    for c, p, al, gt, phased, ps in _vcf_genotypes(path, None, set(chroms), seen):
        if gt[0] == gt[1]:
            continue
        if not phased:
            skipped += 1
            continue
        a = acc.setdefault(c, ([], [], [], []))
        a[0].append(p)
        a[1].append(ord(al[gt[0]].upper()))
        a[2].append(ord(al[gt[1]].upper()))
        a[3].append(0 if ps is None else int(ps))
    if skipped:
        run.log.info(f"{path}: {skipped:,} unphased heterozygous SNVs not used")
    if seen["filtered"]:
        run.log.info(f"{path}: {seen['filtered']:,} records failing a FILTER not used")
    return _frame(acc, chroms)


def _sites_parent_vcf(run, ref_fa, p1, p2, chroms, info: dict | None = None) -> pd.DataFrame:
    """Sites where the parents are homozygous for different bases; a parent not given is the reference.
    A site must be genotyped in both parents when both come from one VCF (two columns). With two files, a site that one
    of them does not list has no known genotype in that parent when the file lists non-variant sites too (all-sites VCF
    or gVCF); a file of variants only lists nothing where its samples carry the reference base, so there the parent is
    taken as homozygous reference (assumed, not seen; sets info['callable'] = 'assumed'). Sites a file lists in any
    other way (filtered, heterozygous, no genotype, indel) are not used."""
    info = info if info is not None else {}
    calls, seen = [], []
    for p in (p1, p2):
        if p is None:
            calls.append(None)
            seen.append(dict(all_sites=True, other=set(), blocks={}))
            continue
        refs.check_vcf_names(set(chroms), p.files[0])
        d, st = {}, {}
        for c, pos, al, gt, _, _ in _vcf_genotypes(p.files[0], p.column, set(chroms), st):
            if gt[0] == gt[1]:
                d[(c, pos)] = ord(al[gt[0]].upper())
            else:
                st["other"].add((c, pos))
        if st["filtered"]:
            run.log.info(f"{p.files[0]} ({p.name}): {st['filtered']:,} records failing a FILTER not used")
        calls.append(d)
        seen.append(st)
    both = p1 is not None and p2 is not None
    joint = both and p1.files[0] == p2.files[0]
    assumed = [both and not joint and not st["all_sites"] for st in seen]      # may a site it does not list be taken
    for p, d, st, fill in zip((p1, p2), calls, seen, assumed):                 # as the reference base there?
        if p is None:
            continue
        what = ("variant and invariant sites" if st["all_sites"] else "variant sites only") + (
            "; where it lists nothing, this parent is taken as homozygous for the reference base" if fill else "")
        run.log.info(f"{p.role} {p.name}: {p.files[0]}" + (f", column {p.column}" if p.column else "")
                     + f", read as a list of {what}; {len(d):,} homozygous SNV genotypes")
    if any(assumed):
        info["callable"] = "assumed"
        run.log.warning("parents from two VCFs, " + ("both" if all(assumed) else "one") + " of variants only: a site "
                        "missing from such a file is taken as homozygous for the reference base in that parent (not "
                        "seen in its data)")
    # sites where a parent differs from the reference, and those of them where the other parent's base is not known
    alts, lost = [0, 0], [0, 0]
    parts = {}
    with pysam.FastaFile(ref_fa) as fa:
        for c in chroms:
            keys = [None if d is None else set(k[1] for k in d if k[0] == c) for d in calls]
            # where each parent's base is known: the sites it lists, and where allowed those that only the other lists
            known = list(keys)
            for i in range(2) if both else ():
                other = set(x[1] for x in seen[i]["other"] if x[0] == c)
                more = np.array(sorted(keys[1 - i] - keys[i] - other), np.int64)
                if not assumed[i]:                   # only those inside its homozygous reference stretches
                    iv = intervals.merge_iv(*zip(*seen[i]["blocks"].get(c, [(0, 0)])))
                    more = more[intervals.overlaps_any(more, more + 1, *iv)]
                known[i] = keys[i] | set(more.tolist())
            pos = np.array(sorted(set.intersection(*(k for k in known if k is not None))), dtype=np.int64)
            ref = _ref_codes(fa, c)
            if both:
                for i in range(2):
                    alt = [x for x in keys[i] if calls[i][(c, x)] != ref[x]]
                    alts[i] += len(alt)
                    lost[i] += sum(x not in known[1 - i] for x in alt)
            if pos.size == 0:
                continue
            b = [ref[pos] if d is None else np.array([d.get((c, int(x)), ref[x]) for x in pos], dtype=np.uint8)
                 for d in calls]
            ok = (b[0] != b[1]) & _IS_BASE[b[0]] & _IS_BASE[b[1]]
            parts[c] = (pos[ok], b[0][ok], b[1][ok], np.zeros(int(ok.sum()), np.int64))
    for i, p in enumerate((p1, p2) if both else ()):
        if lost[i] > alts[i] / 2:
            q = (p2, p1)[i]
            run.log.warning(
                f"{lost[i]:,} of the {alts[i]:,} sites where {p.role} {p.name} differs from the reference are lost, because "
                f"{q.role} {q.name} has no homozygous genotype there in {q.files[0]}"
                + (", a file that lists invariant sites too, so that a missing site counts as not known. If it lists "
                   "only some of them, give a file of variants only, or call both parents together in one VCF"
                   if seen[1 - i]["all_sites"] else "")
                + f". {sum(len(x[0]) for x in parts.values()):,} markers are left")
    return _frame(parts, chroms)


# ---------------------------------------------------------------- alleles of each read

def scan(bam: str, chrom: str, sites: pd.DataFrame, ref_fa: str | None = None, stats: dict | None = None,
         start: int | None = None, end: int | None = None):
    """Like read_alleles, but gives a Read for every alignment, third alleles included. With start and end (0-based,
    half-open), only reads whose alignment starts in [start, end) are read, so that neighboring stretches never share
    a read."""
    sub = sites[sites["chrom"] == chrom]
    pos = sub["pos"].to_numpy(dtype=np.int64)
    a1 = np.frombuffer("".join(sub["a1"].str.upper()).encode(), dtype=np.uint8)
    a2 = np.frombuffer("".join(sub["a2"].str.upper()).encode(), dtype=np.uint8)
    with pysam.AlignmentFile(bam, reference_filename=ref_fa) as bf:
        yield from scan_arrays(bf, chrom, pos, a1, a2, stats, start, end)


_ERROR_OF = 10.0 ** (-np.arange(256) / 10)              # error probability of a base quality


class Read(NamedTuple):
    """One primary alignment at the marker sites (scan_arrays); positions 0-based, half-open."""
    name: str
    idx: np.ndarray             # its markers: their numbers in the arrays given
    allele: np.ndarray          # and alleles: 0 = a1, 1 = a2, THIRD = neither
    supp: bool                  # has a supplementary alignment
    start: int
    end: int
    length: int                 # bp of the whole read
    mol_start: int              # where the molecule's ends would lie on the reference, clipped bases included
    mol_end: int
    reverse: bool
    error: float                # sequencing errors per base expected from the base qualities (NaN without them)


def scan_arrays(bf, chrom: str, pos: np.ndarray, a1: np.ndarray, a2: np.ndarray, stats: dict | None = None,
                start: int | None = None, end: int | None = None):
    """scan() on an open alignment file, with the chromosome's markers as arrays: positions (0-based, sorted)
    and upper-case ASCII codes of a1 and a2. Markers where the read shows a base of neither parent are given too,
    with allele code THIRD."""
    if pos.size > 1 and np.any(np.diff(pos) < 0):
        raise ValueError(f"marker sites of {chrom} are not sorted by position")
    st = stats if stats is not None else {}
    for k in ("reads", "low_mapq", "no_seq", "alleles", "neither", "no_base"):
        st.setdefault(k, 0)
    empty_i, empty_a = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int8)
    if bf.get_tid(chrom) < 0:
        return
    it = bf.fetch(chrom) if start is None else bf.fetch(chrom, start, end)
    for r in it:
        if start is not None and not start <= r.reference_start < end:
            continue
        if r.flag & 0xF04:          # unmapped, secondary, failed QC, duplicate, supplementary
            continue
        if r.mapping_quality < constants.MIN_MAPQ:
            st["low_mapq"] += 1
            continue
        seq = r.query_sequence
        if seq is None:
            st["no_seq"] += 1
            continue
        st["reads"] += 1
        rs, re_ = r.reference_start, r.reference_end
        i0, i1 = np.searchsorted(pos, (rs, re_))
        idx, al = empty_i, empty_a
        if i1 > i0:
            m = pos[i0:i1]
            cig = np.array(r.cigartuples, dtype=np.int64)
            op, ln = cig[:, 0], cig[:, 1]
            rstep = np.where(np.isin(op, (0, 2, 3, 7, 8)), ln, 0)
            qstep = np.where(np.isin(op, (0, 1, 4, 7, 8)), ln, 0)
            rpos = rs + np.r_[0, np.cumsum(rstep)[:-1]]
            qpos = np.r_[0, np.cumsum(qstep)[:-1]]
            blk = np.isin(op, (0, 7, 8))
            bs, bl, bq = rpos[blk], ln[blk], qpos[blk]
            j = np.clip(np.searchsorted(bs, m, side="right") - 1, 0, None)
            inside = (m >= bs[j]) & (m < bs[j] + bl[j])
            q = bq[j] + (m - bs[j])
            base = np.frombuffer(seq.encode(), dtype=np.uint8)[np.where(inside, q, 0)] & 0xDF
            is1 = inside & (base == a1[i0:i1])
            is2 = inside & (base == a2[i0:i1])
            ok = is1 | is2
            st["no_base"] += int((~inside).sum())
            st["neither"] += int((inside & ~ok).sum())
            st["alleles"] += int(ok.sum())
            third = inside & ~ok & _IS_BASE[base]
            got = ok | third
            idx = np.flatnonzero(got) + i0
            al = np.where(third, THIRD, is2)[got].astype(np.int8)
        ct = r.cigartuples
        clip = [n if op in (4, 5) else 0 for op, n in (ct[0], ct[-1])]
        q = r.query_qualities
        err = float(_ERROR_OF[np.frombuffer(q, dtype=np.uint8)].mean()) if q is not None and len(q) else math.nan
        yield Read(r.query_name, idx, al, r.has_tag("SA"), rs, re_, r.infer_read_length() or len(seq), rs - clip[0],
                   re_ + clip[1], r.is_reverse, err)


def read_alleles(bam: str, chrom: str, sites: pd.DataFrame, *, ref_fa: str | None = None,
                 stats: dict | None = None):
    """Alleles of every primary alignment (MAPQ >= constants.MIN_MAPQ) of `chrom` at the marker sites:
    yields (read name, marker index, allele, has_supplementary). The marker index counts this
    chromosome's rows of `sites` in their order (sorted by position, as marker_sites returns them);
    allele 0 = a1, 1 = a2. Bases matching neither allele, and sites deleted in the read, are skipped
    and counted in `stats` ('neither', 'no_base'), as are reads below the MAPQ cutoff ('low_mapq').
    has_supplementary: the read has an SA tag (a chimera or a rearrangement)."""
    for name, idx, al, supp, *_ in scan(bam, chrom, sites, ref_fa, stats):
        k = al != THIRD
        yield name, idx[k], al[k], supp


def write_markers_bed(sites: pd.DataFrame, path: str, extra: tuple = ()) -> None:
    """markers.bed.gz (bgzip, tabix index): chrom, start, end (0-based half-open), a1, a2, phase_set, then
    the columns named in extra."""
    plain = path[:-3] if path.endswith(".gz") else path
    with open(plain + ".tmp", "w") as fh:
        fh.write("\t".join(["#chrom", "start", "end", "a1", "a2", "phase_set", *extra]) + "\n")
        df = pd.DataFrame({"chrom": sites["chrom"], "start": sites["pos"], "end": sites["pos"] + 1,
                           "a1": sites["a1"], "a2": sites["a2"], "ps": sites["ps"]})
        for c in extra:
            df[c] = sites[c].to_numpy()
        df.to_csv(fh, sep="\t", index=False, header=False, lineterminator="\n")
    os.replace(plain + ".tmp", plain)
    if len(sites):
        pysam.tabix_index(plain, preset="bed", force=True)
    else:
        with open(plain, "rb") as src, pysam.BGZFile(plain + ".gz", "wb") as dst:
            dst.write(src.read())
        os.remove(plain)


def median_spacing(sites: pd.DataFrame) -> float:
    """Median distance between neighboring marker sites on the same chromosome (nan with < 2 sites)."""
    d = [np.diff(g.to_numpy()) for _, g in sites.groupby("chrom", sort=False)["pos"]]
    d = np.concatenate(d) if d else np.zeros(0)
    return float(np.median(d)) if d.size else math.nan
