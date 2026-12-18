"""Tracks of lines from a VCF/BCF (a public call set, an all-sites VCF or a gVCF), one track per sample.

Markers: homozygous non-reference genotypes (every allele of GT the same ALT allele: 1/1, 2|2, haploid 1)
whose ALT allele is a single base at a single-base reference with FILTER PASS or '.'; the marker carries the
sample's own allele, so a multi-allelic SNV is used too. A heterozygous site (0/k) is not callable: one copy
differs there and the other does not, so the line can be counted neither as the reference nor as the ALT
(it is kept in het_pos only to be counted). Where a sample is non-reference at a record that cannot be a
marker (indel, spanning deletion '*', symbolic allele, failed filter, or two different ALT alleles such as
1/2), the record's bases are not callable for that sample, in both modes below: a difference may lie there
and would be missed.

Heterozygous columns. A column heterozygous at VCF_HET_SHARE of its variant genotypes or more (counted in
the survey below) is a heterozygous individual. If most of its heterozygous genotypes are phased (GT 0|1),
it gives two haplotype tracks: haplotype 1 carries the first allele of each GT, haplotype 2 the second, each
allele a marker or (not a single base) a hole of that haplotype only; its unphased heterozygous sites are
holes of both. Phase sets (FORMAT/PS; phased genotypes without PS are one set, as the VCF specification
says) end a comparison: where the set changes from one phased heterozygous site to the next, the haplotype
tracks are cut at the second site, and the pieces become separate chains (units), so no switch is called
across the place where the phase is not known. A chromosome whose phased sites are all of one set is not
cut. Without phase, the column stays one line with its heterozygous sites left out (vcf_to_tracks info
says how many; the pipeline says so).

Callable bases depend on what the file lists, decided from its records (there is no option):
  - measured: invariant records (ALT '.', <NON_REF> or <*>) and gVCF reference blocks (END=) cover at
    least SITES_LISTED_MIN_SHARE of the sampled bases of the chromosomes present in the file (an
    all-sites VCF or a gVCF). Callable bases of a sample are the bases of records where its genotype is
    called and its depth lies in
    [max(MIN_DEPTH, DEPTH_LOW_FACTOR x median), DEPTH_HIGH_FACTOR x median] of that sample's own FORMAT/DP
    (a block passes when its MIN_DP, if given, reaches the low bound and its DP stays within the high
    bound); a sample without FORMAT/DP gets no depth rule.
  - assumed: the file lists variant sites only. Every base outside `mask_bed` is callable on each
    chromosome with at least one record, for any number of samples; a chromosome absent from the file has
    none. A long site-free stretch in such a file is what an identical block looks like, so it stays
    callable, and unmappable or deleted regions look identical too unless a mask is given (one warning).
    A sample's no-call record (./., or no GT) is not callable, and a run of two or more consecutive
    records with no call removes the whole stretch from the first to the last of them: that stretch was
    not observed in the sample.
Each track stores callable = "assumed" or "measured", and depth_window = [median, low, high] when measured
(nan without FORMAT/DP). The depth median and the listed share come from DEPTH_SAMPLE_WINDOWS windows read
through the index, or from a first full read of a plain file (which must be sorted).
Coordinates: VCF POS is 1-based and END 1-based closed; every output position is 0-based half-open (POS 501
-> 500; POS 1 END 1000 -> [0, 1000)); the BED mask is 0-based half-open. Layout as the other tracks, one
unit per chromosome (bchain = index of the chromosome in chrom_sizes; the pieces of a cut haplotype track
0, 1, ...), plus het_ref/het_alt and track_kind = "vcf".
"""
import gzip
import logging
import math
import os
import re

import numpy as np
import pysam

from ..intervals import merge_iv, subtract
from ..refs import check_names
from . import _constants as K
from .read_tracks import _sample_windows

log = logging.getLogger("xocall")

_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
_REF_ALTS = {"<NON_REF>", "<*>"}


def _read_mask(path: str, chroms) -> dict:
    """{chrom: (starts, ends)} merged, from a BED file (plain or gzipped); other chromosomes ignored."""
    iv = {}
    bad = 0
    with open(path, "rb") as fh:
        gz = fh.read(2) == b"\x1f\x8b"
    with (gzip.open(path, "rt") if gz else open(path)) as fh:
        for line in fh:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            f = line.split("\t")
            try:
                c, s, e = f[0], int(f[1]), int(f[2])
            except (IndexError, ValueError):
                bad += 1
                continue
            if c in chroms and e > s:
                iv.setdefault(c, ([], []))
                iv[c][0].append(s)
                iv[c][1].append(e)
    if bad:
        log.warning(f"{path}: {bad} malformed BED line(s) skipped")
    return {c: merge_iv(np.array(s, dtype=np.int64), np.array(e, dtype=np.int64)) for c, (s, e) in iv.items()}


def _open_vcf(path, samples):
    try:
        vf = pysam.VariantFile(path)
    except (OSError, ValueError) as e:
        raise SystemExit(f"xocall: cannot read {path}: {e}")
    have = list(vf.header.samples)
    missing = [s for s in samples if s not in have]
    if missing:
        raise SystemExit(f"xocall: sample(s) {', '.join(missing[:3])} not in {path}; its samples are e.g. "
                         f"{', '.join(have[:3]) or '(none)'}")
    if "GT" not in vf.header.formats:
        raise SystemExit(f"xocall: {path} has no GT (genotype) field.")
    vf.subset_samples(list(dict.fromkeys(samples)))
    return vf


def _records(vf, chroms, path):
    """Records of the analyzed chromosomes: per chromosome through the index, else one sorted stream."""
    if vf.index is not None:
        for c in chroms:
            try:
                yield from vf.fetch(c)
            except ValueError:
                continue
        return
    seen, cur = set(), None
    for rec in vf:
        if rec.chrom != cur:
            if rec.chrom in seen:
                raise SystemExit(f"xocall: {path} is not sorted ({rec.chrom} appears twice); sort it with "
                                 "bcftools sort, or bgzip and index it.")
            seen.add(rec.chrom)
            cur = rec.chrom
        if rec.chrom in chroms:
            yield rec


def _invariant(rec) -> bool:
    """An invariant site or a gVCF reference block: no ALT allele, or only <NON_REF> / <*>."""
    return rec.alts is None or all(a in _REF_ALTS for a in rec.alts)


def _alleles(rec):
    """(ref code, codes of each allele index) of a record: code 0-3 for a single-base A/C/G/T allele that
    can be a marker (FILTER PASS or '.', single-base reference), None for any other allele (indel, '*',
    symbolic, failed filter). Index 0 is the reference."""
    ref = rec.ref.upper()
    ok = ref in _CODE and set(rec.filter.keys()) <= {"PASS"}
    codes = [_CODE[ref] if ok else None]
    for a in rec.alts or ():
        a = a.upper()
        codes.append(_CODE[a] if ok and a in _CODE else None)
    return codes[0], codes


def _kind(gt, codes):
    """How a called genotype enters the track: ('ref',), ('hom', alt code), ('het', alt code) or ('bad',)
    for a non-reference genotype that cannot be a marker (its bases are not callable)."""
    if all(x == 0 for x in gt):
        return ("ref",)
    alts = {x for x in gt if x != 0}
    if len(alts) == 1:
        k = alts.pop()
        code = codes[k] if k < len(codes) else None
        if code is not None:
            return ("hom", code) if 0 not in gt else ("het", code)
    return ("bad",)


def _called(rec, s, has_gt):
    gt = rec.samples[s]["GT"] if has_gt else None
    return gt if gt and all(x is not None for x in gt) else None


def _survey(vf, chroms, sizes, samples, path):
    """Share of sampled bases listed by invariant records or reference blocks; per sample the depth of each
    sampled base with a called genotype ({depth: bases}); and per sample the counts of its non-reference,
    heterozygous, and phased heterozygous genotypes. Over the analyzed chromosomes that hold at least one
    record. Indexed files: sampled windows; plain files: everything."""
    present = set()
    if vf.index is not None:
        for c in chroms:
            try:
                if next(vf.fetch(c), None) is not None:
                    present.add(c)
            except ValueError:
                continue
        windows = _sample_windows([c for c in chroms if c in present], sizes)

        def items():
            for c, s, e in windows:
                for rec in vf.fetch(c, s, e):
                    yield (c, s), s, e, rec
    else:
        def items():
            for rec in _records(vf, set(chroms), path):
                present.add(rec.chrom)
                yield (rec.chrom, 0), 0, sizes[rec.chrom], rec
    listed = 0
    depth = {s: {} for s in samples}
    gts = {s: [0, 0, 0] for s in samples}           # variant, heterozygous, heterozygous and phased genotypes
    key, cov = None, 0
    for k, ws, we, rec in items():
        if k != key:
            key, cov = k, ws
        a, b = max(rec.start, ws), min(rec.stop, we)
        if b <= a:
            continue
        if _invariant(rec):
            listed += max(0, b - max(a, cov))
            cov = max(cov, b)
        has_gt = "GT" in rec.format
        if has_gt and rec.start >= ws:                # each record counted once, in the window it starts in
            for s in samples:
                gt = _called(rec, s, True)
                if gt and any(x != 0 for x in gt):
                    g = gts[s]
                    g[0] += 1
                    if len(set(gt)) > 1:
                        g[1] += 1
                        g[2] += bool(rec.samples[s].phased)
        if "DP" not in rec.format:
            continue
        for s in samples:
            dp = rec.samples[s]["DP"]
            if dp is not None and _called(rec, s, has_gt):
                depth[s][dp] = depth[s].get(dp, 0) + (b - a)
    total = sum(e - s for _, s, e in windows) if vf.index is not None else sum(sizes[c] for c in present)
    return (listed / total if total else 0.0), depth, gts


def _depth_window(hist):
    """(median, low, high) of a {depth: bases} histogram; nans when empty."""
    if not hist:
        return float("nan"), float("nan"), float("nan")
    d = np.array(sorted(hist), dtype=np.float64)
    c = np.cumsum([hist[k] for k in sorted(hist)])
    med = float(d[np.searchsorted(c, c[-1] / 2)])
    return med, max(float(K.MIN_DEPTH), K.DEPTH_LOW_FACTOR * med), K.DEPTH_HIGH_FACTOR * med


class _Sample:
    """Per-chromosome accumulator of one sample: callable runs (measured files), bases that are not
    callable (holes), the current run of no-call records, and markers."""

    def __init__(self):
        self.rs, self.re = [], []
        self.hs, self.he = [], []
        self.run = None                     # [start of the first no-call record, end of the last one]
        self.snv, self.het = [], []

    def hole(self, s, e):
        self.hs.append(s)
        self.he.append(e)

    def no_call(self, s, e):
        if self.run is None:
            self.run = [s, e]
        else:
            self.run[1] = max(self.run[1], e)

    def close_run(self):
        """A no-call run ends: its stretch, from the first to the last no-call record, is not callable."""
        if self.run is not None:
            self.hole(*self.run)
            self.run = None

    def cover(self, s, e):
        if self.re and s <= self.re[-1]:
            self.re[-1] = max(self.re[-1], e)
        else:
            self.rs.append(s)
            self.re.append(e)


def _cuts(phase):
    """Where the phase of a column ends on one chromosome: its phased heterozygous sites as (position, phase
    set), PS None where the file gives none. One set (or none named): no cut. Otherwise a cut at each phased
    site whose set differs from that of the phased site before it, so that each piece holds one set."""
    if not phase:
        return np.zeros(0, dtype=np.int64)
    ph = sorted(phase)
    if len({ps for _, ps in ph}) <= 1:
        return np.zeros(0, dtype=np.int64)
    return np.array([p for (p, ps), (_, before) in zip(ph[1:], ph[:-1]) if ps != before], dtype=np.int64)


def _split(s, e, cut):
    """Callable intervals cut at the positions `cut`, and the piece (0, 1, ...) each one lies in."""
    if not cut.size or not s.size:
        return s, e, np.zeros(s.size, dtype=np.int64)
    b = np.unique(np.concatenate([s, e, cut]))
    st, en = b[:-1], b[1:]
    i = np.searchsorted(s, st, side="right") - 1
    keep = (i >= 0) & (st < e[np.maximum(i, 0)])
    st, en = st[keep], en[keep]
    return st, en, np.searchsorted(cut, st, side="right").astype(np.int64)


def _finish(acc, chrom, size, ci, mask, measured, out, stats, cuts=None):
    """Callable intervals and markers of one chromosome for every sample (or haplotype), into out[name].
    acc None: the chromosome has no record. cuts: {name: positions where its phase ends}; the pieces between
    them get chains 0, 1, ... (else the chain is ci)."""
    for name in out:
        a = acc[name] if acc is not None else _Sample()
        if measured:
            s, e = np.array(a.rs, dtype=np.int64), np.minimum(np.array(a.re, dtype=np.int64), size)
        elif acc is not None:
            s, e = np.array([0], dtype=np.int64), np.array([size], dtype=np.int64)
        else:
            s = e = np.zeros(0, dtype=np.int64)
        a.close_run()
        hs, he = np.array(a.hs, dtype=np.int64), np.array(a.he, dtype=np.int64)
        if chrom in mask:
            hs, he = np.r_[hs, mask[chrom][0]], np.r_[he, mask[chrom][1]]
        if s.size and hs.size:
            s, e, _ = subtract(s, e, *merge_iv(hs, np.minimum(he, size)))
            o = np.argsort(s)
            s, e = s[o], e[o]
        cut = cuts.get(name) if cuts else None
        if cut is not None and cut.size:
            s, e, chain = _split(s, e, cut)
        else:
            chain = np.full(s.size, ci, dtype=np.int64)
        d = out[name]
        for kind, rows in (("snv", a.snv), ("het", a.het)):
            r = np.array(rows, dtype=np.int64).reshape(-1, 3)
            r = r[np.unique(r[:, 0], return_index=True)[1]]
            if kind == "snv":                       # heterozygous sites are holes: kept to be counted
                i = np.searchsorted(s, r[:, 0], side="right") - 1
                r = r[(i >= 0) & (r[:, 0] < e[np.maximum(i, 0)])] if s.size else r[:0]
            d[f"{chrom}|{kind}_pos"] = r[:, 0]
            d[f"{chrom}|{kind}_ref"] = r[:, 1].astype(np.int8)
            d[f"{chrom}|{kind}_alt"] = r[:, 2].astype(np.int8)
        sp = d[f"{chrom}|snv_pos"]
        d[f"{chrom}|snv_chain"] = chain[np.searchsorted(s, sp, side="right") - 1] if sp.size else \
            np.zeros(0, dtype=np.int64)
        d[f"{chrom}|bs"], d[f"{chrom}|be"] = s, e
        d[f"{chrom}|bchain"] = chain
        d[f"{chrom}|bq"] = np.zeros(s.size, dtype=np.int64)
        d[f"{chrom}|bstrand"] = np.ones(s.size, dtype=np.int8)
        for k in ("ind_pos", "ind_len", "ind_chain"):
            d[f"{chrom}|{k}"] = np.zeros(0, dtype=np.int64)
        st = stats[name]
        st[0] += int((e - s).sum())
        st[1] += d[f"{chrom}|snv_pos"].size
        st[2] += d[f"{chrom}|het_pos"].size


def _mode(counts):
    """How a column enters: "line" (heterozygous at less than VCF_HET_SHARE of its variant genotypes),
    "haplotypes" (heterozygous, most heterozygous genotypes phased) or "unphased" (heterozygous, not phased).
    counts: its variant, heterozygous and phased heterozygous genotypes."""
    var, het, ph = counts
    if not var or het < K.VCF_HET_SHARE * var:
        return "line"
    return "haplotypes" if 2 * ph > het else "unphased"


def vcf_to_tracks(vcf: str, samples: list[str], chrom_sizes: dict, mask_bed: str | None, outdir: str,
                  info: dict | None = None) -> dict:
    """Write the tracks of each sample to outdir (see module docstring). chrom_sizes: {chrom: length} of the
    analyzed chromosomes. Returns {sample: track path}, or {sample: [path of haplotype 1, path of haplotype
    2]} for a heterozygous column with phased genotypes; each track's `callable` says whether its callable
    bases were "assumed" (variant sites only) or "measured". info, if a dict, receives per sample: mode
    ("line", "haplotypes" or "unphased"; see _mode), variant and het (its non-reference and heterozygous
    genotypes at analyzed records), left_out (heterozygous genotypes whose sites are left out: all of them in
    a line, the unphased ones in haplotypes), cuts (places where a phase set ends, all chromosomes)."""
    samples = list(dict.fromkeys(samples))
    vf = _open_vcf(vcf, samples)
    chroms = list(chrom_sizes)
    contigs = set(vf.header.contigs)
    if contigs and not contigs & set(chroms):
        check_names(set(chroms), contigs, vcf)
    mask = _read_mask(mask_bed, set(chroms)) if mask_bed else {}
    base = os.path.basename(vcf)

    share, hist, gts = _survey(vf, chroms, chrom_sizes, samples, vcf)
    mode = {s: _mode(gts[s]) for s in samples}
    keys = [(s, h) for s in samples for h in ((1, 2) if mode[s] == "haplotypes" else (0,))]
    measured = share >= K.SITES_LISTED_MIN_SHARE
    win = {s: _depth_window(hist[s]) for s in samples}
    if measured:
        log.info(f"{base}: invariant sites or reference blocks cover {share:.0%} of the sampled bases; callable "
                 "bases are the genotyped bases within each sample's depth window"
                 + (", minus the mask" if mask_bed else ""))
        for s, (med, lo, hi) in win.items():
            if math.isnan(med):
                log.warning(f"{base}: sample {s} has no FORMAT/DP; its callable bases are its genotyped bases "
                            "without a depth rule")
            elif lo > hi:
                log.warning(f"{base}: sample {s} has median depth {med:g}, below {K.MIN_DEPTH}: no base passes "
                            "the depth rule")
            else:
                log.debug(f"{s}: depth median {med:g}, callable depth {lo:g}-{hi:g}")
    else:
        log.warning(f"{base} lists variant sites only: every base" + (" outside the mask" if mask_bed else "")
                    + " is assumed callable, so unmappable or deleted regions may appear as identical blocks "
                    "unless a mask or the samples' reads are given")
    if vf.index is None:                 # a plain file was read whole by the survey: read it again
        vf.close()
        vf = _open_vcf(vcf, samples)

    out = {k: {} for k in keys}
    stats = {k: [0, 0, 0] for k in keys}
    seen = {s: dict(variant=0, het=0, left_out=0, cuts=0) for s in samples}
    index = {c: i for i, c in enumerate(chroms)}
    done = set()
    cur, acc, phase = None, None, None

    def finish(c):
        cuts = {}
        for s in samples:
            if mode[s] == "haplotypes":
                cut = _cuts(phase[s])
                cuts[(s, 1)] = cuts[(s, 2)] = cut
                seen[s]["cuts"] += int(cut.size)
        _finish(acc, c, chrom_sizes[c], index[c], mask, measured, out, stats, cuts)
        done.add(c)

    for rec in _records(vf, set(chroms), vcf):
        if rec.chrom != cur:
            if cur is not None:
                finish(cur)
            cur, acc, phase = rec.chrom, {k: _Sample() for k in keys}, {s: [] for s in samples}
        p = rec.start
        ref_code, codes = _alleles(rec)
        has_gt = "GT" in rec.format
        has_dp, has_min, has_ps = "DP" in rec.format, "MIN_DP" in rec.format, "PS" in rec.format
        stop = min(rec.stop, chrom_sizes[cur])
        for s in samples:
            hap = mode[s] == "haplotypes"
            mine = [acc[(s, 1)], acc[(s, 2)]] if hap else [acc[(s, 0)]]
            gt = _called(rec, s, has_gt)
            if gt is None:
                if not measured:
                    for a in mine:
                        a.no_call(p, stop)
                continue
            for a in mine:
                a.close_run()
            het = len(set(gt)) > 1
            if any(x != 0 for x in gt):
                seen[s]["variant"] += 1
                seen[s]["het"] += het
            if measured:
                med, lo, hi = win[s]
                ok = True
                if not math.isnan(med):
                    smp = rec.samples[s]
                    dp = smp["DP"] if has_dp else None
                    low = smp["MIN_DP"] if has_min and smp["MIN_DP"] is not None else dp
                    ok = dp is not None and low >= lo and dp <= hi
                if ok:
                    for a in mine:
                        a.cover(p, stop)
            if hap:
                phased = bool(rec.samples[s].phased)
                if het and not phased:              # which copy carries which allele is not known here
                    seen[s]["left_out"] += 1
                    for a in mine:
                        a.hole(p, stop)
                    continue
                alleles = gt if len(gt) == 2 else (gt[0], gt[0])
                for a, x in zip(mine, alleles):
                    if x == 0:
                        continue
                    code = codes[x] if x < len(codes) else None
                    if code is None:
                        a.hole(p, stop)
                    else:
                        a.snv.append((p, ref_code, code))
                if het:
                    phase[s].append((p, rec.samples[s]["PS"] if has_ps else None))
                continue
            a = mine[0]
            kind = _kind(gt, codes)
            if kind[0] == "bad":
                a.hole(p, stop)
            elif kind[0] == "hom":
                a.snv.append((p, ref_code, kind[1]))
            elif kind[0] == "het":                  # one copy differs: not callable as one line
                seen[s]["left_out"] += 1
                a.het.append((p, ref_code, kind[1]))
                a.hole(p, stop)
    if cur is not None:
        finish(cur)
    vf.close()
    absent = [c for c in chroms if c not in done]
    for c in absent:
        acc, phase = None, {s: [] for s in samples}
        finish(c)
    if absent:
        log.info(f"{base}: no record on {len(absent)} analyzed chromosome(s) (e.g. {absent[0]}): none callable")

    os.makedirs(outdir, exist_ok=True)
    paths = {}
    used = set()
    for k, s in enumerate(samples):
        stem = re.sub(r"[^A-Za-z0-9._-]", "_", s)
        if stem in used:
            stem = f"{stem}_{k}"
        used.add(stem)
        got = []
        for key in (x for x in keys if x[0] == s):
            path = os.path.join(outdir, f"{stem}{'' if key[1] == 0 else f'.{key[1]}'}.vcf_track.npz")
            tmp = path + ".tmp.npz"
            extra = {"depth_window": np.array(win[s], dtype=np.float64)} if measured else {}
            np.savez_compressed(tmp, track_kind=np.array("vcf"),
                                callable=np.array("measured" if measured else "assumed"), **extra, **out[key])
            os.replace(tmp, path)
            got.append(path)
            cal, n_snv, _ = stats[key]
            log.debug(f"{s}{'' if key[1] == 0 else f' (haplotype {key[1]})'}: {cal / 1e6:.2f} Mb callable, "
                      f"{n_snv} SNVs")
        paths[s] = got if len(got) == 2 else got[0]
        if info is not None:
            info[s] = dict(mode=mode[s], **seen[s])
    return paths
