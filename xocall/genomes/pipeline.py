"""xocall genomes: historical crossovers from the genomes of lines against one reference.

Each line (an assembly, an alignment of one to the reference, reads, or a VCF column) becomes a track of
callable bases and SNVs on the reference; a heterozygous VCF column with phased genotypes becomes two
haplotypes, NAME.1 and NAME.2, always compared with each other, and events where the two switch at one
place in opposite directions against the same genome (a switch error of the phasing) are flagged
phase_switch and left out of the rates. Every line is compared with the reference, and every two lines
with each other when the run has at most MAX_ALL_PAIRS_HAPLOTYPES haplotypes; a diploid sample given as
reads also gets its within-sample pair, refused where its heterozygous sites look like collapsed copies
(pairs.py: in clusters). Each pair is cut into
identical (I) and divergent (D) blocks (pairs.py); a switch between them is a historical crossover.
A switch beside a block that may owe its few SNVs to older ancestry is flagged intermediate_rate and left out of every
rate, and a pair with many of them gets a warning (caller.fit_ancestry).
Switches of different pairs at one place are one distinct event, assigned to the lineage that carries it
when every pair was seen there and the pairs place it at one position (events.py); with more haplotypes,
when only the pairs with the reference are compared, two close crossovers in one line can still leave
one event with a wrong lineage.
Planted crossovers give the power of each pair and the LOD drops of the two edges of the switch intervals,
for each edge the smallest that leaves at most 2.5% of the run's planted junctions beyond it (per pair
when the pairs differ; power.py); events are made from those intervals, and the 1.5-LOD core is kept
beside each. Identical tracts give the recombination clock (clock.py). Pairs the caller cannot tell from
genomes that share no recent ancestry (a reference in short pieces; two levels of divergence less than
MIN_FOLD apart) are called only with --call-uncertain, and marked.
Reference bases other than A/C/G/T, and a user mask, are never callable.

Exposure: the bases callable in at least one called pair, weight 1. The rate is distinct crossovers per
callable Mb, not per meiosis: the number of meioses behind a historical event is unknown.
"""
import concurrent.futures as cf
import dataclasses
import gzip
import importlib
import json
import logging
import math
import multiprocessing as mp
import os
import pickle
import re
import resource
import zlib
from statistics import NormalDist

import numpy as np
import pandas as pd
import pysam

from .. import __version__, align, layout, model, plantings, refs, samplesheet
from ..intervals import merge_iv, subtract
from ..run import Run
from . import _constants as K
from . import clock, events, pairs, power

REF = "ref"
METHOD_FILTER = ("Switches beside an identical block whose SNV rate and length fit older ancestry better than the "
                 "recent ancestry of its pair (a peak of rates against an even spread above it, fitted to all "
                 "identical blocks of the pair) were left out.")
RANGE_CHECK = ("in simulated lines of several unrelated founders this range held the true share in 42 of 45 pairs; the "
               "share can be lower, most of all where lines differ at only about 0.2% of sites")
RATE_UNIT = "distinct crossovers per callable Mb"
NOCALL_REASON = "not callable in any called pair"
PAIR_COLUMNS = ["pair", "x", "y", "type", "status", "called", "reason", "note", "callable", "callable_bp", "markers",
                "mosaic_lod", "n_eff", "stretches", "valley", "rate_i", "rate_d", "fold", "fold_lo", "fold_hi",
                "rho", "flagged", "precision_lo", "precision_hi", "classes",
                "drop_identical", "drop_divergent", "calibration",
                "coverage", "coverage_core", "blocks", "switches", "events"]
CANNOT_TELL_CASES = ("The caller cannot tell when the reference is in short pieces, too short to show a mosaic, "
                     f"or when the pair's two levels of divergence differ too little (less than {K.MIN_FOLD:g}-fold) "
                     "to call the lower one recent shared ancestry")
UNCERTAIN_RISK = ("For a reference in short pieces this assumes that the lines belong to one interbreeding "
                  "population and so are mosaics of identical and divergent stretches. For a low contrast it risks "
                  "more: the low-rate class may be a region of low diversity, or the rest of the genome an "
                  "introgression from a more distant line, and every boundary between them is then called a crossover")
UNCERTAIN = ("{n} pair(s) were called although the caller cannot tell them from genomes that share no recent "
             "ancestry (--call-uncertain; reasons in pairs.tsv): {pairs}. " + CANNOT_TELL_CASES + ". " + UNCERTAIN_RISK)
BLOCK_FILE_COLUMNS = ["chrom", "pair", "unit", "start", "end", "state", "n_snv", "callable", "rate", "lod", "extent",
                      "prob", "filter"]
POWER_COLUMNS = ["pair"] + power.COLUMNS
_SCAN_BP = 4_000_000      # reference bases read at a time when looking for runs of N (a few MB of memory)
_BAD_NAME = re.compile(r"[|,]")
_ACGT = np.zeros(256, dtype=bool)
_ACGT[np.frombuffer(b"ACGTacgt", dtype=np.uint8)] = True


def add_arguments(p) -> None:
    p.add_argument("-r", "--ref", required=True, metavar="FASTA", help="reference genome (FASTA, plain or bgzipped)")
    p.add_argument("-s", "--samples", metavar="TSV",
                   help="sample sheet: columns sample, role (line), file[, file2, tech]; one row per line")
    p.add_argument("--asm", action="append", default=[], metavar="[NAME=]FASTA",
                   help="assembly of one line, aligned here with minimap2; repeatable")
    p.add_argument("--paf", action="append", default=[], metavar="[NAME=]PAF",
                   help="an assembly already aligned to -r, instead of --asm: PAF from minimap2 -c --cs "
                   "(base-level alignment with cs tags; primary alignments are used), e.g. -x asm10; repeatable")
    p.add_argument("--reads", action="append", default=[], metavar="[NAME=]FILE",
                   help="reads of one line: FASTQ (R1,R2 for a pair) or BAM/CRAM on the reference; repeatable. "
                   "Short reads, PacBio HiFi or Nanopore: set tech (short, hifi, ont) in the sample sheet, or it is "
                   "told from the read lengths (long reads are then mapped as noisy Nanopore reads). About 5x is "
                   "enough (more gives narrower intervals and more callable sequence). Each read line also gets its "
                   "within-sample pair NAME|NAME, its two haplotypes compared through its heterozygous sites; an "
                   "inbred line has no calls there")
    p.add_argument("--vcf", action="append", default=[], metavar="[NAME=]VCF",
                   help="VCF/BCF of lines: every sample column is a line (NAME=VCF takes column NAME); a "
                   "heterozygous column with phased genotypes (0|1) is two haplotypes, NAME.1 and NAME.2 (phase sets "
                   "PS end a comparison); without phase its heterozygous sites are left out; repeatable")
    p.add_argument("-o", "--outdir", required=True, metavar="DIR", help="output folder")
    p.add_argument("-t", "--threads", type=int, default=4, metavar="N", help="threads [4]")
    p.add_argument("--call-uncertain", action="store_true",
                   help="also call the pairs the caller cannot tell from genomes that share no recent ancestry "
                   "(status 'cannot tell' in details/pairs.tsv); they are marked uncertain. "
                   + (CANNOT_TELL_CASES + ". " + UNCERTAIN_RISK).replace("%", "%%")
                   + ". Pairs refused as no mosaic are never called")
    p.add_argument("--features", action="append", metavar="FILE",
                   help="GFF3/GTF of genes, or BED of features, for the report; repeatable. Genes also set "
                   f"--min-block: the {K.GENE_LENGTH_QUANTILE * 100:.0f}th percentile of their length, so that a "
                   f"conserved gene cannot pass for a shared stretch (without genes: {K.MIN_BLOCK_BP} bp)")
    p.add_argument("--mask", metavar="BED", help="regions never callable (BED, 0-based half-open), e.g. repeats; "
                   "reference N runs are always left out")
    p.add_argument("--mu", type=float, metavar="X", help="mutations per bp per generation: mutation-clock ages "
                   "in generations")
    p.add_argument("--rec-rate", type=float, metavar="X", help="crossovers per bp per meiosis (1 cM/Mb = 1e-8): "
                   "recombination-clock ages in generations")
    p.add_argument("--map", metavar="DIR", help="a finished family or pool run of this species: its mean cM/Mb "
                   "sets --rec-rate")
    p.add_argument("--min-block", type=int, metavar="BP", help="minimum length of an identical or divergent "
                   "block, bp [99th percentile "
                   f"of gene length from --features, else {K.MIN_BLOCK_BP}]")
    p.add_argument("--chroms", metavar="A,B",
                   help="chromosomes to analyze [the sequences holding 95%% of the reference]")
    p.add_argument("--window", type=int, metavar="BP",
                   help="landscape window in bp for the report [chosen from the data]")


# ---------------------------------------------------------------- inputs

def _split_spec(spec: str) -> tuple[str | None, str]:
    if not os.path.exists(spec) and "=" in spec:
        name, path = spec.split("=", 1)
        return name, path
    return None, spec


def _paf_stem(path: str) -> str:
    b = os.path.basename(path)
    b = re.sub(r"\.gz$", "", b)
    return re.sub(r"\.paf$", "", b)


def _safe(name: str) -> str:
    """A line name as part of a file name."""
    return re.sub(r"[^\w.-]", "_", name)


def _lines(args) -> list[samplesheet.Sample]:
    """Lines from the sheet and the input flags, PAFs included; names checked."""
    shortcuts = {"line": list(args.asm) + list(args.reads) + list(args.vcf)}
    samples = samplesheet.load(args.samples, shortcuts, door="genomes") if (args.samples or shortcuts["line"]) else []
    for spec in args.paf:
        name, path = _split_spec(spec)
        if not os.path.isfile(path):
            raise SystemExit(f"xocall: file not found: {path} (--paf)")
        samples.append(samplesheet.Sample(name=name or _paf_stem(path), role="line", files=[path], kind="paf"))
    if not samples:
        raise SystemExit("xocall genomes: no lines given: use -s samples.tsv, --asm, --paf, --reads or --vcf")
    seen = set()
    for s in samples:
        if s.name == REF:
            raise SystemExit(f"xocall genomes: the name '{REF}' is reserved for the reference; give that line "
                             "another name (NAME=FILE)")
        if _BAD_NAME.search(s.name):
            raise SystemExit(f"xocall genomes: line name '{s.name}' contains '|' or ',', which separate names in "
                             "the output tables; give it another name (NAME=FILE)")
        if s.name in seen:
            raise SystemExit(f"xocall genomes: line name '{s.name}' is given twice; give each line one name "
                             "(NAME=FILE)")
        seen.add(s.name)
        if s.kind not in ("fasta", "paf", "bam", "fastq", "vcf"):
            raise SystemExit(f"xocall genomes: cannot use {s.files[0]} ({s.kind}) as a line")
    return samples


def gene_length_quantile(paths: list[str], chroms: list[str]) -> int | None:
    """GENE_LENGTH_QUANTILE of the lengths of 'gene' records (GFF3/GTF: 1-based closed, end - start + 1) on
    `chroms`, rounded up; None with fewer than MIN_GENES_FOR_QUANTILE genes. Other files (BED) add none."""
    want = set(chroms)
    lengths = []
    for path in paths or []:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                f = line.rstrip("\n").split("\t")
                if len(f) < 9 or f[2] != "gene" or f[0] not in want:
                    continue
                try:
                    lengths.append(int(f[4]) - int(f[3]) + 1)
                except ValueError:
                    continue
    if len(lengths) < K.MIN_GENES_FOR_QUANTILE:
        return None
    return int(math.ceil(np.quantile(np.asarray(lengths, dtype=np.float64), K.GENE_LENGTH_QUANTILE)))


def rec_rate_from_run(outdir: str) -> tuple[float, float]:
    """(cM/Mb, crossovers per bp per meiosis) of a finished family or pool run: its own genome-wide rate in
    run.json when it saved one (after subtracting a control), else 100 x PASS crossovers / (summed exposure
    in meioses / 1e6), less a background per Mb when the run measured one. 1 cM/Mb = 1e-8 per bp."""
    try:
        meta = model.read_meta(outdir)
    except FileNotFoundError:
        raise SystemExit(f"xocall genomes: --map {outdir}: no details/run.json there; give the output folder of a finished "
                         "family or pool run")
    if meta.design not in ("family", "pool"):
        raise SystemExit(f"xocall genomes: --map needs the output folder of a family or pool run; {outdir} is a "
                         f"{meta.design} run")
    cm = None
    for k in ("cm_per_mb_minus_control", "cm_per_mb"):
        v = meta.extra.get(k)
        if v is not None and math.isfinite(float(v)) and float(v) > 0:
            cm = float(v)
            break
    if cm is None:
        xo = model.read_crossovers(outdir)
        n = int((xo["filter"].astype(str) == "PASS").sum())
        ex = model.Exposure.load(os.path.join(outdir, "work", "exposure.npz"))
        total = sum(float(ex.in_windows(c, np.array([0, s])).sum()) for c, s in ex.chrom_sizes.items())
        bg = float(meta.extra.get("control_fp_per_Mb") or 0.0)
        cm = 100.0 * (n - bg * total / 1e6) / (total / 1e6) if total > 0 else float("nan")
    if not (math.isfinite(cm) and cm > 0):
        raise SystemExit(f"xocall genomes: --map {outdir}: that run has no crossovers to set a recombination rate")
    return cm, cm * 1e-8


# ---------------------------------------------------------------- mask

def _n_runs(ref_fa: str, chroms: list[str]) -> dict:
    """Runs of reference bases other than A/C/G/T (either case) per chromosome, read in pieces."""
    out = {}
    with pysam.FastaFile(ref_fa) as fa:
        for c in chroms:
            n = fa.get_reference_length(c)
            ss, ee = [], []
            for s in range(0, n, _SCAN_BP):
                a = np.frombuffer(fa.fetch(c, s, min(n, s + _SCAN_BP)).encode("ascii"), dtype=np.uint8)
                bad = ~_ACGT[a]
                if not bad.any():
                    continue
                d = np.diff(np.r_[np.int8(0), bad.view(np.int8), np.int8(0)])
                ss.append(np.flatnonzero(d == 1) + s)
                ee.append(np.flatnonzero(d == -1) + s)
            if ss:
                out[c] = merge_iv(np.concatenate(ss), np.concatenate(ee))
    return out


def _read_bed(path: str, chroms: list[str], log) -> dict:
    want = set(chroms)
    per, bad = {}, 0
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            f = line.split("\t")
            try:
                c, s, e = f[0], int(f[1]), int(f[2])
            except (IndexError, ValueError):
                bad += 1
                continue
            if c in want and e > s:
                per.setdefault(c, ([], []))
                per[c][0].append(s)
                per[c][1].append(e)
    if bad:
        log.warning(f"{path}: {bad} malformed line(s) skipped (BED needs chrom, start, end)")
    return {c: merge_iv(s, e) for c, (s, e) in per.items()}


def _build_mask(run, ref_fa: str, chroms: list[str], user_mask: str | None) -> tuple[str | None, dict]:
    """work/mask.bed: reference N runs plus the user mask, merged. Returns (path or None if empty, mask)."""
    path = os.path.join(run.work, "mask.bed")
    inputs = [ref_fa] + ([user_mask] if user_mask else [])
    if not (run.stage("mask", inputs, dict(chroms=chroms, track_model=K.TRACK_MODEL)) and os.path.exists(path)):
        mask = _n_runs(ref_fa, chroms)
        n_bp = sum(int((e - s).sum()) for s, e in mask.values())
        run.log.info(f"reference: {n_bp:,} bases other than A/C/G/T on the analyzed chromosomes, never callable")
        if user_mask:
            um = _read_bed(user_mask, chroms, run.log)
            run.log.info(f"mask {user_mask}: {sum(int((e - s).sum()) for s, e in um.values()):,} bp")
            for c, (s, e) in um.items():
                if c in mask:
                    s, e = merge_iv(np.r_[mask[c][0], s], np.r_[mask[c][1], e])
                mask[c] = (s, e)
        with open(path + ".tmp", "w") as fh:
            for c in chroms:
                if c in mask:
                    for s, e in zip(*mask[c]):
                        fh.write(f"{c}\t{s}\t{e}\n")
        os.replace(path + ".tmp", path)
        run.done("mask")
    mask = _read_bed(path, chroms, run.log)
    return (path if mask else None), mask


def mask_track(src: str, dst: str, mask: dict) -> None:
    """Copy of a track without the masked bases: callable blocks cut (their contig coordinate and strand
    follow), markers (snv_*, het_*, ind_* arrays) outside the kept blocks dropped."""
    with np.load(src) as z:
        d = {k: z[k] for k in z.files}
    for c in {k.rsplit("|", 1)[0] for k in d if "|" in k}:
        if c not in mask or f"{c}|bs" not in d:
            continue
        ms, me = mask[c]
        bs, be = d[f"{c}|bs"].astype(np.int64), d[f"{c}|be"].astype(np.int64)
        ks, ke, kp = subtract(bs, be, ms, me)
        o = np.argsort(ks, kind="stable")
        ks, ke, kp = ks[o], ke[o], kp[o]
        if f"{c}|bq" in d and f"{c}|bstrand" in d:
            strand = d[f"{c}|bstrand"].astype(np.int64)[kp]
            d[f"{c}|bq"] = (d[f"{c}|bq"].astype(np.int64)[kp] + strand * (ks - bs[kp])).astype(d[f"{c}|bq"].dtype)
        for f in ("bchain", "bstrand"):
            if f"{c}|{f}" in d:
                d[f"{c}|{f}"] = d[f"{c}|{f}"][kp]
        d[f"{c}|bs"], d[f"{c}|be"] = ks.astype(bs.dtype), ke.astype(be.dtype)
        for kind in ("snv", "het", "ind"):
            pk = f"{c}|{kind}_pos"
            if pk not in d:
                continue
            p = d[pk].astype(np.int64)
            i = np.searchsorted(ks, p, side="right") - 1
            keep = (i >= 0) & (p < ke[np.maximum(i, 0)])
            for k in [k for k in d if k.startswith(f"{c}|{kind}_") and d[k].shape[:1] == p.shape]:
                d[k] = d[k][keep]
    tmp = dst + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, dst)


# ---------------------------------------------------------------- tracks

def _tracks(run, ref_fa, lines, chroms, chrom_sizes, mask_bed, mask, threads):
    """Track file of every line, built (or reused) in work/tracks. A heterozygous VCF column with phased
    genotypes becomes two lines, NAME.1 and NAME.2 (vcf_tracks). Returns (tracks {name: path}, the lines
    with those columns split, haplotypes {column line name: (NAME.1, NAME.2)}, VCF column info {line name:
    vcf_to_tracks info})."""
    tdir = os.path.join(run.work, "tracks")
    adir = os.path.join(run.work, "aln")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(adir, exist_ok=True)
    out = {}
    params = dict(chroms=chroms, track_model=K.TRACK_MODEL)
    mask_in = [mask_bed] if mask_bed else []
    for s in lines:
        if s.kind == "vcf":
            continue
        name = _safe(s.name)
        dst = os.path.join(tdir, f"{name}.npz")
        if s.kind == "fasta":
            src = align.asm_to_paf(run, ref_fa, s.files[0], os.path.join(adir, f"{name}.paf"), threads)
        elif s.kind == "fastq":
            src = align.reads_to_bam(run, ref_fa, s.files, s.tech, os.path.join(adir, f"{name}.bam"), threads)
        else:
            src = s.files[0]
        step = f"track.{name}"
        if run.stage(step, [src, ref_fa] + mask_in, dict(params, kind=s.kind)) and os.path.exists(dst):
            out[s.name] = dst
            continue
        raw = os.path.join(tdir, f"{name}.unmasked.npz")
        run.log.info(f"{s.name}: building its track from {os.path.basename(src)}")
        if s.kind in ("fasta", "paf"):
            pairs_cal = _paf_track(src, chroms, raw)
        else:
            pairs_cal = _bam_track(src, ref_fa, chroms, raw, threads)
        run.log.debug(f"{s.name}: {sum(pairs_cal.values()) / 1e6:.2f} Mb callable before the mask")
        mask_track(raw, dst, mask)
        os.remove(raw)
        run.done(step)
        out[s.name] = dst
    by_vcf = {}
    for s in lines:
        if s.kind == "vcf":
            by_vcf.setdefault(s.files[0], []).append(s)
    info, split = {}, {}
    for vcf, group in by_vcf.items():
        cols = [s.column or s.name for s in group]
        vdir = os.path.join(tdir, _safe(os.path.basename(vcf)))
        index = os.path.join(vdir, "tracks.json")
        step = f"track.vcf.{_safe(os.path.basename(vcf))}"
        if not (run.stage(step, [vcf, ref_fa] + mask_in, dict(params, columns=cols)) and os.path.exists(index)):
            os.makedirs(vdir, exist_ok=True)
            run.log.info(f"{os.path.basename(vcf)}: building tracks of {len(cols)} line(s)")
            col_info = {}
            got = _vcf_tracks(vcf, cols, chrom_sizes, mask_bed, vdir, col_info)
            with open(index + ".tmp", "w") as fh:
                json.dump(dict(paths=got, info=col_info), fh)
            os.replace(index + ".tmp", index)
            run.done(step)
        with open(index) as fh:
            got = json.load(fh)
        for s in group:
            col = s.column or s.name
            info[s.name] = got["info"][col]
            path = got["paths"][col]
            if isinstance(path, list):
                split[s.name] = (f"{s.name}.1", f"{s.name}.2")
                out[split[s.name][0]], out[split[s.name][1]] = path
            else:
                out[s.name] = path
    new = []
    for s in lines:
        new += ([dataclasses.replace(s, name=n) for n in split[s.name]] if s.name in split else [s])
    names = [s.name for s in new]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise SystemExit(f"xocall genomes: line name '{twice[0]}' is both a line and a haplotype of a phased VCF "
                         "column (its NAME.1 or NAME.2); give that line another name (NAME=FILE)")
    return {s.name: out[s.name] for s in new}, new, split, info


PHASE_SWITCH = "phase_switch"


def _phase_switches(psw, haplotypes, lmin):
    """Events that look like a switch error in the phasing of a VCF column rather than a crossover: its two
    haplotypes NAME.1 and NAME.2 both switch at one place against the same other genome, one from identical
    to divergent and the other from divergent to identical (intervals overlapping or less than one minimum
    block apart, as events are joined). An error in the phase exchanges the two haplotypes from that place
    on, which mirrors them against every genome they differ from there, and leaves their own pair unchanged;
    a crossover in one of them changes only that one, and a crossover inherited by both (where they are
    identical) turns both the same way. Returns {column: set of event_id}."""
    out = {}
    if psw is None or not len(psw):
        return out
    pr = psw["pair"].astype(str).str.split("|")
    for col, (a, b) in haplotypes.items():
        flagged = set()
        other = {}
        for h in (a, b):
            m = pr.map(lambda ab, h=h: h in ab and (a not in ab or b not in ab))
            sub = psw[m.to_numpy()]
            other[h] = sub.assign(_x=[next(x for x in ab if x != h) for ab in pr[m.to_numpy()]])
        for (x, c), g1 in other[a].groupby(["_x", "chrom"]):
            g2 = other[b][(other[b]["_x"] == x) & (other[b]["chrom"] == c)]
            if not len(g2):
                continue
            s1, e1, o1 = (g1[k].to_numpy() for k in ("start", "end", "ori"))
            s2, e2, o2 = (g2[k].to_numpy() for k in ("start", "end", "ori"))
            gap = np.maximum(s1[:, None], s2[None, :]) - np.minimum(e1[:, None], e2[None, :])
            hit = (gap < lmin) & (o1[:, None] != o2[None, :])
            i, j = np.nonzero(hit)
            flagged |= set(g1["event_id"].to_numpy()[i]) | set(g2["event_id"].to_numpy()[j])
        if flagged:
            out[col] = flagged
    return out


def _vcf_notes(info, split):
    """What became of each VCF column, as (log level, sentence, whether it goes to the run's notes): split into
    two haplotypes, heterozygous sites left out, the phase sets that end comparisons."""
    out = []
    for name, x in info.items():
        share = x["het"] / x["variant"] if x["variant"] else 0.0
        if x["mode"] == "haplotypes":
            a, b = split[name]
            cut = (f"; its phase sets end {x['cuts']:,} comparison(s) where the phase is not known (no crossover "
                   "is called across them)" if x["cuts"] else "")
            left = (f"; {x['left_out']:,} heterozygous site(s) without phase are left out" if x["left_out"] else "")
            out.append(("info", f"{name} is heterozygous at {share:.0%} of its variant sites, with phase: compared "
                                f"as two haplotypes, {a} and {b}{cut}{left}", True))
        elif x["mode"] == "unphased":
            out.append(("warning", f"{name} is heterozygous at {share:.0%} of its variant sites and not phased: those "
                                   "sites are left out; give phased genotypes, haplotype assemblies or the reads",
                        True))
        elif x["left_out"]:
            out.append(("info", f"{name}: {x['left_out']:,} heterozygous site(s) ({share:.1%} of its variant sites) "
                                "left out", False))
    return out


def _paf_track(paf, chroms, out_npz):
    from .paf_tracks import paf_to_track
    return paf_to_track(paf, chroms, out_npz)


def _bam_track(bam, ref_fa, chroms, out_npz, threads):
    from .read_tracks import bam_to_track
    return bam_to_track(bam, ref_fa, chroms, out_npz, threads)


def _vcf_tracks(vcf, cols, chrom_sizes, mask_bed, outdir, info=None):
    from .vcf_tracks import vcf_to_tracks
    return vcf_to_tracks(vcf, cols, chrom_sizes, mask_bed, outdir, info)


# ---------------------------------------------------------------- pairs

def pair_list(lines: list[samplesheet.Sample], haplotypes: dict | None = None) -> list[tuple[str, str, str]]:
    """(x, y, type): every line against the reference, every two lines when the haplotypes (lines and the
    reference) are at most MAX_ALL_PAIRS_HAPLOTYPES, the two haplotypes of each phased VCF column with each
    other in any case (haplotypes: {column: (NAME.1, NAME.2)}), and the within-sample pair of each line
    given as reads."""
    names = [s.name for s in lines]
    out = [(x, REF, "line vs reference") for x in names]
    if len(names) + 1 <= K.MAX_ALL_PAIRS_HAPLOTYPES:
        out += [(x, y, "line vs line") for i, x in enumerate(names) for y in names[i + 1:]]
    else:
        out += [(a, b, "line vs line") for a, b in (haplotypes or {}).values()]
    out += [(s.name, s.name, "within sample") for s in lines if s.kind in ("bam", "fastq")]
    return out


class _Collect(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append((record.levelno, record.getMessage()))


def _worker(fn, args):
    """Run fn(*args) in a worker process, collecting the 'xocall' log for the parent to write; also returns
    the worker's peak resident memory (kB)."""
    log = logging.getLogger("xocall")
    for h in list(log.handlers):
        log.removeHandler(h)
    h = _Collect()
    log.addHandler(h)
    log.setLevel(logging.DEBUG)
    log.propagate = False
    try:
        return fn(*args), h.records, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    finally:
        log.removeHandler(h)


class _Memory:
    """Peak resident memory by stage (MB): this process (its peak is reset between stages where the system
    allows it, else it is the peak so far) and the largest worker process of the stage."""

    def __init__(self, log):
        self.log, self.stages, self.workers = log, {}, 0
        self._reset()

    @staticmethod
    def _reset():
        try:
            with open("/proc/self/clear_refs", "w") as fh:
                fh.write("5")
        except OSError:
            pass

    @staticmethod
    def _peak_kb() -> int:
        try:
            with open("/proc/self/status") as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1])
        except OSError:
            pass
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    def end(self, stage: str, last: bool = False) -> None:
        """Record the stage's peaks; after the last stage the process peak is left as is, for the whole run."""
        self.stages[stage] = dict(process=round(self._peak_kb() / 1024), workers=round(self.workers / 1024))
        self.log.debug(f"peak memory, {stage}: {self.stages[stage]['process']:,} MB in this process, "
                       f"{self.stages[stage]['workers']:,} MB in the largest worker process")
        self.workers = 0
        if not last:
            self._reset()


def _save(res, path: str) -> None:
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(path + ".tmp", path)


def _load(path: str, units: bool = True):
    with open(path, "rb") as fh:
        res = pickle.load(fh)
    if not units:
        res.units = []
    return res


def _call(tag, x_npz, y_npz, chroms, lmin, within, path, call_uncertain=False):
    """Call one pair, write its whole result (units included) to path, return it without units."""
    res = pairs.call_pair(tag, x_npz, y_npz, chroms, lmin, within=within, call_uncertain=call_uncertain)
    _save(res, path)
    res.units = []
    return res


def _plant(path, n_by_chrom, lmin, seed):
    res = _load(path)
    return power.plant_counts([u for u in res.units if u.chrom in n_by_chrom], res.params, lmin, n_by_chrom, seed)


def _run_jobs(run, fn, jobs: list, threads: int, mem: _Memory | None = None, on_done=None) -> list:
    """fn(*job) for every job, in worker processes (spawn) when there are threads and jobs to share.
    on_done(i, result) runs in this process as soon as job i has finished, so its checkpoint is marked even
    if the run stops before the other jobs end. When a job fails, the jobs still waiting in the pool are
    dropped (a few already handed to the workers' queue run anyway), the others are let finish and handed to
    on_done, then the first failure is raised. Results are returned,
    and the workers' log lines written to the run's log, in job order; their peak memory goes to mem."""
    if threads <= 1 or len(jobs) <= 1:
        out = []
        for i, j in enumerate(jobs):
            out.append(fn(*j))
            if on_done is not None:
                on_done(i, out[-1])
        return out
    out, logs, nxt, err = [None] * len(jobs), {}, 0, None
    with cf.ProcessPoolExecutor(max_workers=min(threads, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
        todo = {ex.submit(_worker, fn, j): i for i, j in enumerate(jobs)}
        for f in cf.as_completed(todo):
            i = todo[f]
            if f.cancelled():
                continue
            if f.exception() is not None:
                if err is None:
                    err = f.exception()
                    for g in todo:                    # jobs still waiting in the pool are dropped
                        g.cancel()
                continue
            out[i], logs[i], peak = f.result()
            if mem is not None:
                mem.workers = max(mem.workers, int(peak))
            if on_done is not None:
                on_done(i, out[i])
            while nxt in logs and err is None:
                for level, msg in logs.pop(nxt):
                    run.log.log(level, msg)
                nxt += 1
    if err is not None:
        for i in sorted(logs):
            for level, msg in logs[i]:
                run.log.log(level, msg)
        raise err
    return out


def _pair_path(run, name: str) -> str:
    x, y = name.split("|")
    return os.path.join(run.work, "pairs", f"{_safe(x)}__{_safe(y)}.pkl")


def _call_pairs(run, plist, tracks, chroms, lmin, threads, mem=None, call_uncertain=False) -> dict:
    """Every pair's result without its units (blocks, switches, params), called (or reused from
    work/pairs). The whole result of each pair, units included, stays in its checkpoint file."""
    os.makedirs(os.path.join(run.work, "pairs"), exist_ok=True)
    results, todo = {}, []
    for x, y, kind in plist:
        name = f"{x}|{y}"
        within = kind == "within sample"
        y_npz = None if (y == REF or within) else tracks[y]
        path = _pair_path(run, name)
        step = f"pair.{_safe(x)}__{_safe(y)}"
        inputs = [tracks[x]] + ([y_npz] if y_npz else [])
        key = dict(lmin=lmin, within=within, chroms=chroms, version=__version__, caller_model=K.CALLER_MODEL,
                   call_uncertain=bool(call_uncertain))
        if run.stage(step, inputs, key) and os.path.exists(path):
            results[name] = _load(path, units=False)
            continue
        todo.append((name, step, (name, tracks[x], y_npz, chroms, lmin, within, path, bool(call_uncertain))))
    if todo:
        run.log.info(f"calling {len(todo)} pair(s) of haplotypes")

    def finished(i, res):                         # the pair's checkpoint file is written: mark it at once
        run.done(todo[i][1])
        results[todo[i][0]] = res
    _run_jobs(run, _call, [t[2] for t in todo], threads, mem, on_done=finished)
    return {f"{x}|{y}": results[f"{x}|{y}"] for x, y, _ in plist}


def _many_levels(r) -> str:
    """A caution for a called pair whose divergence may have more than two levels: many of its switches flagged, or
    fewer of the others than MIN_PRECISION real at the low end of their range; '' for the rest."""
    n, flagged, lo, hi = len(r.switches), r.params["flagged"], r.params["precision_lo"], r.params["precision_hi"]
    if not n or (n - flagged >= K.MIN_PRECISION * n and (lo is None or lo >= K.MIN_PRECISION)):
        return ""
    kept = n - flagged
    share = "" if lo is None else _share(lo, hi)
    if not flagged and hi - lo > K.RANGE_TOO_WIDE:
        return f"it has only {kept:,} switch{'es' if kept != 1 else ''}, {share}"
    if not flagged:
        return (f"none of its {n:,} switch{'es' if n != 1 else ''} is flagged {K.INTERMEDIATE}, and {share} "
                f"({RANGE_CHECK}); its divergence may have more than two levels")
    left = "None is left" if lo is None else f"The other {kept:,}: {share}"
    if lo is not None and hi - lo <= K.RANGE_TOO_WIDE:
        left += f" ({RANGE_CHECK})"
    return (f"its divergence may have more than two levels. {flagged:,} of its {n:,} switches lie beside a stretch "
            f"with few SNVs that fits older ancestry better than recent sharing; these are flagged {K.INTERMEDIATE} and "
            f"left out of the rates. {left}. Stretches of older ancestry with as few SNVs as the recent ones cannot be "
            "told apart in one pair")


def _share(lo: float, hi: float) -> str:
    """The range of the share of real switches in words, or that there are too few to judge by."""
    if hi - lo > K.RANGE_TOO_WIDE:
        return "too few to say what share are crossovers since a recent ancestor"
    return f"between about {lo:.0%} and {hi:.0%} are expected to be crossovers since a recent ancestor"


def _run_real(called: dict) -> list[float] | None:
    """Range of the share of real switches among the passing ones of all called pairs: the mean of the pairs' low ends
    and of their high ends, by their switches; None without any."""
    w = {n: len(r.switches) - r.params["flagged"] for n, r in called.items()}
    total = sum(w.values())
    return [sum(called[n].params[k] * m for n, m in w.items() if m) / total
            for k in ("precision_lo", "precision_hi")] if total else None


def _methods_filter(called: dict) -> str:
    """METHOD_FILTER with the range of the share of real switches."""
    real = _run_real(called)
    return METHOD_FILTER + (f" Of those kept, {_share(*real)} ({RANGE_CHECK})."
                            if real and real[1] - real[0] <= K.RANGE_TOO_WIDE else
                            f" Those kept are {_share(*real)}." if real else "")


def _span(res) -> dict:
    """Callable bases of a called pair per sequence (from its blocks), in the order of its sequences."""
    if not len(res.blocks):
        return {}
    g = res.blocks["callable"].astype(np.int64).groupby(res.blocks["chrom"].astype(str), sort=False).sum()
    return {str(c): int(v) for c, v in g.items()}


def _chunks(part: dict, k: int) -> list[dict]:
    """A pair's plantings of a round ({sequence: (first, number)}) in at most k jobs of consecutive plantings,
    as equal as whole plantings allow: a sequence is split between jobs where needed, each piece (first,
    number) going on with the sequence's stream where the piece before it stopped (power.plant_counts).
    One job per piece of the round, so a pair's units are loaded once per job, not once per sequence, and no
    long sequence makes one job much slower than the others."""
    items = [(c, int(k0), int(v)) for c, (k0, v) in part.items() if v > 0]
    total = sum(v for _, _, v in items)
    k = max(1, min(int(k), total))
    sizes = [total // k + (1 if i < total % k else 0) for i in range(k)]
    out, cur, room = [], {}, sizes[0]
    for c, k0, v in items:
        while v > 0:
            take = min(v, room)
            cur[c] = (k0, take)
            k0, v, room = k0 + take, v - take, room - take
            if room == 0:
                out.append(cur)
                cur = {}
                room = sizes[len(out)] if len(out) < k else 0
    return out


def _read_counts(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype={"chrom": str}, keep_default_na=False)
    return power._count_table(df.to_dict("records"))


def _power(run, called: dict, lmin: int, threads: int, mem=None):
    """Planted crossovers of every called pair, in rounds (power.round_size) until the pair has
    POWER_DETECTABLE detectable plantings or POWER_PLANTS_MAX plantings, each round shared among its
    sequences by callable length (plantings.allocate, a seed per pair and round) and continuing each
    sequence's random stream; counted per sequence (power.COUNT_COLUMNS) with every planting and the LOD drop
    the switch interval of each found one needs (power.JUNCTION_COLUMNS); each round reused from work/pairs
    when unchanged. Returns (power table: each pair's rows (power.table) in pair order, then the run's row
    (power.run_row), {pair: junction table}, {pair: planted, detectable, rounds, reached})."""
    pdir = os.path.join(run.work, "pairs")
    spans = {n: _span(res) for n, res in called.items()}
    got = {n: dict(counts=[], junctions=[], by={}, planted=0, detectable=0, rounds=0) for n in called}
    rnd = 0
    while True:
        jobs, where, n_seq, sizes = [], [], 0, {}
        for name in called:
            g = got[name]
            size = power.round_size(g["planted"], g["detectable"])
            if size <= 0:
                continue
            x, y = name.split("|")
            base = os.path.join(pdir, f"{_safe(x)}__{_safe(y)}.{rnd + 1}")
            path, jpath = base + ".power.tsv", base + ".junctions.tsv.gz"
            step = f"power.{_safe(x)}__{_safe(y)}.{rnd + 1}"
            src = _pair_path(run, name)
            n_by = plantings.allocate(spans[name], np.random.default_rng([K.POWER_SEED, zlib.crc32(name.encode()),
                                                                          rnd]), size, size)
            part = {c: (g["by"].get(c, 0), v) for c, v in n_by.items() if v > 0}
            sizes[name] = (size, n_by)
            if run.stage(step, [src], dict(plant=part, seed=K.POWER_SEED, lmin=lmin, columns=power.COUNT_COLUMNS,
                                           version=__version__, caller_model=K.CALLER_MODEL,
                                           power_model=K.POWER_MODEL, grid=power.drops().tolist(),
                                           junction_columns=power.JUNCTION_COLUMNS)) \
                    and os.path.exists(path) and os.path.exists(jpath):
                _add_round(g, _read_counts(path), power.read_junctions(jpath), size, n_by)
                continue
            for chunk in _chunks(part, threads):
                jobs.append((src, chunk, lmin, K.POWER_SEED))
                where.append((name, step, path, jpath))
            n_seq += len(part)
        if not sizes:
            break
        if jobs:
            each = sorted({v[0] for n, v in sizes.items() if any(w[0] == n for w in where)})
            run.log.info(f"planting crossovers, round {rnd + 1}: {', '.join(f'{v:,}' for v in each)} per pair "
                         f"shared by callable length, {n_seq:,} pair-sequence(s) in {len(jobs)} job(s)")
        left = {w: where.count(w) for w in dict.fromkeys(where)}
        parts_of = {}

        def finished(i, res):                     # a pair's last job of the round is in: write and mark its tables
            w = where[i]
            parts_of.setdefault(w, {})[i] = res
            left[w] -= 1
            if left[w]:
                return
            name, step, path, jpath = w
            parts = [v for _, v in sorted(parts_of.pop(w).items())]                          # sequences in order
            ct = pd.concat([c for c, _ in parts], ignore_index=True)
            jt = pd.concat([j for _, j in parts], ignore_index=True)
            jt.to_csv(jpath + ".tmp", sep="\t", index=False, na_rep="NA", lineterminator="\n",
                      compression=dict(method="gzip", compresslevel=6, mtime=0))
            os.replace(jpath + ".tmp", jpath)
            ct.to_csv(path + ".tmp", sep="\t", index=False, lineterminator="\n")
            os.replace(path + ".tmp", path)
            run.done(step)
            _add_round(got[name], ct, jt, *sizes[name])
        _run_jobs(run, _plant, jobs, threads, mem, on_done=finished)
        rnd += 1
    counts, junctions = {}, {}
    for name, g in got.items():
        order = {c: i for i, c in enumerate(spans[name])}
        ct = pd.concat(g["counts"], ignore_index=True) if g["counts"] else power._count_table([])
        if len(ct):
            ct = ct.groupby("chrom", sort=False).sum().reset_index()
            ct = ct.iloc[np.argsort([order.get(c, len(order)) for c in ct["chrom"]], kind="stable")]
        counts[name] = power._count_table(ct.to_dict("records"))
        jt = pd.concat(g["junctions"], ignore_index=True) if g["junctions"] else power._junction_table([])
        if len(jt):
            jt = jt.iloc[np.lexsort((jt["k"].to_numpy(np.int64),
                                     [order.get(c, len(order)) for c in jt["chrom"].astype(str)]))]
        junctions[name] = jt.reset_index(drop=True)
    info = {n: dict(planted=g["planted"], detectable=g["detectable"], rounds=g["rounds"],
                    reached=g["detectable"] >= K.POWER_DETECTABLE) for n, g in got.items()}
    rows = [power.table(counts[n], junctions[n]).assign(pair=n) for n in called if len(counts[n])]
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in POWER_COLUMNS}), junctions, info
    every = power.run_row({n: (counts[n], junctions[n], spans[n]) for n in called})
    pw = pd.concat(rows + [pd.DataFrame([dict(every, pair=power.ALL)])], ignore_index=True)
    return pw[POWER_COLUMNS].reset_index(drop=True), junctions, info


def _add_round(g: dict, ct: pd.DataFrame, jt: pd.DataFrame, size: int, n_by: dict) -> None:
    """Adds one round of a pair's plantings (counts, junctions, its size and allotment) to what it has."""
    g["counts"].append(ct)
    g["junctions"].append(jt)
    for c, v in n_by.items():
        g["by"][c] = g["by"].get(c, 0) + int(v)
    g["planted"] += int(size)
    g["detectable"] += int(ct["detectable"].sum()) if len(ct) else 0
    g["rounds"] += 1


def _planting_short(info: dict) -> str:
    """One plain sentence on the pairs that reached POWER_PLANTS_MAX plantings short of POWER_DETECTABLE
    detectable ones, with the precision of their recall (empty when none)."""
    short = {n: x for n, x in info.items() if not x["reached"]}
    if not short:
        return ""
    each = []
    z = NormalDist().inv_cdf(0.5 + K.RECALL_CONFIDENCE / 2)
    for n, x in short.items():
        d = x["detectable"]
        each.append(f"pair {n} {d:,} of {x['planted']:,}"
                    + (f" (its recall to +-{z * math.sqrt(0.25 / d):.3f} at worst)" if d else ""))
    return (f"Planted crossovers stopped at the ceiling of {K.POWER_PLANTS_MAX:,} per pair before "
            f"{K.POWER_DETECTABLE:,} of them joined two states, so recall is less precise than the "
            f"+-{K.POWER_RECALL_HALF_WIDTH:g} asked: detectable plantings {'; '.join(each)}.")


def _drops(x: dict) -> str:
    """The LOD drops of a calibration, in words."""
    if x["drop_identical"] == x["drop_divergent"]:
        return f"LOD drop {x['drop_identical']:g} on both sides"
    return f"LOD drop {x['drop_identical']:g} on the identical side, {x['drop_divergent']:g} on the divergent side"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _limit_sides(cal: dict) -> list[str]:
    """The sides on which some pair's intervals stop at SUPPORT_LOD_MAX short of their tail."""
    return [e for e in power.EDGES
            if any(x[f"drop_{e}"] >= K.SUPPORT_LOD_MAX and not x.get(f"reached_{e}", x["reached"])
                   for x in cal.values())]


def _below(cal: dict, run: dict, share=_pct) -> str:
    """The pairs whose intervals hold measurably less than INTERVAL_COVERAGE, with what they hold (empty when
    none)."""
    each = [f"{p} ({share(cal[p]['coverage'])})" for p in run.get("pairs_below") or []]
    return f"pair{'s' if len(each) > 1 else ''} {', '.join(each)}" if each else ""


def _shortfall(cal: dict, run: dict) -> str:
    """One plain sentence when the switch intervals were not calibrated or hold less than the target (overall
    or in some pair); empty otherwise."""
    target = f"the {K.INTERVAL_COVERAGE:.0%} target"
    if run["calibration"] == power.NOT_CALIBRATED:
        if not run["n_measure"]:
            return (f"Switch intervals were not calibrated (no planted crossover was found) and are given at LOD drop "
                    f"{K.SUPPORT_LOD_FALLBACK:g}, with no measure of how often they hold the true junction.")
        return (f"Switch intervals were not calibrated (fewer than {K.CALIBRATION_MIN_JUNCTIONS} planted crossovers "
                f"found in each half) and, at LOD drop {K.SUPPORT_LOD_FALLBACK:g}, hold {_pct(run['coverage'])} "
                f"({_pct(run['coverage_lo'])}-{_pct(run['coverage_hi'])}) of the {run['n_measure']:,} found"
                + (f", short of {target}" if run["short_of_target"] else "") + ".")
    below = _below(cal, run)
    if not run["short_of_target"] and not below:
        return ""
    sides = _limit_sides(cal)
    at = (f" at the widest LOD drop allowed ({K.SUPPORT_LOD_MAX:g}) on the {' and the '.join(sides)} side"
          if sides else "")
    whole = (f"Switch intervals hold {_pct(run['coverage'])} ({_pct(run['coverage_lo'])}-{_pct(run['coverage_hi'])}) "
             "of the planted crossovers not used to calibrate them")
    if run["short_of_target"]:
        return (f"{whole}, short of {target}{at}, so about {_pct(1 - run['coverage'])} of the true positions lie "
                "outside their intervals; this matters where single crossovers are placed (against genes or other "
                "features), not for counts.")
    names = run.get("pairs_below") or []
    out = " and ".join(_pct(1 - cal[p]["coverage"]) for p in names)
    its, whose = ("its", "that pair's") if len(names) == 1 else ("their", "those pairs'")
    return (f"{whole}, but those of {below} fall short of {target}{at}, so about {out} of the true positions of "
            f"{' and '.join(names)} lie outside {its} intervals; this matters only if you use {whose} intervals one "
            "by one.")


def _methods(cal: dict, run: dict) -> str:
    """How the switch intervals were made and what they hold, for methods.md (run.json methods_intervals)."""
    if run["calibration"] == power.NOT_CALIBRATED:
        held = (f" They held {_pct(run['coverage'])} (95% interval {_pct(run['coverage_lo'])} to "
                f"{_pct(run['coverage_hi'])}) of the planted crossovers found." if run["n_measure"] else "")
        return (f"Switch intervals were the support intervals of each switch at a LOD drop of "
                f"{K.SUPPORT_LOD_FALLBACK:g}, not calibrated because fewer than {K.CALIBRATION_MIN_JUNCTIONS} planted "
                f"crossovers were found in each half of them.{held}")
    own = any((x["drop_identical"], x["drop_divergent"]) != (run["drop_identical"], run["drop_divergent"])
              for x in cal.values())
    return ("Switch intervals were the support intervals of each switch at a LOD drop chosen separately for the "
            "edge on the identical side and the edge on the divergent side, the smallest from "
            f"{K.SUPPORT_LOD:g} to {K.SUPPORT_LOD_MAX:g} in steps of {K.SUPPORT_LOD_STEP:g} that left at most "
            f"{(1 - K.INTERVAL_COVERAGE) / 2:.1%} of half of the planted crossovers beyond it"
            + (", and pairs whose planted crossovers differed got drops of their own" if own else "")
            + f". On the other half the intervals held {_pct(run['coverage'])} (95% interval "
            f"{_pct(run['coverage_lo'])} to {_pct(run['coverage_hi'])})"
            + (f" and {_pct(run['coverage_min'])} to {_pct(run['coverage_max'])} in single pairs"
               if len(cal) > 1 and np.isfinite(run["coverage_min"]) else "")
            + (f", short of the {K.INTERVAL_COVERAGE:.0%} target" if run["short_of_target"] else "") + ".")


def _calibrated(run, called: dict, junctions: dict, lmin: int) -> tuple[dict, dict]:
    """The LOD drops of each called pair's switch intervals, one per edge (power.calibrate), logged; then its
    switches at those drops with the core beside them (power.switch_intervals), one pair's whole result in
    memory at a time. Returns power.calibrate's ({pair: calibration}, run calibration); the results' switch
    tables are replaced."""
    cal, whole_run = power.calibrate(junctions)
    c = whole_run
    core = f"the {K.SUPPORT_LOD:g}-LOD core holds {c['coverage_core']:.3f}"
    if np.isfinite(c["miss_identical"]):
        core = (f"{c['miss_identical']:.1%} lie beyond its edge on the identical side and {c['miss_divergent']:.1%} "
                f"beyond the edge on the divergent side; {core}")
    if c["calibration"] == power.NOT_CALIBRATED:
        run.log.info(f"switch intervals: not calibrated (fewer than {K.CALIBRATION_MIN_JUNCTIONS} found planted "
                     f"junctions in each half), {_drops(c)}; it holds {c['coverage']:.3f} of "
                     f"{c['n_measure']:,} found junctions, {core}" if c["n_measure"] else
                     f"switch intervals: not calibrated (no planted junction found), {_drops(c)}")
    else:
        tail = (1 - K.INTERVAL_COVERAGE) / 2
        short = "" if c["reached"] else (f" (up to LOD drop {K.SUPPORT_LOD_MAX:g}, the most allowed, more than "
                                         f"{tail:.1%} lie beyond an edge)")
        sides = [e for e in power.EDGES if c[f"pairs_differ_p_{e}"] < K.CALIBRATION_DIFFER_P / len(power.EDGES)]
        run.log.debug(f"switch interval calibration: {_drops(c)} for the run, the smallest leaving at most "
                      f"{tail:.1%} of {c['n_choose']:,} planted junctions beyond each edge{short}; pairs "
                      + (f"differ on the {' and the '.join(sides)} side" if sides else "do not differ")
                      + f" (chi-square P {c['pairs_differ_p_identical']:.2g} on the identical side, "
                      f"{c['pairs_differ_p_divergent']:.2g} on the divergent side)")
        for name, x in cal.items():
            n = f"{x['n_choose']:,} planted junctions per half"
            if x["calibration"] == power.PAIR:
                how = f"its own {_drops(x)} where it differs from the other pairs"
            elif x["calibration"] == power.AT_LEAST_RUN:
                how = f"{_drops(x)}, the larger of the run's and its own where the pairs differ ({n})"
            elif x["calibration"] == power.TOO_FEW:
                how = f"the run's {_drops(x)} ({n}, too few to estimate its own)"
            else:
                continue
            run.log.debug(f"switch intervals of {name}: {how}; on {x['n_measure']:,} others they hold "
                          f"{x['coverage']:.3f}, the core {x['coverage_core']:.3f}")
        spread = (f"; {c['coverage_min']:.3f}-{c['coverage_max']:.3f} in single pairs" if len(cal) > 1 else "")
        run.log.debug(f"switch intervals as written hold {c['coverage']:.3f} ({c['coverage_lo']:.3f}-"
                      f"{c['coverage_hi']:.3f}) of {c['n_measure']:,} planted junctions not used to choose them"
                      f"{spread}: {core}")
        run.log.info(f"switch intervals: {_drops(c)} for the run; they hold {_pct(c['coverage'])} "
                     f"({_pct(c['coverage_lo'])}-{_pct(c['coverage_hi'])}) of the planted crossovers not used to "
                     "choose them" + (f", {_pct(c['coverage_min'])}-{_pct(c['coverage_max'])} in single pairs"
                                      if len(cal) > 1 else ""))
    said = _shortfall(cal, whole_run) if cal else ""
    if said:
        run.log.warning(said)
    for name, r in called.items():
        whole = _load(_pair_path(run, name))
        r.switches = power.switch_intervals(whole.units, r.blocks, r.switches, lmin, cal[name]["drop_identical"],
                                            cal[name]["drop_divergent"])
        del whole
    return cal, whole_run


PLANTED_COLUMNS = ["pair", "chrom", "pos", "source", "identical_side", "detectable", "found", "use", "start",
                   "end", "core_start", "core_end"]


def _planted_table(junctions: dict, cal: dict) -> pd.DataFrame:
    """One row per detectable planted junction of every called pair (PLANTED_COLUMNS), the junctions behind
    the recall (one that joins two places of one state can show nothing and is only counted, in power.tsv):
    found ones with the start, end of their switch at the pair's drops (the edge on the junction's identical
    side at drop_identical) and its core."""
    parts = []
    for name, jt in junctions.items():
        if not len(jt) or name not in cal:
            continue
        a, b = power.at_drops(jt, cal[name]["drop_identical"], cal[name]["drop_divergent"])
        use = np.where(jt["half"].to_numpy() == 0, "choose", "measure") \
            if cal[name]["calibration"] != "not calibrated" else np.full(len(jt), "measure")
        found = jt["found"].to_numpy(bool)
        parts.append(pd.DataFrame({
            "pair": name, "chrom": jt["chrom"].astype(str).to_numpy(), "pos": jt["pos"].to_numpy(np.int64),
            "source": jt["source"].to_numpy(np.int64),
            "identical_side": jt["identical_side"].to_numpy(), "detectable": jt["detectable"].to_numpy(bool),
            "found": found, "use": use, "start": pd.array(np.where(found, a, 0), dtype="Int64"),
            "end": pd.array(np.where(found, b, 0), dtype="Int64"),
            "core_start": pd.array(jt["core_start"], dtype="Int64"),
            "core_end": pd.array(jt["core_end"], dtype="Int64")}))
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in PLANTED_COLUMNS})
    df = pd.concat(parts, ignore_index=True)
    df = df[df["detectable"].to_numpy(bool)].reset_index(drop=True)
    df.loc[~df["found"], ["start", "end"]] = pd.NA
    return df[PLANTED_COLUMNS]


def _evidence(work: str, name: str, res) -> None:
    """work/pair.<X>__<Y>.npz: SNV differences (reference, 0-based) and callable intervals per chromosome."""
    by = {}
    for u in res.units:
        by.setdefault(u.chrom, []).append(u)
    d = {}
    for c, us in by.items():
        pos = np.concatenate([np.asarray(_to_ref(u), dtype=np.int64) for u in us])
        cs = np.concatenate([u.starts for u in us]).astype(np.int64)
        ce = np.concatenate([u.ends for u in us]).astype(np.int64)
        o = np.argsort(cs, kind="stable")
        d[f"{c}|pos"], d[f"{c}|cs"], d[f"{c}|ce"] = np.unique(pos), cs[o], ce[o]
    x, y = name.split("|")
    path = os.path.join(work, f"pair.{_safe(x)}__{_safe(y)}.npz")
    np.savez_compressed(path + ".tmp.npz", **d)
    os.replace(path + ".tmp.npz", path)


def _to_ref(u):
    from .caller import to_ref
    return to_ref(u.u, u.starts, u.cum) if u.u.size else np.zeros(0, dtype=np.int64)


# ---------------------------------------------------------------- outputs

def _key(name: str) -> tuple[str, str]:
    x, y = name.split("|")
    return x, y


def _status(r) -> str:
    """called; uncertain (called, with --call-uncertain, although the caller cannot tell: PairResult.status
    "uncertain"); cannot tell (not called, and the caller cannot tell: params["cannot_tell"]); not called."""
    cannot = bool(r.params.get("cannot_tell"))
    if r.called:
        return "uncertain" if getattr(r, "status", "") == "uncertain" or cannot else "called"
    return "cannot tell" if cannot else "not called"


def _interval_header(cal: dict, run: dict) -> str:
    """What start, end and core_start, core_end of a run's switches and events are, with their coverage."""
    if not cal:
        return "start, end: the switch interval; core_start, core_end: its most likely part"
    short = f"; short of the {K.INTERVAL_COVERAGE:.0%} target" if run["short_of_target"] else ""
    if run["calibration"] == power.NOT_CALIBRATED:
        drop = (f"LOD drop {K.SUPPORT_LOD_FALLBACK:g} on both sides (not calibrated: fewer than "
                f"{K.CALIBRATION_MIN_JUNCTIONS} found planted junctions in each half)")
        held = f"holding {run['coverage']:.3f} of the found planted junctions{short}"
    else:
        own = {(x["drop_identical"], x["drop_divergent"]) for x in cal.values()}
        drop = (f"the LOD drops calibrated on planted crossovers (power.tsv, work/planted.tsv) to hold "
                f"{K.INTERVAL_COVERAGE:.0%} of their junctions, one per edge with at most "
                f"{(1 - K.INTERVAL_COVERAGE) / 2:.1%} beyond each ("
                + (_drops(run) if own == {(run["drop_identical"], run["drop_divergent"])} else "by pair, pairs.tsv")
                + ("" if not _limit_sides(cal) else f"; {K.SUPPORT_LOD_MAX:g} is the most allowed") + ")")
        spread = (f", {run['coverage_min']:.3f}-{run['coverage_max']:.3f} in single pairs" if len(cal) > 1 else "")
        below = _below(cal, run, share=lambda x: f"{x:.3f}")
        held = (f"holding {run['coverage']:.3f} ({run['coverage_lo']:.3f}-{run['coverage_hi']:.3f}) of the planted "
                f"junctions they were not chosen on{spread}, {run['miss_identical']:.3f} missed on the identical "
                f"side and {run['miss_divergent']:.3f} on the divergent side{short}"
                + (f"; below the target: {below}" if below else ""))
    return (f"start, end: the switch interval at {drop}, {held}; core_start, core_end: its most likely part, the "
            f"{K.SUPPORT_LOD:g}-LOD interval, holding {run['coverage_core']:.3f}; uncertain: shown by a pair called "
            "with --call-uncertain")


def _rewrite_first_line(path: str, line: str) -> None:
    """Replace the first line of a text file, streaming the rest."""
    with open(path) as src, open(path + ".tmp", "w") as dst:
        src.readline()
        dst.write(line + "\n")
        for x in src:
            dst.write(x)
    os.replace(path + ".tmp", path)


def _pair_table(plist, results, ev, status: dict, cal: dict) -> pd.DataFrame:
    shown = pd.Series([p for ps in ev["pairs"].astype(str).str.split(",") for p in ps], dtype=object).value_counts() \
        if len(ev) else pd.Series(dtype=np.int64)
    rows = []
    for x, y, kind in plist:
        name = f"{x}|{y}"
        r = results[name]
        p = r.params
        rate = p.get("lam") or [np.nan, np.nan]            # observed SNV rates of identical, divergent blocks
        c = cal.get(name, {})
        rows.append(dict(pair=name, x=x, y=y, type=kind, status=status[name], called=bool(r.called),
                         reason=r.reason or "", note=r.note or "", callable=p.get("callable", ""),
                         callable_bp=int(p.get("callable_bp", 0)), markers=int(p.get("markers", 0)),
                         mosaic_lod=p.get("mosaic_lod"), n_eff=p.get("n_eff"), stretches=p.get("stretches"),
                         valley=p.get("v"), rate_i=rate[0], rate_d=rate[1], fold=p.get("fold"),
                         fold_lo=p.get("fold_lo"), fold_hi=p.get("fold_hi"), rho=p.get("rho"),
                         flagged=int(p.get("flagged") or 0), precision_lo=p.get("precision_lo"),
                         precision_hi=p.get("precision_hi"), classes=p.get("classes"),
                         drop_identical=c.get("drop_identical"), drop_divergent=c.get("drop_divergent"),
                         calibration=c.get("calibration"), coverage=c.get("coverage"),
                         coverage_core=c.get("coverage_core"), blocks=len(r.blocks), switches=len(r.switches),
                         events=int(shown.get(name, 0))))
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def _write_tsv(df: pd.DataFrame, path: str, comments: list[str] = ()) -> None:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path + ".tmp", "wt") as fh:
        for c in comments:
            fh.write(f"# {c}\n")
        df.to_csv(fh, sep="\t", index=False, na_rep="NA", float_format="%.6g", lineterminator="\n")
    os.replace(path + ".tmp", path)


def _report(run, outdir: str, features, window) -> None:
    try:
        rp = importlib.import_module("xocall.report.pipeline")
    except ModuleNotFoundError as e:
        if e.name in ("xocall.report", "xocall.report.pipeline"):
            run.log.info("the report step is not part of this installation: landscape, summary and figure not made")
            return
        raise
    rp.build(outdir, features or None, **({"window": window} if window else {}))


def main(args) -> int:
    run = Run(args.outdir, "genomes", args.verbose)
    log = run.log
    if args.threads < 1:
        raise SystemExit("xocall genomes: -t needs at least 1 thread")
    for opt, v in (("--mu", args.mu), ("--rec-rate", args.rec_rate), ("--min-block", args.min_block)):
        if v is not None and not v > 0:
            raise SystemExit(f"xocall genomes: {opt} must be above 0")
    if args.map and args.rec_rate:
        raise SystemExit("xocall genomes: give --rec-rate or --map, not both")
    ref_fa = os.path.abspath(args.ref)
    sizes = refs.read_fai(ref_fa)
    chroms = refs.select_chroms(sizes, args.chroms.split(",") if args.chroms else None)
    chrom_sizes = {c: sizes[c] for c in chroms}
    lines = _lines(args)
    log.info(f"{len(lines)} line(s): {', '.join(s.name for s in lines)}; {len(chroms)} chromosome(s), "
             f"{sum(chrom_sizes.values()) / 1e6:.1f} Mb")
    notes = []

    rec_rate, rec_source, cm_map = args.rec_rate, ("option" if args.rec_rate else None), None
    if args.map:
        cm_map, rec_rate = rec_rate_from_run(args.map)
        rec_source = f"map {os.path.abspath(args.map)}: {cm_map:.4g} cM/Mb"
        log.info(f"recombination rate from {args.map}: {cm_map:.3g} cM/Mb = {rec_rate:.3g} per bp per meiosis")
    if args.min_block:
        lmin, lmin_source = int(args.min_block), "option"
    else:
        q = gene_length_quantile(args.features, chroms) if args.features else None
        if q is not None:
            lmin, lmin_source = q, f"{K.GENE_LENGTH_QUANTILE:.0%} quantile of gene length (--features)"
        else:
            lmin, lmin_source = K.MIN_BLOCK_BP, "default"
    log.info(f"minimum block: {lmin:,} bp ({lmin_source})")

    mem = _Memory(log)
    mask_bed, mask = _build_mask(run, ref_fa, chroms, args.mask)
    tracks, lines, phased, vcf_info = _tracks(run, ref_fa, lines, chroms, chrom_sizes, mask_bed, mask, args.threads)
    mem.end("tracks")
    for level, text, note in _vcf_notes(vcf_info, phased):
        getattr(log, level)(text)
        if note:
            notes.append(text)
    if vcf_info and all(vcf_info.get(s.name, {}).get("mode") == "unphased" for s in lines):
        raise SystemExit("xocall genomes: every line given is a heterozygous VCF column without phase, so no two "
                         "haplotypes can be compared; give phased genotypes (0|1), haplotype assemblies or the reads")
    if phased:
        log.info(f"lines and haplotypes: {', '.join(s.name for s in lines)}")
    names = [s.name for s in lines]
    haplotypes = names + [REF]
    if len(haplotypes) > K.MAX_ALL_PAIRS_HAPLOTYPES:
        notes.append(f"{len(haplotypes)} haplotypes, more than {K.MAX_ALL_PAIRS_HAPLOTYPES}: each line was compared "
                     "with the reference only, so a crossover gets a lineage only where every line that does not "
                     "show it is identical to the reference on both sides; the others stay unresolved. Two close "
                     "crossovers in one line can cancel in its pair with the reference and leave one event with a "
                     "wrong lineage")
        log.info(notes[-1])
    plist = pair_list(lines, phased)
    results = _call_pairs(run, plist, tracks, chroms, lmin, args.threads, mem, args.call_uncertain)
    called = {n: r for n, r in results.items() if r.called}
    log.info(f"pairs called: {len(called)} of {len(results)}")
    for n, r in results.items():
        if not r.called:
            notes.append(f"pair {n} not called: {r.reason}")
            log.info(notes[-1])
            continue
        if r.note:
            notes.append(f"pair {n}: {r.note}")
        doubt = _many_levels(r)
        if doubt:
            notes.append(f"pair {n}: {doubt}")
            log.warning(notes[-1])
    status = {n: _status(r) for n, r in results.items()}
    unsure = [n for n in results if status[n] == "uncertain"]
    if unsure:
        notes.append(UNCERTAIN.format(n=len(unsure), pairs=", ".join(unsure)))
        log.warning(notes[-1])
    untold = [n for n in results if status[n] == "cannot tell"]
    if untold:
        notes.append(f"{len(untold)} pair(s) not called because the caller cannot tell whether they are mosaics "
                     "(reasons in pairs.tsv). For a reference in short pieces, --call-uncertain calls them if the "
                     "lines belong to one interbreeding population; for a low contrast it risks taking a region of "
                     "low diversity, or the rest of an introgressed genome, for identity and calling every boundary "
                     "a crossover")
        log.info(notes[-1])
    assumed = any(r.params.get("callable") == "assumed" for r in results.values())
    if assumed:
        notes.append("callable bases were assumed, not measured (a VCF of variant sites only): every base outside "
                     "the mask counts as callable")
    mem.end("pairs")

    # planted crossovers: power, and the LOD drop of each pair's switch intervals
    pw, junctions, planting = _power(run, called, lmin, args.threads, mem)
    _write_tsv(pw, layout.place(run.outdir, "power.tsv"), [
        f"found: a new switch less than the {lmin:,}-bp minimum block from the planted junction (new: the pair's "
        "own call of the two joined units has no switch of the same orientation with an overlapping support "
        f"interval there); interval_coverage: found junctions inside the {K.SUPPORT_LOD:g}-LOD core interval of "
        "that switch (the calibrated interval: pairs.tsv coverage); _lo, _hi: exact binomial (Clopper-Pearson) "
        f"{K.RECALL_CONFIDENCE:.0%} intervals",
        f"rows: each pair planted in rounds until {K.POWER_DETECTABLE:,} plantings joined two states (at most "
        f"{K.POWER_PLANTS_MAX:,} plantings), each round shared among its sequences by callable length (rounded at "
        f"random); one row per pair and sequence given at least {K.POWER_ROW_MIN} (scope {power.SEQUENCE}), one "
        f"per pair for its other sequences together (chrom {power.OTHER}, scope {power.OTHERS}), and last the "
        f"whole run (pair and chrom {power.ALL}, scope {power.RUN_SCOPE}): counts summed, recall and recall_any "
        "weighting each pair by its callable bases (times the share of its plantings that join two states), "
        "with a Korn-Graubard interval; n_planted: plantings with at least the minimum block on each side; "
        "n_planted_any: plantings anywhere"])
    if len(pw):
        r = pw.iloc[-1]
        log.info(f"planted crossovers: recall {r['recall']:.3f} ({r['recall_lo']:.3f}-{r['recall_hi']:.3f}) with at "
                 f"least the minimum block on each side ({int(r['n_detectable']):,} detectable), "
                 f"{r['recall_any']:.3f} ({r['recall_any_lo']:.3f}-{r['recall_any_hi']:.3f}) anywhere "
                 f"({int(r['n_detectable_any']):,} detectable), each pair weighted by its callable bases; "
                 f"{K.SUPPORT_LOD:g}-LOD core intervals hold {r['interval_coverage']:.3f} "
                 f"({r['interval_coverage_lo']:.3f}-{r['interval_coverage_hi']:.3f}) of the found junctions")
        log.debug("planted per pair: " + "; ".join(
            f"{n} {x['planted']:,} in {x['rounds']} round(s), {x['detectable']:,} detectable"
            for n, x in planting.items()))
    short = _planting_short(planting)
    if short:
        notes.append(short)
        log.warning(short)
    cal, cal_run = _calibrated(run, called, junctions, lmin)
    if cal and _shortfall(cal, cal_run):
        notes.append(_shortfall(cal, cal_run))
    _write_tsv(_planted_table(junctions, cal), os.path.join(run.work, "planted.tsv"), [
        f"{model.TSV_HEADER[2:]}; every planted junction of the recall: two callable places of one pair, each at "
        "least the minimum block from a block edge and of different states, joined and called again with the "
        "pair's fit (power.tsv; plantings that join two places of one state are only counted there)",
        "pos: the junction (its first right-hand base, on the left place's reference coordinates); source: the "
        "reference position of that base in the right-hand piece; start, end, core_start, core_end are in chimera "
        "coordinates: the reference left of pos, the reference minus (source - pos) from pos on",
        "identical_side: the side whose state is identical; found: a new switch less than the minimum block "
        "away; start, end: that switch's interval at the pair's LOD drops (pairs.tsv: drop_identical for the edge "
        f"on the identical side, drop_divergent for the other); core_start, core_end: its {K.SUPPORT_LOD:g}-LOD "
        "core; use: choose (used to choose the LOD drops) or measure (used to measure the coverage)"])
    del junctions
    mem.end("power")

    # distinct events
    keys = {n: _key(n) for n in called}
    ev, psw = events.merge_events({keys[n]: r.switches for n, r in called.items()}, haplotypes, lmin,
                                  blocks_by_pair={keys[n]: r.blocks for n, r in called.items()}, members=True)
    mirrored = _phase_switches(psw, phased, lmin)
    for col, ids in mirrored.items():
        ev.loc[ev["event_id"].isin(ids), "filter"] = PHASE_SWITCH
        a, b = phased[col]
        notes.append(f"{len(ids):,} event(s) look like switch errors in the phasing of {col}, not crossovers: {a} "
                     f"and {b} switch at one place in opposite directions against the same genome. They are "
                     f"flagged {PHASE_SWITCH} and left out of the rates")
        log.warning(notes[-1])
    n_pass = int((ev["filter"] == "PASS").sum())
    n_lin = int(((ev["filter"] == "PASS") & (ev["lineage"] != events.UNRESOLVED)).sum())
    why = ev.loc[ev["lineage"] == events.UNRESOLVED, "unresolved_reason"].value_counts()
    why = {r: int(why.get(r, 0)) for r in events.REASONS}
    told = ", ".join(f"{why[r]:,} {r}" for r in events.REASONS
                     if why[r] and r not in (events.NO_SPLIT, events.DOUBTFUL))
    n_phase = int((ev["filter"] == PHASE_SWITCH).sum())
    n_mid = int((ev["filter"] == K.INTERMEDIATE).sum())
    n_bad = len(ev) - n_pass - n_phase - n_mid
    log.info(f"{len(ev):,} distinct crossovers ({n_pass:,} PASS, {n_bad:,} {events.INCONSISTENT}"
             + (f", {n_mid:,} {K.INTERMEDIATE}" if n_mid else "")
             + (f", {n_phase:,} {PHASE_SWITCH}" if n_phase else "") + "); "
             f"{n_lin:,} assigned to one lineage, {n_pass - n_lin:,} unresolved" + (f" ({told})" if told else "")
             + (f"; an event whose {events.APART} may be two close crossovers counted as one" if why[events.APART]
                else "")
             + f"; switches of different pairs less than {lmin:,} bp apart joined when they fit one split")
    shown_by = ev["pairs"].astype(str).str.split(",")
    ev["uncertain"] = shown_by.map(lambda ps: any(p in unsure for p in ps)).astype(bool) if len(ev) else \
        pd.Series(dtype=bool)
    head = _interval_header(cal, cal_run)
    model.write_crossovers(ev, run.outdir)
    _rewrite_first_line(os.path.join(run.outdir, "crossovers.tsv"), layout.point(f"{model.TSV_HEADER}; {head}"))
    _write_tsv(psw, layout.place(run.outdir, "switches.tsv.gz"), [
        f"{model.TSV_HEADER[2:]}; {head}", "the switches of every called pair; event_id: the distinct crossover "
        f"each joined (crossovers.tsv); prob: the chance that its two blocks are of the states called; filter: PASS or "
        f"{K.INTERMEDIATE} (prob below 0.5: the identical block may owe its few SNVs to older ancestry)"])
    mem.end("events")

    # evidence, blocks, clock and exposure, one pair's whole result in memory at a time
    bl = [r.blocks.assign(pair=n) for n, r in called.items() if len(r.blocks)]
    blocks = pd.concat(bl, ignore_index=True).reindex(columns=BLOCK_FILE_COLUMNS) if bl else \
        pd.DataFrame({c: pd.Series(dtype=object) for c in BLOCK_FILE_COLUMNS})
    _write_tsv(blocks, layout.place(run.outdir, "blocks.tsv.gz"), [model.TSV_HEADER[2:]])
    del bl, blocks
    expo = model.Exposure(chrom_sizes)
    per, trs = {}, []
    core = psw.assign(start=psw["core_start"], end=psw["core_end"])     # tract cores keep the 1.5-LOD intervals
    for n, r in called.items():
        whole = _load(_pair_path(run, n))
        _evidence(run.work, n, whole)
        trs.append(clock.tracts({keys[n]: r.blocks}, args.mu, rec_rate, lmin, switches=core,
                                units={keys[n]: whole.units}))
        for c in dict.fromkeys(u.chrom for u in whole.units):
            us = [u for u in whole.units if u.chrom == c]
            old = per.get(c, (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)))
            per[c] = merge_iv(np.concatenate([old[0]] + [u.starts for u in us]),
                              np.concatenate([old[1]] + [u.ends for u in us]))
        del whole
    tr = pd.concat(trs, ignore_index=True) if trs else clock.tracts({}, args.mu, rec_rate, lmin)
    _write_tsv(tr, layout.place(run.outdir, "tracts.tsv"), [
        model.TSV_HEADER[2:],
        "tracts: identical blocks; extent = the minimum block plus the reference length of what the block holds "
        "beyond it; switch_ends = ends that are "
        "switches (2 = interior; fewer = cut by a unit end: a chromosome end, an alignment break or a stretch "
        "the pair could not compare); left_event, right_event = the distinct crossovers at the two ends",
        "core: where a tract's state is established (between the support intervals of its switches), less the "
        "minimum block at a cut end; core_snv, core_callable: its SNVs and callable bases",
        "ages under the pairwise SMC: age_mut = core_snv / (2 x core_callable); age_mut_gen = age_mut / mu; "
        f"age_rec_gen = 1 / (2 r (extent - {lmin} bp minimum block)) for interior tracts (cut tracts are "
        f"censored: no age), with its central {K.CLOCK_CONFIDENCE:.0%} interval; selfing lowers the effective "
        "rate r_e, so tracts are longer and these ages are too young by r_e / r",
        "clock_snvs: core_snv / core_callable x the stretch at risk of a breakpoint, extent - "
        f"{lmin} x (2 - switch_ends / 2); summed in clock.tsv"])
    ck = clock.summary(tr, ev, lmin)
    _write_tsv(ck, layout.place(run.outdir, "clock.tsv"), [
        "breakpoints: PASS distinct crossovers the pair shows. breakpoints_per_snv = clock_breakpoints / "
        "clock_snvs, an estimate of r / mu under the pairwise SMC (r_e / mu under selfing) needing neither rate: "
        "each tract counts switch_ends / 2 breakpoints, cut tracts enter as censored observations; "
        f"{K.CLOCK_CONFIDENCE:.0%} interval by the delta method, normal on the log scale; divergent stretches "
        "shorter than the minimum block are absorbed into identical tracts and make it read low",
        "all: every pair's tracts, a tract shared by descent (the same two end events in several pairs) counted "
        "once, tracts cut by a unit end counted per pair",
        "exp_cv, exp_ks_p: interior tract extents less the minimum block against one exponential (cv 1)"])
    for c, (s, e) in per.items():
        expo.add(c, s, e, weight=1.0)
    expo.save(os.path.join(run.work, "exposure.npz"))
    model.write_nocall(expo, run.outdir, NOCALL_REASON)
    pt = _pair_table(plist, results, ev, status, cal)
    _write_tsv(pt, layout.place(run.outdir, "pairs.tsv"), [
        "every pair compared; status: called, uncertain (called with --call-uncertain although the caller cannot "
        "tell it from genomes that share no recent ancestry), cannot tell (not called for that reason) or not "
        "called; reason: why not called, or for an uncertain pair why the caller cannot tell; note: a caution on a "
        "called pair",
        "callable_bp, markers: its callable bases and SNV differences; mosaic_lod: the evidence that the pair is a "
        "mosaic of identical and divergent stretches (two window-rate components against one, in LOD units, at "
        f"n_eff independent windows; a pair is called only from LOD {K.MOSAIC_MIN_LOD:g}; NA where it was not "
        "computed); stretches: the fewest stretches of one state that explain its blocks",
        "valley: the SNV rate per bp where the identical and divergent components cross; rate_i, rate_d: the "
        "observed SNV rates of its identical and divergent blocks; fold, fold_lo, fold_hi: how many times higher "
        f"the SNV rate of its high-rate stretches is than that of its low-rate ones, with its "
        f"{K.CONTRAST_CONFIDENCE:.0%} interval (fold_lo below {K.MIN_FOLD:g}: cannot tell); where fold_hi is NA "
        "the low-rate class holds too few SNVs to measure its rate, and fold, fold_lo give the least the contrast "
        "can be; "
        f"rho: switches per callable bp; flagged: its switches with filter {K.INTERMEDIATE}; "
        "precision_lo, precision_hi: the share of the others expected to lie between recent shared ancestry and none "
        f"is between about these two; {RANGE_CHECK}; "
        "classes: SNV-rate classes per state; "
        "events: the distinct crossovers the pair shows",
        "drop_identical, drop_divergent: the LOD drops of the edges of its switch intervals on the identical and "
        f"on the divergent side, each the smallest leaving at most {(1 - K.INTERVAL_COVERAGE) / 2:.1%} of planted "
        f"crossovers beyond it, at most {K.SUPPORT_LOD_MAX:g}; calibration: '{power.RUN}' (chosen on half of the "
        f"run's planted crossovers and checked on the other half), '{power.PAIR}' (chosen on half of its own, on an "
        f"edge where it differs from the other pairs), '{power.AT_LEAST_RUN}' (on an edge where the pairs differ, "
        f"the larger of the run's and its own: fewer than {K.CALIBRATION_MIN_JUNCTIONS} of its own per half), "
        f"'{power.TOO_FEW}' (fewer than {K.CALIBRATION_MIN_OWN} per half, where the pairs differ) or "
        f"'{power.NOT_CALIBRATED}' (too few planted crossovers in the run: drop {K.SUPPORT_LOD_FALLBACK:g}); "
        "coverage, coverage_core: the share of its planted crossovers not used to choose the drops that the "
        f"interval and the {K.SUPPORT_LOD:g}-LOD core hold"])
    del per, trs
    mem.end("outputs")

    sidecars = {}
    for s in lines:
        side = os.path.join(run.work, "aln", f"{_safe(s.name)}.paf.json")
        if s.kind == "fasta" and os.path.exists(side):
            with open(side) as fh:
                sidecars[s.name] = json.load(fh)
    keep = ("lam", "rho", "v", "callable_bp", "markers", "n_units", "bimodal", "mosaic_lod", "n_eff", "tau_max",
            "mosaic_lod_min", "cannot_tell", "stretches", "fold", "fold_lo", "fold_hi", "fold_at_least", "ashman_d",
            "mixture_log10_means", "mixture_sds", "mixture_weights", "lod", "callable", "cause", "low_runs",
            "identical_n50", "divergent_n50", "identical_in_blocks", "divergent_in_blocks", "ancestry", "flagged",
            "precision_lo", "precision_hi", "classes")
    extra = dict(min_block=lmin, min_block_source=lmin_source, callable="assumed" if assumed else
                 "measured", mu=args.mu, rec_rate=rec_rate, rec_rate_source=rec_source, map_cm_per_mb=cm_map,
                 haplotypes=haplotypes, n_events=len(ev), n_pass=n_pass, n_lineage=n_lin,
                 n_pass_unresolved=n_pass - n_lin, n_unresolved_by_reason=why,
                 pairs={n: {k: r.params.get(k) for k in keep} | {"called": r.called, "status": status[n],
                                                                   "reason": r.reason or "", "note": r.note or ""}
                        for n, r in results.items()},
                 call_uncertain=bool(args.call_uncertain), calibration=cal, calibration_run=cal_run,
                 methods_intervals=f"{_methods(cal, cal_run)} {_methods_filter(called)}" if cal else None,
                 interval_coverage_target=K.INTERVAL_COVERAGE, support_lod_core=K.SUPPORT_LOD,
                 alignments=sidecars, mask=os.path.abspath(args.mask) if args.mask else None,
                 power_detectable=K.POWER_DETECTABLE, power_plants_max=K.POWER_PLANTS_MAX, planting=planting,
                 caller_model=K.CALLER_MODEL, expected_real=_run_real(called),
                 peak_memory_mb=mem.stages)
    inputs = [ref_fa] + [os.path.abspath(f) for s in lines for f in s.files] + \
        ([os.path.abspath(args.mask)] if args.mask else []) + [os.path.abspath(f) for f in (args.features or [])]
    meta = model.RunMeta(design="genomes", cross=None, n_units=len(called), meioses_per_unit=None,
                         rate_unit=RATE_UNIT, chrom_sizes=chrom_sizes, inputs=inputs, tools=dict(run.tools),
                         notes=notes, extra=extra)
    model.write_meta(meta, run.outdir)
    _report(run, run.outdir, args.features, args.window)
    mem.end("report", last=True)
    log.info(f"done: {n_pass:,} distinct crossovers in {os.path.join(args.outdir, 'crossovers.tsv')}")
    return 0
