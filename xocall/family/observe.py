"""Observations for the family caller: allele read counts per site and sample, one chromosome at a time.

Positions are 0-based in memory (VCF POS and SAM positions are 1-based in the files).
"""
import bisect
import os
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pysam
from scipy import sparse

from .. import constants
from ..run import find_exe
from . import _constants as fc

_ROWS = 20_000             # VCF records parsed per batch
_FLUSH = 2_000_000         # read bases buffered before they are summed into counts
_PRUNE = 100_000           # reads between two clean-ups of the mates still waited for
_SKIP_FLAGS = 0x4 | 0x100 | 0x200 | 0x400 | 0x800     # unmapped, secondary, failed QC, duplicate, supplementary


@dataclass
class Obs:
    """Allele read counts of one chromosome. ad_ref and ad_alt are (sites, samples) int32. A genotype
    without allele depths counts as constants.GT_PSEUDO_DEPTH reads split by the genotype.
    skipped: records or reads left out, by reason. ploidy: per sample, the largest number of alleles in
    any called genotype (1 = haploid; 2 when no genotype was given). gt_only: no record of the chromosome
    gives allele depths, so every count stands for a genotype call. called: None, or (sites, samples)
    bool for a file that mixes the two: True where a genotype came without allele depths, so that the
    counts there stand for a call and not for reads.
    From barcoded_counts the two matrices are scipy.sparse CSC when dense ones would exceed
    _constants.DENSE_COUNTS_BYTES."""
    chrom: str
    pos: np.ndarray
    ref: np.ndarray
    alt: np.ndarray
    ad_ref: np.ndarray
    ad_alt: np.ndarray
    samples: list
    skipped: dict = field(default_factory=dict)
    ploidy: np.ndarray | None = None
    gt_only: bool = False
    called: np.ndarray | None = None

    def __post_init__(self):
        if self.ploidy is None:
            self.ploidy = np.full(len(self.samples), 2, dtype=np.int8)


def _empty(chrom: str, samples: list, skipped: dict | None = None) -> Obs:
    z = np.zeros((0, len(samples)), dtype=np.int32)
    return Obs(chrom, np.zeros(0, dtype=np.int64), np.zeros(0, dtype="U1"), np.zeros(0, dtype="U1"), z, z.copy(),
               list(samples), dict(skipped or {"multiallelic": 0, "not_snv": 0}))


_PLACEHOLDER = r",<(?:\*|NON_REF)>$"


def _gt_counts(gt: str) -> tuple[int, int, int]:
    """(reference reads, alternative reads, ploidy) that stand for one genotype string; a genotype with
    a missing or third allele gives no reads."""
    alleles = gt.replace("|", "/").split("/")
    if not alleles or any(a not in ("0", "1") for a in alleles):
        return 0, 0, 0
    per = constants.GT_PSEUDO_DEPTH / len(alleles)
    n_alt = sum(a == "1" for a in alleles)
    return int(round(per * (len(alleles) - n_alt))), int(round(per * n_alt)), len(alleles)


def read_vcf_chrom(vcf: str, chrom: str, samples: list[str]) -> Obs:
    """Allele counts of the biallelic single-nucleotide variants of one chromosome for the given sample
    columns (in the given order). Counts come from FORMAT/AD; where AD is absent or missing, from the
    genotype, and such cells are marked in Obs.called when other cells of the chromosome have depths
    (Obs.gt_only when none has). A placeholder for "any other allele" after the real one (<*> of bcftools
    mpileup, <NON_REF> of gVCFs) is ignored. Other records are counted in Obs.skipped ('multiallelic',
    'not_snv') and left out."""
    if not os.path.isfile(vcf):
        raise SystemExit(f"xocall: file not found: {vcf}")
    samples = list(samples)
    with pysam.VariantFile(vcf) as vf:
        cols = set(vf.header.samples)
        contigs = set(vf.header.contigs)
        formats = set(vf.header.formats)
    missing = [s for s in samples if s not in cols]
    if missing:
        raise SystemExit(f"xocall: sample '{missing[0]}' is not a column of {vcf}; check the sample names "
                         "in the sample sheet against the VCF header (bcftools query -l)")
    has_gt, has_ad = "GT" in formats, "AD" in formats
    if not (has_gt or has_ad):
        raise SystemExit(f"xocall: {vcf} has neither genotypes (GT) nor allele depths (AD); "
                         "call variants with genotypes, e.g. bcftools mpileup -a AD | bcftools call -m")
    if not samples or (contigs and chrom not in contigs):
        return _empty(chrom, samples)
    n = len(samples)
    fmt = "%POS\t%REF\t%ALT" + ("[\t%GT]" if has_gt else "") + ("[\t%AD{0}][\t%AD{1}]" if has_ad else "") + "\n"
    indexed = os.path.exists(vcf + ".tbi") or os.path.exists(vcf + ".csi")
    cmd = [find_exe("bcftools"), "query", "-r" if indexed else "-t", chrom, "-s", ",".join(samples), "-f", fmt, vcf]
    gt_cols = list(range(3, 3 + n)) if has_gt else []
    ad0 = 3 + len(gt_cols)
    ad_cols = list(range(ad0, ad0 + 2 * n)) if has_ad else []
    dtype = {0: np.int64, 1: str, 2: str, **{c: "category" for c in gt_cols}, **{c: np.float32 for c in ad_cols}}
    skipped = {"multiallelic": 0, "not_snv": 0}
    parts, ploidy = [], np.zeros(n, dtype=np.int8)
    depths_seen = False                    # any allele depth given (a header may declare AD that no record has)
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        try:
            reader = pd.read_csv(proc.stdout, sep="\t", header=None, dtype=dtype, chunksize=_ROWS,
                                 na_values={c: ["."] for c in ad_cols}, keep_default_na=False)
            for df in reader:
                ref = df[1].str.upper().to_numpy(dtype=str)
                alt = df[2].str.upper().str.replace(_PLACEHOLDER, "", regex=True).to_numpy(dtype=str)
                multi = np.char.find(alt, ",") >= 0
                snv = np.isin(ref, list("ACGTN")) & np.isin(alt, list("ACGT"))
                skipped["multiallelic"] += int(multi.sum())
                skipped["not_snv"] += int((~multi & ~snv).sum())
                df = df[snv]
                if not len(df):
                    continue
                r = np.zeros((len(df), n), dtype=np.int32)
                a = np.zeros((len(df), n), dtype=np.int32)
                if has_gt:
                    for i, c in enumerate(gt_cols):
                        cat = df[c].cat
                        table = np.array([_gt_counts(str(g)) for g in cat.categories], dtype=np.int32).reshape(-1, 3)
                        code = cat.codes.to_numpy()
                        r[:, i], a[:, i] = table[code, 0], table[code, 1]
                        ploidy[i] = max(ploidy[i], table[np.unique(code), 2].max())
                call = (r + a) > 0                       # a genotype stands in for reads
                if has_ad:
                    ad = df[ad_cols].to_numpy(dtype=np.float32)
                    given = ~np.isnan(ad[:, :n])
                    depths_seen = depths_seen or bool(given.any())
                    r[given] = ad[:, :n][given]
                    a[given] = np.nan_to_num(ad[:, n:])[given]
                    call &= ~given
                parts.append((df[0].to_numpy() - 1, ref[snv], alt[snv], r, a, call))
        except pd.errors.EmptyDataError:
            pass
        finally:
            proc.stdout.close()
            code = proc.wait()
        if code != 0:
            err.seek(0)
            raise SystemExit(f"xocall: could not read {vcf} with bcftools:\n" +
                             err.read().decode(errors="replace").strip())
    if not parts:
        return _empty(chrom, samples, skipped)
    ploidy[ploidy == 0] = 2
    call = np.concatenate([p[5] for p in parts])
    return Obs(chrom, np.concatenate([p[0] for p in parts]).astype(np.int64), np.concatenate([p[1] for p in parts]),
               np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts]),
               np.concatenate([p[4] for p in parts]), samples, skipped, ploidy, gt_only=not depths_seen,
               called=call if depths_seen and call.any() else None)


def _sum_keys(keys: np.ndarray, counts: np.ndarray, new: list) -> tuple[np.ndarray, np.ndarray]:
    """Add the buffered keys to the running (sorted keys, counts)."""
    k, c = np.unique(np.asarray(new, dtype=np.int64), return_counts=True)
    if keys.size == 0:
        return k, c.astype(np.int64)
    allk = np.concatenate([keys, k])
    allc = np.concatenate([counts, c])
    uk, inv = np.unique(allk, return_inverse=True)
    return uk, np.bincount(inv, weights=allc, minlength=uk.size).astype(np.int64)


def barcoded_counts(bam: str, chrom: str, sites: pd.DataFrame, tag: str = "CB", ref_fa: str | None = None) -> Obs:
    """Allele counts per cell at the given sites of one chromosome, from one pass over a barcoded
    single-cell BAM. sites: columns chrom, pos (0-based), ref, alt. A read counts when it is a primary
    alignment with mapping quality >= constants.MIN_MAPQ, is not marked duplicate or failed, carries the
    cell tag, and shows the reference or the alternative base with quality >= _constants.MIN_BASEQ.
    A fragment counts once per site: where the two mates of a pair overlap, the site is taken from the
    mate that comes first in the file and skipped in the other. Duplicates are left to the flag in the
    BAM: reads that share a molecule tag (UMI) are not collapsed here, so run the duplicate marking of
    the single-cell pipeline first.
    Cells with fewer than _constants.MIN_CELL_SITES sites covered on this chromosome are dropped and
    counted in Obs.skipped['cells_dropped']; the cell list can therefore differ between chromosomes.
    The counts are dense int32 matrices unless they would exceed _constants.DENSE_COUNTS_BYTES; then
    they are scipy.sparse CSC matrices under the same names."""
    for col in ("chrom", "pos", "ref", "alt"):
        if col not in sites.columns:
            raise ValueError(f"barcoded_counts: sites lacks column '{col}'")
    s = sites[sites["chrom"].astype(str) == chrom].sort_values("pos")
    pos = s["pos"].to_numpy(dtype=np.int64)
    ref = s["ref"].astype(str).str.upper().to_numpy(dtype=str)
    alt = s["alt"].astype(str).str.upper().to_numpy(dtype=str)
    m = pos.size
    plist = pos.tolist()
    cells: dict[str, int] = {}
    keys, counts, buf = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), []
    skipped = {"cells_dropped": 0, "reads_without_tag": 0}
    pending: dict[str, tuple[int, set]] = {}           # read name -> (end, sites counted) of a mate seen first
    n_reads = 0
    try:
        fh = pysam.AlignmentFile(bam, reference_filename=ref_fa)    # ref_fa: the FASTA that decodes a CRAM
    except (OSError, ValueError) as e:
        raise SystemExit(f"xocall: cannot open {bam}: {e}")
    with fh:
        if not fh.has_index():
            raise SystemExit(f"xocall: {bam} has no index; run: samtools index '{bam}'")
        if m and chrom in fh.references:
            for read in fh.fetch(chrom):
                if read.flag & _SKIP_FLAGS or read.mapping_quality < constants.MIN_MAPQ:
                    continue
                lo = bisect.bisect_left(plist, read.reference_start)
                hi = bisect.bisect_left(plist, read.reference_end)
                if lo == hi:
                    continue
                if not read.has_tag(tag):
                    skipped["reads_without_tag"] += 1
                    continue
                cell = cells.setdefault(read.get_tag(tag), len(cells))
                seq, qual = read.query_sequence, read.query_qualities
                if seq is None:
                    continue
                n_reads += 1
                if n_reads % _PRUNE == 0:                     # mates that never came (filtered, or far away)
                    pending = {k: v for k, v in pending.items() if v[0] > read.reference_start}
                done, mine = (), None
                if read.is_paired:
                    if read.query_name in pending:
                        done = pending.pop(read.query_name)[1]
                    elif not read.mate_is_unmapped and read.next_reference_id == read.reference_id and \
                            read.reference_start <= read.next_reference_start < read.reference_end:
                        mine = set()
                        pending[read.query_name] = (read.reference_end, mine)
                q, r, j = 0, read.reference_start, lo
                for op, ln in read.cigartuples:
                    if op in (0, 7, 8):                       # aligned bases
                        while j < hi and plist[j] < r + ln:
                            i = q + plist[j] - r
                            if (qual is None or qual[i] >= fc.MIN_BASEQ) and j not in done:
                                base = seq[i].upper()
                                if base == ref[j] or base == alt[j]:
                                    buf.append((cell * m + j) * 2 + (base == alt[j]))
                                    if mine is not None:
                                        mine.add(j)
                            j += 1
                        q += ln
                        r += ln
                    elif op in (1, 4):                        # insertion, soft clip
                        q += ln
                    elif op in (2, 3):                        # deletion, intron: no base at these sites
                        r += ln
                        while j < hi and plist[j] < r:
                            j += 1
                    if j >= hi:
                        break
                if len(buf) >= _FLUSH:
                    keys, counts = _sum_keys(keys, counts, buf)
                    buf = []
    if buf:
        keys, counts = _sum_keys(keys, counts, buf)
    names = np.array(list(cells), dtype=object)
    cell_of, site_of, is_alt = keys // 2 // max(m, 1), keys // 2 % max(m, 1), keys % 2 == 1
    covered = np.bincount(np.unique(keys // 2) // max(m, 1), minlength=names.size)
    keep = covered >= fc.MIN_CELL_SITES
    skipped["cells_dropped"] = int((~keep).sum())
    order = np.array(sorted(np.nonzero(keep)[0], key=lambda i: names[i]), dtype=np.int64)
    new = np.full(names.size, -1, dtype=np.int64)
    new[order] = np.arange(order.size)
    ok = new[cell_of] >= 0 if keys.size else np.zeros(0, dtype=bool)
    shape = (m, order.size)
    mats = []
    for sel in (ok & ~is_alt, ok & is_alt):
        mat = sparse.coo_matrix((counts[sel].astype(np.int32), (site_of[sel], new[cell_of[sel]])), shape=shape,
                                dtype=np.int32)
        mats.append(mat.toarray() if 8 * m * order.size <= fc.DENSE_COUNTS_BYTES else mat.tocsc())
    return Obs(chrom, pos, ref, alt, mats[0], mats[1], [str(x) for x in names[order]], skipped,
               np.ones(order.size, dtype=np.int8))
