import numpy as np
import pandas as pd
import pysam
import pytest

from xocall import constants
from xocall.family import _constants as fc
from xocall.family import observe

HEADER = """##fileformat=VCFv4.2
##contig=<ID=c1,length=5000>
##contig=<ID=c2,length=5000>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">
##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\ts2\ts3
"""
RECORDS = [
    "c1\t101\t.\tA\tG\t.\t.\t.\tGT\t0/0\t0/1\t1/1",                       # genotypes only
    "c1\t201\t.\tC\tT\t.\t.\t.\tGT:AD\t1:0,7\t0|1:3,4\t./.:.",            # haploid, phased, missing
    "c1\t301\t.\tA\tG,T\t.\t.\t.\tGT:AD\t0/1:5,5,0\t0/2:5,0,5\t1/2:0,5,5",  # multi-allelic: skipped
    "c1\t401\t.\tAT\tA\t.\t.\t.\tGT:AD\t0/1:5,5\t0/0:9,0\t1/1:0,9",        # indel: skipped
    "c1\t501\t.\tG\tC\t.\t.\t.\tGT:AD:DP\t0/0:3,0:3\t0/1:.:.\t./.:.:.",    # GATK layout, AD missing
    "c1\t601\t.\tT\t.\t.\t.\t.\tGT\t0/0\t0/0\t0/0",                       # no alternative allele: skipped
    "c1\t701\t.\tT\t<*>\t.\t.\t.\tGT:AD\t0/0:4,0\t0/0:4,0\t0/0:4,0",       # symbolic allele: skipped
    "c2\t11\t.\tA\tC\t.\t.\t.\tGT:AD\t0/1:2,2\t0/1:1,1\t1/1:0,6",
]


def _vcf(tmp_path, records=RECORDS, name="t.vcf.gz"):
    plain = tmp_path / "t.vcf"
    plain.write_text(HEADER + "\n".join(records) + "\n")
    path = str(tmp_path / name)
    pysam.tabix_compress(str(plain), path, force=True)
    pysam.tabix_index(path, preset="vcf", force=True)
    return path


def test_vcf_variants_matrix(tmp_path):
    obs = observe.read_vcf_chrom(_vcf(tmp_path), "c1", ["s1", "s2", "s3"])
    assert obs.chrom == "c1" and obs.samples == ["s1", "s2", "s3"]
    assert obs.pos.tolist() == [100, 200, 500]
    assert obs.ref.tolist() == ["A", "C", "G"] and obs.alt.tolist() == ["G", "T", "C"]
    assert obs.ad_ref.dtype == np.int32 and obs.ad_alt.dtype == np.int32
    d = constants.GT_PSEUDO_DEPTH
    assert obs.ad_ref.tolist() == [[d, d // 2, 0], [0, 3, 0], [3, d // 2, 0]]
    assert obs.ad_alt.tolist() == [[0, d // 2, d], [7, 4, 0], [0, d // 2, 0]]
    assert obs.skipped == {"multiallelic": 1, "not_snv": 3}
    assert obs.ploidy.tolist() == [2, 2, 2]                    # s1 is haploid at one site only
    assert not obs.gt_only                                     # the file has allele depths
    # ... but not everywhere: a genotype without depths is marked as a call, not passed off as reads
    assert obs.called.tolist() == [[True, True, True], [False, False, False], [False, True, False]]


@pytest.mark.parametrize("extra", ["<*>", "<NON_REF>"])
def test_placeholder_allele_is_not_a_third_allele(tmp_path, extra):
    """bcftools mpileup and GATK gVCFs list a placeholder for 'any other allele' after the real one."""
    obs = observe.read_vcf_chrom(_vcf(tmp_path, [
        f"c1\t101\t.\tA\tG,{extra}\t.\t.\t.\tGT:AD\t0/1:5,4,0\t0/0:9,0,0\t1/1:0,8,0",
        f"c1\t201\t.\tA\tG,T,{extra}\t.\t.\t.\tGT:AD\t0/1:5,4,0,0\t0/2:5,0,4,0\t0/0:9,0,0,0",
        f"c1\t301\t.\tA\t{extra}\t.\t.\t.\tGT:AD\t0/0:5,0\t0/0:9,0\t0/0:8,0"]), "c1", ["s1", "s2", "s3"])
    assert obs.pos.tolist() == [100] and obs.alt.tolist() == ["G"]
    assert obs.ad_ref.tolist() == [[5, 9, 0]] and obs.ad_alt.tolist() == [[4, 0, 8]]
    assert obs.skipped == {"multiallelic": 1, "not_snv": 1}


def test_sample_order_and_subset(tmp_path):
    obs = observe.read_vcf_chrom(_vcf(tmp_path), "c2", ["s3", "s1"])
    assert obs.samples == ["s3", "s1"]
    assert obs.ad_ref.tolist() == [[0, 2]] and obs.ad_alt.tolist() == [[6, 2]]


def test_pos_is_zero_based(tmp_path):
    obs = observe.read_vcf_chrom(_vcf(tmp_path), "c1", ["s1"])
    assert obs.pos[0] == 100                                   # VCF POS 101
    assert obs.pos.dtype == np.int64


def test_haploid_samples_and_plain_vcf(tmp_path):
    recs = ["c1\t11\t.\tA\tC\t.\t.\t.\tGT\t0\t1\t.", "c1\t21\t.\tA\tC\t.\t.\t.\tGT\t1\t1\t0"]
    plain = tmp_path / "h.vcf"
    plain.write_text(HEADER + "\n".join(recs) + "\n")
    obs = observe.read_vcf_chrom(str(plain), "c1", ["s1", "s2", "s3"])     # not compressed, not indexed
    d = constants.GT_PSEUDO_DEPTH
    assert obs.ploidy.tolist() == [1, 1, 1] and obs.gt_only    # no AD anywhere: counts stand for calls
    assert obs.ad_alt.tolist() == [[0, d, 0], [d, d, 0]] and obs.ad_ref.tolist() == [[d, 0, 0], [0, 0, d]]


def test_missing_chrom_and_sample(tmp_path):
    path = _vcf(tmp_path)
    obs = observe.read_vcf_chrom(path, "c9", ["s1"])
    assert obs.pos.size == 0 and obs.ad_ref.shape == (0, 1)
    with pytest.raises(SystemExit, match="nope"):
        observe.read_vcf_chrom(path, "c1", ["s1", "nope"])


def _bam(tmp_path, reads):
    """reads: (name, start0, sequence, cell or None, mapq, base quality)."""
    path = str(tmp_path / "cells.bam")
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "c1", "LN": 1000}, {"SN": "c2", "LN": 1000}]}
    with pysam.AlignmentFile(path, "wb", header=header) as out:
        for name, start, seq, cell, mapq, bq in sorted(reads, key=lambda r: r[1]):
            a = pysam.AlignedSegment()
            a.query_name, a.query_sequence, a.flag = name, seq, 0
            a.reference_id, a.reference_start, a.mapping_quality = 0, start, mapq
            a.cigar = [(0, len(seq))]
            a.query_qualities = pysam.qualitystring_to_array(chr(33 + bq) * len(seq))
            if cell:
                a.set_tag("CB", cell)
            out.write(a)
    pysam.index(path)
    return path


def test_barcoded_counts(tmp_path):
    sites = pd.DataFrame({"chrom": ["c1"] * 5 + ["c2"], "pos": [100, 200, 300, 400, 500, 100],
                          "ref": list("ACGTAC"), "alt": list("GTACGT")})
    need = fc.MIN_CELL_SITES
    assert 2 <= need <= 5

    def read(name, pos, base, cell, mapq=60, bq=30):
        return (name, pos - 2, "TT" + base + "TT", cell, mapq, bq)

    reads = []
    # cell A: reference allele at every site, twice at site 100
    reads += [read(f"a{p}", p, b, "A-1") for p, b in zip([100, 200, 300, 400, 500], "ACGTA")]
    reads += [read("a100b", 100, "A", "A-1")]
    # cell B: alternative allele everywhere; cell C: mixed, plus a third base that is neither allele
    reads += [read(f"b{p}", p, b, "B-1") for p, b in zip([100, 200, 300, 400, 500], "GTACG")]
    reads += [read(f"c{p}", p, b, "C-1") for p, b in zip([100, 200, 300, 400, 500], "GCAT" + "A")]
    reads += [read("c200x", 200, "G", "C-1")]
    # cell D has one site only: dropped; reads without a cell tag, with low mapping or base quality: not counted
    reads += [read("d100", 100, "G", "D-1"), read("n100", 100, "G", None), read("q100", 100, "G", "A-1", mapq=5),
              read("b200low", 200, "T", "B-1", bq=5)]
    obs = observe.barcoded_counts(_bam(tmp_path, reads), "c1", sites)
    assert obs.samples == ["A-1", "B-1", "C-1"]
    assert obs.pos.tolist() == [100, 200, 300, 400, 500] and obs.ref.tolist() == list("ACGTA")
    at = {p: i for i, p in enumerate(obs.pos.tolist())}
    assert obs.ad_ref[at[100]].tolist() == [2, 0, 0] and obs.ad_alt[at[100]].tolist() == [0, 1, 1]
    assert obs.ad_ref[at[200]].tolist() == [1, 0, 1] and obs.ad_alt[at[200]].tolist() == [0, 1, 0]
    assert obs.ad_ref.dtype == np.int32 and obs.ploidy.tolist() == [1, 1, 1]
    assert obs.skipped["cells_dropped"] == 1 and obs.skipped["reads_without_tag"] == 1


def test_genotypes_without_depths_in_a_file_with_depths_are_calls(tmp_path):
    from xocall.family import markers
    # 12 offspring 1:2:1 at 8 sites; at the odd sites the caller gave genotypes but no depths (AD '.')
    gts = ["0/0", "0/1", "0/1", "1/1"] * 3
    with_ad = {"0/0": "0/0:9,0", "0/1": "0/1:5,4", "1/1": "1/1:0,9"}
    recs = []
    for i in range(8):
        cells = [with_ad[g] if i % 2 == 0 else g + ":." for g in gts[i % 4:] + gts[:i % 4]]
        recs.append(f"c1\t{1000 * (i + 1)}\t.\tA\tG\t.\t.\t.\tGT:AD\t" + "\t".join(cells))
    names = [f"o{i}" for i in range(12)]
    plain = tmp_path / "m.vcf"
    head = HEADER.rstrip("\n").rsplit("\t", 3)[0]                 # the header without its three sample columns
    plain.write_text(head + "\t" + "\t".join(names) + "\n" + "\n".join(recs) + "\n")
    path = str(tmp_path / "m.vcf.gz")
    pysam.tabix_compress(str(plain), path, force=True)
    pysam.tabix_index(path, preset="vcf", force=True)
    obs = observe.read_vcf_chrom(path, "c1", names)
    assert not obs.gt_only and obs.called is not None
    assert obs.called[1::2].all() and not obs.called[0::2].any()
    m = markers.classify(obs, {n: "offspring" for n in names}, "f2", 150)
    assert m.pos.size == 8 and m.called is not None and m.called.shape == m.x.shape
    # a called heterozygote is a heterozygote; read as "one reference read, one alternative read" it would
    # be far from sure, and a called homozygote read as two reads would leave room for a heterozygote
    lr, la, laa = markers.geno_loglik(obs.ad_ref[1], obs.ad_alt[1], 0.0, called=obs.called[1])
    as_reads = markers.geno_loglik(obs.ad_ref[1], obs.ad_alt[1], 0.0)
    het = np.array(gts[1:] + gts[:1]) == "0/1"
    sure = (la - np.maximum(lr, laa))[het]
    unsure = (as_reads[1] - np.maximum(as_reads[0], as_reads[2]))[het]
    assert (sure > 5).all() and (unsure < 4).all()
    assert (np.abs(m.x[1][~het]) > 0.95).all() and (np.abs(m.x[1][het]) < 0.05).all()


def test_overlapping_mates_count_once(tmp_path):
    sites = pd.DataFrame({"chrom": ["c1"] * 4, "pos": [100, 110, 120, 300], "ref": list("ACGT"), "alt": list("GTAC")})
    path = str(tmp_path / "pairs.bam")
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "c1", "LN": 1000}]}

    def seg(name, start, seq, flag, mate_start, bq=30, cell="A-1"):
        a = pysam.AlignedSegment()
        a.query_name, a.query_sequence, a.flag = name, seq, flag
        a.reference_id, a.reference_start, a.mapping_quality = 0, start, 60
        a.cigar = [(0, len(seq))]
        a.query_qualities = pysam.qualitystring_to_array(chr(33 + bq) * len(seq))
        a.next_reference_id, a.next_reference_start = 0, mate_start
        a.set_tag("CB", cell)
        return a

    def bases(start, length, put):
        s = ["N"] * length
        for p, b in put.items():
            s[p - start] = b
        return "".join(s)

    segs = [
        # pair 1 (cell A): mates overlap at 110 and 120; the first mate alone covers 100
        seg("p1", 95, bases(95, 30, {100: "A", 110: "C", 120: "G"}), 0x1 | 0x40 | 0x20, 105),
        seg("p1", 105, bases(105, 30, {110: "C", 120: "G"}), 0x1 | 0x80 | 0x10, 95),
        # pair 2 (cell A): overlap at 120, where the first mate's base is of low quality: the second counts
        seg("p2", 96, bases(96, 30, {100: "A", 110: "C", 120: "A"}), 0x1 | 0x40 | 0x20, 115, bq=5),
        seg("p2", 115, bases(115, 30, {120: "A"}), 0x1 | 0x80 | 0x10, 96),
        # pair 3 (cell A): mates far apart, no overlap: both count where they are
        seg("p3", 97, bases(97, 10, {100: "G"}), 0x1 | 0x40 | 0x20, 295),
        seg("p3", 295, bases(295, 10, {300: "T"}), 0x1 | 0x80 | 0x10, 97),
        # cell B: an unpaired read, and enough sites to keep the cell
        seg("s1", 95, bases(95, 30, {100: "G", 110: "T", 120: "A"}), 0, 0, cell="B-1"),
        seg("s2", 295, bases(295, 10, {300: "C"}), 0, 0, cell="B-1"),
    ]
    with pysam.AlignmentFile(path, "wb", header=header) as out:
        for a in sorted(segs, key=lambda x: x.reference_start):
            out.write(a)
    pysam.index(path)
    obs = observe.barcoded_counts(path, "c1", sites)
    assert obs.samples == ["A-1", "B-1"]
    # cell A: site 100: p1 ref + p3 alt (p2 low quality); 110: p1 once (not twice); 120: p1 once + p2's second mate
    assert obs.ad_ref[:, 0].tolist() == [1, 1, 1, 1] and obs.ad_alt[:, 0].tolist() == [1, 0, 1, 0]
    assert obs.ad_ref[:, 1].tolist() == [0, 0, 0, 0] and obs.ad_alt[:, 1].tolist() == [1, 1, 1, 1]
