"""Tracks of lines from a VCF: 1-based POS to 0-based positions, homozygous non-reference SNVs as markers,
heterozygous sites; callable bases assumed (variant sites only) or measured (all-sites VCF, gVCF)."""
import logging

import numpy as np
import pysam
import pytest

from xocall.genomes.pairs import call_pair
from xocall.genomes.vcf_tracks import vcf_to_tracks
from xocall.simulate.genomes import mosaic_pair

HEAD = ("##fileformat=VCFv4.2\n##contig=<ID=chr1,length=10000>\n##contig=<ID=chr2,length=100000>\n"
        "##contig=<ID=chr3,length=8000000>\n"
        "##FILTER=<ID=PASS,Description=\"All filters passed\">\n##FILTER=<ID=lowq,Description=\"low\">\n"
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
        "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n")
SIZES = {"chr1": 10_000, "chr2": 100_000}


def rec(chrom, pos, ref, alt, g1, g2, flt="PASS"):
    return f"{chrom}\t{pos}\t.\t{ref}\t{alt}\t50\t{flt}\t.\tGT\t{g1}\t{g2}\n"


def write_vcf(path, lines, bgzip):
    path.write_text(HEAD + "".join(lines))
    if bgzip:
        return pysam.tabix_index(str(path), preset="vcf", force=True)   # writes path.gz + .tbi
    return str(path)


def sites_every(chrom, start, end, step):
    """0/0 calls in both samples: genotyped, no difference from the reference."""
    return [rec(chrom, p, "A", "C", "0/0", "0/0") for p in range(start, end, step)]


@pytest.mark.parametrize("bgzip", [False, True])
def test_hom_alt_is_snv_one_based_to_zero(tmp_path, bgzip):
    lines = sites_every("chr1", 1, 500, 100) + [
        rec("chr1", 501, "A", "G", "1/1", "0/0"),     # POS 501 -> 0-based 500
        rec("chr1", 601, "C", "T", "1|1", "./."),     # S2: an isolated no-call removes its own base
        rec("chr1", 701, "G", "A", "0/1", "1"),       # het in S1, haploid alt in S2
        rec("chr1", 801, "G", "A,T", "1/1", "2/2"),   # multi-allelic: each sample's own allele is its SNV
        rec("chr1", 901, "GA", "G", "1/1", "0/0"),    # indel in S1: [900, 902) not callable for S1 only
        rec("chr1", 1001, "T", "C", "1/1", "0/0", flt="lowq"),   # failed filter: not callable where non-reference
        "chr1\t1051\t.\tT\tC\t50\tPASS\t.\tDP\t7\t9\n",           # no GT in FORMAT: a no-call in both samples
    ] + sites_every("chr1", 1101, 10_000, 100)
    vcf = write_vcf(tmp_path / "a.vcf", lines, bgzip)
    out = vcf_to_tracks(vcf, ["S1", "S2"], {"chr1": 10_000}, None, str(tmp_path / "tracks"))
    with np.load(out["S1"]) as t1, np.load(out["S2"]) as t2:
        assert t1["chr1|snv_pos"].tolist() == [500, 600, 800]
        assert t1["chr1|snv_alt"].tolist() == [2, 3, 0] and t1["chr1|snv_ref"].tolist() == [0, 1, 2]
        assert t1["chr1|het_pos"].tolist() == [700]
        assert t2["chr1|snv_pos"].tolist() == [700, 800] and t2["chr1|snv_alt"].tolist() == [0, 3]
        assert t2["chr1|het_pos"].size == 0
        # the heterozygous site [700, 701) is not callable: one copy differs there, the other does not
        assert t1["chr1|bs"].tolist() == [0, 701, 902, 1001, 1051]
        assert t1["chr1|be"].tolist() == [700, 900, 1000, 1050, 10_000]
        assert t2["chr1|bs"].tolist() == [0, 601, 1051] and t2["chr1|be"].tolist() == [600, 1050, 10_000]
        assert np.all(t1["chr1|snv_chain"] == t1["chr1|bchain"][0])
        assert str(t1["track_kind"]) == "vcf" and str(t1["callable"]) == "assumed"


def test_unusable_non_reference_records_are_not_callable(tmp_path):
    """Where a sample is non-reference at a record that cannot be a marker (indel, spanning deletion '*',
    failed filter, two different ALT alleles), its bases are not callable; a 0/k call at a multi-allelic
    SNV is a heterozygous site with the sample's own allele, not callable either; reference calls at such
    records stay callable."""
    lines = sites_every("chr1", 1, 1000, 100) + [
        rec("chr1", 1001, "A", "*", "1/1", "0/0"),
        rec("chr1", 1101, "G", "A,T", "1/2", "0/2"),
        rec("chr1", 1201, "ACG", "A", "0/1", "0/0"),
        rec("chr1", 1301, "T", "C", "0/0", "0/1", flt="lowq"),
    ] + sites_every("chr1", 1401, 10_000, 100)
    vcf = write_vcf(tmp_path / "u.vcf", lines, True)
    out = vcf_to_tracks(vcf, ["S1", "S2"], {"chr1": 10_000}, None, str(tmp_path / "t"))
    with np.load(out["S1"]) as t1, np.load(out["S2"]) as t2:
        assert t1["chr1|bs"].tolist() == [0, 1001, 1101, 1203] and t1["chr1|be"].tolist() == [1000, 1100, 1200, 10_000]
        assert t2["chr1|bs"].tolist() == [0, 1101, 1301] and t2["chr1|be"].tolist() == [1100, 1300, 10_000]
        assert t2["chr1|het_pos"].tolist() == [1100] and t2["chr1|het_alt"].tolist() == [3]
        assert t1["chr1|snv_pos"].size == 0 and t2["chr1|snv_pos"].size == 0


def test_no_call_runs_are_not_callable(tmp_path):
    """Variants-only file: an isolated no-call removes its own base; a run of two or more consecutive
    no-call records removes the whole stretch from the first to the last of them."""
    lines = sites_every("chr1", 1, 10_000, 100)
    for i, p in enumerate(range(1, 10_000, 100)):
        if p == 2001 or 5001 <= p <= 5301:
            lines[i] = rec("chr1", p, "A", "C", "./.", "0/0")
    vcf = write_vcf(tmp_path / "n.vcf", lines, False)
    out = vcf_to_tracks(vcf, ["S1", "S2"], {"chr1": 10_000}, None, str(tmp_path / "t"))
    with np.load(out["S1"]) as t1, np.load(out["S2"]) as t2:
        assert t1["chr1|bs"].tolist() == [0, 2001, 5301] and t1["chr1|be"].tolist() == [2000, 5000, 10_000]
        assert t2["chr1|bs"].tolist() == [0] and t2["chr1|be"].tolist() == [10_000]


def test_missing_genotypes_make_no_false_switch(tmp_path):
    """Two lines from a variants-only VCF, compared through the reference. X and Y carry the same founder
    over [2, 5) Mb, but Y has no call at any record in [3, 4) Mb: that stretch is not callable for Y, so it
    neither shows X's SNVs as differences nor breaks the identical block."""
    L = 8_000_000
    rng = np.random.default_rng(11)
    f = {k: np.sort(rng.choice(L, 40_000, replace=False)) for k in (1, 2)}          # founder SNVs, 5e-3 per bp
    priv = {k: np.sort(rng.choice(L, 800, replace=False)) for k in "XY"}             # private SNVs, 1e-4 per bp
    layout = {"X": [(0, 1), (2_000_000, 2), (5_000_000, 1)], "Y": [(0, 1), (1_000_000, 2)]}

    def founder(line, p):
        return [k for s, k in layout[line] if s <= p][-1]

    pos = np.unique(np.concatenate([f[1], f[2], priv["X"], priv["Y"]]))
    lines = []
    for p in pos:
        g = {}
        for line in "XY":
            alt = p in f[founder(line, p)] or p in priv[line]
            g[line] = "1/1" if alt else "0/0"
        if 3_000_000 <= p < 4_000_000:
            g["Y"] = "./."
        lines.append(f"chr3\t{p + 1}\t.\tA\tC\t50\tPASS\t.\tGT\t{g['X']}\t{g['Y']}\n")
    head = HEAD.replace("\tS1\tS2\n", "\tX\tY\n")
    path = tmp_path / "xy.vcf"
    path.write_text(head + "".join(lines))
    vcf = pysam.tabix_index(str(path), preset="vcf", force=True)
    out = vcf_to_tracks(vcf, ["X", "Y"], {"chr3": L}, None, str(tmp_path / "t"))
    res = call_pair("X_Y", out["X"], out["Y"], ["chr3"], lmin=20_000)
    assert res.called
    sw = res.switches
    assert not ((sw.start < 4_100_000) & (sw.end > 2_900_000)).any()
    b = res.blocks
    inside = b[(b.start < 4_000_000) & (b.end > 3_000_000)]
    assert len(inside) == 1 and inside.state.iloc[0] == "I"
    assert sorted(hits(sw, [1_000_000, 2_000_000, 5_000_000])) == [1, 1, 1]


def hits(sw, truth, pad=5000):
    return [int(((sw.start - pad <= t) & (t < sw.end + pad)).sum()) for t in truth]


def test_mask_reduces_callable(tmp_path):
    lines = (sites_every("chr1", 1, 2501, 100) + [rec("chr1", 2551, "A", "T", "1/1", "1/1")]
             + sites_every("chr1", 2601, 10_000, 100))
    vcf = write_vcf(tmp_path / "m.vcf", lines, True)
    bed = tmp_path / "mask.bed"
    # a mask merged from several sources: unsorted, overlapping and adjacent intervals
    bed.write_text("track name=mask\nchr1\t2500\t3000\nchr9\t0\t10\nchr1\t2000\t2600\nchr1\t2600\t2700\n")
    full = vcf_to_tracks(vcf, ["S1"], {"chr1": 10_000}, None, str(tmp_path / "t0"))
    masked = vcf_to_tracks(vcf, ["S1"], {"chr1": 10_000}, str(bed), str(tmp_path / "t1"))
    with np.load(full["S1"]) as t0, np.load(masked["S1"]) as t1:
        assert (t0["chr1|be"] - t0["chr1|bs"]).sum() == 10_000 and t0["chr1|snv_pos"].tolist() == [2550]
        assert t1["chr1|bs"].tolist() == [0, 3000] and t1["chr1|be"].tolist() == [2000, 10_000]
        assert t1["chr1|snv_pos"].size == 0                      # the SNV at 2550 lies in the mask


def one_sample_head(contigs, extra=""):
    return ("##fileformat=VCFv4.2\n" + "".join(f"##contig=<ID={c},length={n}>\n" for c, n in contigs.items())
            + "##FILTER=<ID=PASS,Description=\"All filters passed\">\n"
            "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
            "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">\n" + extra
            + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n")


def write_text_vcf(path, text, bgzip):
    path.write_text(text)
    return pysam.tabix_index(str(path), preset="vcf", force=True) if bgzip else str(path)


def test_variants_only_identical_block_stays_callable(tmp_path, caplog):
    """A one-sample VCF of variant sites only: a 60-kb identical block holds no record at all. It stays
    callable (callability is assumed outside the mask), and the pair is called with that block identical.
    A chromosome absent from the VCF has no callable base."""
    sizes = {"chr1": 4_000_000, "chr2": 100_000}
    pos, L = mosaic_pair(4_000_000, [900_000, 1_200_000, 2_000_000, 2_500_000, 3_000_000, 3_500_000], 2e-4, 8e-3,
                         seed=5)
    pos = pos[(pos < 1_000_000) | (pos >= 1_060_000)]           # chr1 [1,000,000, 1,060,000): no record
    body = "".join(f"chr1\t{p + 1}\t.\tA\tC\t50\tPASS\t.\tGT\t1/1\n" for p in pos)
    vcf = write_text_vcf(tmp_path / "v.vcf", one_sample_head(sizes) + body, True)
    with caplog.at_level(logging.INFO, logger="xocall"):
        out = vcf_to_tracks(vcf, ["S1"], sizes, None, str(tmp_path / "t"))
    with np.load(out["S1"]) as t:
        assert str(t["callable"]) == "assumed"
        assert t["chr1|bs"].tolist() == [0] and t["chr1|be"].tolist() == [4_000_000]
        assert t["chr2|bs"].size == 0
        assert t["chr1|snv_pos"].size == pos.size
    assert any(r.levelno == logging.WARNING and "assumed callable" in r.getMessage() for r in caplog.records)
    res = call_pair("S1_ref", out["S1"], None, list(sizes), lmin=30_000)
    assert res.called and res.params["callable_bp"] == 4_000_000
    b = res.blocks
    assert ((b.state == "I") & (b.start <= 1_000_000) & (b.end >= 1_060_000)).any()


def test_variant_sites_with_trimmed_alts_stay_assumed(tmp_path):
    """A variants-only file subset to one sample with its unused ALT alleles trimmed keeps records with
    ALT '.' at population variant sites. They list a small share of the bases: callability stays assumed."""
    trimmed = {p: p % 300 == 1 for p in range(1, 10_000, 100)}        # every third site: ALT '.', GT 0/0
    body = "".join(f"chr1\t{p}\t.\tA\t{'.' if t else 'C'}\t50\tPASS\t.\tGT\t{'0/0' if t else '1/1'}\n"
                   for p, t in trimmed.items())
    vcf = write_text_vcf(tmp_path / "s.vcf", one_sample_head({"chr1": 10_000}) + body, True)
    out = vcf_to_tracks(vcf, ["S1"], {"chr1": 10_000}, None, str(tmp_path / "t"))
    with np.load(out["S1"]) as t:
        assert str(t["callable"]) == "assumed"
        assert t["chr1|bs"].tolist() == [0] and t["chr1|be"].tolist() == [10_000]
        assert t["chr1|snv_pos"].size == 66


@pytest.mark.parametrize("bgzip", [False, True])
def test_all_sites_unlisted_stretch_not_callable(tmp_path, bgzip):
    """An all-sites VCF (invariant records with ALT '.'): callable = listed, genotyped bases whose depth lies
    in [max(3, median/2), 2 x median]. chr1 [10,000, 40,000) has no record; [5,000, 5,100) has depth 100
    against a median of 20; 0-based 45,000 has no genotype."""
    lines = []
    for p in list(range(10_000)) + list(range(40_000, 50_000)):
        dp = 100 if 5_000 <= p < 5_100 else 20
        if p in (2_000, 5_050):
            lines.append(f"chr1\t{p + 1}\t.\tA\tG\t50\tPASS\t.\tGT:DP\t1/1:{dp}\n")
        else:
            gt = "./." if p == 45_000 else "0/0"
            lines.append(f"chr1\t{p + 1}\t.\tA\t.\t50\tPASS\t.\tGT:DP\t{gt}:{dp}\n")
    vcf = write_text_vcf(tmp_path / "a.vcf", one_sample_head({"chr1": 50_000, "chr2": 10_000_000}) + "".join(lines),
                         bgzip)
    # chr2 (10 Mb) has no record: the listed share is measured over chr1 only
    out = vcf_to_tracks(vcf, ["S1"], {"chr1": 50_000, "chr2": 10_000_000}, None, str(tmp_path / "t"))
    with np.load(out["S1"]) as t:
        assert str(t["callable"]) == "measured"
        assert t["chr1|bs"].tolist() == [0, 5_100, 40_000, 45_001]
        assert t["chr1|be"].tolist() == [5_000, 10_000, 45_000, 50_000]
        assert t["chr1|snv_pos"].tolist() == [2_000]            # the SNV at 5,050 lies in the deep stretch
        assert t["depth_window"].tolist() == [20, 10, 40]
        assert t["chr2|bs"].size == 0


def test_gvcf_block_end_is_callable_over_its_span(tmp_path):
    """gVCF reference blocks: POS..END (1-based, closed) -> [POS-1, END) 0-based half-open. A block passes
    the depth rule when MIN_DP >= the low bound and DP <= the high bound."""
    extra = ("##ALT=<ID=NON_REF,Description=\"Any other allele\">\n"
             "##INFO=<ID=END,Number=1,Type=Integer,Description=\"End of the block\">\n"
             "##FORMAT=<ID=MIN_DP,Number=1,Type=Integer,Description=\"Minimum depth in the block\">\n")
    body = ("chr1\t1\t.\tA\t<NON_REF>\t.\t.\tEND=1000\tGT:DP:MIN_DP\t0/0:20:18\n"      # [0, 1000)
            "chr1\t1001\t.\tC\tG,<NON_REF>\t50\t.\t.\tGT:DP\t1/1:20\n"                 # SNV at 1000
            "chr1\t1002\t.\tA\t<NON_REF>\t.\t.\tEND=3000\tGT:DP:MIN_DP\t0/0:20:15\n"    # [1001, 3000)
            "chr1\t5001\t.\tA\t<NON_REF>\t.\t.\tEND=8000\tGT:DP:MIN_DP\t0/0:3:2\n"      # too shallow
            "chr1\t8001\t.\tA\t<NON_REF>\t.\t.\tEND=10000\tGT:DP:MIN_DP\t0/0:21:12\n")  # [8000, 10000)
    vcf = write_text_vcf(tmp_path / "g.g.vcf", one_sample_head({"chr1": 10_000}, extra) + body, True)
    out = vcf_to_tracks(vcf, ["S1"], {"chr1": 10_000}, None, str(tmp_path / "t"))
    with np.load(out["S1"]) as t:
        assert str(t["callable"]) == "measured"
        assert t["chr1|bs"].tolist() == [0, 8_000] and t["chr1|be"].tolist() == [3_000, 10_000]
        assert t["chr1|snv_pos"].tolist() == [1_000]
        assert t["chr1|snv_ref"].tolist() == [1] and t["chr1|snv_alt"].tolist() == [2]


def test_unknown_sample_fails(tmp_path):
    vcf = write_vcf(tmp_path / "u.vcf", sites_every("chr1", 1, 1000, 100), False)
    with pytest.raises(SystemExit, match="S3"):
        vcf_to_tracks(vcf, ["S3"], {"chr1": 10_000}, None, str(tmp_path / "t"))


HEAD_PS = HEAD.replace('##FORMAT=<ID=DP,', '##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase set">\n'
                       '##FORMAT=<ID=DP,')


def rec_ps(chrom, pos, ref, alt, g1, g2, ps1=None):
    """A record with GT:PS; PS of S1 (S2 none)."""
    return f"{chrom}\t{pos}\t.\t{ref}\t{alt}\t50\tPASS\t.\tGT:PS\t{g1}:{'.' if ps1 is None else ps1}\t{g2}:.\n"


def test_a_phased_heterozygous_column_gives_two_haplotypes(tmp_path):
    """S1 is heterozygous with phase: haplotype 1 carries the first allele of each GT, haplotype 2 the second;
    1|2 gives each its own SNV; an indel allele is a hole of its haplotype only; an unphased heterozygous
    site is a hole of both. S2, homozygous, stays one line."""
    lines = sites_every("chr1", 1, 500, 100) + [
        rec("chr1", 501, "A", "G", "1|0", "1/1"),
        rec("chr1", 601, "C", "T", "0|1", "0/0"),
        rec("chr1", 701, "G", "A", "1|1", "1/1"),
        rec("chr1", 801, "G", "A,T", "1|2", "0/0"),
        rec("chr1", 901, "GA", "G", "1|0", "0/0"),      # deletion on haplotype 1: [900, 902) a hole of it only
        rec("chr1", 1001, "T", "C", "0/1", "0/0"),      # heterozygous without phase: a hole of both
    ] + [rec("chr1", p, "A", "C", "0|1" if p % 200 == 101 else "1|0", "0/0") for p in range(1101, 10_000, 100)]
    vcf = write_vcf(tmp_path / "p.vcf", lines, True)
    info = {}
    out = vcf_to_tracks(vcf, ["S1", "S2"], {"chr1": 10_000}, None, str(tmp_path / "t"), info)
    assert isinstance(out["S1"], list) and len(out["S1"]) == 2 and isinstance(out["S2"], str)
    assert info["S1"]["mode"] == "haplotypes" and info["S2"]["mode"] == "line"
    assert info["S1"]["left_out"] == 1 and info["S1"]["cuts"] == 0
    rest = list(range(1100, 10_000, 100))
    with np.load(out["S1"][0]) as h1, np.load(out["S1"][1]) as h2:
        assert h1["chr1|snv_pos"].tolist() == [500, 700, 800] + [p for p in rest if p % 200 == 0]
        assert h2["chr1|snv_pos"].tolist() == [600, 700, 800] + [p for p in rest if p % 200 == 100]
        assert h1["chr1|snv_alt"].tolist()[2] == 0 and h2["chr1|snv_alt"].tolist()[2] == 3
        assert h1["chr1|bs"].tolist() == [0, 902, 1001] and h1["chr1|be"].tolist() == [900, 1000, 10_000]
        assert h2["chr1|bs"].tolist() == [0, 1001] and h2["chr1|be"].tolist() == [1000, 10_000]
    assert out["S1"][0].endswith("S1.1.vcf_track.npz") and out["S1"][1].endswith("S1.2.vcf_track.npz")


def test_phase_sets_cut_the_haplotypes(tmp_path):
    """Phase sets end a comparison: the haplotype tracks are cut at the first phased site of each new set,
    and the pieces are chains 0, 1, ... with their SNVs; a chromosome whose phased sites are of one set, or
    carry no PS, is not cut."""
    het = lambda c, p, g, ps: rec_ps(c, p, "A", "C", g, "0/0", ps)  # noqa: E731
    lines = ([het("chr1", p, "0|1", 1) for p in range(101, 4_000, 100)]
             + [het("chr1", p, "1|0", 4001) for p in range(4_001, 7_000, 100)]
             + [het("chr1", p, "0|1", 1) for p in range(7_001, 10_000, 100)]
             + [het("chr2", p, "0|1", 7) for p in range(101, 100_000, 1_000)])
    (tmp_path / "ps.vcf").write_text(HEAD_PS + "".join(lines))
    vcf = pysam.tabix_index(str(tmp_path / "ps.vcf"), preset="vcf", force=True)
    info = {}
    out = vcf_to_tracks(vcf, ["S1"], {"chr1": 10_000, "chr2": 100_000}, None, str(tmp_path / "t"), info)
    assert info["S1"]["mode"] == "haplotypes" and info["S1"]["cuts"] == 2
    with np.load(out["S1"][1]) as h2:
        assert h2["chr1|bs"].tolist() == [0, 4000, 7000] and h2["chr1|be"].tolist() == [4000, 7000, 10_000]
        assert h2["chr1|bchain"].tolist() == [0, 1, 2]
        pos, chain = h2["chr1|snv_pos"], h2["chr1|snv_chain"]
        assert chain.tolist() == [int(p >= 4000) + int(p >= 7000) for p in pos] and pos.size == 69
        assert h2["chr2|bs"].tolist() == [0] and h2["chr2|bchain"].tolist() == [1]      # one set: not cut
    no_ps = [rec("chr1", p, "A", "C", "0|1" if p < 5_000 else "1|0", "0/0") for p in range(101, 10_000, 100)]
    out = vcf_to_tracks(write_vcf(tmp_path / "nops.vcf", no_ps, True), ["S1"], {"chr1": 10_000}, None,
                        str(tmp_path / "t2"))
    with np.load(out["S1"][0]) as h1:
        assert h1["chr1|bs"].tolist() == [0] and h1["chr1|bchain"].tolist() == [0]


def test_a_heterozygous_column_without_phase_leaves_its_heterozygous_sites_out(tmp_path):
    """S1 heterozygous (0/1) at half its variant sites, without phase: one line whose heterozygous sites are
    not callable. S2, an inbred line with one heterozygous call among many homozygous ones, stays a line and
    its heterozygous site is left out too."""
    lines = [rec("chr1", p, "A", "C", "0/1" if p % 200 == 1 else "1/1", "1/1" if p != 501 else "0/1")
             for p in range(101, 10_000, 100)]
    info = {}
    out = vcf_to_tracks(write_vcf(tmp_path / "u.vcf", lines, True), ["S1", "S2"], {"chr1": 10_000}, None,
                        str(tmp_path / "t"), info)
    assert info["S1"]["mode"] == "unphased" and info["S1"]["left_out"] == 49 and info["S1"]["variant"] == 99
    assert info["S2"]["mode"] == "line" and info["S2"]["left_out"] == 1
    with np.load(out["S1"]) as t1:
        assert t1["chr1|snv_pos"].tolist() == list(range(100, 10_000, 200))
        assert t1["chr1|het_pos"].tolist() == list(range(200, 10_000, 200))
        assert (t1["chr1|be"] - t1["chr1|bs"]).sum() == 10_000 - 49
