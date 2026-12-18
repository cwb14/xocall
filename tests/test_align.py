"""minimap2 front doors: assembly -> PAF (preset from measured divergence) -> track -> switches, reads ->
sorted indexed BAM, read technology from read lengths, and the mosaic assembly simulator."""
import json
import os

import numpy as np
import pysam
import pytest

from xocall import align
from xocall.genomes.paf_tracks import paf_to_track
from xocall.genomes.pairs import call_pair
from xocall.run import Run
from xocall.simulate.genome import random_genome, simulate_reads, write_fasta
from xocall.simulate.genomes import mosaic_assemblies

BLOCKS = {"L1": {"c1": [(0, 1), (90_000, 0), (200_000, 1)],
                 "c2": [(0, 0), (150_000, 1)],
                 "c3": [(0, 1), (120_000, 0), (230_000, 1)],
                 "c4": [(0, 0), (140_000, 1)]}}


def test_mosaic_assemblies_truth():
    ref = random_genome({"a": 50_000, "b": 30_000}, seed=1)
    blocks = {"X": {"a": [(0, 1), (20_000, 0)]}, "Y": {"a": [(0, 1), (35_000, 2)], "b": [(0, 2)]}}
    seqs, truth = mosaic_assemblies(ref, blocks, 0.01, seed=2)
    assert set(seqs) == {"X", "Y"} and set(seqs["X"]) == {"a", "b"}
    assert list(truth.columns) == ["line", "chrom", "pos", "left", "right"]
    assert truth.values.tolist() == [["X", "a", 20_000, 1, 0], ["Y", "a", 35_000, 1, 2]]
    x = np.frombuffer(seqs["X"]["a"].encode(), "S1")
    y = np.frombuffer(seqs["Y"]["a"].encode(), "S1")
    r = np.frombuffer(ref["a"].encode(), "S1")
    # founder 1 is shared: X and Y differ before 20 kb only by private SNVs (rate div/40 each)
    assert (x[:20_000] != y[:20_000]).mean() < 0.002
    assert 0.006 < (x[:20_000] != r[:20_000]).mean() < 0.014
    assert (x[20_000:] != r[20_000:]).mean() < 0.002            # founder 0 is the reference
    assert len(seqs["X"]["b"]) == 30_000


def test_preset_rule():
    assert align.preset_for_divergence(0.001) == "asm5"
    assert align.preset_for_divergence(0.01) == "asm10"
    assert align.preset_for_divergence(0.05) == "asm20"


def test_asm_e2e(tmp_path):
    ref = random_genome({c: 300_000 for c in ("c1", "c2", "c3", "c4")}, seed=5)
    seqs, truth = mosaic_assemblies(ref, BLOCKS, 0.008, seed=6)
    assert len(truth) == 6
    ref_fa, asm_fa = str(tmp_path / "ref.fa"), str(tmp_path / "L1.fa")
    write_fasta(ref, ref_fa)
    write_fasta({f"L1_{c}": s for c, s in seqs["L1"].items()}, asm_fa)
    run = Run(str(tmp_path / "out"), "genomes", False)
    paf = align.asm_to_paf(run, ref_fa, asm_fa, str(tmp_path / "out" / "work" / "L1.paf"), threads=2)
    with open(paf + ".json") as fh:
        info = json.load(fh)
    assert info["preset"] in ("asm5", "asm10") and 0.002 < info["divergence"] < 0.008
    cal = paf_to_track(paf, list(ref), str(tmp_path / "L1.npz"))
    assert all(v > 290_000 for v in cal.values())
    res = call_pair("L1_ref", str(tmp_path / "L1.npz"), None, list(ref), lmin=20_000)
    assert res.called
    sw = res.switches
    found = [int(((sw.chrom == c) & (sw.start - 5000 <= p) & (p < sw.end + 5000)).sum() > 0)
             for c, p in zip(truth.chrom, truth.pos)]
    near = np.zeros(len(sw), dtype=bool)
    for c, p in zip(truth.chrom, truth.pos):
        near |= ((sw.chrom == c) & (sw.start - 5000 <= p) & (p < sw.end + 5000)).values
    assert sum(found) >= 5 and (~near).sum() <= 1
    # a rerun with the same inputs reuses the alignment
    mt = os.stat(paf).st_mtime_ns
    assert align.asm_to_paf(run, ref_fa, asm_fa, paf, threads=2) == paf
    assert os.stat(paf).st_mtime_ns == mt
    assert "reusing" in (tmp_path / "out" / "xocall.log").read_text()


def test_reads_to_bam(tmp_path):
    ref = random_genome({"c1": 20_000}, seed=8)
    ref_fa = str(tmp_path / "ref.fa")
    write_fasta(ref, ref_fa)
    fq = str(tmp_path / "s_R1.fq.gz")
    simulate_reads(ref, 10, 150, 0.002, seed=1, path=fq, paired=True)
    run = Run(str(tmp_path / "out"), "genomes", False)
    bam = align.reads_to_bam(run, ref_fa, [fq, fq.replace("_R1", "_R2")], None, str(tmp_path / "out" / "s.bam"), threads=2)
    assert os.path.exists(bam + ".bai")
    with pysam.AlignmentFile(bam) as fh:
        assert fh.header.get("HD", {}).get("SO") == "coordinate"
        assert fh.header["RG"][0]["SM"] == "s"
        n = sum(1 for r in fh.fetch("c1") if r.is_proper_pair)
    assert n > 1000


@pytest.mark.parametrize("length,tech,gz", [(150, "short", False), (250, "short", True), (3000, "long", True)])
def test_detect_tech(tmp_path, length, tech, gz):
    ref = random_genome({"c1": 50_000}, seed=1)
    fq = str(tmp_path / ("r.fq.gz" if gz else "r.fq"))
    simulate_reads(ref, 5, length, 0.01, seed=2, path=fq)
    assert align.detect_tech(fq) == tech


def test_index_is_csi_for_sequences_over_the_bai_limit(tmp_path):
    """BAI addresses positions below 2^29; a sequence longer than that needs a CSI index."""
    run = Run(str(tmp_path / "out"), "genomes", False)
    for name, length, ext in (("long", 600_000_000, ".csi"), ("short", 20_000, ".bai")):
        bam = str(tmp_path / f"{name}.bam")
        header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "c1", "LN": length}]}
        with pysam.AlignmentFile(bam, "wb", header=header) as fh:
            a = pysam.AlignedSegment(fh.header)
            a.query_name, a.query_sequence, a.flag, a.reference_id = "r1", "ACGT" * 25, 0, 0
            a.reference_start, a.mapping_quality, a.cigarstring = 1000, 60, "100M"
            a.query_qualities = pysam.qualitystring_to_array("I" * 100)
            fh.write(a)
        assert align._index_bam(run, bam) == bam + ext
        assert os.path.exists(bam + ext) and not os.path.exists(bam + (".bai" if ext == ".csi" else ".csi"))
        with pysam.AlignmentFile(bam) as fh:
            assert fh.has_index() and sum(1 for _ in fh.fetch("c1")) == 1


def test_short_read_files_pair_in_order(tmp_path):
    ref = random_genome({"c1": 20_000}, seed=8)
    ref_fa = str(tmp_path / "ref.fa")
    write_fasta(ref, ref_fa)
    files = []
    for k in (1, 2):
        fq = str(tmp_path / f"s{k}_R1.fq.gz")
        simulate_reads(ref, 5, 150, 0.002, seed=k, path=fq, paired=True)
        files += [fq, fq.replace("_R1", "_R2")]
    run = Run(str(tmp_path / "out"), "genomes", False)
    bam = align.reads_to_bam(run, ref_fa, files, "short", str(tmp_path / "out" / "s.bam"), threads=2)
    with pysam.AlignmentFile(bam) as fh:
        reads = [r for r in fh.fetch("c1") if not r.is_secondary and not r.is_supplementary]
    assert sum(r.is_proper_pair for r in reads) > 0.9 * len(reads)
    # resume: a CSI index in place of the BAI is accepted
    pysam.index(bam, "-c")
    os.remove(bam + ".bai")
    mtime = os.path.getmtime(bam)
    assert align.reads_to_bam(run, ref_fa, files, "short", bam, threads=2) == bam
    assert os.path.getmtime(bam) == mtime
    with pytest.raises(SystemExit, match="odd number"):
        align.reads_to_bam(run, ref_fa, files[:3], "short", str(tmp_path / "out" / "t.bam"), threads=2)
