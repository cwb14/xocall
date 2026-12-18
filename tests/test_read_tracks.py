"""Pileup track from reads on the reference: homozygous and heterozygous sites at the planted 0-based
positions, and a callable depth window taken from the sample's own depth."""
import shlex
import subprocess

import numpy as np
import pytest

from xocall.genomes import read_tracks as R
from xocall.genomes import _constants as K
from xocall.run import find_exe
from xocall.simulate.genome import random_genome, simulate_reads, write_fasta

BASES = "ACGT"


def bam_from(tmp_path, ref_fa, haps, depth, name, extra=None):
    """Reads from each haplotype (dict chrom->seq) at depth/len(haps); optional extra (seqs, depth)."""
    fqs = []
    for k, h in enumerate(haps):
        fq = tmp_path / f"{name}.h{k}.fq"
        simulate_reads(h, depth / len(haps), 150, 0.002, seed=11 + k, path=str(fq))
        fqs.append(fq)
    if extra is not None:
        fq = tmp_path / f"{name}.x.fq"
        simulate_reads(extra[0], extra[1], 150, 0.002, seed=99, path=str(fq))
        fqs.append(fq)
    allfq = tmp_path / f"{name}.fq"
    allfq.write_bytes(b"".join(f.read_bytes() for f in fqs))
    bam = tmp_path / f"{name}.bam"
    mm, st = find_exe("minimap2"), find_exe("samtools")
    cmd = (f"{shlex.quote(mm)} -ax sr -t 2 {shlex.quote(str(ref_fa))} {shlex.quote(str(allfq))} 2>/dev/null | "
           f"{shlex.quote(st)} sort -o {shlex.quote(str(bam))} - 2>/dev/null && {shlex.quote(st)} index {shlex.quote(str(bam))}")
    subprocess.run(["bash", "-o", "pipefail", "-c", cmd], check=True)
    return str(bam)


@pytest.fixture
def ref(tmp_path):
    seqs = random_genome({"c1": 8000, "c2": 4000}, seed=3)
    fa = tmp_path / "ref.fa"
    write_fasta(seqs, str(fa))
    return str(fa), seqs


def mutate_at(seq, pos, alt):
    return seq[:pos] + alt + seq[pos + 1:]


def test_hom_and_het_sites(tmp_path, ref):
    fa, seqs = ref
    hom_alt = BASES[(BASES.index(seqs["c1"][500]) + 1) % 4]
    het_alt = BASES[(BASES.index(seqs["c1"][900]) + 2) % 4]
    h1 = dict(seqs, c1=mutate_at(mutate_at(seqs["c1"], 500, hom_alt), 900, het_alt))
    h2 = dict(seqs, c1=mutate_at(seqs["c1"], 500, hom_alt))
    bam = bam_from(tmp_path, fa, [h1, h2], 30, "s")
    cal = R.bam_to_track(bam, fa, ["c1", "c2"], str(tmp_path / "s.npz"), threads=1)
    tr = np.load(tmp_path / "s.npz")
    assert tr["c1|snv_pos"].tolist() == [500]
    assert tr["c1|snv_alt"].tolist() == [BASES.index(hom_alt)]
    assert tr["c1|snv_ref"].tolist() == [BASES.index(seqs["c1"][500])]
    assert tr["c1|het_pos"].tolist() == [900]
    assert tr["c2|snv_pos"].size == 0 and tr["c2|het_pos"].size == 0
    assert np.all(tr["c1|bchain"] == 0) and np.all(tr["c2|bchain"] == 1)
    assert 7000 < cal["c1"] <= 8000 and 3000 < cal["c2"] <= 4000
    assert str(tr["track_kind"]) == "reads"


def test_depth_window_from_data(tmp_path, ref):
    fa, seqs = ref
    # a 1-kb stretch of c1 gets 2x extra reads (3x depth in total): outside the window, not callable
    extra = ({"dup": seqs["c1"][3000:4000]}, 40)
    bam = bam_from(tmp_path, fa, [seqs], 20, "d20", extra=extra)
    R.bam_to_track(bam, fa, ["c1", "c2"], str(tmp_path / "d20.npz"), threads=2)
    tr = np.load(tmp_path / "d20.npz")
    med, lo, hi = tr["depth_window"][:3]
    assert 15 <= med <= 25
    assert lo == max(K.MIN_DEPTH, med * K.DEPTH_LOW_FACTOR) and hi == med * K.DEPTH_HIGH_FACTOR
    def callable_in(chrom, a, b):
        x = np.minimum(tr[f"{chrom}|be"], b) - np.maximum(tr[f"{chrom}|bs"], a)
        return x[x > 0].sum()
    assert callable_in("c1", 3200, 3800) == 0                # triple depth: not callable
    # ordinary depth: callable except Poisson dips below median/2 (about 1% of bases at 20x)
    assert callable_in("c1", 4500, 7500) + callable_in("c2", 500, 3500) > 0.9 * 6000
    # a shallower sample gets its own, narrower window
    bam8 = bam_from(tmp_path, fa, [seqs], 8, "d8")
    R.bam_to_track(bam8, fa, ["c1", "c2"], str(tmp_path / "d8.npz"), threads=1)
    med8, lo8, hi8 = np.load(tmp_path / "d8.npz")["depth_window"][:3]
    assert 5 <= med8 <= 11 and hi8 == 2 * med8 and hi8 < hi


def test_resume_reuses_parts(tmp_path, ref):
    fa, seqs = ref
    bam = bam_from(tmp_path, fa, [seqs], 10, "r")
    out = str(tmp_path / "r.npz")
    R.bam_to_track(bam, fa, ["c1", "c2"], out, threads=1)
    parts = sorted((tmp_path / "r.npz.parts").iterdir())
    assert len(parts) == 2
    mt = [p.stat().st_mtime_ns for p in parts]
    R.bam_to_track(bam, fa, ["c1", "c2"], out, threads=1)
    assert [p.stat().st_mtime_ns for p in sorted((tmp_path / "r.npz.parts").iterdir())] == mt


def test_too_shallow_fails(tmp_path, ref):
    fa, seqs = ref
    bam = bam_from(tmp_path, fa, [seqs], 1, "shallow")
    with pytest.raises(SystemExit, match="depth"):
        R.bam_to_track(bam, fa, ["c1", "c2"], str(tmp_path / "x.npz"), threads=1)


def test_median_depth_over_covered_bases(tmp_path, ref):
    """Reads cover only c1[0, 3000) of a 12-kb reference: bases without a read (deleted, unassembled or
    unmappable in the sample) do not pull the median depth down."""
    fa, seqs = ref
    bam = bam_from(tmp_path, fa, [{"c1": seqs["c1"][:3000]}], 20, "part")
    cal = R.bam_to_track(bam, fa, ["c1", "c2"], str(tmp_path / "p.npz"), threads=1)
    with np.load(tmp_path / "p.npz") as tr:
        med = tr["depth_window"][0]
    assert 15 <= med <= 25
    assert 2500 < cal["c1"] <= 3000 and cal["c2"] == 0
