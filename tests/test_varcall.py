import os
import pathlib
import shutil
import subprocess

import numpy as np
import pysam
import pytest

from xocall import varcall
from xocall.run import Run, find_exe
from xocall.simulate.genome import mutate, r2_path, random_genome, simulate_reads, write_fasta


def _bam(tmp_path, name, haplotypes, ref_fa, seed, paired):
    """Reads of a diploid sample (one set of sequences per haplotype) mapped to the reference: BAM path."""
    mates = [str(tmp_path / f"{name}_R1.fq")] + ([str(tmp_path / f"{name}_R2.fq")] if paired else [])
    texts = [[] for _ in mates]
    for h, seqs in enumerate(haplotypes):
        fq = str(tmp_path / f"{name}.h{h}_R1.fq")
        simulate_reads(seqs, 15, 100, 0.001, seed + h, fq, paired=paired)
        for i, part in enumerate([fq] + ([r2_path(fq)] if paired else [])):
            lines = pathlib.Path(part).read_text().splitlines()
            lines[0::4] = [f"@h{h}_{x[1:]}" for x in lines[0::4]]      # names unique across haplotypes
            texts[i].append("\n".join(lines) + "\n")
    for path, parts in zip(mates, texts):
        pathlib.Path(path).write_text("".join(parts))
    sam = str(tmp_path / f"{name}.sam")
    with open(sam, "w") as out:
        subprocess.run([find_exe("minimap2"), "-a", "-x", "sr", "-R", f"@RG\\tID:{name}\\tSM:other_{name}",
                        ref_fa] + mates, stdout=out, stderr=subprocess.DEVNULL, check=True)
    bam = str(tmp_path / f"{name} sorted.bam")                         # a path with a space
    pysam.sort("-o", bam, sam)
    return bam


def test_two_samples_e2e(tmp_path):
    sizes = {"c1": 30_000, "c2": 12_000}
    ref = random_genome(sizes, seed=5)
    ref_fa = str(tmp_path / "ref.fa")
    write_fasta(ref, ref_fa)
    rng = np.random.default_rng(1)
    het, hom = 9_999, 20_500                                           # 0-based positions on c1
    with_hom = dict(ref, c1=mutate(ref["c1"], np.array([hom]), rng))
    both = dict(ref, c1=mutate(with_hom["c1"], np.array([het]), rng))
    # sample a: heterozygous at `het`, homozygous for the other base at `hom`; sample b: reference at both
    bams = {"a": _bam(tmp_path, "a", [with_hom, both], ref_fa, 10, paired=True),
            "b": _bam(tmp_path, "b", [ref, ref], ref_fa, 20, paired=False)}
    # the alignments sit in a folder that cannot be written to; a has no index, b has one
    locked = tmp_path / "alignments"
    locked.mkdir()
    for name in bams:
        bams[name] = shutil.move(bams[name], str(locked / os.path.basename(bams[name])))
    pysam.index(bams["b"])
    before = sorted(os.listdir(locked))
    locked.chmod(0o555)
    run = Run(str(tmp_path / "out"), "family", False)
    try:
        out = varcall.call(run, ref_fa, bams, ["c1", "c2"], 2, str(tmp_path / "out" / "work" / "calls.bcf"))
        assert sorted(os.listdir(locked)) == before                    # nothing was written next to the alignments
    finally:
        locked.chmod(0o755)
    links = sorted(os.listdir(os.path.join(run.work, "varcall_bams")))
    assert len(links) == 2 and links[0].endswith("a sorted.bam") and links[1] == links[0] + ".bai"   # only a's
    assert out.endswith("calls.bcf") and os.path.exists(out) and os.path.exists(out + ".csi")
    with pysam.VariantFile(out) as vf:
        assert list(vf.header.samples) == ["a", "b"]                   # names from the dict, not the read groups
        recs = {(r.chrom, r.pos): (r.ref, r.alts, {s: r.samples[s]["AD"] for s in "ab"}, "DP" in r.format)
                for r in vf}
    assert ("c1", het + 1) in recs and ("c1", hom + 1) in recs         # VCF positions are 1-based
    assert len(recs) <= 4                                              # no flood of false sites
    assert all(len(r[0]) == 1 and all(len(a) == 1 for a in r[1]) for r in recs.values())      # no indels
    r_ref, r_alts, ad, has_dp = recs[("c1", het + 1)]
    assert r_ref == ref["c1"][het] and r_alts[0] == both["c1"][het] and has_dp
    assert min(ad["a"]) >= 5 and sum(ad["a"]) >= 18 and ad["b"][1] == 0 and ad["b"][0] >= 8
    r_ref, r_alts, ad, _ = recs[("c1", hom + 1)]
    assert ad["a"][0] <= 1 and ad["a"][1] >= 18 and ad["b"][1] == 0
    assert not os.path.exists(os.path.join(run.work, "varcall_parts"))
    log = pathlib.Path(run.outdir, "xocall.log").read_text()
    assert "mpileup" in log and " -A " in log and " -I " in log


def test_chunks_cover_each_chromosome_once():
    regs = varcall.regions({"c1": 25, "c2": 10, "c3": 7}, ["c1", "c3"], 10)
    assert regs == ["c1:1-10", "c1:11-20", "c1:21-25", "c3:1-7"]       # 1-based, closed, as bcftools reads them


def test_open_file_limit_is_checked_before_anything_runs(tmp_path, monkeypatch):
    raised = []
    monkeypatch.setattr(varcall.resource, "setrlimit", lambda what, lim: raised.append(lim))
    # 1000 samples: every mpileup process opens 1000 alignments and 1000 indexes
    monkeypatch.setattr(varcall.resource, "getrlimit", lambda what: (1024, 1024))
    with pytest.raises(SystemExit) as e:
        varcall._check_open_files(1000, 4)
    msg = str(e.value)
    assert "ulimit -n 2016" in msg and "1024" in msg and "2000 files" in msg and "per process" in msg
    assert not raised
    varcall._check_open_files(100, 4)                                  # 216 files fit
    # a soft limit below the hard limit is raised without asking
    monkeypatch.setattr(varcall.resource, "getrlimit", lambda what: (1024, 4096))
    varcall._check_open_files(1000, 4)
    assert raised == [(2016, 4096)]
    # the check comes before any file is opened or any program is run
    monkeypatch.setattr(varcall.resource, "getrlimit", lambda what: (8, 8))
    ref_fa = str(tmp_path / "ref.fa")
    write_fasta(random_genome({"c1": 2_000}, seed=1), ref_fa)
    bam = str(tmp_path / "x.bam")
    with pysam.AlignmentFile(bam, "wb", header={"HD": {"VN": "1.6", "SO": "coordinate"},
                                               "SQ": [{"SN": "c1", "LN": 2_000}]}):
        pass
    run = Run(str(tmp_path / "out"), "family", False)
    with pytest.raises(SystemExit, match="ulimit -n"):
        varcall.call(run, ref_fa, {"x": bam}, ["c1"], 2, str(tmp_path / "out" / "calls.bcf"))
    assert not os.path.exists(os.path.join(run.work, "varcall_parts")) and not os.path.exists(bam + ".bai")


def test_reference_in_a_read_only_folder(tmp_path):
    # without an index beside it, the reference is linked and indexed in the work folder; nothing is written
    # next to the user's file
    ref = random_genome({"c1": 20_000}, seed=7)
    ref_fa = str(tmp_path / "ref.fa")
    write_fasta(ref, ref_fa)
    bam = _bam(tmp_path, "a", [ref, ref], ref_fa, 3, paired=False)
    pysam.index(bam)
    locked = tmp_path / "reference"
    locked.mkdir()
    moved = shutil.move(ref_fa, str(locked / "ref.fa"))
    for x in (ref_fa + ".fai", moved + ".fai"):
        if os.path.exists(x):
            os.remove(x)
    locked.chmod(0o555)
    run = Run(str(tmp_path / "out"), "family", False)
    try:
        out = varcall.call(run, moved, {"a": bam}, ["c1"], 1, str(tmp_path / "out" / "work" / "calls.bcf"))
        assert sorted(os.listdir(locked)) == ["ref.fa"]
    finally:
        locked.chmod(0o755)
    assert os.path.exists(out) and os.path.exists(os.path.join(run.work, "varcall_ref", "ref.fa.fai"))
