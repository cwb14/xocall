"""The layout of an output folder, short chromosome names, and the question about the cross type."""
import os
import subprocess

import pytest

from xocall import layout, refs
from xocall.family import pipeline
from xocall.samplesheet import Sample


def test_secondary_files_go_to_details_and_replace_old_copies(tmp_path):
    d = str(tmp_path)
    (tmp_path / "power.tsv").write_text("old\n")
    assert layout.find(d, "power.tsv") == os.path.join(d, "power.tsv")          # a folder of an earlier version
    new = layout.place(d, "power.tsv")
    assert new == os.path.join(d, "details", "power.tsv") and not (tmp_path / "power.tsv").exists()
    assert layout.find(d, "power.tsv") == new
    assert layout.place(d, "crossovers.tsv") == layout.find(d, "crossovers.tsv") == os.path.join(d, "crossovers.tsv")


def test_a_folder_of_an_earlier_version_is_tidied(tmp_path):
    for f in ("pairs.tsv", "crossovers.tsv"):
        (tmp_path / f).write_text(f)
    layout.tidy(str(tmp_path))                                                  # not a run folder: left alone
    assert (tmp_path / "pairs.tsv").exists()
    (tmp_path / "run.json").write_text("{}")
    layout.tidy(str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == ["crossovers.tsv", "details"]
    assert sorted(os.listdir(tmp_path / "details")) == ["pairs.tsv", "run.json"]


def test_text_names_the_folder_once():
    text = "see nocall.bed, control_crossovers.tsv and crossovers.tsv; short_tracts.tsv. work/planted.tsv"
    want = ("see details/nocall.bed, details/control_crossovers.tsv and crossovers.tsv; details/short_tracts.tsv. "
            "work/planted.tsv")
    assert layout.point(text) == want and layout.point(want) == want


HEADERS = [">NC_029256.1 Oryza sativa Japonica Group cultivar Nipponbare chromosome 1, IRGSP-1.0",
           ">NC_003071.7 Arabidopsis thaliana chromosome 2, partial sequence",
           ">CM000663.2 Homo sapiens chromosome X, GRCh38.p14 Primary Assembly",
           ">NW_029256.1 Oryza sativa unplaced scaffold",
           ">NT_187361.1 Homo sapiens chromosome 1 unlocalized genomic scaffold, GRCh38.p14 Primary Assembly",
           ">chr7 something chromosome 8"]


@pytest.mark.parametrize("gz", [False, True])
def test_short_names_come_from_ncbi_headers(tmp_path, gz):
    fa = tmp_path / "ref.fa"
    fa.write_text("".join(h + "\n" + "ACGTACGTAC\n" * 9000 + "ACG\n" for h in HEADERS))
    if gz:
        subprocess.run(["bgzip", str(fa)], check=True)
        fa = tmp_path / "ref.fa.gz"
    names = list(refs.read_fai(str(fa)))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert refs.short_names(str(fa), names) == {"NC_029256.1": "Chr1", "NC_003071.7": "Chr2", "CM000663.2": "ChrX"}
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before          # the index is only read


def test_a_reference_changed_after_the_run_gives_no_short_names(tmp_path):
    fa = tmp_path / "ref.fa"
    fa.write_text(HEADERS[0] + "\n" + "ACGT\n" * 5000 + HEADERS[1] + "\nACGT\n")
    names = list(refs.read_fai(str(fa)))
    fa.write_text(HEADERS[0] + "\nACGT\n")
    assert refs.short_names(str(fa), names) == {"NC_029256.1": "Chr1"}


def test_no_short_names_when_two_sequences_would_share_one(tmp_path):
    fa = tmp_path / "ref.fa"
    fa.write_text(">NC_000001.1 x chromosome 1, hap1\nACGT\n>NC_000002.1 x chromosome 1, hap2\nACGT\n")
    assert refs.short_names(str(fa), list(refs.read_fai(str(fa)))) == {}


def _s(name, role, kind):
    return Sample(name, role, ["x"], kind)


def test_reads_without_both_parents_need_the_cross_before_mapping():
    kids = [_s(f"k{i}", "offspring", "fastq") for i in range(3)]
    one, two = _s("P1", "parent1", "fastq"), _s("P2", "parent2", "fasta")
    for given in (kids, kids + [one]):
        with pytest.raises(SystemExit, match="--cross f2"):
            pipeline._need_cross(given, "auto")
    for given, cross in ((kids, "f2"), (kids + [one, two], "auto"), ([_s("k", "offspring", "vcf")], "auto"),
                         ([_s("g", "gametes", "bam")], "auto")):
        pipeline._need_cross(given, cross)
