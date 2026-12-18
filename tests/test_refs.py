import logging
import os

import pytest

from xocall import refs


def test_select_chroms_95pct():
    sizes = {"a": 100, "b": 90, "c": 5, "d": 3, "e": 2}
    assert refs.select_chroms(sizes, None) == ["a", "b"]


def test_select_chroms_keeps_reference_order():
    sizes = {"small": 10, "big": 100, "mid": 90}
    assert refs.select_chroms(sizes, None) == ["big", "mid"]


def test_select_chroms_by_name():
    sizes = {"a": 100, "b": 90, "c": 5}
    assert refs.select_chroms(sizes, ["c", "a"]) == ["c", "a"]
    with pytest.raises(SystemExit, match="zz"):
        refs.select_chroms(sizes, ["a", "zz"])


def test_name_mismatch_message():
    with pytest.raises(SystemExit) as ex:
        refs.check_names({"chr1", "chr2", "chr3", "chr4"}, {"1", "2", "3", "4"}, "calls.vcf.gz")
    msg = str(ex.value)
    assert "calls.vcf.gz" in msg
    assert "chr1" in msg and "1," in msg
    assert "chr" in msg and "prefix" in msg


def test_vcf_without_contig_lines_is_checked_by_its_records(tmp_path):
    """A VCF whose header lists no ##contig lines: its records name the sequences. Shared names pass; names that
    really differ are refused with the names of both sides."""
    head = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    ok, bad = tmp_path / "ok.vcf", tmp_path / "bad.vcf"
    ok.write_text(head + "chr2\t5\t.\tA\tC\t50\tPASS\t.\n")
    bad.write_text(head + "scaffold_7\t5\t.\tA\tC\t50\tPASS\t.\nscaffold_9\t5\t.\tA\tC\t50\tPASS\t.\n")
    refs.check_vcf_names({"chr1", "chr2"}, str(ok))
    with pytest.raises(SystemExit) as e:
        refs.check_vcf_names({"chr1", "chr2"}, str(bad))
    msg = str(e.value)
    assert "reference: chr1, chr2" in msg and "scaffold_7, scaffold_9" in msg and "(empty)" not in msg


def test_partial_name_overlap_warns(caplog, monkeypatch):
    monkeypatch.setattr(logging.getLogger("xocall"), "propagate", True)
    caplog.set_level(logging.WARNING, logger="xocall")
    refs.check_names({"chr1", "chr2"}, {"chr1", "chr2", "chrM"}, "x.bam")
    assert "chrM" in caplog.text


def test_read_fai_builds_index(tiny_ref):
    path, seqs = tiny_ref
    assert not os.path.exists(path + ".fai")
    sizes = refs.read_fai(path)
    assert sizes == {k: len(v) for k, v in seqs.items()}
    assert list(sizes) == ["c1", "c2", "c3"]
    assert os.path.exists(path + ".fai")


def test_read_fai_missing_file(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        refs.read_fai(str(tmp_path / "nope.fa"))
