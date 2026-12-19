import gzip
import os
import sys

import numpy as np
import pandas as pd
import pytest

from xocall import model
from xocall.biology import _constants as K
from xocall.report import pipeline, tables

SIZES = {"c1": 300_000, "c2": 200_000}


@pytest.fixture(autouse=True)
def no_figure(monkeypatch):
    """These tests are about reading tables; the figures have their own tests."""
    monkeypatch.setitem(sys.modules, "xocall.report.figure", None)


def _write(path, text):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt") as fh:
        fh.write(text)
    return str(path)


def test_iter_table_reads_like_read_table(tmp_path):
    rows = "".join(f"{c}\t{i}\t{v}\n" for i, (c, v) in enumerate(
        [("01", "1.5"), ("1", "NA"), ("chrX", ""), ("01", "nan"), ("2", "7"), ("1", "8"), ("3", "9")]))
    p = _write(tmp_path / "t.tsv.gz", "# intervals are 0-based, half-open\n# second note\nchrom\tpos\trate\n" + rows)
    chunks = list(tables.iter_table(p, chunksize=3))
    assert [len(c) for c in chunks] == [3, 3, 1]
    whole = tables.read_table(p)
    got = pd.concat(chunks, ignore_index=True)
    pd.testing.assert_frame_equal(got, whole)
    assert got["chrom"].tolist() == ["01", "1", "chrX", "01", "2", "1", "3"]     # chromosome names stay text
    assert got["rate"].isna().tolist() == [False, True, True, True, False, False, False]
    only = list(tables.iter_table(p, columns=["chrom"], chunksize=100))
    assert len(only) == 1 and list(only[0].columns) == ["chrom"]


def test_iter_table_header_only_gives_its_columns(tmp_path):
    p = _write(tmp_path / "h.tsv", "# note\nchrom\tstart\n")
    chunks = list(tables.iter_table(p))
    assert len(chunks) == 1 and chunks[0].empty and list(chunks[0].columns) == ["chrom", "start"]


def test_iter_bed_columns_types_and_empty_files(tmp_path):
    nocall = _write(tmp_path / "nocall.bed", "".join(f"1\t{i * 10}\t{i * 10 + 5}\tno_markers\n" for i in range(5)))
    chunks = list(tables.iter_bed(nocall, chunksize=2))
    assert [len(c) for c in chunks] == [2, 2, 1]
    assert list(chunks[0].columns) == ["chrom", "start", "end"]
    assert chunks[0]["chrom"].tolist() == ["1", "1"] and chunks[0]["start"].dtype == np.int64
    named = next(tables.iter_bed(nocall, names=["chrom", "start", "end", "reason"]))
    assert named["reason"].iloc[0] == "no_markers"
    markers = _write(tmp_path / "m.bed.gz",
                     "track name=m\n#chrom\tstart\tend\ta1\ta2\nc1\t9\t10\tA\tG\nc2\t0\t1\tC\tT\n")
    m = pd.concat(tables.iter_bed(markers))
    assert list(m.columns) == ["chrom", "start", "end", "a1", "a2"] and m["end"].tolist() == [10, 1]
    assert list(tables.iter_bed(_write(tmp_path / "empty.bed", ""))) == []
    assert list(tables.iter_bed(_write(tmp_path / "head.bed.gz", "#chrom\tstart\tend\n"))) == []


MIXED = {                         # a column's values in rows 1-4; read in chunks, each chunk alone would differ
    "int_then_text": ["0", "1", "2", "A"], "int_then_na": ["1", "2", "NA", "NA"], "na_then_int": ["NA", "", "1", "2"],
    "bool_then_na": ["True", "False", "NA", "NA"], "na_then_bool": ["nan", "NA", "True", "False"],
    "bool_then_int": ["True", "False", "1", "0"], "float_then_int": ["1.5", "2", "3", "4"],
    "int_then_float": ["1", "2", "3", "4.5"], "text_then_na": ["a", "b", "NA", "NA"], "all_na": ["NA"] * 4,
    "bool": ["True", "False", "True", "True"], "text": ["a", "b", "c", "d"], "int": ["5", "6", "7", "8"]}


@pytest.fixture
def mixed_kinds(monkeypatch):
    """The columns of MIXED known as numbers or flags, as xocall's own columns would be."""
    monkeypatch.setattr(tables, "NUMBERS", tables.NUMBERS | {"int_then_text", "int_then_na", "na_then_int",
                                                             "bool_then_int", "float_then_int", "int_then_float",
                                                             "all_na", "int"})
    monkeypatch.setattr(tables, "FLAGS", tables.FLAGS | {"bool_then_na", "na_then_bool", "bool"})


def _mixed(path):
    rows = "".join("1\t" + "\t".join(v[i] for v in MIXED.values()) + "\n" for i in range(4))
    return _write(path, "# a header line\nchrom\t" + "\t".join(MIXED) + "\n" + rows)


@pytest.mark.parametrize("chunk", [1, 2, 3, 100])
def test_iter_table_gives_read_tables_types_in_every_chunk(tmp_path, chunk, mixed_kinds):
    """pandas guesses a column's type from the rows it reads, so chunks read alone can disagree with each other
    and with the whole table: every chunk has the types read_table gives the whole table."""
    path = _mixed(tmp_path / "m.tsv.gz")
    whole = tables.read_table(path)
    chunks = list(tables.iter_table(path, chunksize=chunk))
    assert len(chunks) == -(-4 // chunk)
    for c in chunks:
        assert c.dtypes.to_dict() == whole.dtypes.to_dict()
    pd.testing.assert_frame_equal(pd.concat(chunks, ignore_index=True), whole)
    some = ["int_then_na", "chrom", "bool_then_na"]
    for c in tables.iter_table(path, columns=some, chunksize=chunk):
        assert c.dtypes.to_dict() == whole[["chrom", "int_then_na", "bool_then_na"]].dtypes.to_dict()


def test_iter_table_with_given_types_reads_once(tmp_path, monkeypatch, mixed_kinds):
    path = _mixed(tmp_path / "m.tsv")
    calls, real = [], pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: calls.append(1) or real(*a, **k))
    got = pd.concat(tables.iter_table(path, columns=["chrom", "int", "text"], chunksize=1,
                                      dtype={"int": "float64", "text": str}), ignore_index=True)
    assert len(calls) == 1 and got["int"].dtype == "float64" and got["chrom"].tolist() == ["1"] * 4


def test_iter_bed_named_columns_keep_one_type(tmp_path):
    path = _write(tmp_path / "m.bed", "#chrom\tstart\tend\ta1\tscore\n" + "".join(
        f"c1\t{i}\t{i + 1}\t{a}\t{d}\n" for i, (a, d) in enumerate([("0", "3"), ("1", "4"), ("A", "NA")])))
    types = {tuple(str(t) for t in c.dtypes) for c in tables.iter_bed(path, chunksize=1)}
    assert types == {("str", "int64", "int64", "str", "float64")}


NAMES = ["001", "2.10", "NA", "1e5", "nan", "007"]        # names a user may give: they read back as written


@pytest.mark.parametrize("chunk", [1, 2, 100])
def test_names_are_text_as_written(tmp_path, chunk):
    rows = "".join(f"{n}\t{n}\t{n}|ref\t{i * 10}\t{'NA' if i == 2 else i / 4}\t{'True' if i % 2 else 'False'}\t"
                   f"{'NA' if i == 3 else 'ok'}\t{n}\n" for i, n in enumerate(NAMES))
    p = _write(tmp_path / "n.tsv", "# a note\nsample\tchrom\tpair\tstart\trate\tfound\treason\tunknown_column\n"
               + rows)
    for df in (tables.read_table(p), pd.concat(tables.iter_table(p, chunksize=chunk), ignore_index=True)):
        for c in ("sample", "chrom", "unknown_column"):
            assert df[c].tolist() == NAMES, c                     # text in every column not known as a number
        assert df["pair"].tolist() == [f"{n}|ref" for n in NAMES]
        assert df["start"].dtype == np.int64 and df["rate"].isna().tolist() == [False, False, True] + [False] * 3
        assert df["found"].dtype == bool and df["found"].tolist() == [False, True] * 3
        assert df["reason"].isna().tolist() == [False, False, False, True, False, False]   # NA: no reason given


def test_empty_text_is_missing_and_a_known_number_column_may_hold_text(tmp_path):
    p = _write(tmp_path / "pairs.tsv", "pair\tcallable\tnote\nA|B\tmeasured\t\nA|C\tNA\tNA\n")
    df = tables.read_table(p)
    assert df["callable"].tolist()[0] == "measured" and df["note"].isna().all()


def test_count_rows(tmp_path):
    p = _write(tmp_path / "c.tsv", "# intervals are 0-based, half-open\nsample\tread\tchrom\n"
               + "".join(f"s\tr{i}\tc1\n" for i in range(23)))
    assert tables.count_rows(p) == 23 == len(tables.read_table(p))
    assert tables.count_rows(_write(tmp_path / "h.tsv", "# note\nsample\tread\n")) == 0
    assert tables.count_rows(_write(tmp_path / "z.tsv", "")) == 0


# ---------------------------------------------------------------- memory guard: rows held, never megabytes

N_ROWS = 1_050          # every large table has this many rows, ten times the chunk size set below
CHUNK = 100


def _pool_run_with_large_tables(d):
    """A finished pool run with every large table a door can write, each N_ROWS rows long."""
    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(d, "work"))
    rows = []
    for c, size in SIZES.items():
        for p in rng.integers(0, size - 1000, size=60):
            rows.append((c, p, p + 500, p + 250, 500, "pool", f"r{len(rows)}", "pool", "p1", "p2", 5, 5, 8.0, "PASS",
                         f"x{len(rows)}"))
    model.write_crossovers(pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS), d)
    ex = model.Exposure(SIZES)
    for c, size in SIZES.items():
        ex.add(c, [0], [size], 40)
    ex.save(os.path.join(d, "work", "exposure.npz"))
    model.write_meta(model.RunMeta(design="pool", cross=None, n_units=5000, meioses_per_unit=1.0, rate_unit="cM/Mb",
                                   chrom_sizes=SIZES), d)
    pos = np.arange(N_ROWS) * 100
    _write(os.path.join(d, "reads_evidence.tsv.gz"), "sample\tread\tchrom\tkind\tpos\tallele\n" + "".join(
        f"pollen\tr{i // 10}\tc1\tcrossover\t{p}\t{i % 2}\n" for i, p in enumerate(pos)))
    _write(os.path.join(d, "complex_reads.tsv"), "# intervals are 0-based, half-open\nsample\tread\tchrom\tstart\t"
           "end\treason\tn_loci\n" + "".join(f"pollen\tq{i}\tc1\t{p}\t{p + 50}\tsupplementary\t0\n"
                                             for i, p in enumerate(pos)))
    _write(os.path.join(d, "blocks.tsv.gz"), "# intervals are 0-based, half-open\nchrom\tpair\tunit\tstart\tend\n"
           + "".join(f"c1\ta|b\t1\t{p}\t{p + 100}\n" for p in pos))
    _write(os.path.join(d, "switches.tsv.gz"), "# intervals are 0-based, half-open\nchrom\tpair\tunit\tstart\tend\n"
           + "".join(f"c1\ta|b\t1\t{p}\t{p + 10}\n" for p in pos))
    _write(os.path.join(d, "nocall.bed"), "".join(f"c1\t{p}\t{p + 20}\tno_markers\n" for p in pos))
    _write(os.path.join(d, "markers.bed.gz"), "#chrom\tstart\tend\ta1\ta2\tphase_set\n" + "".join(
        f"c1\t{p}\t{p + 1}\tA\tG\t0\n" for p in pos))
    return d


LARGE = ("reads_evidence.tsv.gz", "complex_reads.tsv", "blocks.tsv.gz", "switches.tsv.gz", "nocall.bed",
         "markers.bed.gz")


class _Reader:
    """A chunked pandas reader that notes the rows of every chunk it hands out."""

    def __init__(self, inner, name, held):
        self.inner, self.name, self.held = inner, name, held

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.inner.close()

    def __iter__(self):
        for chunk in self.inner:
            self.held[self.name] = max(self.held.get(self.name, 0), len(chunk))
            yield chunk

    def close(self):
        self.inner.close()


def test_report_never_holds_a_large_table_whole(tmp_path, monkeypatch):
    """The report and load_run read per-read, per-block and per-stretch tables in chunks of at most
    K.CHUNK_ROWS rows: no data frame of more rows is ever made from them, however long they are."""
    d = _pool_run_with_large_tables(str(tmp_path / "pool"))
    monkeypatch.setattr(K, "CHUNK_ROWS", CHUNK)
    held, real = {}, pd.read_csv

    def spy(src, *a, **kw):
        name = os.path.basename(str(getattr(src, "name", src)))
        out = real(src, *a, **kw)
        if kw.get("chunksize"):
            return _Reader(out, name, held)
        held[name] = max(held.get(name, 0), len(out))
        return out

    monkeypatch.setattr(pd, "read_csv", spy)
    pipeline.build(d)
    run = pipeline.load_run(d)
    for name in LARGE:
        assert held.get(name, 0) <= CHUNK, (name, held.get(name))
    assert held.get("complex_reads.tsv", 0) > 0                     # it was read, in chunks
    with open(os.path.join(d, "summary.md")) as fh:
        assert f"Reads set aside (details/complex_reads.tsv): {N_ROWS:,} aligned in two places" in fh.read()
    assert not {"blocks", "reads_evidence", "complex_reads", "nocall", "markers", "switches"} & set(run)
    want = {"blocks": "blocks.tsv.gz", "reads_evidence": "reads_evidence.tsv.gz", "complex_reads": "complex_reads.tsv",
            "nocall": "nocall.bed", "markers": "markers.bed.gz", "switches": "switches.tsv.gz"}
    assert run["files"] == {k: os.path.join(os.path.abspath(d), v) for k, v in want.items()}


def test_plantings_anywhere_are_numbers(tmp_path):
    p = tmp_path / "power.tsv"
    p.write_text("pair\tchrom\tn_planted_any\tscope\nx|y\tc1\t400\tsequence\n")
    df = tables.read_table(str(p))
    assert df["n_planted_any"].dtype.kind in "if" and df["scope"].tolist() == ["sequence"]
