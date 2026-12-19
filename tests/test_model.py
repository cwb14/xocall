import os

import numpy as np
import pandas as pd
import pytest

from xocall import model


def _xo(**kw):
    row = dict(chrom="chr", start=10, end=20, mid=15, width=10, design="family", unit="kid1", track="parent1",
               left_state="0", right_state="1", support_left=4, support_right=6, lod=12.5, filter="PASS",
               event_id="xo1")
    row.update(kw)
    return row


def test_empty_crossovers():
    df = model.empty_crossovers()
    assert list(df.columns) == model.CROSSOVER_COLUMNS and len(df) == 0
    assert df["start"].dtype == np.int64 and df["lod"].dtype == np.float64


def test_bed_is_half_open(tmp_path):
    df = pd.DataFrame([_xo(), _xo(start=5, end=6, mid=5, width=1, lod=500.0, event_id="xo2", chrom="a")])
    model.write_crossovers(df, str(tmp_path))
    bed = (tmp_path / "crossovers.bed").read_text().splitlines()
    assert bed[0].startswith("chr\t10\t20\txo1\t125")
    assert bed[1] == "a\t5\t6\txo2\t1000"
    tsv = (tmp_path / "crossovers.tsv").read_text().splitlines()
    assert tsv[0] == "# intervals are 0-based, half-open"
    assert tsv[1].split("\t") == model.CROSSOVER_COLUMNS


def test_crossovers_roundtrip_keeps_extra_columns(tmp_path):
    df = pd.DataFrame([_xo(), _xo(start=30, end=40, mid=35, event_id="xo2", lod=float("nan"))])
    df["lineage"] = ["L1", "unresolved"]
    model.write_crossovers(df, str(tmp_path))
    back = model.read_crossovers(str(tmp_path))
    assert list(back.columns) == model.CROSSOVER_COLUMNS + ["lineage"]
    assert back["start"].tolist() == [10, 30] and back["end"].dtype == np.int64
    assert back["lineage"].tolist() == ["L1", "unresolved"]
    assert np.isnan(back["lod"].iloc[1])
    bed = (tmp_path / "crossovers.bed").read_text().splitlines()
    assert bed[1].split("\t")[4] == "0"


def test_bed_holds_only_passing_calls(tmp_path):
    """A genome browser shows every BED row as a call: the flagged ones stay in crossovers.tsv only."""
    df = pd.DataFrame([_xo(), _xo(start=30, end=40, mid=35, event_id="xo2", filter="near_end"),
                       _xo(start=50, end=60, mid=55, event_id="xo3", filter="low_support")])
    model.write_crossovers(df, str(tmp_path))
    bed = [ln.split("\t") for ln in (tmp_path / "crossovers.bed").read_text().splitlines()]
    assert [b[3] for b in bed] == ["xo1"]
    assert model.read_crossovers(str(tmp_path))["filter"].tolist() == ["PASS", "near_end", "low_support"]


def test_empty_crossovers_roundtrip(tmp_path):
    model.write_crossovers(model.empty_crossovers(), str(tmp_path))
    back = model.read_crossovers(str(tmp_path))
    assert list(back.columns) == model.CROSSOVER_COLUMNS and len(back) == 0
    assert os.path.getsize(tmp_path / "crossovers.bed") == 0


def test_float_positions_written_exactly(tmp_path):
    big = 15_234_567
    df = pd.DataFrame([_xo(start=float(big), end=float(big + 9), mid=float(big + 4), width=9.0,
                           support_left=3.0, support_right=1234567.0, lod=123.456789, event_id="xo1"),
                       _xo(start=999_999_999, end=1_000_000_001, mid=1_000_000_000, width=2, event_id="xo2")])
    df["age"] = [1.234567891e-8, 250000.5]
    model.write_crossovers(df, str(tmp_path))
    back = model.read_crossovers(str(tmp_path))
    assert back["start"].tolist() == [big, 999_999_999] and back["end"].tolist() == [big + 9, 1_000_000_001]
    assert back["support_right"].tolist() == [1234567, 6]
    assert back["lod"].iloc[0] == 123.456789 and back["age"].tolist() == [1.234567891e-8, 250000.5]
    bed = [ln.split("\t") for ln in (tmp_path / "crossovers.bed").read_text().splitlines()]
    assert [(int(b[1]), int(b[2])) for b in bed] == list(zip(back["start"], back["end"]))
    tsv = (tmp_path / "crossovers.tsv").read_text()
    assert "e+" not in tsv and f"\t{big}\t{big + 9}\t" in tsv


def test_non_whole_positions_fail(tmp_path):
    with pytest.raises(ValueError, match="start"):
        model.write_crossovers(pd.DataFrame([_xo(start=10.5)]), str(tmp_path))
    with pytest.raises(ValueError, match="support_left"):
        model.write_crossovers(pd.DataFrame([_xo(support_left=float("nan"))]), str(tmp_path))


def test_exposure_windows():
    ex = model.Exposure({"c": 200})
    ex.add("c", [0], [100])
    ex.add("c", np.array([0]), np.array([100]))
    ex.add("c", [50], [150])
    ex.finalize()
    assert ex.in_windows("c", np.array([0, 50, 100, 150])).tolist() == [100, 150, 50]
    assert ex.in_windows("c", np.array([0, 200])).tolist() == [300]
    assert ex.in_windows("c", np.array([120, 130])).tolist() == [10]


def test_exposure_weights_and_many_intervals():
    rng = np.random.default_rng(3)
    size = 10_000
    ex = model.Exposure({"c": size})
    dense = np.zeros(size)
    for _ in range(30):
        s = rng.integers(0, size, 1000)
        e = np.minimum(s + rng.integers(1, 500, 1000), size)
        w = float(rng.integers(1, 4))
        ex.add("c", s, e, weight=w)
        np.add.at(dense, np.concatenate([np.arange(a, b) for a, b in zip(s, e)]), w)
    ex.finalize()
    edges = np.arange(0, size + 1, 250)
    want = np.add.reduceat(dense, edges[:-1])
    assert np.allclose(ex.in_windows("c", edges), want)


def test_nocall_is_complement(tmp_path):
    ex = model.Exposure({"c1": 100, "c2": 50, "c3": 30})
    ex.add("c1", [10, 40], [20, 100])
    ex.add("c1", [15], [30])
    ex.add("c2", [0], [50])
    ex.finalize()
    nc = ex.nocall()
    assert list(nc.columns) == ["chrom", "start", "end"]
    assert nc.values.tolist() == [["c1", 0, 10], ["c1", 30, 40], ["c3", 0, 30]]
    model.write_nocall(ex, str(tmp_path), "no informative markers")
    lines = (tmp_path / "details" / "nocall.bed").read_text().splitlines()
    assert lines[0] == "c1\t0\t10\tno_informative_markers"
    assert len(lines) == 3


def test_exposure_save_load(tmp_path):
    ex = model.Exposure({"c1": 100, "c 2": 60})
    ex.add("c1", [10], [60], weight=2.5)
    ex.add("c 2", [0], [60])
    ex.finalize()
    p = str(tmp_path / "exposure.npz")
    ex.save(p)
    back = model.Exposure.load(p)
    assert back.chrom_sizes == {"c1": 100, "c 2": 60}
    edges = np.array([0, 30, 100])
    assert back.in_windows("c1", edges).tolist() == ex.in_windows("c1", edges).tolist() == [50.0, 75.0]
    assert back.nocall().values.tolist() == ex.nocall().values.tolist()


def test_exposure_tiny_weights_and_float_noise(tmp_path):
    ex = model.Exposure({"c": 100, "d": 100})
    ex.add("c", [0], [50], weight=1e-12)                       # real but tiny weight: still observed
    ex.add("d", [0, 5], [10, 20], weight=np.array([0.1, 0.2]))  # 0.1 + 0.2 - 0.1 - 0.2 leaves float residue
    ex.add("d", [20, 20, 20], [30, 30, 30], weight=0.1)
    ex.add("d", [30], [40], weight=0.3)                         # 0.1 * 3 next to 0.3: one step
    assert ex.nocall().values.tolist() == [["c", 50, 100], ["d", 40, 100]]
    assert np.isclose(ex.in_windows("c", np.array([0, 100]))[0], 5e-11)
    s, e, w = ex.segments("d")
    assert s.tolist() == [0, 5, 10, 20, 40] and w[-1] == 0.0 and np.isclose(w[3], 0.3)
    p = str(tmp_path / "x.npz")
    ex.save(p)
    assert model.Exposure.load(p).nocall().values.tolist() == ex.nocall().values.tolist()


def test_exposure_many_single_adds():
    rng = np.random.default_rng(2)
    s = rng.integers(0, 9000, 5000)
    e = s + rng.integers(1, 1000, 5000)
    one = model.Exposure({"c": 10_000})
    one.add("c", s, e)
    many = model.Exposure({"c": 10_000})
    for a, b in zip(s.tolist(), e.tolist()):
        many.add("c", [a], [b])
    assert len(many._buf["c"]) < 1024                         # calls are joined as they come
    edges = np.arange(0, 10_001, 100)
    assert np.array_equal(many.in_windows("c", edges), one.in_windows("c", edges))
    assert many.nocall().values.tolist() == one.nocall().values.tolist()


def test_writers_create_outdir(tmp_path):
    ex = model.Exposure({"c": 10})
    out = str(tmp_path / "new" / "dir")
    model.write_nocall(ex, out, "none")
    model.write_meta(model.RunMeta("pool", None, 0, 1.0, "cM/Mb", {"c": 10}), out + "2")
    assert os.path.exists(os.path.join(out, "details", "nocall.bed")) and os.path.exists(os.path.join(out + "2", "details", "run.json"))


def test_exposure_clips_to_chromosome():
    ex = model.Exposure({"c": 100})
    ex.add("c", [-5, 90], [10, 130])
    assert ex.in_windows("c", np.array([0, 100])).tolist() == [20]


def test_meta_roundtrip(tmp_path):
    meta = model.RunMeta(design="family", cross="bc", n_units=40, meioses_per_unit=1.0, rate_unit="cM/Mb",
                         chrom_sizes={"c1": np.int64(100)}, version="0.1.0", inputs=["a.vcf"],
                         tools={"bcftools": "1.25"}, notes=["parent identity unresolved"],
                         extra={"fp_rate": np.float64(1e-6)})
    model.write_meta(meta, str(tmp_path))
    back = model.read_meta(str(tmp_path))
    assert back == meta and type(back.chrom_sizes["c1"]) is int


def test_names_stay_text_and_extra_numbers_are_numbers(tmp_path):
    """Names (chromosome, unit, lineage and the like) stay as written, even NA, 001 or 2.10; an extra column
    becomes a number only if every value is a number written plainly, which reads back the same."""
    df = pd.DataFrame([_xo(chrom="NA", unit="001", event_id="xo1"), _xo(chrom="2.10", unit="2.10", event_id="xo2")])
    df["lineage"] = ["001", "2.10"]
    df["label"] = ["001", "7"]                      # not a name column, but 001 is no plain number
    df["score2"] = [3, 12]
    df["ratio"] = [0.25, float("nan")]
    model.write_crossovers(df, str(tmp_path))
    back = model.read_crossovers(str(tmp_path))
    assert back["chrom"].tolist() == ["NA", "2.10"] and back["unit"].tolist() == ["001", "2.10"]
    assert back["lineage"].tolist() == ["001", "2.10"] and back["label"].tolist() == ["001", "7"]
    assert back["score2"].tolist() == [3, 12] and back["ratio"].iloc[0] == 0.25 and np.isnan(back["ratio"].iloc[1])
