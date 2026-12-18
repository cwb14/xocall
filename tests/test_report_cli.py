import gzip
import importlib.util
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest

from xocall import cli, model
from xocall.report import pipeline

SIZES = {"c1": 3_000_000, "c2": 2_000_000}
W = 100_000


@pytest.fixture(autouse=True)
def no_figure(monkeypatch):
    """These tests are about the tables and the summary; the overview figure has its own tests."""
    monkeypatch.setitem(sys.modules, "xocall.report.figure", None)


def _make_run(path, design, cross=None, n=200, hot_window=None, seed=0):
    """A finished door run: crossovers.tsv, work/exposure.npz, run.json. hot_window: index of a window on c1
    that gets five times the crossovers of the others."""
    rng = np.random.default_rng(seed)
    rows = []
    for c, size in SIZES.items():
        n_xo = n * size // 1_000_000 if design != "family" else rng.poisson(size / 2_500_000 * n)
        pos = rng.integers(0, size - 1000, size=n_xo)
        if hot_window is not None and c == "c1":
            extra = int(4 * n_xo * W / size)
            pos = np.r_[pos, rng.integers(hot_window * W, (hot_window + 1) * W - 1000, size=extra)]
        for j, p in enumerate(pos):
            unit = f"u{j % n}" if design == "family" else f"r{len(rows)}"
            rows.append((c, p, p + 500, p + 250, 500, design, unit, "parent1" if design == "family" else "lineX",
                         "a", "b", 5, 5, 8.0, "PASS", f"x{len(rows)}"))
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    ex = model.Exposure(SIZES)
    for c, size in SIZES.items():
        ex.add(c, [0], [size], n if design == "family" else 1)
    os.makedirs(os.path.join(path, "work"), exist_ok=True)
    model.write_crossovers(xo, str(path))
    ex.save(os.path.join(path, "work", "exposure.npz"))
    model.write_meta(model.RunMeta(design=design, cross=cross, n_units=n,
                                   meioses_per_unit=1.0 if design == "family" else None,
                                   rate_unit="cM/Mb" if design == "family" else "crossovers/Mb",
                                   chrom_sizes=SIZES), str(path))
    return str(path)


def _figure_built():
    return importlib.util.find_spec("xocall.report.figure") is not None


def test_report_rebuilds_tables(tmp_path):
    d = _make_run(tmp_path / "fam", "family", cross="bc", hot_window=7)
    assert cli.main(["report", d, "--window", str(W)]) == 0
    for f in ("landscape.tsv", "landscape.bedgraph", "hotspots.bed", "coldspots.bed", "map.tsv",
              "interference.tsv", "summary.md", "methods.md"):
        assert os.path.exists(os.path.join(d, f)), f
    assert not os.path.exists(os.path.join(d, "features.tsv"))
    with open(os.path.join(d, "landscape.tsv")) as fh:
        assert fh.readline().startswith("# intervals are 0-based, half-open")
    bg = pd.read_csv(os.path.join(d, "landscape.bedgraph"), sep="\t", header=None)
    assert bg.shape[1] == 4 and (bg[2] - bg[1] == W).all() and bg[1].iloc[0] == 0
    hot = pd.read_csv(os.path.join(d, "hotspots.bed"), sep="\t", header=None)
    assert hot.shape[1] == 12 and hot.iloc[0, 1] == 7 * W and hot.iloc[0, 2] == 8 * W
    assert hot.iloc[0, 3].startswith("hot") and hot.iloc[0, 5] == "." and hot.iloc[0, 6] > 3
    assert os.path.getsize(os.path.join(d, "coldspots.bed")) == 0
    with open(os.path.join(d, "summary.md")) as fh:
        assert "No region had fewer crossovers than expected" in fh.read()
    os.remove(os.path.join(d, "landscape.tsv"))
    assert cli.main(["report", d, "--window", str(W)]) == 0
    assert os.path.exists(os.path.join(d, "landscape.tsv"))
    with open(os.path.join(d, "xocall.log")) as fh:
        log = fh.read()
    assert "report" in log
    if not _figure_built():
        assert log.count("overview figure") == 2                # one line per report run


def test_report_two_runs_kept_separate(tmp_path):
    g = _make_run(tmp_path / "lines", "genomes", n=150, seed=1)
    f = _make_run(tmp_path / "cross", "family", cross="bc", n=200, seed=2)
    pipeline.build([g, f])
    assert os.path.exists(os.path.join(g, "historical_map.tsv")) and not os.path.exists(os.path.join(g, "map.tsv"))
    assert os.path.exists(os.path.join(f, "map.tsv")) and not os.path.exists(os.path.join(f, "historical_map.tsv"))
    rg, rf = pipeline.load_run(g), pipeline.load_run(f)
    assert (rg["label"], rf["label"]) == ("lines", "cross")
    assert rg["map"] is None and rg["historical_map"] is not None and rf["map"] is not None
    n_g = int((rg["crossovers"]["filter"] == "PASS").sum())
    assert rg["landscape"]["count"].sum() == pytest.approx(n_g)
    assert rf["landscape"]["count"].sum() == pytest.approx(len(rf["crossovers"]))
    with open(os.path.join(g, "summary.md")) as fh:
        sg = fh.read()
    with open(os.path.join(f, "summary.md")) as fh:
        sf = fh.read()
    assert "historical" in sg and "cM/Mb" not in sg.split("## What this data could not show")[0]
    assert "cM/Mb" in sf
    if not _figure_built():
        assert not os.path.exists(os.path.join(g, "xocall_report.pdf"))


def test_load_run_contract(tmp_path):
    d = _make_run(tmp_path / "fam", "family", cross="bc")
    pipeline.build(d)
    run = pipeline.load_run(d)
    assert set(run) == {"meta", "outdir", "label", "work", "crossovers", "exposure", "window", "landscape", "hot",
                        "cold", "info", "map", "historical_map", "interference", "features", "power", "samples",
                        "tracts", "clock", "pairs", "short_tracts", "files", "absent", "track_exposure",
                        "power_all"}
    assert run["files"] == dict.fromkeys(("blocks", "switches", "nocall", "reads_evidence", "complex_reads",
                                          "markers"))
    assert run["work"] == os.path.join(os.path.abspath(d), "work")
    assert isinstance(run["exposure"], model.Exposure) and run["window"] > 0
    assert list(run["landscape"].columns) == ["chrom", "start", "end", "count", "exposure", "rate", "rate_lo",
                                              "rate_hi", "evaluable", "expected", "p", "q", "call"]
    assert list(run["hot"].columns) == ["chrom", "start", "end", "observed", "expected", "fold", "p", "q",
                                        "n_windows"]
    assert {"min_detectable_fold", "cold_detectable", "gini", "gini_uniform"} <= set(run["info"])
    assert run["features"] is None and "features.tsv" in run["absent"]
    assert run["power"] is None and run["power_all"] is None and "power.tsv" in run["absent"]
    assert list(run["map"].columns) == ["chrom", "start", "end", "track", "crossovers", "meioses",
                                        "observed_bp", "cM", "covered", "basis"]
    assert "n_chains" in run["interference"].columns and run["track_exposure"] == {}


def test_features_reused_when_rebuilt(tmp_path):
    d = _make_run(tmp_path / "fam", "family", cross="bc")
    bed = tmp_path / "genes.bed"
    bed.write_text("".join(f"c1\t{i * 50_000}\t{i * 50_000 + 5_000}\n" for i in range(50)))
    assert cli.main(["report", "--features", str(bed), d]) == 0       # the option takes one file, not the folder
    first = pd.read_csv(os.path.join(d, "features.tsv"), sep="\t")
    os.remove(os.path.join(d, "features.tsv"))
    assert cli.main(["report", d]) == 0
    again = pd.read_csv(os.path.join(d, "features.tsv"), sep="\t")
    assert again["class"].tolist() == first["class"].tolist() == ["genes"]


def test_missing_exposure_fails_plainly(tmp_path):
    d = _make_run(tmp_path / "fam", "family", cross="bc")
    os.remove(os.path.join(d, "work", "exposure.npz"))
    with pytest.raises(SystemExit, match="exposure.npz"):
        cli.main(["report", d])


@pytest.mark.parametrize("design", ["genomes", "family", "pool"])
def test_report_handles_no_crossovers(tmp_path, design):
    d = str(tmp_path / design)
    os.makedirs(os.path.join(d, "work"))
    model.write_crossovers(model.empty_crossovers(), d)
    ex = model.Exposure(SIZES)
    for c, size in SIZES.items():
        ex.add(c, [0], [size], 10 if design != "genomes" else 1)
    ex.save(os.path.join(d, "work", "exposure.npz"))
    model.write_meta(model.RunMeta(design=design, cross="bc" if design == "family" else None, n_units=10,
                                   meioses_per_unit=None if design == "genomes" else 1.0,
                                   rate_unit="crossovers/Mb" if design == "genomes" else "cM/Mb",
                                   chrom_sizes=SIZES), d)
    pipeline.build(d)
    run = pipeline.load_run(d)
    assert len(run["hot"]) == 0 and len(run["cold"]) == 0
    assert run["landscape"]["count"].sum() == 0
    assert os.path.getsize(os.path.join(d, "hotspots.bed")) == 0
    fit = run["interference"][run["interference"]["kind"] == "fit"]
    assert (fit["method"] == "not estimated").all()
    with open(os.path.join(d, "summary.md")) as fh:
        assert "No crossover passed the filters" in fh.read()


def test_features_option_repeats(tmp_path):
    d = _make_run(tmp_path / "fam", "family", cross="bc")
    beds = []
    for name, off in (("genes", 0), ("repeats", 20_000)):
        b = tmp_path / f"{name}.bed"
        b.write_text("".join(f"c1\t{i * 50_000 + off}\t{i * 50_000 + off + 5_000}\n" for i in range(50)))
        beds.append(str(b))
    assert cli.main(["report", "--features", beds[0], "--features", beds[1], d]) == 0
    got = pd.read_csv(os.path.join(d, "features.tsv"), sep="\t")
    assert got["class"].tolist() == ["genes", "repeats"]


def test_per_track_exposure_files_are_used(tmp_path):
    d = _make_run(tmp_path / "fam", "family", cross="f1", n=200)
    xo = pd.read_csv(os.path.join(d, "crossovers.tsv"), sep="\t", comment="#")
    half = xo.iloc[::2].assign(track="parent2")
    model.write_crossovers(pd.concat([xo, half], ignore_index=True), d)
    for t, start in (("parent1", 0), ("parent2", 1_500_000)):     # parent 2 seen only from 1.5 Mb on c1
        one = model.Exposure(SIZES)
        for c, size in SIZES.items():
            one.add(c, [start if c == "c1" else 0], [size], 200)
        one.save(os.path.join(d, "work", f"exposure.{t}.npz"))
    pipeline.build(d)
    run = pipeline.load_run(d)
    assert set(run["track_exposure"]) == {"parent1", "parent2"}
    m = run["map"]
    p2 = m[(m["track"] == "parent2") & (m["chrom"] == "c1")]
    assert not p2.loc[p2["end"] <= 1_500_000, "covered"].any()
    assert p2.loc[p2["end"] <= 1_500_000, "cM"].max() == 0


def test_load_run_gives_paths_of_large_tables(tmp_path):
    d = _make_run(tmp_path / "g", "genomes", n=150)
    for name in ("blocks.tsv.gz", "switches.tsv.gz"):
        with gzip.open(os.path.join(d, name), "wt") as fh:
            fh.write("# intervals are 0-based, half-open\nchrom\tpair\tunit\tstart\tend\n")
    open(os.path.join(d, "nocall.bed"), "w").close()                  # empty: nothing could not be called
    pipeline.build(d)
    files = pipeline.load_run(d)["files"]
    root = os.path.abspath(d)
    assert files["blocks"] == os.path.join(root, "blocks.tsv.gz")
    assert files["switches"] == os.path.join(root, "switches.tsv.gz")
    assert files["nocall"] is None and files["reads_evidence"] is None and files["markers"] is None


def test_load_run_takes_the_pools_overall_power_row_apart(tmp_path):
    """The pool door's power.tsv ends with a row 'all' over every sequence: load_run gives the sequences as power
    (so no reader takes that row for a chromosome) and the row itself as power_all; tables without it are kept
    whole, with power_all None."""
    d = _make_run(tmp_path / "p", "pool", n=300)
    cols = ["chrom", "n_planted", "n_detectable", "recall", "recall_lo", "recall_hi", "median_width", "false_hit"]
    rows = [["c1", 200, 100, 0.8, 0.708, 0.873, 1500, 0], ["c2", 3, 0, "NA", "NA", "NA", "NA", "NA"],
            ["all", 203, 100, 0.8, 0.708, 0.873, 1500, 0]]
    pd.DataFrame(rows, columns=cols).to_csv(os.path.join(d, "power.tsv"), sep="\t", index=False)
    pipeline.build(d)
    for run in (pipeline.load_run(d), pipeline.compute_run(d)):
        assert run["power"]["chrom"].tolist() == ["c1", "c2"] and run["power"].index.tolist() == [0, 1]
        assert run["power_all"] == {"chrom": "all", "n_planted": 203, "n_detectable": 100, "recall": 0.8,
                                    "recall_lo": 0.708, "recall_hi": 0.873, "median_width": 1500, "false_hit": 0}
    pd.DataFrame(rows[:2], columns=cols).drop(columns=["recall_lo", "recall_hi"]).to_csv(
        os.path.join(d, "power.tsv"), sep="\t", index=False)
    run = pipeline.load_run(d)
    assert run["power"]["chrom"].tolist() == ["c1", "c2"] and run["power_all"] is None
    g = _make_run(tmp_path / "g", "genomes", n=150)
    pd.DataFrame(rows, columns=cols).assign(pair="a|b").to_csv(os.path.join(g, "power.tsv"), sep="\t", index=False)
    run = pipeline.compute_run(g)                               # only the pool door writes an overall row
    assert run["power"]["chrom"].tolist() == ["c1", "c2", "all"] and run["power_all"] is None


def test_power_scope_column_names_the_overall_row(tmp_path):
    """With a scope column the overall row is the one with scope 'run', whatever the sequences are called: a
    sequence named 'all' stays a sequence, even as the last row with the sums of the rows above."""
    d = _make_run(tmp_path / "p", "pool", n=300)
    cols = ["chrom", "n_planted", "n_detectable", "recall", "recall_lo", "recall_hi", "median_width", "false_hit",
            "scope"]
    c1 = ["c1", 200, 100, 0.8, 0.708, 0.873, 1500, 0, "sequence"]
    seq_all = ["all", 200, 100, 0.6, 0.497, 0.696, 1400, 0, "sequence"]
    run_row = ["all", 400, 200, 0.7, 0.632, 0.763, 1450, 0, "run"]
    path = os.path.join(d, "power.tsv")
    pd.DataFrame([c1, seq_all, run_row], columns=cols).to_csv(path, sep="\t", index=False)
    pipeline.build(d)
    for run in (pipeline.load_run(d), pipeline.compute_run(d)):
        assert run["power"]["chrom"].tolist() == ["c1", "all"] and run["power"].index.tolist() == [0, 1]
        assert run["power_all"]["scope"] == "run" and run["power_all"]["n_planted"] == 400
    pd.DataFrame([c1, seq_all], columns=cols).to_csv(path, sep="\t", index=False)   # no run row
    run = pipeline.load_run(d)
    assert run["power"]["chrom"].tolist() == ["c1", "all"] and run["power_all"] is None


@pytest.mark.parametrize("short", [True, False])
def test_features_header_says_when_not_significant_may_still_be_enriched(tmp_path, short):
    """features.tsv gets one header line, only when a class shorter than the crossover intervals is not
    significant; the table reads back the same."""
    d = _make_run(tmp_path / "fam", "family", cross="bc")
    run = pipeline.compute_run(d)
    run["features"] = pd.DataFrame({
        "class": ["CDS", "gene"], "observed_share": [0.24, 0.42], "null_share": [0.2, 0.4], "fold": [1.2, 1.05],
        "lo": [0.9, 0.9], "hi": [1.6, 1.2], "p": [0.2, 0.5], "n_crossovers": [200, 200],
        "median_feature_bp": [150.0 if short else 900.0, 3000.0], "median_interval_bp": [750.0, 750.0],
        "file": ["g.gff3", "g.gff3"]})
    pipeline.write_run(run)
    with open(os.path.join(d, "features.tsv")) as fh:
        head = fh.readline().rstrip("\n")
    if short:
        assert head == ("# CDS: not significant does not mean not enriched; these features are shorter than the "
                        "crossover intervals, so the test can miss a real enrichment: read fold, lo and hi")
    else:
        assert head.startswith("class\t")
    pd.testing.assert_frame_equal(pipeline.load_run(d)["features"], run["features"], check_dtype=False)


def test_figure_not_drawn_yet_leaves_tables_and_summary(tmp_path, monkeypatch):
    """A figure module that has no layout for this run raises its NotDrawnYet: the report still finishes."""
    fake = types.ModuleType("xocall.report.figure")

    class NotDrawnYet(NotImplementedError):
        pass

    def draw(runs, prefix):
        raise NotDrawnYet("the overview figure of family runs is not drawn yet")

    fake.NotDrawnYet, fake.draw = NotDrawnYet, draw
    monkeypatch.setitem(sys.modules, "xocall.report.figure", fake)
    d = _make_run(tmp_path / "fam", "family", cross="bc")
    assert cli.main(["report", d]) == 0
    assert os.path.exists(os.path.join(d, "summary.md"))
    with open(os.path.join(d, "xocall.log")) as fh:
        assert "overview figure: the overview figure of family runs is not drawn yet" in fh.read()
