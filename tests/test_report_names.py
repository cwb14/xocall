"""Names a user gives (samples, offspring, lines, chromosomes) read back as written through `xocall report`: the
tables it reads, summary.md, the landscape and map, and the figures of each design."""
import glob
import gzip
import json
import os

import numpy as np
import pytest

from test_figure import make_genomes_run, texts
from test_figure_family import make_family_run
from test_figure_pool import make_pool_run
from xocall.report import figure as F
from xocall.report import pipeline

pytestmark = pytest.mark.filterwarnings("error")

W = 100_000


def _rename_fields(path, mapping):
    """Replace every tab-separated field equal to a key of mapping, in a text table (gzip allowed)."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        lines = fh.read().split("\n")
    out = []
    for line in lines:
        if line.startswith("#"):
            out.append(line)
            continue
        out.append("\t".join(mapping.get(f, f) for f in line.split("\t")))
    with opener(path, "wt") as fh:
        fh.write("\n".join(out))


def _rename(obj, mapping):
    if isinstance(obj, str):
        return mapping.get(obj, obj)
    if isinstance(obj, list):
        return [_rename(v, mapping) for v in obj]
    if isinstance(obj, dict):
        return {k: _rename(v, mapping) for k, v in obj.items()}
    return obj


def rename_samples(d, mapping):
    """Rename samples in every table, in run.json and in the string arrays of the work files of a run."""
    for p in glob.glob(os.path.join(d, "**", "*.tsv*"), recursive=True) + glob.glob(os.path.join(d, "*.bed")):
        _rename_fields(p, mapping)
    with open(os.path.join(d, "details", "run.json")) as fh:
        meta = json.load(fh)
    meta["extra"] = _rename(meta.get("extra") or {}, mapping)
    with open(os.path.join(d, "details", "run.json"), "w") as fh:
        json.dump(meta, fh)
    for p in glob.glob(os.path.join(d, "work", "*.npz")):
        if os.path.basename(p) == "exposure.npz":
            continue
        z = dict(np.load(p, allow_pickle=False))
        for k, v in z.items():
            if v.dtype.kind == "U":
                z[k] = np.array([mapping.get(x, x) for x in v.ravel()], dtype=str).reshape(v.shape)
        np.savez(p, **z)


def _drawn_texts(d):
    """Every text of the run's figures, drawn again from the tables `xocall report` wrote."""
    import importlib
    run = pipeline.load_run(d)
    mod = importlib.import_module(f"xocall.report.figure_{run['meta'].design}")
    import matplotlib.pyplot as plt
    out = []
    with F.rc_context(F.style()):
        for make in mod.FIGURES:
            fig = make(run)
            if fig is not None:
                out += texts(fig)
                plt.close(fig.canvas.fig)
    return out


def test_genomes_lines_keep_their_names(tmp_path):
    haps = ["001", "2.10", "1e5"]
    d = make_genomes_run(tmp_path / "g", {"01": 1_000_000, "2.10": 800_000}, haps, planted="source")
    pipeline.build([d], window=W)
    run = pipeline.load_run(d)
    assert set(run["pairs"]["pair"]) == {"001|2.10", "001|1e5", "2.10|1e5"}
    assert run["pairs"]["x"].tolist()[0] == "001"
    assert set(run["landscape"]["chrom"]) == {"01", "2.10"}
    assert set(run["tracts"]["chrom"]) <= {"01", "2.10"}
    shown = _drawn_texts(d)
    assert {"01", "2.10"} <= set(shown)                         # chromosome names
    assert any("1e5" in t for t in shown) and any("001" in t for t in shown)
    assert not any(t in ("100000", "100000.0", "2.1") for t in shown)          # names never as numbers


def test_family_offspring_named_001_to_012_are_counted_and_drawn_once(tmp_path):
    d = make_family_run(tmp_path / "f", {"c1": 2_000_000, "c2": 1_500_000}, 12, flag_unit="s03")
    names = {f"s{i:02d}": f"{i:03d}" for i in range(1, 13)}
    rename_samples(d, names)
    pipeline.build([d], window=W)
    run = pipeline.load_run(d)
    assert run["samples"]["sample"].tolist() == list(names.values())
    assert set(run["crossovers"]["unit"]) <= set(names.values())
    assert set(run["map"]["chrom"]) == {"c1", "c2"} and set(run["landscape"]["chrom"]) == {"c1", "c2"}
    with open(os.path.join(d, "summary.md")) as fh:
        summary = fh.read()
    assert "in 11 F1 offspring" in summary and "003 was left out" in summary
    shown = _drawn_texts(d)
    assert all(shown.count(n) == 2 for n in names.values())      # a row for each parent's meiosis
    assert "parent A\n11 offspring" in shown and "1 left out" in shown


def test_pool_sample_and_control_keep_their_names(tmp_path):
    d = make_pool_run(tmp_path / "p", {"c1": 600_000, "c2": 400_000})
    rename_samples(d, {"pollen": "007", "leaf": "1.50"})
    pipeline.build([d], window=W)
    run = pipeline.load_run(d)
    assert run["samples"]["sample"].tolist() == ["007", "1.50"]
    assert set(run["landscape"]["chrom"]) == {"c1", "c2"}
    shown = _drawn_texts(d)
    assert "007" in shown and "1.50" in shown
    assert "7.0" not in shown and "7" not in shown


def test_a_control_named_na_is_a_name(tmp_path):
    d = make_pool_run(tmp_path / "p", {"c1": 600_000})
    rename_samples(d, {"leaf": "NA"})
    pipeline.build([d], window=W)
    run = pipeline.load_run(d)
    assert run["samples"]["sample"].tolist() == ["pollen", "NA"]
    assert "NA" in _drawn_texts(d)


def test_names_in_crossovers_stay_text(tmp_path):
    d = make_pool_run(tmp_path / "p", {"c1": 600_000})
    rename_samples(d, {"pollen": "007"})
    xo = pipeline.read_crossovers(d)
    assert set(xo["sample"]) == {"007"} and xo["start"].dtype == np.int64 and xo["lod"].dtype == np.float64
    d2 = make_genomes_run(tmp_path / "g", {"01": 800_000}, ["001", "2.10"])
    xo = pipeline.read_crossovers(d2)
    assert set(xo["chrom"]) == {"01"} and set(xo["unit"]) == {"001|2.10"}
    assert set(xo["lineage"]) <= {"001", "2.10", "unresolved"}
